#!/usr/bin/env python3
"""Per-sample group labels (case/control) from ENA fields only, without reading papers.

Scope (from study_info.tsv):
  direct rule   healthy_only -> all control/healthy; disease_only with one disease -> all case/that disease
  LLM rules     disease_only with several diseases; case_control/intervention with a clear case_label_hint
                (hint non-empty and without phrases like "cannot tell / unclear / check the paper")
The LLM does not label samples one by one. It looks at the study's attribute value distribution and
example sample title/alias, and writes ordered "field + regex -> group" rules that this script applies
to each sample (first match wins), plus optional regexes for subject ID and time point from title/alias.
So the number of LLM calls = number of studies, and results can be audited.

Output (data/preprocess/metadata/):
  sample_groups.tsv   one row per sample: status(case/control/other/unknown), condition, group,
                      label_src(study_rule/llm_rule/llm_default), label_rule, subject_raw, timepoint_raw
  label_summary.tsv   one row per study: coverage, counts per class, flags
  llm_label_cache/    one JSON per study (input hash, raw reply, parsed result)

Usage:
  python scripts/preprocess/metadata/m05_label_samples.py --limit 5
  python scripts/preprocess/metadata/m05_label_samples.py --studies PRJNA1,PRJNA2 --refresh
  python scripts/preprocess/metadata/m05_label_samples.py --workers 4
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402
from m04_extract_study_info import call_llm, parse_json  # noqa: E402
from m03_standardize_metadata import is_null  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
PROMPT_VERSION = "v1"
csv.field_size_limit(sys.maxsize)

NEG_HINT = re.compile(
    r"无法|未(明确|提供|体现|给出|标注|说明|见)|不明确|不清|需(结合|查看|参考|查阅)|"
    r"not (specified|provided|clear|indicated|available|possible)|unclear|cannot|no (clear|explicit)|"
    r"unknown|paper|论文|补充", re.I)
STATUSES = {"case", "control", "other", "unknown"}
MAX_VALUES = 60      # 属性不同取值数不超过此值才完整列出
N_EXAMPLES = 40      # 取值过多时列出的示例数

SYSTEM = ("You design sample-labelling rules for a human oral microbiome database. "
          "Given one ENA study's description and the distribution of its sample attributes, titles and "
          "aliases, write regex rules that assign every sample its group. Reply with one JSON object only.")

INSTRUCT = """Task: write ordered rules that label each sample of this study.

Output JSON:
{
  "rules": [
    {"field": "attr:<tag> | title | alias | description",
     "match": "<Python regex, applied with re.search, case-insensitive>",
     "status": "case | control | other",
     "condition": "<disease/state in short lowercase English, e.g. periodontitis, healthy, smoker, pre-treatment>",
     "group": "<the study's own group name, short>"}
  ],
  "default": {"status": "unknown", "condition": "", "group": ""},
  "subject": null or {"field": "title | alias | description | attr:<tag>", "regex": "<one capture group = subject id>"},
  "timepoint": null or {"field": "...", "regex": "<one capture group = timepoint>"},
  "notes": "<one sentence: what the rules rely on, any doubt>"
}

Rules:
- First matching rule wins; order specific rules before general ones. Use only fields/tags shown below.
- status: case = has the disease/condition under study; control = healthy or reference group;
  other = a third arm that is neither (e.g. different exposure, treated arm when both arms are diseased),
  also use other for samples that are not study subjects (e.g. blanks) if you see them.
- For interventions where everyone has the same disease, status=case for all and put the arm/time in group.
- Only write rules supported by the shown values; never guess from sample order. If the samples cannot be
  told apart, return an empty rules list and set default to what the study description supports for all
  samples (or unknown).
- subject/timepoint: only if a field clearly encodes them (and no dedicated attribute already exists);
  otherwise null.
"""


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def split_list(v):
    return [x.strip() for x in (v or "").split(";") if x.strip()]


def select_studies(info):
    """返回 {study: (method, row)}，method = rule_healthy / rule_disease / llm。"""
    sel = {}
    for r in info:
        pop, dis = r["population"], split_list(r["diseases"])
        hint = r["case_label_hint"].strip()
        if pop == "healthy_only":
            sel[r["study_accession"]] = ("rule_healthy", r)
        elif pop == "disease_only":
            sel[r["study_accession"]] = ("rule_disease" if len(dis) == 1 else "llm", r)
        elif pop in ("case_control", "intervention") and hint and not NEG_HINT.search(hint):
            sel[r["study_accession"]] = ("llm", r)
    return sel


def load_samples(meta, studies):
    by_study = defaultdict(list)
    for r in read_tsv(meta_file("samples.tsv", meta)):
        if r["study_accession"] in studies:
            by_study[r["study_accession"]].append(r)
    return by_study


def load_attrs(meta, accs):
    attrs = defaultdict(dict)
    with open(meta_file("sample_attributes.tsv", meta), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["sample_accession"] in accs and not is_null(r["value"]):
                attrs[r["sample_accession"]].setdefault(r["tag"].strip().lower(), r["value"].strip())
    return attrs


def field_value(s, attrs, field):
    """attr:<tag> 取属性；title/alias/description/runs 取样本字段。LLM 偶尔把两者写混，互相兜底。"""
    a = attrs.get(s["sample_accession"], {})
    if field.startswith("attr:"):
        t = field[5:].strip().lower()
        v = a.get(t) or (s.get(t) if t in ("title", "alias", "description") else "")
    else:
        v = s.get(field)
        if v is None:
            v = a.get(field.strip().lower(), "")
    return "" if not v or is_null(v) else v


def describe_field(name, values, n):
    """一个字段的取值概况文本；全相同或全空返回 None。"""
    c = Counter(v for v in values if v)
    if len(c) <= 1 and (not c or sum(c.values()) == n):
        return f"- {name}: constant = {next(iter(c), '')[:80]!r}" if c else None
    miss = n - sum(c.values())
    head = f"- {name}: {len(c)} distinct" + (f", {miss} empty" if miss else "")
    if len(c) <= MAX_VALUES:
        body = "; ".join(f"{v[:80]!r} x{k}" for v, k in c.most_common())
    else:
        vals = sorted(c)
        step = len(vals) / N_EXAMPLES
        body = "examples: " + "; ".join(repr(vals[int(i * step)][:80]) for i in range(N_EXAMPLES))
    return f"{head}\n    {body}"


def build_prompt(info, st, samples, attrs):
    n = len(samples)
    desc = (st.get("study_description") or st.get("description") or st.get("project_description") or "")
    lines = [f"Study {info['study_accession']} ({n} samples)",
             f"Title: {st.get('study_title') or info['study_title']}",
             f"Description: {desc[:3000]}",
             f"Design (extracted earlier): population={info['population']}; diseases={info['diseases']}; "
             f"exposures={info['exposures']}; longitudinal={info['longitudinal']}",
             f"Hint on how groups are encoded: {info['case_label_hint']}",
             "", "Sample fields:"]
    for fld in ("title", "alias", "description"):
        d = describe_field(fld, [field_value(s, attrs, fld) for s in samples], n)
        if d:
            lines.append(d)
    tags = Counter(t for s in samples for t in attrs.get(s["sample_accession"], {}))
    consts = []
    for t, _ in sorted(tags.items(), key=lambda x: -x[1]):
        d = describe_field(f"attr:{t}", [attrs.get(s["sample_accession"], {}).get(t, "") for s in samples], n)
        if d and "constant =" in d:
            consts.append(d)
        elif d:
            lines.append(d)
    if consts:
        lines.append("Constant attributes: " + " ".join(c[2:] for c in consts[:30]))
    return INSTRUCT + "\n\n" + "\n".join(lines)


def compile_rules(parsed):
    """校验并编译 LLM 规则；有问题抛 ValueError。"""
    rules = []
    for r in parsed.get("rules") or []:
        st = str(r.get("status", "")).lower()
        if st not in STATUSES:
            raise ValueError(f"bad status {st!r}")
        rules.append((r["field"], re.compile(r["match"], re.I), st,
                      str(r.get("condition") or ""), str(r.get("group") or "")))
    extra = {}
    for k in ("subject", "timepoint"):
        v = parsed.get(k)
        if v and v.get("field") and v.get("regex"):
            rx = re.compile(v["regex"], re.I)
            if rx.groups < 1:
                raise ValueError(f"{k} regex has no capture group")
            extra[k] = (v["field"], rx)
    return rules, extra


def ask(acc, prompt, model, cache_dir, refresh):
    key = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{SYSTEM}|{prompt}".encode()).hexdigest()
    cf = cache_dir / f"{acc}.json"
    if cf.exists() and not refresh:
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("key") == key and c.get("parsed"):
            return c["parsed"], "cached"
    parsed, status, reply = None, "error", ""
    for _ in range(2):   # 解析或正则编译失败重问一次
        reply = call_llm(prompt, model, max_tokens=3000, system=SYSTEM)
        try:
            parsed = parse_json(reply)
            compile_rules(parsed)
            status = "ok"
            break
        except (ValueError, KeyError, TypeError, re.error, json.JSONDecodeError) as e:
            parsed, status = None, f"invalid: {e}"
    cf.write_text(json.dumps(dict(key=key, model=model, prompt=prompt, reply=reply, parsed=parsed),
                             ensure_ascii=False, indent=1), encoding="utf-8")
    return parsed, status


def feedback(info, parsed, rows, samples, attrs):
    """检查规则执行结果；有问题时返回给 LLM 的反馈文本，否则 None。"""
    n = len(rows)
    st = Counter(r["status"] for r in rows)
    probs = []
    if n and st["unknown"] / n > 0.2:
        probs.append(f"{st['unknown']}/{n} samples ended as unknown")
    if info["population"] == "case_control" and n > 1 and (not st["case"] or not st["control"]):
        probs.append("this is a case_control study but no sample is labelled "
                     + ("case" if not st["case"] else "control"))
    if not probs:
        return None
    rules = parsed.get("rules") or []
    by_rule = defaultdict(list)
    for r, smp in zip(rows, samples):
        by_rule[r["label_rule"]].append((r, smp))
    lines = ["Your rules were applied to all samples.", f"Status counts: {dict(st)}",
             "Problems: " + "; ".join(probs), "What each rule caught (distinct values of the matched field):"]
    for key, items in sorted(by_rule.items()):
        r0 = items[0][0]
        fld = rules[int(key)]["field"] if key.isdigit() and int(key) < len(rules) else "alias"
        vals = Counter(field_value(smp, attrs, fld)[:80] for _, smp in items)
        lines.append(f"- rule {key} -> {r0['status']}/{r0['condition']}: {len(items)} samples; {fld} values: "
                     + "; ".join(f"{v!r} x{c}" for v, c in vals.most_common(8)))
        if key in ("default", "failed"):
            for f2 in ("title", "alias"):
                v2 = Counter(field_value(smp, attrs, f2)[:80] for _, smp in items)
                lines.append(f"    {f2} values: " + "; ".join(f"{v!r} x{c}" for v, c in v2.most_common(8)))
    lines.append("Check for regexes that match too broadly (e.g. 'asthma' also matching 'no asthma'; anchor them "
                 "or put the control rule first), wrong field names, or values you missed. Reply with the complete "
                 "corrected JSON in the same format. If the result is actually right (ENA holds only one group, or "
                 "nothing distinguishes the groups), return the same JSON and say so in notes.")
    return "\n".join(lines)


def ask_fix(cf, prompt, prev, fb, model, validate, refresh, system, max_tokens=3000):
    """带着上一轮答案和检查结果再问一次；结果存在同一缓存文件的 fix 字段。"""
    p2 = (f"{prompt}\n\n===== Your previous answer =====\n{json.dumps(prev, ensure_ascii=False)}"
          f"\n\n===== Check result =====\n{fb}")
    key = hashlib.sha1(f"{PROMPT_VERSION}|{model}|{system}|{p2}".encode()).hexdigest()
    c = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
    fx = c.get("fix") or {}
    if fx.get("key") == key and fx.get("parsed") and not refresh:
        return fx["parsed"]
    parsed, reply = None, ""
    for _ in range(2):
        reply = call_llm(p2, model, max_tokens=max_tokens, system=system)
        try:
            parsed = parse_json(reply)
            validate(parsed)
            break
        except (ValueError, KeyError, TypeError, re.error, json.JSONDecodeError):
            parsed = None
    c["fix"] = dict(key=key, feedback=fb, reply=reply, parsed=parsed)
    cf.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    return parsed


def process(acc, info, prompt, samples, attrs, model, cache_dir, refresh):
    parsed, status = ask(acc, prompt, model, cache_dir, refresh)
    if not parsed:
        return None, status, None
    rows = apply_rules(parsed, samples, attrs)
    fb = feedback(info, parsed, rows, samples, attrs)
    if fb:
        p2 = ask_fix(cache_dir / f"{acc}.json", prompt, parsed, fb, model, compile_rules, refresh, SYSTEM)
        if p2:
            parsed, rows, status = p2, apply_rules(p2, samples, attrs), status + "+fix"
    return parsed, status, rows


def apply_rules(parsed, samples, attrs):
    rules, extra = compile_rules(parsed)
    dflt = parsed.get("default") or {}
    d_st = str(dflt.get("status") or "unknown").lower()
    d_st = d_st if d_st in STATUSES else "unknown"
    out = []
    for s in samples:
        row = dict(status=d_st, condition=str(dflt.get("condition") or ""),
                   group=str(dflt.get("group") or ""), label_src="llm_default", label_rule="default")
        for i, (fld, rx, st, cond, grp) in enumerate(rules):
            if rx.search(field_value(s, attrs, fld)):
                row.update(status=st, condition=cond, group=grp, label_src="llm_rule", label_rule=str(i))
                break
        for k, (fld, rx) in extra.items():
            m = rx.search(field_value(s, attrs, fld))
            row[f"{k}_raw"] = m.group(1) if m else ""
        out.append(row)
    return out


def summarize(acc, method, info, rows, status, notes=""):
    n = len(rows)
    st = Counter(r["status"] for r in rows)
    matched = sum(not r["label_src"].endswith("_default") for r in rows)
    flags = []
    if method in ("llm", "paper"):
        if n and matched / n < 0.8:
            flags.append("low_coverage")
        if info["population"] == "case_control" and (st["case"] == 0 or st["control"] == 0):
            flags.append("single_class")
        if status.split("+")[0] not in ("ok", "cached"):
            flags.append("llm_failed")
    return dict(study_accession=acc, method=method, population=info["population"], n_samples=n,
                n_matched=matched, coverage=f"{matched / n:.3f}" if n else "",
                n_case=st["case"], n_control=st["control"], n_other=st["other"], n_unknown=st["unknown"],
                conditions="; ".join(f"{c}={k}" for c, k in Counter(r["condition"] for r in rows).most_common(8)),
                flags=",".join(flags), status=status, notes=notes)


GROUP_FIELDS = ["sample_accession", "study_accession", "status", "condition", "group",
                "label_src", "label_rule", "subject_raw", "timepoint_raw"]
SUM_FIELDS = ["study_accession", "method", "population", "n_samples", "n_matched", "coverage",
              "n_case", "n_control", "n_other", "n_unknown", "conditions", "flags", "status", "notes"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=META,
                    help="old flat metadata dir; default = split layout in scripts/paths.py")
    ap.add_argument("--model", default=os.environ.get("EXTRACT_MODEL", "claude-sonnet-5"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N LLM studies (for testing)")
    ap.add_argument("--studies", default="", help="comma-separated study accessions")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()

    sel = select_studies(read_tsv(meta_file("study_info.tsv", a.meta)))
    if a.studies:
        want = set(a.studies.split(","))
        sel = {k: v for k, v in sel.items() if k in want}
    llm_ids = sorted(k for k, (m, _) in sel.items() if m == "llm")
    if a.limit:
        keep = set(llm_ids[:a.limit])
        sel = {k: v for k, v in sel.items() if v[0] != "llm" or k in keep}
        llm_ids = sorted(keep)
    log(f"studies: {dict(Counter(m for m, _ in sel.values()))}")
    if llm_ids and "ANTHROPIC_API_KEY" not in os.environ:
        sys.exit("Env var ANTHROPIC_API_KEY is required")

    samples = load_samples(a.meta, set(sel))
    attrs = load_attrs(a.meta, {s["sample_accession"] for k in llm_ids for s in samples[k]})
    studies = {r["study_accession"]: r for r in read_tsv(meta_file("studies.tsv", a.meta))}
    cache_dir = meta_file("llm_label_cache", a.meta)
    cache_dir.mkdir(exist_ok=True)

    groups, summary = [], []
    for acc, (method, info) in sel.items():
        if method == "llm":
            continue
        if method == "rule_healthy":
            lab = dict(status="control", condition="healthy", group="")
        else:
            lab = dict(status="case", condition=split_list(info["diseases"])[0].lower(), group="")
        rows = [dict(lab, label_src="study_rule", label_rule=method) for _ in samples[acc]]
        summary.append(summarize(acc, method, info, rows, "rule"))
        groups += [dict(r, sample_accession=s["sample_accession"], study_accession=acc)
                   for r, s in zip(rows, samples[acc])]

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, acc, sel[acc][1],
                          build_prompt(sel[acc][1], studies.get(acc, {}), samples[acc], attrs),
                          samples[acc], attrs, a.model, cache_dir, a.refresh): acc for acc in llm_ids}
        done = Counter()
        for i, f in enumerate(as_completed(futs), 1):
            acc = futs[f]
            info = sel[acc][1]
            try:
                parsed, status, rows = f.result()
            except Exception as e:  # noqa: BLE001
                parsed, status, rows = None, f"error: {e}", None
            if rows is not None:
                notes = str(parsed.get("notes") or "")
            else:
                rows = [dict(status="unknown", condition="", group="", label_src="llm_default",
                             label_rule="failed") for _ in samples[acc]]
                notes = ""
            summary.append(summarize(acc, "llm", info, rows, status, notes))
            groups += [dict(r, sample_accession=s["sample_accession"], study_accession=acc)
                       for r, s in zip(rows, samples[acc])]
            done[status.split(":")[0]] += 1
            if i % 25 == 0 or i == len(futs):
                log(f"llm {i}/{len(futs)} {dict(done)}")

    write_tsv(meta_file("sample_groups.tsv", a.meta), groups, GROUP_FIELDS)
    summary.sort(key=lambda r: r["study_accession"])
    write_tsv(meta_file("label_summary.tsv", a.meta), summary, SUM_FIELDS)
    log("samples by status:", dict(Counter(g["status"] for g in groups)))
    log("samples by label_src:", dict(Counter(g["label_src"] for g in groups)))
    log("study flags:", dict(Counter(f for r in summary for f in r["flags"].split(",") if f)))


if __name__ == "__main__":
    main()
