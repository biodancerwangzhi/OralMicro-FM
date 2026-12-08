#!/usr/bin/env python3
"""Item 6: spot check of group labels.

Stratify by label_src (study_rule / llm_rule / llm_default / paper_rule / paper_table / paper_default),
sample some studies per stratum and a few samples per study, and let a separate LLM call that sees only
the raw fields and the rule used judge each label (correct / wrong / cannot_tell). Then draw a manual review table.

Note: the checking model and the labelling model are both Sonnet, so errors may be correlated; it sees only
ENA fields and a note on the paper excerpt, so most paper_* labels will be cannot_tell. The manual review
table is used to calibrate this estimate.

Output:
  spot_check.tsv          one row per checked sample: label + verdict
  spot_check_summary.tsv  accuracy per stratum (with 95% Wilson interval)
  manual_review.tsv       manual review table (human_verdict left blank)

Usage:
  python scripts/preprocess/metadata/m08_spot_check.py --studies-per-stratum 40 --per-study 5 --workers 6
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402
from m04_extract_study_info import call_llm, parse_json  # noqa: E402
from m05_label_samples import load_attrs, read_tsv  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
csv.field_size_limit(sys.maxsize)
STRATA = ["study_rule", "llm_rule", "llm_default", "paper_rule", "paper_table", "paper_default"]
VERDICTS = {"correct", "wrong", "cannot_tell"}
MAX_ATTRS = 25

SYSTEM = ("You audit sample group labels in a human oral microbiome database. You did not write the labels. "
          "Judge each label only from the evidence shown. Reply with one JSON object only.")

INSTRUCT = """Each sample below was labelled automatically. Check every label against the evidence.

status meanings: case = has the disease/condition under study; control = healthy or reference group;
other = a third arm or a non-subject sample (blank, mock); unknown = cannot be told.

For each sample give:
- verdict: "correct" if the evidence supports this status (and condition is not contradicted),
  "wrong" if the evidence points to a different status or condition,
  "cannot_tell" if the shown evidence is not enough to decide either way.
- expected: the status you think is right (only when verdict is wrong, else "").
- reason: a few words.

A label of unknown is "correct" when the shown fields really cannot separate groups, and "wrong" when they can.

Output JSON: {"samples": [{"sample": "<accession>", "verdict": "...", "expected": "...", "reason": "..."}]}
"""


def wilson(k, n, z=1.96):
    if not n:
        return "", ""
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((c - h) / d, 3), round((c + h) / d, 3)


def load_rules():
    """{(study, 'llm'|'paper'): parsed}，有 fix 用 fix 的结果。"""
    out = {}
    for kind, d in (("llm", "llm_label_cache"), ("paper", "llm_paper_cache")):
        for f in meta_file(d, META).glob("*.json"):
            c = json.loads(f.read_text(encoding="utf-8"))
            p = (c.get("fix") or {}).get("parsed") or c.get("parsed")
            if p:
                out[(f.stem, kind)] = p
    return out


def rule_text(parsed, src, idx):
    """把 label_rule 编号还原成规则文本。"""
    if not parsed:
        return idx
    try:
        if src.endswith("_default"):
            return "default: " + json.dumps(parsed.get("default"), ensure_ascii=False)
        if src == "paper_table":
            k, j = idx[1:].split(".")
            tr = parsed["table_rules"][int(k) - 1]
            r = tr["rules"][int(j)]
            return f"table {tr.get('table')} key_col={tr.get('key_col')} value_col={tr.get('value_col')}: " \
                   + json.dumps(r, ensure_ascii=False)
        return json.dumps(parsed["rules"][int(idx)], ensure_ascii=False)
    except (KeyError, IndexError, ValueError, TypeError):
        return idx


def pick(meta, a):
    """分层抽样：每层抽 study，每个 study 尽量各 status 都抽到。"""
    by = defaultdict(lambda: defaultdict(list))
    for r in meta:
        if r["keep"] == "1" and r["label_src"] in STRATA:
            by[r["label_src"]][r["study_accession"]].append(r)
    rng, out = random.Random(a.seed), []
    for s in STRATA:
        studies = sorted(by[s])
        rng.shuffle(studies)
        for st in studies[:a.studies_per_stratum]:
            rows = by[s][st][:]
            rng.shuffle(rows)
            rows.sort(key=lambda r: r["status"])   # 稳定排序后轮流取各 status
            grp = defaultdict(list)
            for r in rows:
                grp[r["status"]].append(r)
            chosen = []
            while len(chosen) < a.per_study and any(grp.values()):
                for k in list(grp):
                    if grp[k] and len(chosen) < a.per_study:
                        chosen.append(grp[k].pop())
            out.extend((s, st, r) for r in chosen)
    return out


def build_prompt(st, info, studies, rows, samples, attrs, rules, notes):
    s0 = studies.get(st, {})
    desc = s0.get("study_description") or s0.get("description") or s0.get("project_description") or ""
    lines = [f"Study {st}", f"Title: {s0.get('study_title') or info.get('study_title', '')}",
             f"Description: {desc[:2500]}",
             f"Design: population={info.get('population', '')}; diseases={info.get('diseases', '')}; "
             f"exposures={info.get('exposures', '')}",
             f"Labeller's notes: {notes[:1500]}", "", "Samples:"]
    for src, r in rows:
        acc = r["sample_accession"]
        s = samples.get(acc, {})
        at = attrs.get(acc, {})
        fields = {k: s.get(k, "") for k in ("title", "alias", "description") if s.get(k)}
        fields.update(list(at.items())[:MAX_ATTRS])
        kind = "paper" if src.startswith("paper") else "llm"
        lines.append(json.dumps(dict(
            sample=acc, fields={k: str(v)[:120] for k, v in fields.items()},
            label=dict(status=r["status"], condition=r["condition"], group=r["group"]),
            label_source=src, rule_used=rule_text(rules.get((st, kind)), src, r.get("label_rule", ""))),
            ensure_ascii=False))
    return INSTRUCT + "\n\n" + "\n".join(lines)


def verify(st, prompt, accs, model, cache_dir, refresh):
    key = hashlib.sha1(f"{model}|{SYSTEM}|{prompt}".encode()).hexdigest()
    cf = cache_dir / f"{st}.json"
    if cf.exists() and not refresh:
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("key") == key and c.get("parsed"):
            return c["parsed"], "cached"
    parsed, status, reply = None, "error", ""
    for _ in range(2):
        reply = call_llm(prompt, model, max_tokens=2500, system=SYSTEM)
        try:
            parsed = parse_json(reply)
            got = {x["sample"] for x in parsed["samples"]}
            if not accs <= got:
                raise ValueError(f"missing {len(accs - got)} samples")
            status = "ok"
            break
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            parsed, status = None, f"invalid: {e}"
    cf.write_text(json.dumps(dict(key=key, model=model, prompt=prompt, reply=reply, parsed=parsed),
                             ensure_ascii=False, indent=1), encoding="utf-8")
    return parsed, status


OUT_FIELDS = ["stratum", "study_accession", "sample_accession", "status", "condition", "group", "rule_used",
              "verdict", "expected", "reason", "check_status"]
SUM_FIELDS = ["stratum", "n_studies", "n_samples", "correct", "wrong", "cannot_tell", "acc_decidable",
              "ci_low", "ci_high", "wrong_by_status"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("EXTRACT_MODEL", "claude-sonnet-5"))
    ap.add_argument("--studies-per-stratum", type=int, default=40)
    ap.add_argument("--per-study", type=int, default=5)
    ap.add_argument("--manual", type=int, default=120, help="rows in the manual review table (wrong first)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    if "ANTHROPIC_API_KEY" not in os.environ:
        sys.exit("ANTHROPIC_API_KEY is required")

    meta = read_tsv(meta_file("sample_metadata.tsv", META))
    grp = {}
    for p in ("sample_groups.tsv", "sample_groups_paper.tsv"):   # 取回 label_rule（与合并规则一致）
        for r in read_tsv(meta_file(p, META)):
            if p.endswith("paper.tsv") and r["status"] == "unknown" and r["sample_accession"] in grp:
                continue
            grp[r["sample_accession"]] = r
    for r in meta:
        r["label_rule"] = grp.get(r["sample_accession"], {}).get("label_rule", "")
        r["label_src"] = grp.get(r["sample_accession"], {}).get("label_src", "")
    picks = pick(meta, a)
    accs = {r["sample_accession"] for _, _, r in picks}
    sts = {st for _, st, _ in picks}
    log(f"{len(picks)} samples from {len(sts)} studies")
    info = {r["study_accession"]: r for r in read_tsv(meta_file("study_info.tsv", META))}
    studies = {r["study_accession"]: r for r in read_tsv(meta_file("studies.tsv", META))}
    samples = {r["sample_accession"]: r for r in read_tsv(meta_file("samples.tsv", META)) if r["sample_accession"] in accs}
    attrs = load_attrs(META, accs)
    rules = load_rules()
    notes = {}
    for p in ("label_summary.tsv", "paper_label_summary.tsv"):
        for r in read_tsv(meta_file(p, META)):
            notes[r["study_accession"]] = r["notes"]

    by = defaultdict(list)
    for s, st, r in picks:
        by[st].append((s, r))
    cache = meta_file("spot_check_cache", META)
    cache.mkdir(exist_ok=True)
    out = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {}
        for st, rows in by.items():
            prompt = build_prompt(st, info.get(st, {}), studies, rows, samples, attrs, rules, notes.get(st, ""))
            futs[ex.submit(verify, st, prompt, {r["sample_accession"] for _, r in rows},
                           a.model, cache, a.refresh)] = (st, rows)
        for i, fu in enumerate(as_completed(futs), 1):
            st, rows = futs[fu]
            try:
                parsed, status = fu.result()
            except Exception as e:   # noqa: BLE001
                parsed, status = None, f"error: {e}"[:200]
            v = {x["sample"]: x for x in (parsed or {}).get("samples", [])}
            for s, r in rows:
                x = v.get(r["sample_accession"], {})
                verdict = str(x.get("verdict", "")).lower()
                kind = "paper" if s.startswith("paper") else "llm"
                out.append(dict(stratum=s, study_accession=st, sample_accession=r["sample_accession"],
                                status=r["status"], condition=r["condition"], group=r["group"],
                                rule_used=rule_text(rules.get((st, kind)), s, r["label_rule"])[:300],
                                verdict=verdict if verdict in VERDICTS else "", expected=x.get("expected", ""),
                                reason=str(x.get("reason", ""))[:200], check_status=status))
            if i % 20 == 0:
                log(f"{i}/{len(futs)} studies checked")
    out.sort(key=lambda r: (STRATA.index(r["stratum"]), r["study_accession"], r["sample_accession"]))
    write_tsv(meta_file("spot_check.tsv", META), out, OUT_FIELDS)

    summ = []
    for s in STRATA + ["all"]:
        rs = [r for r in out if s in ("all", r["stratum"]) and r["verdict"]]
        c = Counter(r["verdict"] for r in rs)
        dec = c["correct"] + c["wrong"]
        lo, hi = wilson(c["correct"], dec)
        summ.append(dict(stratum=s, n_studies=len({r["study_accession"] for r in rs}), n_samples=len(rs),
                         correct=c["correct"], wrong=c["wrong"], cannot_tell=c["cannot_tell"],
                         acc_decidable=round(c["correct"] / dec, 3) if dec else "", ci_low=lo, ci_high=hi,
                         wrong_by_status="; ".join(f"{k}->{e}={n}" for (k, e), n in Counter(
                             (r["status"], r["expected"]) for r in rs if r["verdict"] == "wrong").most_common())))
    write_tsv(meta_file("spot_check_summary.tsv", META), summ, SUM_FIELDS)
    for r in summ:
        log(r["stratum"], f"n={r['n_samples']} correct={r['correct']} wrong={r['wrong']} "
                          f"cannot_tell={r['cannot_tell']} acc={r['acc_decidable']} [{r['ci_low']}, {r['ci_high']}]")

    rng = random.Random(a.seed)
    wrong = [r for r in out if r["verdict"] == "wrong"]
    rest = [r for r in out if r["verdict"] != "wrong"]
    rng.shuffle(wrong)
    rng.shuffle(rest)
    man = wrong[:a.manual // 2]
    man += rest[:a.manual - len(man)]
    for r in man:
        r["human_verdict"], r["human_note"] = "", ""
    write_tsv(meta_file("manual_review.tsv", META), man, OUT_FIELDS + ["human_verdict", "human_note"])
    if any(r["check_status"].startswith(("error", "invalid")) for r in out):
        log("Some studies failed checking; rerun (cache skips finished ones)")


if __name__ == "__main__":
    main()
