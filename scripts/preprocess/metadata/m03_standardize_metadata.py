#!/usr/bin/env python3
"""Sample metadata standardization (step 1: tag mapping).

Reads the output of m02_fetch_metadata.py (data/preprocess/metadata/) and maps site / sex / age /
country / lat-lon / raw disease text, spread across dozens of tag names, into fixed columns.
Deterministic rule mapping only; case/control is not inferred here (that is step 3, per study).

Output (data/preprocess/metadata/):
  samples_std.tsv      one row per sample; *_src is the source tag, *_raw the raw value, for tracing back
  unmapped_values.tsv  (field, tag, value, n) that have a value but were not mapped, for adding rules
  std_summary.tsv      coverage and category counts per standard field

Usage:
  python scripts/preprocess/metadata/m03_standardize_metadata.py
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m01_build_oral_catalog import log, write_tsv  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import meta_file  # noqa: E402
META = None  # None -> paths.meta_file split (external/metadata_raw, preprocess/metadata[/qc])
csv.field_size_limit(sys.maxsize)

NULL_RE = re.compile(
    r"^\s*(|-+|\.|\?|na|n/?a|n\.a\.?|nan|null|unknown|unk|missing.*|unspecified|"
    r"not[ _-]?(applicable|collected|provided|available|availalble|determined|recorded|reported|known)|"
    r"restricted access|labcontrol test)\s*$", re.I)


def is_null(v):
    return NULL_RE.match(v or "") is not None


# ---------------------------------------------------------------- 部位
# 按优先级排列的 tag；前面的更可能描述“具体采样部位”
SITE_TAGS = [
    "host_body_site", "body_site", "host body site", "host_tissue_sampled", "isolation_site",
    "host_body_product", "body_product", "sample_type", "qiita_sample_type", "tissue",
    "isolation_source", "env_medium", "env_material", "environment (material)",
    "env_local_scale", "host_body_habitat", "body_habitat", "source_material_id", "isolate",
]
# 有序规则：先具体后笼统，命中即停
SITE_RULES = [(c, re.compile(p, re.I)) for c, p in [
    ("peri_implant", r"peri.?implant|implant"),
    ("root_canal", r"root.?canal|endodont|periapical|\bpulp"),
    ("subgingival_plaque", r"sub.?gingival|periodontal pocket|gingival (sulcus|crevic|fluid|groove)|crevicular|\bgcf\b"),
    ("supragingival_plaque", r"supra.?gingival"),
    ("dental_plaque", r"plaque|biofilm|tooth|teeth|dent(al|ition)|enamel|cari(es|ous)|molar|incisor|aligner"),
    ("tongue", r"tongue|tougue|lingual dors"),
    ("buccal_mucosa", r"buccal|cheek"),
    ("gingiva", r"gingiva|\bgums?\b"),
    ("tonsil_pharynx", r"tonsil|pharyn|throat"),
    ("palate", r"palat"),
    ("oral_mucosa", r"mucosa|UBERON:000(2424|3729)|floor of mouth|\blips?\b|labial|lesion|tumou?r|carcinoma|leukoplak|biopsy"),
    ("oral_rinse", r"rinse|mouth ?wash|gargl|oral wash"),
    ("saliva", r"saliva|salivary|\bspit\b|ENVO:02000036|UBERON:0001836"),
    ("non_oral", r"f(a)?ec(es|al)|stool|\bgut\b|intestin|colon|rectal|\bskin\b|nasal|\bnares?\b|\bnose\b|"
                 r"sputum|lung|bronch|vagin|blood|urine|milk|retroauricular|antecubital|fossa|elbow"),
    ("oral_unspecified", r"oral|mouth|stomat"),
]]
GENERIC_SITES = {"oral_unspecified"}


def map_site(v):
    for cat, rx in SITE_RULES:
        if rx.search(v):
            return cat
    return None


def pick_site(attrs, sample, unmapped):
    """先找具体部位；tag 里只有笼统的“口腔”时，再看样本标题能否给出具体部位。"""
    generic = None
    for t in SITE_TAGS:
        v = attrs.get(t)
        if v is None:
            continue
        c = map_site(v)
        if c is None:
            unmapped[("body_site", t, v)] += 1
            continue
        if c not in GENERIC_SITES:
            return c, t, v
        generic = generic or (c, t, v)
    for k in ("title", "scientific_name"):
        v = sample.get(k) or ""
        c = map_site(v) if v else None
        if c and c not in GENERIC_SITES and c != "non_oral":
            return c, "sample." + k, v
    return generic or ("", "", "")


# ---------------------------------------------------------------- 性别
SEX_TAGS = ["host_sex", "sex", "host sex", "gender", "host_gender", "hostgender", "host gender",
            "sex_cat", "demog.gender", "host_subject_sex", "gender1"]
FEMALE = {"female", "f", "woman", "women", "girl", "g", "feminine", "fem"}
MALE = {"male", "m", "man", "men", "boy", "b", "masculine"}


def pick_sex(attrs, unmapped):
    for t in SEX_TAGS:
        v = attrs.get(t)
        if v is None:
            continue
        k = v.strip().lower()
        if k in FEMALE:
            return "female", t, v
        if k in MALE:
            return "male", t, v
        unmapped[("sex", t, v)] += 1
    return "", "", ""


# ---------------------------------------------------------------- 年龄
AGE_TAGS = ["host_age", "age", "host age", "age_years", "age_corrected", "host_age_in_months"]
AGE_GROUP_TAGS = ["host_life_stage", "life_stage", "age_cat", "age_gp"]
NUM = r"(\d+(?:[.,]\d+)?)"
RANGE_RE = re.compile(NUM + r"\s*(?:-|–|to|~)\s*" + NUM)
DECADE_RE = re.compile(r"^(\d{1,2})0s$")
PLUS_RE = re.compile(NUM + r"\s*\+")
CMP_RE = re.compile(r"([<>]=?)\s*" + NUM)
ONE_RE = re.compile(r"^\D{0,20}?" + NUM + r"\s*(?:y|yr|yrs|year|years|years old|y/o|yo|m|mo|mos|month|months|"
                    r"w|wk|wks|week|weeks|d|day|days)?\.?\s*$", re.I)
AGE_WORD_RE = re.compile(NUM + r"\s*-?\s*(year|yr|month|week|day)s?(-old)?", re.I)
GROUP_WORDS = [
    ("infant", r"infant|neonat|newborn|baby|toddler|preterm|<\s*3\s*y"),
    ("child", r"child|juvenile|kid|pediatric|paediatric|school"),
    ("adolescent", r"adolescen|teen|youth"),
    ("elderly", r"elder|senior|aged|old|geriatric|70\+|80\+"),
    ("adult", r"adult|young|middle|parent|mother|father"),
]


def _f(x):
    return float(x.replace(",", "."))


def unit_factor(text, unit_attr, tag):
    s = (text + " " + (unit_attr or "")).lower()
    if tag == "host_age_in_months" or re.search(r"month|\bmo\b|\bmos\b|\d\s*m\b", s):
        return 1 / 12
    if re.search(r"week|\bwks?\b|\d\s*w\b", s):
        return 1 / 52
    if re.search(r"\bdays?\b|\d\s*d\b", s):
        return 1 / 365
    return 1.0


def parse_age(v, unit_attr, tag):
    """返回 (min, max)，单位年；解析不了返回 None。"""
    s = v.strip()
    f = unit_factor(s, unit_attr, tag)
    m = DECADE_RE.match(s)
    if m:
        lo = int(m.group(1)) * 10
        return lo, lo + 9
    m = RANGE_RE.search(s)
    if m:
        return _f(m.group(1)) * f, _f(m.group(2)) * f
    m = PLUS_RE.search(s)
    if m:
        return _f(m.group(1)) * f, 120.0
    m = CMP_RE.search(s)
    if m:
        x = _f(m.group(2)) * f
        return (0.0, x) if m.group(1).startswith("<") else (x, 120.0)
    m = ONE_RE.match(s)
    if m:
        x = _f(m.group(1)) * f
        return x, x
    m = AGE_WORD_RE.search(s)   # "child 2-year visit"、"3-months-old"
    if m:
        x = _f(m.group(1)) * {"month": 1 / 12, "week": 1 / 52, "day": 1 / 365}.get(m.group(2).lower(), 1.0)
        return x, x
    return None


def age_group(lo, hi):
    mid = (lo + hi) / 2
    if hi - lo > 30:
        return ""
    return ("infant" if mid < 3 else "child" if mid < 12 else "adolescent" if mid < 18
            else "adult" if mid < 65 else "elderly")


def pick_age(attrs, units, unmapped):
    unit_attr = attrs.get("host_age_units") or attrs.get("age_unit") or attrs.get("age_units")
    for t in AGE_TAGS:
        v = attrs.get(t)
        if v is None:
            continue
        r = parse_age(v, unit_attr or units.get(t), t)
        if r and 0 <= r[0] <= r[1] <= 120:
            lo, hi = r
            years = round(lo, 2) if hi - lo < 1e-9 else (round((lo + hi) / 2, 2) if hi - lo <= 10 else "")
            return dict(age_years=years, age_min=round(lo, 2), age_max=round(hi, 2),
                        age_group=age_group(lo, hi), age_src=t, age_raw=v)
        g = next((g for g, p in GROUP_WORDS if re.search(p, v, re.I)), None)
        if g:   # host_age 里写 "Child"/"Adult"/"preterm"
            return dict(age_years="", age_min="", age_max="", age_group=g, age_src=t, age_raw=v)
        unmapped[("age", t, v)] += 1
    for t in AGE_GROUP_TAGS:
        v = attrs.get(t)
        if v is None:
            continue
        r = parse_age(v, None, t)
        if r and 0 <= r[0] <= r[1] <= 120:
            return dict(age_years="", age_min=round(r[0], 2), age_max=round(r[1], 2),
                        age_group=age_group(*r), age_src=t, age_raw=v)
        for g, p in GROUP_WORDS:
            if re.search(p, v, re.I):
                return dict(age_years="", age_min="", age_max="", age_group=g, age_src=t, age_raw=v)
        unmapped[("age", t, v)] += 1
    return dict(age_years="", age_min="", age_max="", age_group="", age_src="", age_raw="")
# ---------------------------------------------------------------- 国家 / 经纬度
GEO_TAGS = ["geo_loc_name", "geographic location (country and/or sea)", "geo loc name", "country"]
COUNTRY_ALIAS = {
    "usa": "USA", "us": "USA", "u.s.a.": "USA", "united states": "USA", "united states of america": "USA",
    "uk": "United Kingdom", "great britain": "United Kingdom", "england": "United Kingdom",
    "scotland": "United Kingdom", "wales": "United Kingdom", "prc": "China", "p.r. china": "China",
    "korea": "South Korea", "republic of korea": "South Korea", "korea, republic of": "South Korea",
    "the netherlands": "Netherlands", "holland": "Netherlands", "russian federation": "Russia",
    "viet nam": "Vietnam", "hongkong": "Hong Kong", "hong kong sar": "Hong Kong",
}


def pick_country(attrs, unmapped):
    for t in GEO_TAGS:
        v = attrs.get(t)
        if v is None:
            continue
        s = re.sub(r"^\s*GAZ:\s*", "", v, flags=re.I)
        s = re.split(r"[:;]", s)[0].strip().strip(".")
        if not s or is_null(s) or re.search(r"\d", s):
            unmapped[("country", t, v)] += 1
            continue
        k = s.lower()
        return COUNTRY_ALIAS.get(k, s if not s.islower() and not s.isupper() else s.title()), t, v
    return "", "", ""


LATLON_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*([NS])?[\s,;]+(-?\d+(?:[.,]\d+)?)\s*([EW])?", re.I)


def _coord(x, hemi, neg):
    val = _f(x)
    if hemi and hemi.upper() == neg:
        val = -abs(val)
    return val


def pick_latlon(attrs, unmapped):
    for t in ("lat_lon", "lat lon"):
        v = attrs.get(t)
        if v is None:
            continue
        m = LATLON_RE.search(v)
        if m:
            lat, lon = _coord(m.group(1), m.group(2), "S"), _coord(m.group(3), m.group(4), "W")
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return round(lat, 4), round(lon, 4)
        unmapped[("lat_lon", t, v)] += 1
    for lt, ln in (("geographic location (latitude)", "geographic location (longitude)"),
                   ("latitude", "longitude")):
        a, b = attrs.get(lt), attrs.get(ln)
        if a is None or b is None:
            continue
        try:
            lat, lon = _f(a), _f(b)
        except ValueError:
            unmapped[("lat_lon", lt, f"{a} | {b}")] += 1
            continue
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return round(lat, 4), round(lon, 4)
        unmapped[("lat_lon", lt, f"{a} | {b}")] += 1
    return "", ""
# ---------------------------------------------------------------- 疾病（只收原文，不判定病例/对照）
DISEASE_TAG_RE = re.compile(
    r"disease|diagnos|health|condition|phenotype|caries|periodont|host_status|status_host|"
    r"case|control|\bgroup\b|study_group|host_group|cohort", re.I)
DISEASE_TAG_EXCLUDE = re.compile(r"^(subset_|vioscreen_)|_units?$|date|time|plate", re.I)


def disease_raw(attrs):
    parts = [f"{t}={v}" for t, v in attrs.items()
             if DISEASE_TAG_RE.search(t) and not DISEASE_TAG_EXCLUDE.search(t)]
    return " | ".join(parts)[:1000]


# ---------------------------------------------------------------- 主流程
WANTED = set(SITE_TAGS + SEX_TAGS + AGE_TAGS + AGE_GROUP_TAGS + GEO_TAGS) | {
    "host_age_units", "age_unit", "age_units", "lat_lon", "lat lon",
    "geographic location (latitude)", "geographic location (longitude)", "latitude", "longitude"}


def load_attrs(path):
    """只保留标准化用得到的 tag（小写）；同一样本同一 tag 取第一个非空值。"""
    attrs, units = defaultdict(dict), defaultdict(dict)
    n = 0
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            n += 1
            t = (r["tag"] or "").strip().lower()
            if t not in WANTED and not (DISEASE_TAG_RE.search(t) and not DISEASE_TAG_EXCLUDE.search(t)):
                continue
            v = (r["value"] or "").strip()
            if is_null(v):
                continue
            a = attrs[r["sample_accession"]]
            if t not in a:
                a[t] = v
                if r.get("units"):
                    units[r["sample_accession"]][t] = r["units"]
    log(f"read {n} attribute rows, kept tags for {len(attrs)} samples")
    return attrs, units


FIELDS = ["sample_accession", "study_accession", "body_site", "body_site_src", "body_site_raw",
          "host_sex", "host_sex_src", "age_years", "age_min", "age_max", "age_group", "age_src", "age_raw",
          "country", "country_src", "lat", "lon", "disease_raw"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=META,
                    help="old flat metadata dir; default = split layout in scripts/paths.py")
    a = ap.parse_args()

    with open(meta_file("samples.tsv", a.meta), encoding="utf-8", newline="") as f:
        samples = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    attrs, units = load_attrs(meta_file("sample_attributes.tsv", a.meta))
    unmapped = Counter()
    rows = []
    for s in samples:
        acc = s["sample_accession"]
        at, un = attrs.get(acc, {}), units.get(acc, {})
        site, site_src, site_raw = pick_site(at, s, unmapped)
        sex, sex_src, _ = pick_sex(at, unmapped)
        country, country_src, _ = pick_country(at, unmapped)
        lat, lon = pick_latlon(at, unmapped)
        rows.append(dict(sample_accession=acc, study_accession=s["study_accession"],
                         body_site=site, body_site_src=site_src, body_site_raw=site_raw,
                         host_sex=sex, host_sex_src=sex_src, **pick_age(at, un, unmapped),
                         country=country, country_src=country_src, lat=lat, lon=lon,
                         disease_raw=disease_raw(at)))
    write_tsv(meta_file("samples_std.tsv", a.meta), rows, FIELDS)

    um = [dict(field=k[0], tag=k[1], value=k[2], n=n) for k, n in unmapped.most_common()]
    write_tsv(meta_file("unmapped_values.tsv", a.meta), um, ["field", "tag", "value", "n"])

    total = len(rows)
    summ = []
    for fld in ("body_site", "host_sex", "age_years", "age_group", "country", "lat", "disease_raw"):
        filled = sum(1 for r in rows if r[fld] != "")
        summ.append(dict(field=fld, value="(any)", n=filled, frac=round(filled / total, 4)))
        if fld in ("body_site", "host_sex", "age_group", "country"):
            for v, n in Counter(r[fld] for r in rows if r[fld]).most_common(30):
                summ.append(dict(field=fld, value=v, n=n, frac=round(n / total, 4)))
    write_tsv(meta_file("std_summary.tsv", a.meta), summ, ["field", "value", "n", "frac"])
    for r in summ:
        if r["value"] == "(any)":
            log(f"{r['field']:12s} {r['n']:>7} ({r['frac']:.1%})")


if __name__ == "__main__":
    main()
