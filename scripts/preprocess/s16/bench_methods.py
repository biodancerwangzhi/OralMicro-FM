#!/usr/bin/env python3
"""Table method comparison (52 local runs): closed-reference (eHOMD) vs Kraken2/Bracken.

Writes genus_counts.tsv.gz / species_counts.tsv.gz / runs.tsv in the same format as s02_build_tables.py merge,
then the compare subcommand compares them with the full zOTU mapping result (tables_full).

  closedref --out D [--id 0.97] [--cache]     per-sample derep sequences -> eHOMD usearch_global
  krakendb  --db D                            build a Kraken2 db from eHOMD (HMT as species nodes) + Bracken db
  kraken    --db D --out D [--bracken]        per-sample Kraken2 (derep sequences weighted by size; --bracken expands to reads)
  compare   REF D1 D2 ...                     genus/species Bray-Curtis, read retention
"""
import argparse, csv, gzip, hashlib, os, resource, subprocess, sys, time
from collections import defaultdict, Counter
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s02_build_tables import read_fasta, size_of, load_info, best_hits  # noqa: E402

REF = ROOT / "data/external/ehomd"
EFA = REF / "HOMD_16S_rRNA_RefSeq_V16.03.fasta"
ETAX = REF / "HOMD_16S_rRNA_RefSeq_V16.03.qiime.taxonomy"
INFO = REF / "ehomd_V16.03.info.tsv"
TEST = ROOT / "work/bt_test"


def runs_by_study():
    rs = {}
    for r in csv.DictReader(open(TEST / "tables_full/runs.tsv"), delimiter="\t"):
        rs[r["run"]] = r["study"]
    return dict(sorted(rs.items(), key=lambda x: (x[1], x[0])))


def cpu_children():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    s = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime + s.ru_utime + s.ru_stime


def sh(cmd):
    p = subprocess.run(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} exit {p.returncode}: {p.stderr[-800:]}")
    return p


def sampled(seqs, frac):
    """单例按序列哈希抽 frac，权重 1/frac；与 build_tables.map_reads 相同。"""
    out = {}
    for s, n in seqs.items():
        if n == 1 and frac < 1:
            if int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac:
                out[s] = 1.0 / frac
        else:
            out[s] = 1.0
    return out


def write_tables(out, rows_g, rows_s, runs_rows):
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "genus_counts.tsv.gz", "wt") as f:
        f.write("run\tstudy\tgenus\tcount\n")
        for (run, st, g), n in sorted(rows_g.items()):
            if round(n):
                f.write(f"{run}\t{st}\t{g}\t{round(n)}\n")
    with gzip.open(out / "species_counts.tsv.gz", "wt") as f:
        f.write("run\tstudy\thmt\tspecies\tcount\n")
        for (run, st, h, s), n in sorted(rows_s.items()):
            if round(n):
                f.write(f"{run}\t{st}\t{h}\t{s}\t{round(n)}\n")
    with open(out / "runs.tsv", "w") as f:
        f.write("run\tstudy\treads_in\treads_mapped\n")
        for r in runs_rows:
            f.write("\t".join(map(str, r)) + "\n")


def add(rows_g, rows_s, run, st, genus, hmt, species, n):
    g = genus or "Unassigned"
    rows_g[(run, st, g)] += n
    rows_s[(run, st, hmt if species else "", species or f"{g} (unresolved)")] += n


# ---------------------------------------------------------------- closed-reference

def closedref(a):
    out, wd = Path(a.out), Path(a.out) / "tmp"
    wd.mkdir(parents=True, exist_ok=True)
    info = load_info(INFO)
    cache = {}                       # seq -> (genus, hmt, species) 或 None（无命中）
    rows_g, rows_s, runs_rows = defaultdict(float), defaultdict(float), []
    nq = 0
    t0, c0 = time.time(), cpu_children()
    for run, st in runs_by_study().items():
        seqs = {s: size_of(h) for h, s in read_fasta(TEST / f"16S/{run}.derep.fa.gz")}
        w = sampled(seqs, a.singleton_frac)
        todo = [s for s in w if s not in cache] if a.cache else list(w)
        res = {}
        if todo:
            qfa, b6 = wd / "q.fa", wd / "hits.tsv"
            with open(qfa, "w") as f:
                f.writelines(f">q{i}\n{s}\n" for i, s in enumerate(todo))
            sh(["vsearch", "--usearch_global", qfa, "--db", EFA, "--id", a.id, "--strand", "both",
                "--maxaccepts", "64", "--maxrejects", "32", "--top_hits_only", "--wordlength", "12",
                "--userout", b6, "--userfields", "query+target+id", "--threads", a.threads])
            hits = best_hits(b6, info)
            nq += len(todo)
            for i, s in enumerate(todo):
                h = hits.get(f"q{i}")
                if h:
                    hmt, pid, _, hg, hs = h
                    sp = hs if (hmt and pid / 100 >= a.species_id) else ""
                    res[s] = (hg, hmt, sp)
                else:
                    res[s] = None
            if a.cache:
                cache.update(res)
        mapped = 0.0
        for s, wt in w.items():
            r = cache[s] if a.cache else res[s]
            if r:
                n = seqs[s] * wt
                mapped += n
                add(rows_g, rows_s, run, st, *r, n)
        runs_rows.append((run, st, sum(seqs.values()), round(mapped)))
    write_tables(out, rows_g, rows_s, runs_rows)
    print(f"closedref id={a.id} cache={a.cache}: queries={nq} "
          f"cpu={cpu_children() - c0:.1f}s wall={time.time() - t0:.1f}s")


# ---------------------------------------------------------------- Kraken2

KRANKS = [("k", "superkingdom"), ("p", "phylum"), ("c", "class"), ("o", "order"),
          ("f", "family"), ("g", "genus")]


def krakendb(a):
    db = Path(a.db)
    (db / "taxonomy").mkdir(parents=True, exist_ok=True)
    nodes, names, meta = {1: (1, "no rank")}, {1: "root"}, {}
    key2id, seq2tax = {}, {}
    for line in open(ETAX):
        sid, t = line.rstrip("\n").split("\t")[:2]
        parts = dict(x.split("__", 1) for x in t.split(";") if "__" in x)
        parent, path = 1, ()
        for r, rank in KRANKS:
            path += (parts.get(r, "") or f"unclassified_{r}",)
            if path not in key2id:
                key2id[path] = len(key2id) + 2
                nodes[key2id[path]] = (parent, rank)
                names[key2id[path]] = path[-1]
                meta[key2id[path]] = (rank, parts.get("g", "") if r == "g" else "", "", "")
            parent = key2id[path]
        hmt = sid.split("_")[0]
        if ("hmt", hmt) not in key2id:
            tid = len(key2id) + 2
            key2id[("hmt", hmt)] = tid
            sp = f"{parts.get('g', '')} {parts.get('s', '')}".strip()
            nodes[tid] = (parent, "species")
            names[tid] = f"{sp} {hmt}"
            meta[tid] = ("species", parts.get("g", ""), hmt, sp)
        seq2tax[sid] = key2id[("hmt", hmt)]
    with open(db / "taxonomy/nodes.dmp", "w") as f:
        for tid, (p, rank) in nodes.items():
            f.write(f"{tid}\t|\t{p}\t|\t{rank}\t|\t\t|\n")
    with open(db / "taxonomy/names.dmp", "w") as f:
        for tid, n in names.items():
            f.write(f"{tid}\t|\t{n}\t|\t\t|\tscientific name\t|\n")
    with open(db / "taxid_meta.tsv", "w") as f:
        for tid, (rank, g, h, s) in meta.items():
            f.write(f"{tid}\t{rank}\t{g}\t{h}\t{s}\n")
    lib = db / "ehomd_kraken.fna"
    with open(lib, "w") as f:
        for h, s in read_fasta(EFA):
            sid = h.split()[0]
            f.write(f">{sid}|kraken:taxid|{seq2tax[sid]}\n{s.upper().replace('U', 'T')}\n")
    sh(["kraken2-build", "--db", db, "--add-to-library", lib, "--no-masking"])
    sh(["kraken2-build", "--db", db, "--build", "--threads", a.threads])
    for L in a.lengths.split(","):
        sh(["bracken-build", "-d", db, "-t", a.threads, "-k", "35", "-l", L])
    print(f"kraken db: {len(seq2tax)} seqs, {len(nodes)} taxa -> {db}")


def load_meta(db):
    m = {0: ("", "", "", "")}
    for line in open(Path(db) / "taxid_meta.tsv"):
        tid, rank, g, h, s = line.rstrip("\n").split("\t")
        m[int(tid)] = (rank, g, h, s)
    return m


def kraken(a):
    out, wd = Path(a.out), Path(a.out) / "tmp"
    wd.mkdir(parents=True, exist_ok=True)
    meta = load_meta(a.db)
    lengths = [int(x) for x in a.lengths.split(",")]
    rows_g, rows_s, runs_rows = defaultdict(float), defaultdict(float), []
    t0, c0 = time.time(), cpu_children()
    for run, st in runs_by_study().items():
        seqs = {s: size_of(h) for h, s in read_fasta(TEST / f"16S/{run}.derep.fa.gz")}
        total = sum(seqs.values())
        qfa, ko, rep = wd / "q.fa", wd / "k.out", wd / "k.report"
        if not a.bracken:
            w = sampled(seqs, a.singleton_frac)
            todo = list(w)
            with open(qfa, "w") as f:
                f.writelines(f">q{i}\n{s}\n" for i, s in enumerate(todo))
            sh(["kraken2", "--db", a.db, "--threads", a.threads, "--confidence", a.confidence,
                "--output", ko, qfa])
            mapped = 0.0
            for line in open(ko):
                c, q, tid = line.split("\t")[:3]
                if c != "C":
                    continue
                rank, g, h, sp = meta.get(int(tid), ("", "", "", ""))
                s = todo[int(q[1:])]
                n = seqs[s] * w[s]
                mapped += n
                add(rows_g, rows_s, run, st, g, h if rank == "species" else "",
                    sp if rank == "species" else "", n)
            runs_rows.append((run, st, total, round(mapped)))
            continue
        # Bracken：展开为逐条 read，按样本 read 长度中位数选最接近的 Bracken 库
        lens = sorted(len(s) for s, n in seqs.items() for _ in range(min(n, 50)))
        L = min(lengths, key=lambda x: abs(x - lens[len(lens) // 2]))
        with open(qfa, "w") as f:
            i = 0
            for s, n in seqs.items():
                for _ in range(n):
                    f.write(f">r{i}\n{s}\n")
                    i += 1
        sh(["kraken2", "--db", a.db, "--threads", a.threads, "--confidence", a.confidence,
            "--output", "/dev/null", "--report", rep, qfa])
        est = {}
        for lvl in ("G", "S"):
            bo = wd / f"b.{lvl}"
            sh(["bracken", "-d", a.db, "-i", rep, "-o", bo, "-r", L, "-l", lvl, "-t", "0"])
            est[lvl] = {}
            for r in csv.DictReader(open(bo), delimiter="\t"):
                est[lvl][int(r["taxonomy_id"])] = float(r["new_est_reads"])
        for tid, n in est["G"].items():
            rows_g[(run, st, meta[tid][1] or "Unassigned")] += n
        for tid, n in est["S"].items():
            _, g, h, sp = meta[tid]
            rows_s[(run, st, h, sp)] += n
        runs_rows.append((run, st, total, round(sum(est["G"].values()))))
    write_tables(out, rows_g, rows_s, runs_rows)
    print(f"kraken bracken={a.bracken} conf={a.confidence}: "
          f"cpu={cpu_children() - c0:.1f}s wall={time.time() - t0:.1f}s")


# ---------------------------------------------------------------- 对比

def load_tab(d, kind):
    c = defaultdict(Counter)
    for r in csv.DictReader(gzip.open(Path(d) / f"{kind}_counts.tsv.gz", "rt"), delimiter="\t"):
        key = r["genus"] if kind == "genus" else f"{r['hmt']}|{r['species']}"
        c[r["run"]][key] += int(r["count"])
    return c


def bc(x, y, drop_unassigned):
    if drop_unassigned:
        x = {k: v for k, v in x.items() if "Unassigned" not in k and "(unresolved)" not in k}
        y = {k: v for k, v in y.items() if "Unassigned" not in k and "(unresolved)" not in k}
    sx, sy = sum(x.values()), sum(y.values())
    if not sx or not sy:
        return 1.0
    return sum(abs(x.get(k, 0) / sx - y.get(k, 0) / sy) for k in set(x) | set(y)) / 2


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def compare(a):
    rs = runs_by_study()
    reads_in = {r["run"]: int(r["reads_in"])
                for r in csv.DictReader(open(Path(a.ref) / "runs.tsv"), delimiter="\t")}
    ref = {k: load_tab(a.ref, k) for k in ("genus", "species")}
    studies = sorted(set(rs.values()))
    hdr = ["method", "genus_BC_med", "genus_BC_max", "genus_BC(annot)", "sp_BC_med", "sp_BC_max", "sp_BC(annot)",
           "kept_med", "kept_min", "genus_annot%", "sp_annot%"]
    print("\t".join(hdr))
    for d in [a.ref] + a.dirs:
        tab = {k: load_tab(d, k) for k in ("genus", "species")}
        row, per_study = [Path(d).name], defaultdict(list)
        for k in ("genus", "species"):
            b_all = [bc(ref[k][r], tab[k].get(r, {}), False) for r in rs]
            b_as = [bc(ref[k][r], tab[k].get(r, {}), True) for r in rs]
            row += [f"{med(b_all):.3f}", f"{max(b_all):.3f}", f"{med(b_as):.3f}"]
            for r, b in zip(rs, b_all):
                per_study[(rs[r], k)].append(b)
        kept = [sum(tab["genus"].get(r, {}).values()) / reads_in[r] for r in rs]
        g = sum(v for r in rs for kk, v in tab["genus"].get(r, {}).items() if kk != "Unassigned")
        s = sum(v for r in rs for kk, v in tab["species"].get(r, {}).items()
                if "(unresolved)" not in kk)
        tot = sum(sum(tab["genus"].get(r, {}).values()) for r in rs)
        row += [f"{med(kept):.3f}", f"{min(kept):.3f}", f"{100 * g / tot:.1f}", f"{100 * s / tot:.1f}"]
        print("\t".join(row))
        print("\t  per-study genus/species BC median: " + "  ".join(
            f"{st}={med(per_study[(st, 'genus')]):.3f}/{med(per_study[(st, 'species')]):.3f}"
            for st in studies))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("closedref")
    c.add_argument("--out", required=True)
    c.add_argument("--id", default="0.97")
    c.add_argument("--species-id", type=float, default=0.985)
    c.add_argument("--singleton-frac", type=float, default=0.1)
    c.add_argument("--cache", action="store_true", help="cache sequence annotations across samples (simulates the streaming persistent cache)")
    c.add_argument("--threads", default="4")
    k = sub.add_parser("krakendb")
    k.add_argument("--db", required=True)
    k.add_argument("--threads", default="8")
    k.add_argument("--lengths", default="150,250,300,400,500")
    k = sub.add_parser("kraken")
    k.add_argument("--db", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--bracken", action="store_true")
    k.add_argument("--confidence", default="0")
    k.add_argument("--singleton-frac", type=float, default=0.1)
    k.add_argument("--lengths", default="150,250,300,400,500")
    k.add_argument("--threads", default="4")
    m = sub.add_parser("compare")
    m.add_argument("ref")
    m.add_argument("dirs", nargs="+")
    a = p.parse_args()
    {"closedref": closedref, "krakendb": krakendb, "kraken": kraken, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
