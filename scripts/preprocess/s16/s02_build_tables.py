#!/usr/bin/env python3
"""16S abundance tables: per-study pooled denoising + eHOMD annotation, incremental.

Once all runs of a study reach a final state (done, or failed with retries used up):
  0. screen_16s removes runs that are not bacterial 16S (18S, ITS, ...); the study is split into table
     units by read mode (merged / R1_only / single) and run median length (see group_runs); each unit is
     denoised separately
  1. detect the primers used by the unit from a sample, trim primers and Illumina adapters
     (trim_primers.py; --no-trim-primers turns it off); pool derep sequences of all runs in the study
     (header tagged sample=RUN), then derep globally
  2. vsearch --cluster_unoise (minsize 8) -> --uchime3_denovo chimera removal -> zOTU
  3. zOTUs are named by the first 16 hex of the sequence sha1, so identical sequences share a name across studies
  4. --usearch_global (97%) maps all runs' sequences back to zOTUs, giving run x zOTU counts
  5. sintax (eHOMD, cutoff 0.8) assigns genus and above; usearch_global best hit on eHOMD assigns species
     (HMT) when identity >= 98.5% and the HMT is unique
merge collects all studies into long (sparse) tables; genus/species levels can be merged directly across
studies and regions.

Usage:
  python3 scripts/preprocess/s16/s02_build_tables.py build --out /data/w16 --workers 2 --threads 2
  python3 scripts/preprocess/s16/s02_build_tables.py build --out /data/w16 --watch 1800 --merge   # incremental
  python3 scripts/preprocess/s16/s02_build_tables.py merge --out /data/w16
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import META as META_STD, EHOMD  # noqa: E402
from s01_stream_pipeline import DEFAULT_BIN, ROOT  # noqa: E402
from screen_16s import DEFAULT_OUT as DEFAULT_SCREEN, load_screen, screen_runs  # noqa: E402
import trim_primers  # noqa: E402

csv.field_size_limit(sys.maxsize)
EHOMD_URL = "https://www.homd.org/ftp/16S_rRNA_refseq/HOMD_16S_rRNA_RefSeq/current/"
EHOMD_VER = "V16.03"
RANKS = ["d", "p", "c", "o", "f", "g", "s"]
TERMINAL_FAIL_ATTEMPTS = 3   # 与 stream_pipeline --max-attempts 默认一致


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean(s):
    """sintax 的 tax 字段不能含 , : ; 和空白。"""
    for ch in ",:; \t":
        s = s.replace(ch, "_")
    return s


def ensure_ehomd(ref_dir):
    """下载 eHOMD 16S RefSeq，生成 sintax 库和 seqid→HMT/属/种 映射。"""
    ref_dir = Path(ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    fa = ref_dir / f"HOMD_16S_rRNA_RefSeq_{EHOMD_VER}.fasta"
    tax = ref_dir / f"HOMD_16S_rRNA_RefSeq_{EHOMD_VER}.qiime.taxonomy"
    sintax_db = ref_dir / f"ehomd_{EHOMD_VER}.sintax.fa"
    info = ref_dir / f"ehomd_{EHOMD_VER}.info.tsv"
    for f in (fa, tax):
        if not f.exists() or f.stat().st_size == 0:
            log(f"download {f.name}")
            tmp = f.with_suffix(f.suffix + ".tmp")
            urllib.request.urlretrieve(EHOMD_URL + f.name, tmp)
            tmp.rename(f)
    if not sintax_db.exists() or not info.exists():
        lineage = {}
        for line in open(tax):
            sid, t = line.rstrip("\n").split("\t")[:2]
            parts = dict(x.split("__", 1) for x in t.split(";") if "__" in x)
            genus = parts.get("g", "")
            sp = parts.get("s", "")
            lineage[sid] = {"d": parts.get("k", ""), "p": parts.get("p", ""),
                            "c": parts.get("c", ""), "o": parts.get("o", ""),
                            "f": parts.get("f", ""), "g": genus,
                            "s": f"{genus} {sp}".strip() if sp else ""}
        tmp_db, tmp_info = sintax_db.with_suffix(".tmp"), info.with_suffix(".tmp")
        n = 0
        with open(fa) as fin, open(tmp_db, "w") as fdb, open(tmp_info, "w") as finfo:
            finfo.write("seqid\thmt\tgenus\tspecies\n")
            for line in fin:
                if line.startswith(">"):
                    sid = line[1:].split()[0]
                    L = lineage.get(sid, {})
                    tags = ",".join(f"{r}:{_clean(L[r])}" for r in RANKS if L.get(r))
                    fdb.write(f">{sid};tax={tags};\n")
                    finfo.write(f"{sid}\t{sid.split('_')[0]}\t{L.get('g', '')}\t{L.get('s', '')}\n")
                    n += 1
                else:
                    fdb.write(line.upper().replace("U", "T"))
        tmp_db.rename(sintax_db)
        tmp_info.rename(info)
        log(f"eHOMD {EHOMD_VER}: {n} reference sequences -> {sintax_db.name}")
    return fa, sintax_db, info


def load_info(info):
    with open(info) as f:
        return {r["seqid"]: r for r in csv.DictReader(f, delimiter="\t")}


def run_cmd(cmd, log_file=None):
    t0 = os.times()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t1 = os.times()
    cpu = (t1.children_user - t0.children_user) + (t1.children_system - t0.children_system)
    if log_file:
        step = next((str(x) for x in cmd if str(x).startswith("--")), "?")
        if "--db" in cmd:
            step += ":" + Path(str(cmd[cmd.index("--db") + 1])).name
        with open(log_file, "a") as f:
            f.write(f"# STEP {step} cpu={cpu:.1f}s wall={t1.elapsed - t0.elapsed:.1f}s\n")
            f.write("$ " + " ".join(map(str, cmd)) + "\n" + p.stderr[-4000:] + "\n")
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} exit {p.returncode}: {p.stderr[-500:]}")
    return p.stderr


# ---------------------------------------------------------------- study 就绪判断

def load_run_study(path):
    """run_metadata.tsv（keep=1）→ {run: study}"""
    m = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("keep", "1") == "1" and r.get("library_strategy", "AMPLICON") == "AMPLICON":
                m[r["run_accession"]] = r["study_accession"]
    return m


def ready_studies(state_db, run_study, max_attempts):
    """返回 ({study: [已完成 run]}, 未就绪 study 数, {run: 读段模式})；
    只含所有 run 都到终态的 study。模式来自 stream_pipeline 的 stats：merged / R1_only / single。"""
    con = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True, timeout=60)
    con.execute("PRAGMA busy_timeout=60000")
    rows = con.execute("SELECT run, status, attempts, stats FROM runs WHERE type='16S'").fetchall()
    con.close()
    by_study = defaultdict(lambda: {"done": [], "open": 0})
    modes = {}
    for run, status, attempts, stats in rows:
        st = run_study.get(run)
        if not st:
            continue
        if status == "done":
            by_study[st]["done"].append(run)
            try:
                modes[run] = json.loads(stats or "{}").get("mode") or "single"
            except ValueError:
                modes[run] = "single"
        elif not (status == "failed" and (attempts or 0) >= max_attempts):
            by_study[st]["open"] += 1
    ready = {st: sorted(v["done"]) for st, v in by_study.items() if v["open"] == 0 and v["done"]}
    n_open = sum(1 for v in by_study.values() if v["open"])
    return ready, n_open, modes


def group_runs(study, runs, modes, lens, gap):
    """把一个 study 的 run 分成建表单元 {unit: [run]}。

    同一个 study 里 merged 和 R1_only（或长短不同的区段，如 V4 与 V3-V4）一起去噪时，
    短序列是长序列的子串，reads 映射回 zOTU 时会在两者之间随机分配。所以先按读段模式分，
    再按 run 的中位长度排序，相邻差距 > gap bp 就断开（区段边界抖动只差几十 bp，不会被拆开）。
    只有一组时单元名就是 study，否则是 study@模式-L长度。"""
    groups = []
    by_mode = defaultdict(list)
    for r in runs:
        by_mode[modes.get(r, "single")].append(r)
    for mode, rs in sorted(by_mode.items()):
        rs = sorted(rs, key=lambda r: (lens.get(r, 0), r))
        cur = [rs[0]]
        for r in rs[1:]:
            if lens.get(r, 0) - lens.get(cur[-1], 0) > gap:
                groups.append((mode, cur))
                cur = []
            cur.append(r)
        groups.append((mode, cur))
    if len(groups) == 1:
        return {study: sorted(groups[0][1])}
    units = {}
    for mode, rs in groups:
        L = sorted(lens.get(r, 0) for r in rs)[len(rs) // 2]
        name, k = f"{study}@{mode}-L{round(L / 25) * 25}", 2
        while name in units:
            name, k = f"{study}@{mode}-L{round(L / 25) * 25}-{k}", k + 1
        units[name] = sorted(rs)
    return units


def open_tables_db(path):
    con = sqlite3.connect(path, timeout=60)
    con.execute("""CREATE TABLE IF NOT EXISTS studies(
        study TEXT PRIMARY KEY, status TEXT, n_runs INTEGER, runs_hash TEXT,
        n_zotus INTEGER, reads_in INTEGER, reads_mapped INTEGER,
        error TEXT, secs REAL, updated REAL)""")
    con.commit()
    return con


def runs_hash(runs, tag=""):
    """tag 是去引物规则版本：规则变了，已建好的单元也要重建。"""
    return hashlib.sha1((",".join(runs) + (f"|{tag}" if tag else "")).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- 单个 study

def read_fasta(path):
    op = gzip.open if str(path).endswith(".gz") else open
    name, seq = None, []
    with op(path, "rt") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:], []
            elif line:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def size_of(header):
    for x in header.split(";"):
        if x.startswith("size="):
            return int(x[5:])
    return 1


def pool_runs(study, runs, derep_dir, out_fa, plan=None):
    """合并各 run 的 derep 序列，header 加 sample=RUN。返回 {run: reads}。
    plan（trim_primers.detect 的结果）不为空时先去引物/接头，切完相同的序列在 run 内合并；
    reads 仍按切之前计（切完太短丢掉的部分算没映射上）。"""
    reads = {}
    trimmer = trim_primers.Trimmer(plan) if plan is not None else None
    with open(out_fa, "w") as fo:
        for run in runs:
            p = derep_dir / f"{run}.derep.fa.gz"
            if not p.exists():
                continue
            n = 0
            if plan is None:
                for i, (h, s) in enumerate(read_fasta(p)):
                    sz = size_of(h)
                    n += sz
                    fo.write(f">{run}.{i};size={sz};sample={run};\n{s}\n")
            else:
                agg = defaultdict(int)
                for h, s in read_fasta(p):
                    sz = size_of(h)
                    n += sz
                    t = trimmer(s)
                    if t:
                        agg[t] += sz
                for i, (s, sz) in enumerate(sorted(agg.items(), key=lambda x: -x[1])):
                    fo.write(f">{run}.{i};size={sz};sample={run};\n{s}\n")
            reads[run] = n
    return reads


def best_hits(b6, info):
    """usearch_global --userout(query,target,id) → {zotu: (hmt|'', id, n_tied, genus, species)}"""
    hits = defaultdict(list)
    if b6.exists():
        for line in open(b6):
            q, t, pid = line.rstrip("\n").split("\t")[:3]
            hits[q.split(";")[0]].append((float(pid), t))
    out = {}
    for q, hs in hits.items():
        top = max(p for p, _ in hs)
        tied = {t for p, t in hs if p >= top - 1e-9}
        hmts = {info[t]["hmt"] for t in tied if t in info}
        genera = {info[t]["genus"] for t in tied if t in info}
        sp = {info[t]["species"] for t in tied if t in info}
        out[q] = (hmts.pop() if len(hmts) == 1 else "", top, len(hmts) or len(tied),
                  genera.pop() if len(genera) == 1 else "",
                  sp.pop() if len(sp) == 1 else "")
    return out


def parse_sintax(path, cutoff):
    """sintax tabbedout → {zotu: {rank: (name, conf)}}，只保留 conf ≥ cutoff 的层级。"""
    res = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        q = f[0].split(";")[0]
        d = {}
        if len(f) > 1 and f[1]:
            for x in f[1].split(","):
                r, rest = x.split(":", 1)
                name, conf = rest.rsplit("(", 1)
                conf = float(conf.rstrip(")"))
                if conf >= cutoff:
                    d[r] = (name, conf)
        res[q] = d
    return res


def build_study(unit, study, runs, a):
    """在子进程里跑一个建表单元（study 或其分组），结果写到 OUT/tables/studies/<unit>/。"""
    t0 = time.time()
    os.environ["PATH"] = f"{a.bin}:{os.environ['PATH']}"
    out = Path(a.out)
    dst = out / "tables" / "studies" / unit
    wd = Path(a.work) / f"bt_{unit}"
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True)
    res = wd / "result"
    res.mkdir()
    lg = res / "vsearch.log"
    t = str(a.threads)
    try:
        allfa, uniq, raw, zfa = wd / "all.fa", wd / "uniq.fa", wd / "unoise.fa", wd / "zotus.fa"
        plan = None
        if a.trim_tag:
            plan = trim_primers.detect(trim_primers.sample_runs(runs, out / "16S", read_fasta, size_of))
            with open(res / "primers.json", "w") as f:
                json.dump(plan, f, ensure_ascii=False, indent=1)
            # 没有引物、抽样也没有接头：不逐条切，结果与不去引物相同
            if not plan["p5"] and not plan["p3"] and not plan["adapter"]:
                plan = None
        reads = pool_runs(unit, runs, out / "16S", allfa, plan)
        run_cmd(["vsearch", "--derep_fulllength", allfa, "--sizein", "--sizeout",
                 "--minuniquesize", "2", "--output", uniq, "--fasta_width", "0",
                 "--threads", t], lg)
        nz = 0
        if uniq.stat().st_size:
            run_cmd(["vsearch", "--cluster_unoise", uniq, "--minsize", str(a.minsize),
                     "--unoise_alpha", str(a.alpha), "--sizein", "--sizeout",
                     "--centroids", raw, "--fasta_width", "0", "--threads", t], lg)
            nochim = wd / "nochim.fa"
            if raw.exists() and raw.stat().st_size:
                run_cmd(["vsearch", "--uchime3_denovo", raw, "--sizein", "--sizeout",
                         "--nonchimeras", nochim, "--fasta_width", "0"], lg)
                # 部分研究（如 454 反向引物测序）是负链，按 eHOMD 统一成正链再命名
                ori, notm = wd / "oriented.fa", wd / "notmatched.fa"
                run_cmd(["vsearch", "--orient", nochim, "--db", a.ehomd_fa, "--fastaout", ori,
                         "--notmatched", notm, "--threads", t], lg)
                seen = set()
                with open(zfa, "w") as fo:
                    for h, s in [x for p in (ori, notm) if p.exists() for x in read_fasta(p)]:
                        zid = "Z" + hashlib.sha1(s.encode()).hexdigest()[:16]
                        if zid not in seen:
                            seen.add(zid)
                            fo.write(f">{zid}\n{s}\n")
                nz = len(seen)
        counts = defaultdict(lambda: defaultdict(int))   # run -> zotu -> n
        tax_rows = []
        if nz:
            map_reads(allfa, zfa, wd, a, lg, counts)
            tax_rows = annotate(zfa, wd, a, lg)
        write_study(res, study, unit, runs, reads, counts, tax_rows, zfa if nz else None)
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(res), dst)
        mapped = sum(sum(v.values()) for v in counts.values())
        return {"study": unit, "status": "done", "n_runs": len(runs), "n_zotus": nz,
                "reads_in": sum(reads.values()), "reads_mapped": mapped,
                "error": "", "secs": time.time() - t0}
    except Exception as e:
        return {"study": unit, "status": "failed", "n_runs": len(runs), "n_zotus": 0,
                "reads_in": 0, "reads_mapped": 0, "error": f"{type(e).__name__}: {e}"[:1000],
                "secs": time.time() - t0}
    finally:
        if not a.keep_work:
            shutil.rmtree(wd, ignore_errors=True)


_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def map_reads(allfa, zfa, wd, a, lg, counts):
    """read → zOTU 计数。与 zOTU（或其反向互补）完全相同的序列直接计数；
    其余序列在 study 内去重后只搜一次，再按各 run 的丰度分回去。"""
    exact = {}
    for z, s in read_fasta(zfa):
        exact[s] = z
        exact.setdefault(s.translate(_RC)[::-1], z)
    rest = {}                                   # seq -> [(run, size)]
    for h, s in read_fasta(allfa):
        run, sz = h.split(".")[0], size_of(h)
        z = exact.get(s)
        if z:
            counts[run][z] += sz
        else:
            rest.setdefault(s, []).append((run, sz))
    # 全研究只出现一次的序列（单例）占查询的绝大多数，但 read 占比小：
    # 按序列哈希确定性地抽 singleton_frac 去映射，计数乘 1/frac 代表全部单例，最后取整。
    # 直接丢弃单例会有偏（错误率高的研究/类群损失更多），抽样是无偏估计。
    frac = a.singleton_frac
    weight = {}
    for s, v in rest.items():
        if len(v) == 1 and v[0][1] == 1 and frac < 1:
            if int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac:
                weight[s] = 1.0 / frac
        else:
            weight[s] = 1.0
    if not weight:
        return
    rfa, uc = wd / "rest.fa", wd / "map.uc"
    seqs = list(weight)
    with open(rfa, "w") as fo:
        for i, s in enumerate(seqs):
            fo.write(f">r{i};size={sum(n for _, n in rest[s])}\n{s}\n")
    # maxrejects 8：与 32 相比命中目标 99.99% 一致，速度约 2 倍
    run_cmd(["vsearch", "--usearch_global", rfa, "--db", zfa, "--id", str(a.map_id),
             "--strand", "both", "--uc", uc, "--maxaccepts", "1", "--maxrejects",
             str(a.maxrejects), "--threads", str(a.threads)], lg)
    extra = defaultdict(lambda: defaultdict(float))
    for line in open(uc):
        f = line.split("\t")
        if f[0] == "H":
            s = seqs[int(f[8].split(";")[0][1:])]
            for run, sz in rest[s]:
                extra[run][f[9].strip()] += sz * weight[s]
    for run, d in extra.items():
        for z, n in d.items():
            n = int(round(n))
            if n:
                counts[run][z] += n


def annotate(zfa, wd, a, lg):
    """sintax（属及以上）+ eHOMD 最佳命中（种/HMT）。返回 taxonomy 行列表。
    zOTU 以序列命名，注释结果按 zOTU 缓存，跨研究共享，只注释新出现的序列。"""
    sig = f"{EHOMD_VER}|{a.sintax_cutoff}|{a.species_id}|{a.genus_id}"
    con = sqlite3.connect(a.cache, timeout=300)
    con.execute("CREATE TABLE IF NOT EXISTS annot(zotu TEXT, sig TEXT, row TEXT, PRIMARY KEY(zotu, sig))")
    seqs = {h.split(";")[0]: s for h, s in read_fasta(zfa)}
    cached = {}
    ids = list(seqs)
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        q = f"SELECT zotu, row FROM annot WHERE sig=? AND zotu IN ({','.join('?' * len(chunk))})"
        cached.update((z, json.loads(r)) for z, r in con.execute(q, [sig] + chunk))
    new = {z: s for z, s in seqs.items() if z not in cached}
    rows = list(cached.values())
    if new:
        nfa = wd / "new_zotus.fa"
        with open(nfa, "w") as fo:
            fo.writelines(f">{z}\n{s}\n" for z, s in new.items())
        new_rows = _annotate(nfa, new, wd, a, lg)
        with con:
            con.executemany("INSERT OR REPLACE INTO annot VALUES(?,?,?)",
                            [(r["zotu"], sig, json.dumps(r)) for r in new_rows])
        rows += new_rows
    con.close()
    return rows


def _annotate(zfa, seqs, wd, a, lg):
    t = str(a.threads)
    sx, b6 = wd / "sintax.tsv", wd / "hits.tsv"
    run_cmd(["vsearch", "--sintax", zfa, "--db", a.sintax_db, "--sintax_cutoff",
             str(a.sintax_cutoff), "--tabbedout", sx, "--strand", "plus",
             "--randseed", "1", "--threads", t], lg)
    # 只要 ≥ genus_id 的最高分命中（含并列）；穷举 6600 条全长参考太慢
    run_cmd(["vsearch", "--usearch_global", zfa, "--db", a.ehomd_fa, "--id", str(a.genus_id),
             # maxrejects 32 与 256 相比：种/HMT 注释 2347/2347 一致，属 3341/3343，快 4.4 倍
             # wordlength 12：最高 identity 1726/1726 一致，再快 2.3 倍
             "--strand", "plus", "--maxaccepts", "64", "--maxrejects", "32", "--top_hits_only",
             "--wordlength", "12",
             "--userout", b6, "--userfields", "query+target+id", "--threads", t], lg)
    info = load_info(a.info)
    sin = parse_sintax(sx, a.sintax_cutoff)
    hits = best_hits(b6, info)
    rows = []
    for z, s in seqs.items():
        d = sin.get(z, {})
        hmt, pid, ntied, hg, hs = hits.get(z, ("", 0.0, 0, "", ""))
        pid /= 100.0
        genus = d.get("g", ("", 0))[0].replace("_", " ")
        if not genus and pid >= a.genus_id and hg:
            genus = hg                       # sintax 不够自信时用 ≥94.5% 的唯一属命中
        species = hs if (hmt and pid >= a.species_id) else ""
        row = {"zotu": z, "length": len(s)}
        for r in RANKS[:-1]:
            row[r] = d.get(r, ("", 0))[0].replace("_", " ")
        row.update({"g": genus, "g_conf": d.get("g", ("", 0))[1],
                    "hmt": hmt if species else "", "species": species,
                    "best_id": round(pid, 4), "n_tied_hmt": ntied, "seq": s})
        rows.append(row)
    return rows


TAX_FIELDS = ["zotu", "length", "d", "p", "c", "o", "f", "g", "g_conf",
              "hmt", "species", "best_id", "n_tied_hmt", "seq"]


def write_tsv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_study(res, study, unit, runs, reads, counts, tax_rows, zfa):
    with gzip.open(res / "counts.tsv.gz", "wt") as f:
        f.write("run\tzotu\tcount\n")
        for run in sorted(counts):
            for z, n in sorted(counts[run].items(), key=lambda x: -x[1]):
                f.write(f"{run}\t{z}\t{n}\n")
    write_tsv(res / "taxonomy.tsv", TAX_FIELDS, tax_rows)
    write_tsv(res / "runs.tsv", ["run", "study", "unit", "reads_in", "reads_mapped", "n_zotus"],
              [{"run": r, "study": study, "unit": unit, "reads_in": reads.get(r, 0),
                "reads_mapped": sum(counts[r].values()) if r in counts else 0,
                "n_zotus": len(counts[r]) if r in counts else 0} for r in runs])
    if zfa:
        shutil.copy(zfa, res / "zotus.fa")


# ---------------------------------------------------------------- 汇总

def merge(a):
    """所有 done 的 study → OUT/tables/ 下的跨研究长表。"""
    tdir = Path(a.out) / "tables"
    sdirs = sorted(p for p in (tdir / "studies").glob("*") if (p / "runs.tsv").exists())
    tax, zseq = {}, {}
    g_cnt, s_cnt = defaultdict(int), defaultdict(int)
    tmp = {k: tdir / f"{k}.tmp" for k in ("zotu", "genus", "species", "runs", "tax", "fa")}
    with gzip.open(tmp["zotu"], "wt") as fz, open(tmp["runs"], "w") as fr:
        fz.write("run\tstudy\tzotu\tcount\n")
        fr_header = False
        for sd in sdirs:
            # 目录名是建表单元（可能带 @分组），真实 study 取自 runs.tsv
            with open(sd / "runs.tsv") as f:
                lines = f.readlines()
            row1 = next(csv.DictReader(lines, delimiter="\t"), None)
            study = row1["study"] if row1 else sd.name.split("@")[0]
            st_tax = {}
            if (sd / "taxonomy.tsv").exists():
                with open(sd / "taxonomy.tsv") as f:
                    for r in csv.DictReader(f, delimiter="\t"):
                        st_tax[r["zotu"]] = r
                        if r["zotu"] not in tax:
                            tax[r["zotu"]] = r
            with gzip.open(sd / "counts.tsv.gz", "rt") as f:
                next(f)
                for line in f:
                    run, z, n = line.rstrip("\n").split("\t")
                    n = int(n)
                    fz.write(f"{run}\t{study}\t{z}\t{n}\n")
                    r = st_tax.get(z, {})
                    g = r.get("g") or "Unassigned"
                    g_cnt[(run, study, g)] += n
                    s_cnt[(run, study, r.get("hmt") or "", r.get("species") or f"{g} (unresolved)")] += n
            if not fr_header:
                fr.write(lines[0])
                fr_header = True
            fr.writelines(lines[1:])
    with gzip.open(tmp["genus"], "wt") as f:
        f.write("run\tstudy\tgenus\tcount\n")
        for (run, study, g), n in sorted(g_cnt.items()):
            f.write(f"{run}\t{study}\t{g}\t{n}\n")
    with gzip.open(tmp["species"], "wt") as f:
        f.write("run\tstudy\thmt\tspecies\tcount\n")
        for (run, study, h, s), n in sorted(s_cnt.items()):
            f.write(f"{run}\t{study}\t{h}\t{s}\t{n}\n")
    write_tsv(tmp["tax"], [x for x in TAX_FIELDS if x != "seq"], tax.values())
    with gzip.open(tmp["fa"], "wt") as f:
        for z, r in tax.items():
            f.write(f">{z}\n{r['seq']}\n")
    names = {"zotu": "zotu_counts.tsv.gz", "genus": "genus_counts.tsv.gz",
             "species": "species_counts.tsv.gz", "runs": "runs.tsv",
             "tax": "zotu_taxonomy.tsv", "fa": "zotus.fa.gz"}
    for k, p in tmp.items():
        p.replace(tdir / names[k])
    log(f"merge: {len(sdirs)} studies, {len(tax)} zOTUs, "
        f"{len({k[0] for k in g_cnt})} runs -> {tdir}")


# ---------------------------------------------------------------- 驱动

def build_once(a, run_study):
    if a.bin not in os.environ["PATH"].split(os.pathsep):   # screen_16s 也要用 vsearch
        os.environ["PATH"] = f"{a.bin}{os.pathsep}{os.environ['PATH']}"
    out = Path(a.out)
    ready, n_open, modes = ready_studies(out / "state.sqlite", run_study, a.max_attempts)
    if a.studies:
        keep = set(a.studies.split(","))
        ready = {k: v for k, v in ready.items() if k in keep}

    # 16S 识别：非细菌 16S（18S、ITS 等）和空 run 不进建表
    screen = load_screen(a.screen)
    miss = [r for rs in ready.values() for r in rs if r not in screen]
    if miss:
        log(f"16S screen: screening {len(miss)} new runs")
        screen.update(screen_runs(miss, out / "16S", a.ehomd_fa, a.screen, a.workers * a.threads, a.screen_top))
    excluded, units = [], {}
    for st, runs in ready.items():
        ok = []
        for r in runs:
            v = screen.get(r, {})
            if not v.get("reads_used"):
                excluded.append((r, st, "empty", 0))
            elif v["frac_16s"] < a.min_16s:
                excluded.append((r, st, "not_16S", v["frac_16s"]))
            else:
                ok.append(r)
        if ok:
            g = group_runs(st, ok, modes, {r: screen[r]["median_len"] for r in ok}, a.len_gap)
            for u, rs in g.items():
                # 拆出来的零星小组（少数 R1_only、长度异常的失败文库）单独去噪没有意义，剔除
                if len(g) > 1 and len(rs) < a.min_unit_runs:
                    excluded += [(r, st, "small_group", screen[r]["frac_16s"]) for r in rs]
                else:
                    units[u] = (st, rs)
    write_tsv(out / "tables" / "excluded_runs.tsv", ["run", "study", "reason", "frac_16s"],
              [dict(zip(("run", "study", "reason", "frac_16s"), x)) for x in sorted(excluded)])

    con = open_tables_db(out / "tables" / "tables.sqlite")
    prev = {r[0]: (r[1], r[2]) for r in con.execute("SELECT study, status, runs_hash FROM studies")}
    # study 的分组变了（新 run、重新分组）时，删掉不再存在的旧单元
    for u in prev:
        if u.split("@")[0] in ready and u not in units:
            con.execute("DELETE FROM studies WHERE study=?", (u,))
            shutil.rmtree(out / "tables" / "studies" / u, ignore_errors=True)
    con.commit()
    todo = []
    for u, (st, runs) in sorted(units.items(), key=lambda x: len(x[1][1])):
        h = runs_hash(runs, a.trim_tag)
        status, ph = prev.get(u, (None, None))
        if ph == h and (status == "done" or (status == "failed" and not a.retry_failed)):
            continue
        todo.append((u, st, runs, h))
    if a.limit:
        todo = todo[:a.limit]
    log(f"ready studies {len(ready)} -> table units {len(units)} (excluded runs {len(excluded)}), "
        f"to build {len(todo)}, not ready {n_open}")
    n = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(build_study, u, st, runs, a): h for u, st, runs, h in todo}
        for fu in as_completed(futs):
            r = fu.result()
            con.execute("INSERT OR REPLACE INTO studies VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (r["study"], r["status"], r["n_runs"], futs[fu], r["n_zotus"],
                         r["reads_in"], r["reads_mapped"], r["error"], r["secs"], time.time()))
            con.commit()
            n += 1
            frac = r["reads_mapped"] / r["reads_in"] if r["reads_in"] else 0
            log(f"[{n}/{len(todo)}] {r['study']} {r['status']} runs={r['n_runs']} "
                f"zotus={r['n_zotus']} mapped={frac:.1%} {r['secs']:.0f}s {r['error'][:200]}")
    con.close()
    return len(todo), n_open


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True, help="--out of stream_pipeline (contains 16S/ and state.sqlite)")
    b.add_argument("--work", help="temp dir (default OUT/tmp_tables)")
    b.add_argument("--run-meta", default=str(META_STD / "run_metadata.tsv"))
    b.add_argument("--ref-dir", default=str(EHOMD))
    b.add_argument("--bin", default=str(DEFAULT_BIN))
    b.add_argument("--workers", type=int, default=2)
    b.add_argument("--threads", type=int, default=2)
    b.add_argument("--nice", type=int, default=10, help="lower priority so it does not compete with download/processing for CPU")
    b.add_argument("--studies", help="only build these studies (comma-separated)")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--max-attempts", type=int, default=TERMINAL_FAIL_ATTEMPTS)
    b.add_argument("--minsize", type=int, default=8, help="UNOISE3 minimum abundance")
    b.add_argument("--alpha", type=float, default=2.0)
    b.add_argument("--map-id", type=float, default=0.97, help="identity for mapping reads back to zOTUs")
    b.add_argument("--singleton-frac", type=float, default=0.1,
                   help="sampling fraction for mapping singletons across studies (1 = map all)")
    b.add_argument("--maxrejects", type=int, default=8)
    b.add_argument("--sintax-cutoff", type=float, default=0.8)
    b.add_argument("--species-id", type=float, default=0.985)
    b.add_argument("--genus-id", type=float, default=0.945)
    b.add_argument("--screen", default=str(DEFAULT_SCREEN), help="screen_16s.py results (missing runs are screened)")
    b.add_argument("--screen-top", type=int, default=50)
    b.add_argument("--min-16s", type=float, default=0.5,
                   help="drop runs with frac_16s (fraction of reads at >=80%% identity to eHOMD) below this")
    b.add_argument("--len-gap", type=int, default=60,
                   help="within a study and read mode, split into units where adjacent run median lengths differ by more than this")
    b.add_argument("--min-unit-runs", type=int, default=5,
                   help="when a study is split, drop groups with fewer runs than this")
    b.add_argument("--no-trim-primers", action="store_true",
                   help="do not trim primers/adapters (default: detect per unit and trim; see trim_primers.py)")
    b.add_argument("--retry-failed", action="store_true")
    b.add_argument("--keep-work", action="store_true")
    b.add_argument("--merge", action="store_true", help="merge after building")
    b.add_argument("--watch", type=int, default=0, help="check again every N seconds until all studies are ready")
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    a = p.parse_args()

    if a.cmd == "merge":
        merge(a)
        return
    os.nice(a.nice)
    a.work = a.work or str(Path(a.out) / "tmp_tables")
    a.trim_tag = "" if a.no_trim_primers else trim_primers.VERSION
    a.ehomd_fa, a.sintax_db, a.info = map(str, ensure_ehomd(a.ref_dir))
    a.cache = str(Path(a.out) / "tables" / "annot_cache.sqlite")
    run_study = load_run_study(a.run_meta)
    (Path(a.out) / "tables").mkdir(parents=True, exist_ok=True)
    while True:
        built, n_open = build_once(a, run_study)
        if a.merge and built:
            merge(a)
        if not a.watch or n_open == 0:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
