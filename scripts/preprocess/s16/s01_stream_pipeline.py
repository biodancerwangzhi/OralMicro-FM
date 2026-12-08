#!/usr/bin/env python3
"""
Streaming pipeline: download -> compute -> delete raw data and intermediates right away.

Only small, re-analysable intermediates are kept:
  16S : derep fasta.gz after vsearch merge/filter/dereplicate (with ;size=, SHA1-named),
        denoised later per study with UNOISE3/Deblur
  WGS : deacon host removal -> sylph sketch (.sylsp), can be re-profiled against any database
        or --wgs-stop s16: bbduk recruits 16S reads -> deacon removes host from them -> vsearch vs HOMD -> count table + 16S fasta.gz

Subcommands:
  prepare  build the task table from the catalog (optional random sample, for small speed tests)
  run      execute (state in SQLite, resumable)
  stats    per-sample CPU/wall time, extrapolated to CPU-hours for the full set

Examples:
  python scripts/preprocess/s16/s01_stream_pipeline.py prepare --type 16S --n 300 --out work/test
  python scripts/preprocess/s16/s01_stream_pipeline.py run --out work/test --dl-workers 8 --proc-workers 2
  python scripts/preprocess/s16/s01_stream_pipeline.py prepare --type WGS --n 30 --out work/test
  python scripts/preprocess/s16/s01_stream_pipeline.py run --out work/test --deacon-index panhuman-1.k31w15.idx
  python scripts/preprocess/s16/s01_stream_pipeline.py stats --out work/test
  python scripts/preprocess/s16/s01_stream_pipeline.py clean16s --out /data/wgs   (16S for runs already in WGS_clean)
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import CATALOG as CATALOG_DIR, EHOMD  # noqa: E402
CATALOG = CATALOG_DIR / "oral_catalog.tsv"
# 依次查找：本机 miniconda、colab_setup.sh 装的 micromamba
BIN_CANDIDATES = [Path.home() / "miniconda3" / "envs" / "oralstream" / "bin",
                  Path.home() / "micromamba" / "root" / "envs" / "oralstream" / "bin"]
DEFAULT_BIN = next((p for p in BIN_CANDIDATES if p.is_dir()), BIN_CANDIDATES[0])
# bbduk（bbmap + java）单独装在 s16 环境，加在 --bin 之后
S16_BIN = Path.home() / "micromamba" / "root" / "envs" / "s16" / "bin"
HOMD_DIR = EHOMD
HOMD_FASTA = HOMD_DIR / "HOMD_16S_rRNA_RefSeq_V16.03.fasta"
HOMD_TAX = HOMD_DIR / "HOMD_16S_rRNA_RefSeq_V16.03.qiime.taxonomy"
S3_URL = "https://sra-pub-run-odp.s3.amazonaws.com/sra/{run}/{run}"
# 全量人类口腔数据规模（来自 catalog 统计），用于外推
TOTAL = {"16S": {"runs": 232689, "bases": 12.86e12},
         "WGS": {"runs": 33325, "bases": 102.23e12}}
# 每碱基字节数：fastq.gz ≈ 0.5 B/base；解压 fastq ≈ 2.4 B/base
GZ_BPB = {"16S": 0.506, "WGS": 0.432}
csv.field_size_limit(sys.maxsize)

# ---------------------------------------------------------------- 通用工具

class StepError(RuntimeError):
    pass


def run_cmd(cmd, timings, stage, stdout=None, cwd=None):
    """运行外部命令，用 os.wait4 记录子进程 CPU 时间（user+sys），返回 stderr 文本。"""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=stdout or subprocess.DEVNULL,
                         stderr=subprocess.PIPE, cwd=cwd)
    err = p.stderr.read().decode(errors="replace")
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    st = timings.setdefault(stage, {"wall": 0.0, "cpu": 0.0})
    st["wall"] += time.time() - t0
    st["cpu"] += ru.ru_utime + ru.ru_stime
    st["maxrss_mb"] = max(st.get("maxrss_mb", 0), ru.ru_maxrss / 1024)
    if p.returncode != 0:
        raise StepError(f"{stage} failed rc={p.returncode}: {' '.join(map(str, cmd))[:200]}\n{err[-800:]}")
    return err


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rm(*paths):
    for p in paths:
        p = Path(p)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


# 硬盘密集步骤（fasterq-dump、deacon）同时只跑 --io-workers 个，避免多个样本抢同一块盘
IO_GATE = threading.Semaphore(1)


class DiskBudget:
    """磁盘缓冲预算：下载前按估算峰值占用预约空间，处理完释放。
    单个超大样本在空闲时允许独占（避免永远卡住）。"""

    def __init__(self, limit_bytes):
        self.limit = limit_bytes
        self.used = 0
        self.cv = threading.Condition()

    def acquire(self, n):
        with self.cv:
            while self.used > 0 and self.used + n > self.limit:
                self.cv.wait()
            self.used += n

    def release(self, n):
        with self.cv:
            self.used -= n
            self.cv.notify_all()


class DB:
    COLS = ["run", "type", "layout", "platform", "bases", "urls", "md5s",
            "status", "attempts", "source", "error", "bytes_dl",
            "timings", "stats", "updated"]

    def __init__(self, path):
        self.lock = threading.Lock()
        # build_tables 等外部读者会持锁；WAL 让读写互不阻塞，timeout 兜底等待锁
        self.con = sqlite3.connect(path, check_same_thread=False, timeout=120)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("""CREATE TABLE IF NOT EXISTS runs(
            run TEXT PRIMARY KEY, type TEXT, layout TEXT, platform TEXT,
            bases INTEGER, urls TEXT, md5s TEXT,
            status TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0,
            source TEXT, error TEXT, bytes_dl INTEGER,
            timings TEXT, stats TEXT, updated REAL)""")
        self.con.commit()

    def execute(self, sql, args=()):
        with self.lock:
            cur = self.con.execute(sql, args)
            self.con.commit()
            return cur.fetchall()

    def update(self, run, **kw):
        kw["updated"] = time.time()
        sets = ", ".join(f"{k}=?" for k in kw)
        self.execute(f"UPDATE runs SET {sets} WHERE run=?", (*kw.values(), run))

    def rows(self, where="1", args=()):
        with self.lock:
            cur = self.con.execute(f"SELECT {','.join(self.COLS)} FROM runs WHERE {where}", args)
            return [dict(zip(self.COLS, r)) for r in cur.fetchall()]

# ---------------------------------------------------------------- prepare

def pick_fastq(ftp, md5):
    """返回 (urls, md5s, layout)。3 文件时取 _1/_2；PAIRED 但只有 1 个文件按单端处理。"""
    urls = [u for u in ftp.split(";") if u]
    md5s = md5.split(";") if md5 else [""] * len(urls)
    if len(md5s) != len(urls):
        md5s = [""] * len(urls)
    pairs = list(zip(urls, md5s))
    if len(pairs) >= 3:
        r1 = [p for p in pairs if p[0].endswith("_1.fastq.gz")]
        r2 = [p for p in pairs if p[0].endswith("_2.fastq.gz")]
        pairs = r1[:1] + r2[:1] if r1 and r2 else pairs[:1]
    if not pairs:
        return [], [], "NONE"
    layout = "PAIRED" if len(pairs) == 2 else "SINGLE"
    return [p[0] for p in pairs], [p[1] for p in pairs], layout


def load_run_list(path):
    """每行一个 run 的文本文件；或带表头、含 run_accession（及可选 keep）列的 TSV，只取 keep=1。"""
    with open(path, encoding="utf-8", newline="") as f:
        first = f.readline()
        f.seek(0)
        if "run_accession" in first.split("\t"):
            return {r["run_accession"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                    if r.get("keep", "1") == "1"}
        return {line.strip() for line in f if line.strip()}


def step_prepare(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    strategy = {"16S": "AMPLICON", "WGS": "WGS"}[a.type]
    exclude = {p.strip().upper() for p in a.exclude_platforms.split(",") if p.strip()}
    allow = load_run_list(a.runs) if a.runs else None
    cand = []
    with open(a.catalog, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["is_human"] != "yes" or r["library_strategy"] != strategy:
                continue
            if allow is not None and r["run_accession"] not in allow:
                continue
            if r["instrument_platform"].upper() in exclude:
                continue
            urls, md5s, layout = pick_fastq(r["fastq_ftp"], r["fastq_md5"])
            if not urls and not a.allow_s3_only:
                continue
            bases = int(r["base_count"] or 0)
            if a.max_bases and bases > a.max_bases:
                continue
            if a.min_bases and bases < a.min_bases:
                continue
            cand.append((r["run_accession"], a.type, layout, r["instrument_platform"],
                         bases, ";".join(urls), ";".join(md5s)))
    random.Random(a.seed).shuffle(cand)
    if a.n:
        cand = cand[:a.n]
    db = DB(out / "state.sqlite")
    n0 = db.execute("SELECT count(*) FROM runs")[0][0]
    with db.lock:
        db.con.executemany(
            "INSERT OR IGNORE INTO runs(run,type,layout,platform,bases,urls,md5s) VALUES(?,?,?,?,?,?,?)",
            cand)
        db.con.commit()
    n1 = db.execute("SELECT count(*) FROM runs")[0][0]
    print(f"[prepare] {a.type}: candidates {len(cand)}, added {n1 - n0}, total tasks {n1} -> {out/'state.sqlite'}")

# ---------------------------------------------------------------- 下载

def est_peak_bytes(row, source, wgs_stop="sketch"):
    """估算单样本峰值磁盘占用：压缩输入 + 解压中间文件（deacon 输出/fasterq-dump 输出）。"""
    bases = row["bases"] or 50_000_000
    gz = bases * GZ_BPB[row["type"]]
    if source == "s3":
        return int(bases * 0.6 + bases * 2.6 * 1.2)   # .sra + fastq + 临时文件
    if row["type"] == "WGS" and wgs_stop == "host_filter":
        return int(gz * 2.2)   # 输入 gz + 去宿主后的 gz 输出（不超过输入）
    if row["type"] == "WGS" and wgs_stop == "s16":
        return int(gz * 1.1)   # bbduk 直接读 gz，挑出的 16S reads 只占 <1%
    # sketch：输入 gz + 去宿主后的未压缩 fastq
    return int(gz + bases * 2.6)


def curl(url, dest, timings, stage, max_time):
    cmd = ["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
           "--connect-timeout", "30", "--speed-limit", "10240", "--speed-time", "120",
           "-C", "-", "-o", str(dest), url]
    if max_time:
        cmd[1:1] = ["--max-time", str(max_time)]
    run_cmd(cmd, timings, stage)
    st = timings[stage]
    st["bytes"] = st.get("bytes", 0) + Path(dest).stat().st_size


def download_ena(row, wd, timings, a):
    files = []
    md5s = (row["md5s"] or "").split(";")
    for i, u in enumerate(row["urls"].split(";")):
        url = u if u.startswith(("http", "ftp://")) else f"{a.ena_scheme}://{u}"
        dest = wd / Path(u).name
        # md5 不符时删掉重下，最多 md5_retries 次（之前遇到过 3 次，重下通常能过）
        for k in range(a.md5_retries + 1):
            curl(url, dest, timings, "download", a.max_time)
            if not (a.md5 and i < len(md5s) and md5s[i]):
                break
            t0, c0 = time.time(), time.thread_time()
            got = md5_file(dest)
            st = timings.setdefault("md5", {"wall": 0.0, "cpu": 0.0})
            st["wall"] += time.time() - t0
            st["cpu"] += time.thread_time() - c0
            if got == md5s[i]:
                break
            rm(dest)
            if k == a.md5_retries:
                raise StepError(f"md5 mismatch {dest.name}: {got} != {md5s[i]} (re-downloaded {k} times)")
        files.append(dest)
    return files


def download_s3(row, wd, timings, a):
    """只下载 .sra；转 fastq 放到计算阶段（sra_to_fastq），不占下载槽。"""
    sra = wd / f"{row['run']}.sra"
    curl(S3_URL.format(run=row["run"]), sra, timings, "download", a.max_time)
    return [sra]


def sra_to_fastq(row, sra, wd, timings, a):
    run = row["run"]
    odir = wd / "fq"
    odir.mkdir()
    run_cmd(["fasterq-dump", "--split-3", "-e", str(a.threads), "-t", str(wd / "tmp"),
             "-O", str(odir), str(sra)], timings, "fasterq_dump")
    rm(sra, wd / "tmp")
    r1, r2, r0 = odir / f"{run}_1.fastq", odir / f"{run}_2.fastq", odir / f"{run}.fastq"
    if r1.exists() and r2.exists():
        rm(r0)
        return [r1, r2]
    if r0.exists():
        return [r0]
    if r1.exists():
        return [r1]
    raise StepError("fasterq-dump produced no output")


def fetch(row, wd, timings, a):
    """按 source 下载，返回 (files, source)。auto: 有 ENA fastq 用 ENA，失败回退 S3。
    s3first: 先 S3（AWS 内网快得多），失败且有 ENA fastq 时回退 ENA。"""
    src = a.source
    if src == "s3first":
        try:
            return download_s3(row, wd, timings, a), "s3"
        except StepError as e:
            if not row["urls"]:
                raise
            s3_err = str(e)
            for p in wd.iterdir():
                rm(p)
        try:
            return download_ena(row, wd, timings, a), "ena"
        except StepError as e:
            raise StepError(f"S3: {s3_err[-300:]} | ENA: {e}") from e
    ena_err = None
    if src in ("ena", "auto") and row["urls"]:
        try:
            return download_ena(row, wd, timings, a), "ena"
        except StepError as e:
            if src == "ena":
                raise
            ena_err = str(e)
            for p in wd.iterdir():
                rm(p)
    if src == "ena":
        raise StepError("no ENA fastq link")
    try:
        return download_s3(row, wd, timings, a), "s3"
    except StepError as e:
        if ena_err:  # 两个源都失败时保留 ENA 的错误，否则只看得到 S3 的 404
            raise StepError(f"ENA: {ena_err[-300:]} | S3: {e}") from e
        raise

# ---------------------------------------------------------------- 计算

def _num(pat, text, cast=int):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else None


def process_16s(row, files, wd, outdir, timings, a):
    run, t = row["run"], str(a.threads)
    stats = {}
    reads = files[0]
    if len(files) == 2:
        merged = wd / "merged.fq"
        err = run_cmd(["vsearch", "--fastq_mergepairs", str(files[0]), "--reverse", str(files[1]),
                       "--fastqout", str(merged), "--fastq_allowmergestagger",
                       "--fastq_qmax", "93", "--fastq_qmaxout", "93", "--threads", t],
                      timings, "merge")
        pairs = _num(r"(\d+)\s+Pairs", err)
        nm = _num(r"(\d+)\s+Merged", err)
        stats.update(pairs=pairs, merged=nm,
                     merge_rate=round(nm / pairs, 4) if pairs else None)
        if pairs and nm / pairs >= a.min_merge_rate:
            reads, stats["mode"] = merged, "merged"
            rm(files[1])
        else:
            rm(merged)
            stats["mode"] = "R1_only"     # 合并率低（如 2x150 测 V1-V3），只用 R1
    else:
        stats["mode"] = "single"
    filt = wd / "filt.fa"
    err = run_cmd(["vsearch", "--fastq_filter", str(reads), "--fastaout", str(filt),
                   "--fastq_maxee", str(a.maxee), "--fastq_minlen", str(a.minlen),
                   "--fastq_maxns", "0", "--fastq_qmax", "93", "--threads", t],
                  timings, "filter")
    stats["kept"] = _num(r"(\d+) sequences kept", err)
    stats["discarded"] = _num(r"(\d+) sequences discarded", err)
    for f in files + [wd / "merged.fq"]:
        rm(f)
    derep = wd / f"{run}.derep.fa"
    err = run_cmd(["vsearch", "--derep_fulllength", str(filt), "--output", str(derep),
                   "--sizeout", "--relabel_sha1", "--minuniquesize", str(a.min_uniq),
                   "--fasta_width", "0", "--threads", t], timings, "derep")
    stats["uniques"] = _num(r"(\d+) unique sequences", err)
    rm(filt)
    run_cmd(["pigz", "-f", "-p", t, str(derep)], timings, "compress")
    dst = outdir / "16S" / f"{run}.derep.fa.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(derep) + ".gz", dst)
    stats["out_bytes"] = dst.stat().st_size
    return stats


_HOMD_TAX = {}


def homd_tax(path):
    """HOMD 序列号 -> (HMT, 属, "属 种")，同一文件只读一次。"""
    if path not in _HOMD_TAX:
        tax = {}
        for line in open(path):
            acc, t = line.rstrip("\n").split("\t")
            f = dict(x.split("__", 1) for x in t.split(";") if "__" in x)
            g = f.get("g", "")
            tax[acc] = (acc.split("_")[0], g, f"{g} {f.get('s', '')}".strip())
        _HOMD_TAX[path] = tax
    return _HOMD_TAX[path]


def fq_to_fa_gz(fqs, dest):
    """把 bbduk 挑出的 fastq 合成一个 fasta.gz；read 名只留第一个空格前（R1/R2 同名，按对计数）。"""
    n = 0
    with gzip.open(dest, "wt", compresslevel=6) as out:
        for fq in fqs:
            with open(fq) as f:
                for i, line in enumerate(f):
                    if i % 4 == 0:
                        out.write(">" + line[1:].split()[0] + "\n")
                        n += 1
                    elif i % 4 == 1:
                        out.write(line)
    return n


def classify_hits(hits, tax):
    """每个 read 对取最高 identity 的命中（并列的都留着）：
    ≥99% 且并列命中都是同一个 HMT -> 种；≥97% 且同一个属 -> 属；其余不计。"""
    best = {}
    for line in open(hits):
        q, t, i = line.rstrip("\n").split("\t")[:3]
        i = float(i)
        cur = best.get(q)
        if cur is None or i > cur[0]:
            best[q] = [i, {t}]
        elif i == cur[0]:
            cur[1].add(t)
    sp, gen = {}, {}
    n97 = n99 = 0
    for i, ts in best.values():
        info = [tax[t] for t in ts if t in tax]
        if not info:
            continue
        n97 += i >= 97
        n99 += i >= 99
        hmts = {x[0] for x in info}
        gens = {x[1] for x in info}
        if i >= 99 and len(hmts) == 1:
            k = (info[0][0], info[0][1], info[0][2])
            sp[k] = sp.get(k, 0) + 1
        elif i >= 97 and len(gens) == 1:
            g = info[0][1]
            gen[g] = gen.get(g, 0) + 1
    stats = {"pairs_hit": len(best), "pairs_ge97": n97, "pairs_ge99": n99,
             "pairs_species": sum(sp.values()), "pairs_genus_only": sum(gen.values())}
    return sp, gen, stats


def bbduk_16s(fqs, wd, timings, a, stats):
    """bbduk 按 k-mer 挑出 16S reads，返回挑出的 fastq（单端 1 个、双端 2 个）。"""
    m = [wd / "m_1.fq", wd / "m_2.fq"]
    cmd = ["bbduk.sh", f"-Xmx{a.bbduk_mem}", f"in1={fqs[0]}", f"ref={a.homd_fasta}",
           "k=31", f"outm1={m[0]}", f"threads={a.threads}"]
    if len(fqs) == 2:
        cmd[3:3] = [f"in2={fqs[1]}"]
        cmd += [f"outm2={m[1]}"]
    err = run_cmd(cmd, timings, "bbduk")
    stats["s16_reads_in"] = _num(r"Input:\s+(\d+) reads", err)
    stats["s16_recruited"] = _num(r"Contaminants:\s+(\d+) reads", err)
    return m[:len(fqs)]


def run_s16(run, fqs, wd, outdir, timings, a, stats, recruited=False):
    """bbduk 按 k-mer 挑出 16S reads -> vsearch 比对 HOMD -> 计数表。
    recruited=True 时 fqs 已是挑出（并去宿主）的 16S reads，跳过 bbduk。
    输出 OUT/WGS16S/{run}.s16.tsv（level/hmt/genus/name/count）和 {run}.16S.fa.gz。"""
    t = str(a.threads)
    m = list(fqs) if recruited else bbduk_16s(fqs, wd, timings, a, stats)
    dst = outdir / "WGS16S"
    dst.mkdir(parents=True, exist_ok=True)
    fa = wd / f"{run}.16S.fa.gz"
    t0 = time.time()
    n = fq_to_fa_gz([p for p in m if p.exists()], fa)
    timings["fq2fa"] = {"wall": time.time() - t0, "cpu": time.time() - t0}
    rm(*m)
    sp, gen = {}, {}
    if n:
        hits = wd / "hits.tsv"
        run_cmd(["vsearch", "--usearch_global", str(fa), "--db", str(a.homd_fasta),
                 "--id", "0.90", "--strand", "both", "--query_cov", "0.8",
                 "--maxaccepts", "10", "--maxrejects", "64", "--top_hits_only",
                 "--threads", t, "--userout", str(hits),
                 "--userfields", "query+target+id+alnlen", "--quiet"], timings, "vsearch")
        sp, gen, cs = classify_hits(hits, homd_tax(str(a.homd_tax)))
        stats.update(cs)
        rm(hits)
    tsv = wd / f"{run}.s16.tsv"
    with open(tsv, "w") as f:
        f.write("level\thmt\tgenus\tname\tcount\n")
        for (h, g, nm), c in sorted(sp.items(), key=lambda x: -x[1]):
            f.write(f"species\t{h}\t{g}\t{nm}\t{c}\n")
        for g, c in sorted(gen.items(), key=lambda x: -x[1]):
            f.write(f"genus\t\t{g}\t{g}\t{c}\n")
    stats["n_species"], stats["n_genus_only"] = len(sp), len(gen)
    for p in (tsv, fa):
        shutil.move(str(p), dst / p.name)
    stats["out_bytes"] = sum((dst / p.name).stat().st_size for p in (tsv, fa))
    return stats


def process_wgs(row, files, wd, outdir, timings, a):
    run, t = row["run"], str(a.threads)
    if not a.deacon_index:
        raise StepError("WGS requires --deacon-index")
    stats = {}
    summ = wd / "deacon.json"
    if a.wgs_stop == "s16":
        # 先 bbduk 后 deacon：去宿主只处理挑出的 16S reads（通常 <1%），不再读写整份 fastq。
        # 两步都按 read 对独立判定，先后顺序不影响留下哪些 read 对；
        # 代价是 deacon 统计只针对 16S 候选 reads，不再给出全样本宿主比例。
        stats["order"] = "bbduk_first"
        m = bbduk_16s(files, wd, timings, a, stats)
        rm(*files)
        if not stats["s16_recruited"]:
            run_s16(run, m, wd, outdir, timings, a, stats, recruited=True)
            return stats
        c = [wd / "c_1.fq", wd / "c_2.fq"][:len(m)]
        cmd = ["deacon", "filter", "-d", str(a.deacon_index), *map(str, m),
               "-o", str(c[0]), "-s", str(summ), "-t", t, "-q"]
        if len(m) == 2:
            cmd += ["-O", str(c[1])]
        run_cmd(cmd, timings, "host_filter")
        rm(*m)
        try:
            d = json.loads(summ.read_text())
            stats["deacon"] = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
        except Exception:
            pass
        run_s16(run, c, wd, outdir, timings, a, stats, recruited=True)
        return stats
    keep = a.wgs_stop == "host_filter"
    # 只去宿主时直接输出压缩 fastq，留作下载到本地；否则输出未压缩的临时文件给 sylph
    ext = ".fq.gz" if keep else ".fq"
    if len(files) == 2:
        c1, c2 = wd / f"{run}_1{ext}", wd / f"{run}_2{ext}"
    else:
        c1, c2 = wd / f"{run}{ext}", wd / f"{run}_2{ext}"  # 单端只用 c1
    cmd = ["deacon", "filter", "-d", str(a.deacon_index), *map(str, files),
           "-o", str(c1), "-s", str(summ), "-t", t, "-q"]
    if len(files) == 2:
        cmd += ["-O", str(c2)]
    with IO_GATE:
        run_cmd(cmd, timings, "host_filter")
    for f in files:
        rm(f)
    try:
        d = json.loads(summ.read_text())
        stats["deacon"] = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
    except Exception:
        pass
    if keep:
        dst = outdir / "WGS_clean"
        dst.mkdir(parents=True, exist_ok=True)
        outs = [c1, c2] if len(files) == 2 else [c1]
        stats["out_bytes"] = sum(f.stat().st_size for f in outs)
        for f in outs:
            shutil.move(str(f), dst / f.name)
        return stats
    sk = wd / "sketch"
    cmd = ["sylph", "sketch", "-t", t, "-d", str(sk), "-S", run]
    cmd += ["-1", str(c1), "-2", str(c2)] if len(files) == 2 else ["-r", str(c1)]
    run_cmd(cmd, timings, "sketch")
    rm(c1, c2)
    got = list(sk.glob("*.sylsp"))
    if not got:
        raise StepError("sylph produced no output")
    dst = outdir / "WGS" / f"{run}.sylsp"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(got[0]), dst)
    stats["out_bytes"] = dst.stat().st_size
    return stats

# ---------------------------------------------------------------- run

def step_run(a):
    out = Path(a.out)
    bindir = Path(a.bin)
    if bindir.is_dir():
        os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ['PATH']}"
    else:
        print(f"[warn] --bin dir not found: {bindir}")
    if a.wgs_stop == "s16":
        # s16 环境放在 --bin 之后：vsearch/deacon 仍用 oralstream 的，bbduk.sh/java 来自 s16
        os.environ["PATH"] = f"{os.environ['PATH']}{os.pathsep}{a.s16_bin}"
        for p in (a.homd_fasta, a.homd_tax):
            if not Path(p).is_file():
                sys.exit(f"[run] HOMD reference file not found: {p}")
    db = DB(out / "state.sqlite")
    db.execute("UPDATE runs SET status='pending' WHERE status IN ('downloading','processing')")
    if a.skip_bases:
        # 超大样本（derep 内存/临时盘吃不消）先跳过并记录，之后在大内存机器上单独处理
        cond = "bases>? AND (status='pending' OR (status='failed' AND attempts<?))"
        n = db.execute(f"SELECT count(*) FROM runs WHERE {cond}", (a.skip_bases, a.max_attempts))[0][0]
        db.execute(f"UPDATE runs SET status='skipped_large', error=?, updated=? WHERE {cond}",
                   (f"bases>{a.skip_bases:.3g}, skipped for now", time.time(), a.skip_bases, a.max_attempts))
        print(f"[run] large samples bases>{a.skip_bases:.3g}: newly marked skipped_large {n}")
    study = {}
    if a.order_by_study:
        with open(a.order_by_study) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                study[r["run_accession"]] = r["study_accession"]
    if a.max_study_gb:
        # 总碱基数过大的 study 整个跳过（按库里该 study 全部 run 统计，不分状态）
        if not study:
            sys.exit("[run] --max-study-gb needs --order-by-study for the run->study mapping")
        tot = {}
        for run, bases in db.execute("SELECT run, bases FROM runs"):
            s = study.get(run, "?")
            tot[s] = tot.get(s, 0) + (bases or 0)
        big = {s for s, b in tot.items() if b > a.max_study_gb * 1e9}
        cond = "status='pending' OR (status='failed' AND attempts<?)"
        n = 0
        for run, in db.execute(f"SELECT run FROM runs WHERE {cond}", (a.max_attempts,)):
            s = study.get(run, "?")
            if s in big:
                db.execute("UPDATE runs SET status='skipped_study', error=?, updated=? WHERE run=?",
                           (f"{s} total {tot[s]/1e9:.0f} Gb > {a.max_study_gb:g} Gb, skipped for now", time.time(), run))
                n += 1
        print(f"[run] large studies (>{a.max_study_gb:g} Gb): {len(big)}; newly marked skipped_study {n} runs")
    where = "status='pending' OR (status='failed' AND attempts<?)"
    args = [a.max_attempts]
    if a.type:
        where = f"({where}) AND type=?"
        args.append(a.type)
    todo = db.rows(where, args)
    if study:
        # 同一 study 的 run 连续处理，study 尽早凑齐，build_tables 可以增量建表
        todo.sort(key=lambda r: (study.get(r["run"], "~"), r["run"]))
    if a.limit:
        todo = todo[:a.limit]
    print(f"[run] to process {len(todo)}; buffer {a.buffer_gb} GB, download concurrency {a.dl_workers}, "
          f"compute {a.proc_workers}x{a.threads} threads, source={a.source}")
    if not todo:
        return
    # 缺少必需工具时直接退出，避免白白下载后全部失败
    types = {r["type"] for r in todo}
    need = {"curl"} | ({"vsearch", "pigz"} if "16S" in types else set()) \
        | ({"deacon"} if "WGS" in types else set()) \
        | ({"sylph"} if "WGS" in types and a.wgs_stop == "sketch" else set()) \
        | ({"bbduk.sh", "java", "vsearch"} if "WGS" in types and a.wgs_stop == "s16" else set()) \
        | ({"fasterq-dump"} if a.source in ("s3", "auto", "s3first") else set())
    missing = sorted(t for t in need if not shutil.which(t))
    if missing:
        sys.exit(f"[run] tools not found: {missing}; --bin={bindir} (exists={bindir.is_dir()}). "
                 f"Run scripts/preprocess/install.sh first, or point --bin to the oralstream env bin dir")
    work =Path(a.work or out / "tmp")
    work.mkdir(parents=True, exist_ok=True)
    budget = DiskBudget(a.buffer_gb * 1e9)
    global IO_GATE
    IO_GATE = threading.Semaphore(a.io_workers)
    queued = threading.Semaphore(a.proc_workers * 2)   # 已下载等待计算的样本上限
    proc_pool = ThreadPoolExecutor(a.proc_workers)
    counter = {"ok": 0, "fail": 0, "t0": time.time(), "bytes": 0}
    clock = threading.Lock()
    stop = threading.Event()

    def finish(row, wd, need, timings, status, source=None, stats=None, error=None, bytes_dl=None):
        rm(wd)
        budget.release(need)
        db.update(row["run"], status=status, source=source, error=error, bytes_dl=bytes_dl,
                  timings=json.dumps(timings), stats=json.dumps(stats) if stats else None)
        with clock:
            counter["ok" if status == "done" else "fail"] += 1
            n = counter["ok"] + counter["fail"]
            el = time.time() - counter["t0"]
            if status != "done" or n % a.log_every == 0 or n == len(todo):
                cpu = sum(v["cpu"] for v in timings.values())
                msg = f"[{n}/{len(todo)}] {row['run']} {row['type']} {status}"
                msg += f" cpu={cpu:.1f}s" if status == "done" else f" {str(error)[:300]}"
                msg += f" | total ok={counter['ok']} fail={counter['fail']}"
                msg += f" downloaded {counter['bytes']/1e9:.2f} GB, {counter['bytes']/1e6/el:.1f} MB/s, {el/60:.1f} min"
                print(msg, flush=True)

    def process(row, wd, need, files, source, timings, bytes_dl):
        try:
            db.update(row["run"], status="processing")
            if len(files) == 1 and files[0].suffix == ".sra":
                with IO_GATE:
                    files = sra_to_fastq(row, files[0], wd, timings, a)
            fn = process_16s if row["type"] == "16S" else process_wgs
            stats = fn(row, files, wd, out, timings, a)
            if row["type"] == "WGS" and a.wgs_stop == "host_filter":
                with clock:
                    out_bytes["n"] += stats.get("out_bytes", 0)
            finish(row, wd, need, timings, "done", source, stats, bytes_dl=bytes_dl)
        except Exception as e:
            finish(row, wd, need, timings, "failed", source, error=f"{type(e).__name__}: {e}",
                   bytes_dl=bytes_dl)
        finally:
            queued.release()

    clean_dir = out / "WGS_clean"
    out_bytes = {"n": sum(f.stat().st_size for f in clean_dir.iterdir()) if clean_dir.is_dir() else 0}

    def download(row):
        if stop.is_set():
            return
        if a.max_out_gb and out_bytes["n"] > a.max_out_gb * 1e9:
            # 去宿主产出攒够上限就停止领新任务，等下载到本地并清理后再续跑
            if not stop.is_set():
                stop.set()
                print(f"[run] WGS_clean at {out_bytes['n']/1e9:.1f} GB > {a.max_out_gb} GB; not taking new tasks",
                      flush=True)
            return
        src_guess = "s3" if a.source in ("s3", "s3first") or not row["urls"] else "ena"
        need = est_peak_bytes(row, src_guess, a.wgs_stop)
        budget.acquire(need)
        # 磁盘剩余空间低于 --min-free-gb 时暂停领新任务（缓冲里还有样本在算时才等，避免死锁）
        while not stop.is_set() and budget.used > need and \
                shutil.disk_usage(work).free < a.min_free_gb * 1e9:
            time.sleep(30)
        wd = work / row["run"]
        rm(wd)
        wd.mkdir(parents=True)
        timings = {}
        db.execute("UPDATE runs SET status='downloading', attempts=attempts+1 WHERE run=?", (row["run"],))
        try:
            files, source = fetch(row, wd, timings, a)
            bytes_dl = timings.get("download", {}).get("bytes", 0)
            with clock:
                counter["bytes"] += bytes_dl
        except Exception as e:
            finish(row, wd, need, timings, "failed", error=f"{type(e).__name__}: {e}")
            return
        queued.acquire()
        proc_pool.submit(process, row, wd, need, files, source, timings, bytes_dl)

    def heartbeat():
        # 每 --heartbeat 秒写一行状态，run.log 不会长时间不更新，方便定时检查
        last = (time.time(), 0, 0)
        while not stop.wait(a.heartbeat):
            st = dict(db.execute("SELECT status, count(*) FROM runs GROUP BY status"))
            with clock:
                now, b, n = time.time(), counter["bytes"], counter["ok"]
            dt = now - last[0]
            print(f"[hb {time.strftime('%m-%d %H:%M')}] {st} | buffer {budget.used/1e9:.0f}/{a.buffer_gb:g} GB"
                  f" free {shutil.disk_usage(work).free/1e9:.0f} GB | last {dt/60:.0f} min"
                  f" download {(b-last[1])/1e6/dt:.1f} MB/s done {n-last[2]}", flush=True)
            last = (now, b, n)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        with ThreadPoolExecutor(a.dl_workers) as dl_pool:
            list(dl_pool.map(download, todo))
        proc_pool.shutdown(wait=True)
        stop.set()
    except KeyboardInterrupt:
        stop.set()
        print("\n[run] interrupted; in-progress samples reset to pending on next start")
        proc_pool.shutdown(wait=False, cancel_futures=True)
        raise
    print(f"[run] done ok={counter['ok']} fail={counter['fail']}, elapsed {(time.time()-counter['t0'])/60:.1f} min")

# ---------------------------------------------------------------- stats

def step_clean16s(a):
    """对已去宿主、留在 OUT/WGS_clean 的 run 补做 16S（之前用 --wgs-stop host_filter 跑的）。
    结果并进 stats；默认不删 WGS_clean，加 --delete-clean 才删。"""
    out = Path(a.out)
    os.environ["PATH"] = f"{a.bin}{os.pathsep}{os.environ['PATH']}{os.pathsep}{a.s16_bin}"
    missing = [t for t in ("bbduk.sh", "java", "vsearch") if not shutil.which(t)]
    if missing:
        sys.exit(f"[clean16s] tools not found: {missing}")
    db = DB(out / "state.sqlite")
    clean = out / "WGS_clean"
    work = Path(a.work or out / "tmp")
    done = 0
    for row in db.rows("status='done' AND type='WGS'"):
        run = row["run"]
        if (out / "WGS16S" / f"{run}.s16.tsv").exists():
            continue
        fqs = [clean / f"{run}_1.fq.gz", clean / f"{run}_2.fq.gz"]
        if not fqs[1].exists():
            fqs = [clean / f"{run}.fq.gz"]
        if not fqs[0].exists():
            print(f"[clean16s] {run}: no files in WGS_clean, skipping")
            continue
        wd = work / f"c16_{run}"
        rm(wd)
        wd.mkdir(parents=True)
        timings = json.loads(row["timings"] or "{}")
        stats = json.loads(row["stats"] or "{}")
        try:
            run_s16(run, fqs, wd, out, timings, a, stats)
        except Exception as e:
            print(f"[clean16s] {run} failed: {type(e).__name__}: {str(e)[:300]}")
            rm(wd)
            continue
        rm(wd)
        db.update(run, timings=json.dumps(timings), stats=json.dumps(stats))
        if a.delete_clean:
            rm(*fqs)
        done += 1
        print(f"[clean16s] {run} done 16S reads={stats.get('s16_recruited')} "
              f"species={stats.get('n_species')} genus={stats.get('n_genus_only')}", flush=True)
    print(f"[clean16s] done {done}")


def step_stats(a):
    out = Path(a.out)
    db = DB(out / "state.sqlite")
    print("== status ==")
    for t, s, n in db.execute("SELECT type,status,count(*) FROM runs GROUP BY type,status ORDER BY type,status"):
        print(f"  {t:4s} {s:12s} {n}")
    lines = [["type", "n_done", "sum_gbases", "cpu_s_median", "cpu_s_mean", "cpu_s_per_gbase",
              "wall_s_median", "dl_MBps_per_stream", "out_bytes_per_run",
              "full_cpu_hours", "full_core_days", "full_out_GB"]]
    for t in ("16S", "WGS"):
        rows = db.rows("status='done' AND type=?", (t,))
        if not rows:
            continue
        cpus, walls, bases, outs, stage_cpu = [], [], 0, [], {}
        dl_b, dl_s = 0, 0.0
        for r in rows:
            tm = json.loads(r["timings"] or "{}")
            st = json.loads(r["stats"] or "{}")
            # 不计 download 的 curl CPU（很小，且与网络相关）；md5/fasterq-dump 计入
            c = sum(v["cpu"] for k, v in tm.items() if k != "download")
            cpus.append(c)
            walls.append(sum(v["wall"] for v in tm.values()))
            bases += r["bases"] or 0
            outs.append(st.get("out_bytes", 0))
            for k, v in tm.items():
                stage_cpu.setdefault(k, []).append(v["cpu"])
            d = tm.get("download", {})
            dl_b += d.get("bytes", 0)
            dl_s += d.get("wall", 0)
        per_gb = sum(cpus) / (bases / 1e9) if bases else 0
        full_h = per_gb * TOTAL[t]["bases"] / 1e9 / 3600
        full_out = statistics.mean(outs) * TOTAL[t]["runs"] / 1e9
        lines.append([t, len(rows), round(bases / 1e9, 2), round(statistics.median(cpus), 2),
                      round(statistics.mean(cpus), 2), round(per_gb, 1),
                      round(statistics.median(walls), 1), round(dl_b / 1e6 / dl_s, 2) if dl_s else "",
                      int(statistics.mean(outs)), round(full_h), round(full_h / 24, 1), round(full_out, 1)])
        print(f"\n== {t}: {len(rows)} finished samples, {bases/1e9:.2f} Gbases ==")
        print("  CPU seconds per stage (median / mean):")
        for k, v in stage_cpu.items():
            print(f"    {k:13s} {statistics.median(v):8.2f} / {statistics.mean(v):8.2f}")
        print(f"  median CPU per sample {statistics.median(cpus):.1f}s, {per_gb:.0f} CPU s per Gbase")
        print(f"  extrapolated to {TOTAL[t]['runs']} runs / {TOTAL[t]['bases']/1e12:.2f} Tbases: "
              f"≈ {full_h:,.0f} CPU-hours ≈ {full_h/24/32:.1f} days (32 cores), output ≈ {full_out:,.0f} GB")
        if t == "16S":
            modes = {}
            for r in rows:
                m = json.loads(r["stats"] or "{}").get("mode")
                modes[m] = modes.get(m, 0) + 1
            print(f"  mode counts: {modes}")
    fails = db.rows("status='failed'")
    if fails:
        print(f"\n== failed {len(fails)} (first 10) ==")
        for r in fails[:10]:
            print(f"  {r['run']} {r['type']} {r['platform']}: {(r['error'] or '')[:160]!r}")
    with open(out / "stats.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(lines)
    print(f"\n-> {out/'stats.tsv'}")


# ---------------------------------------------------------------- main

def add_s16_args(p):
    p.add_argument("--s16-bin", default=str(S16_BIN), help="dir with bbduk.sh/java, appended to PATH")
    p.add_argument("--homd-fasta", default=str(HOMD_FASTA))
    p.add_argument("--homd-tax", default=str(HOMD_TAX))
    p.add_argument("--bbduk-mem", default="4g", help="Java heap size for bbduk")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="build tasks from the catalog")
    p.add_argument("--out", required=True)
    p.add_argument("--catalog", default=str(CATALOG))
    p.add_argument("--type", choices=["16S", "WGS"], required=True)
    p.add_argument("--n", type=int, default=0, help="random sample of n (0 = all)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-bases", type=float, default=0, help="skip runs with more bases than this (for testing)")
    p.add_argument("--min-bases", type=float, default=0, help="skip runs with fewer bases than this (for testing large samples)")
    p.add_argument("--exclude-platforms", default="OXFORD_NANOPORE,NANOPORE,PACBIO_SMRT,PACBIO",
                   help="comma-separated; long-read platforms need a separate pipeline")
    p.add_argument("--allow-s3-only", action="store_true", help="keep runs without an ENA fastq link (fetched from S3)")
    p.add_argument("--runs", help="keep only these runs: text file with one accession per line, or TSV with run_accession/keep columns")

    p = sub.add_parser("run", help="run the pipeline")
    p.add_argument("--out", required=True)
    p.add_argument("--work", help="temp dir (default OUT/tmp; local SSD recommended)")
    p.add_argument("--bin", default=str(DEFAULT_BIN), help="tool dir, prepended to PATH")
    p.add_argument("--type", choices=["16S", "WGS"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--source", choices=["ena", "s3", "auto", "s3first"], default="auto")
    p.add_argument("--order-by-study", metavar="RUN_META_TSV",
                   help="process in study order (TSV with run_accession/study_accession columns)")
    p.add_argument("--ena-scheme", choices=["https", "ftp"], default="https")
    p.add_argument("--no-md5", dest="md5", action="store_false")
    p.add_argument("--dl-workers", type=int, default=8)
    p.add_argument("--proc-workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2, help="threads per compute task")
    p.add_argument("--io-workers", type=int, default=1,
                   help="concurrent disk-heavy steps such as fasterq-dump/deacon")
    p.add_argument("--buffer-gb", type=float, default=50)
    p.add_argument("--max-time", type=int, default=0, help="per-file download timeout in seconds (0 = none)")
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--skip-bases", type=float, default=0,
                   help="mark runs with more bases than this as skipped_large (0 = no skip)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--min-merge-rate", type=float, default=0.5)
    p.add_argument("--maxee", type=float, default=1.0)
    p.add_argument("--minlen", type=int, default=50)
    p.add_argument("--min-uniq", type=int, default=1, help="derep minimum abundance (1 = keep singletons)")
    p.add_argument("--deacon-index", help="deacon host index, e.g. panhuman-1.k31w15.idx")
    p.add_argument("--wgs-stop", choices=["host_filter", "sketch", "s16"], default="sketch",
                   help="where WGS stops: host_filter = host removal only, gzipped fastq kept in OUT/WGS_clean/; "
                        "s16 = after host removal extract 16S and align to HOMD, results in OUT/WGS16S/, all reads deleted")
    p.add_argument("--md5-retries", type=int, default=2, help="re-download attempts on md5 mismatch")
    p.add_argument("--min-free-gb", type=float, default=100,
                   help="pause taking new tasks when free disk is below this")
    p.add_argument("--heartbeat", type=int, default=600, help="seconds between status lines")
    add_s16_args(p)
    p.add_argument("--max-out-gb", type=float, default=0,
                   help="stop taking new tasks when WGS_clean exceeds this (0 = no limit); download and clean, then resume")
    p.add_argument("--max-study-gb", type=float, default=0,
                   help="mark a whole study skipped_study if its total bases (Gb) exceed this (0 = no skip)")

    p = sub.add_parser("clean16s", help="run 16S on host-filtered runs in OUT/WGS_clean")
    p.add_argument("--out", required=True)
    p.add_argument("--work", help="temp dir (default OUT/tmp)")
    p.add_argument("--bin", default=str(DEFAULT_BIN))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--delete-clean", action="store_true", help="delete fastq in WGS_clean afterwards")
    add_s16_args(p)

    p = sub.add_parser("stats", help="summarize and extrapolate")
    p.add_argument("--out", required=True)

    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # 经 tee 写日志时也能及时看到
    {"prepare": step_prepare, "run": step_run, "clean16s": step_clean16s,
     "stats": step_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
