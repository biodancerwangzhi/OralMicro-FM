#!/usr/bin/env python3
"""Functional profiles (ground truth) for paired metagenomic runs: download, compute, delete as it goes; runs on Lightsail.

Per run: .sra from S3 -> fasterq-dump -> deacon host removal -> merge pairs into one fastq (--max-reads keeps the first N)
        -> MetaPhlAn 4.1 -> HUMAnN 3.9 (ChocoPhlAn; UniRef90 translated search can be skipped with --bypass-translated) -> keep only small result tables, delete the rest.
Files kept (<out>/<run>/): genefamilies.tsv.gz, pathabundance.tsv, pathcoverage.tsv, metaphlan_bugs_list.tsv, <run>.sylsp,
humann.log, meta.json (read counts, host fraction, time per step).
State comes only from status in <out>/<run>/meta.json: done is skipped, failed is retried next time (at most --attempts times).

usage:
  python3 func_pipeline.py --runs /data/func/runs.txt --out /data/func/out --work /work/func [--jobs 2] [--bypass-translated] [--max-reads 0] [--limit 3]
Stop: touch <out>/STOP (exits after the current sample).
"""
import argparse, gzip, json, os, queue, shutil, subprocess, threading, time
from pathlib import Path

S3_URL = "https://sra-pub-run-odp.s3.amazonaws.com/sra/{run}/{run}"
DB = Path(os.environ.get("FUNC_DB", "/mnt/data/oralfm/data/external/humann"))               # 换机器（如 CS）时用环境变量覆盖这四个路径
DEACON_IDX = os.environ.get("DEACON_IDX", "/data/idx/panhuman-1.k31w15.idx")
BIN_STREAM = os.environ.get("BIN_STREAM", "/home/biodancer/micromamba/root/envs/oralstream/bin")
BIN_BIO = os.environ.get("BIN_BIO", "/home/biodancer/micromamba/root/envs/biobakery/bin")
ENV = dict(os.environ, PATH=f"{BIN_BIO}:{BIN_STREAM}:{os.environ['PATH']}")


def sh(cmd, T, stage, **kw):
    t = time.time()
    r = subprocess.run(list(map(str, cmd)), env=ENV, stderr=subprocess.PIPE, text=True, **kw)
    T[stage] = round(T.get(stage, 0) + time.time() - t, 1)
    if r.returncode:
        raise RuntimeError(f"{stage}: exit {r.returncode}: {r.stderr[-800:]}")
    return r


def count_reads(p):
    return int(subprocess.run(["wc", "-l", str(p)], capture_output=True, text=True).stdout.split()[0]) // 4


def prepare(run, wd, od, a, T, M):
    """下载、转 fastq、去宿主、合并；返回给 HUMAnN 的单个 fastq。"""
    wd.mkdir(parents=True)
    sra = wd / f"{run}.sra"
    local = Path(a.sra_dir) / f"{run}.sra" if a.sra_dir else None
    if local and local.exists():                        # 已提前下好的 .sra（LAN 硬盘）：直接读，不删原文件
        sra = local; T["download"] = 0.0
    elif a.dl_conns > 1:                                # 单连接很慢的机器（CS）：aria2c 多连接分段下载
        sh(["aria2c", "-x", a.dl_conns, "-s", a.dl_conns, "-k", "1M", "-c", "-m", "10", "--retry-wait", "5",
            "--file-allocation=none", "--summary-interval=0", "-q", "-d", wd, "-o", sra.name, S3_URL.format(run=run)], T, "download")
    else:
        sh(["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30",
            "--speed-limit", "10240", "--speed-time", "120", "-o", sra, S3_URL.format(run=run)], T, "download")
    M["bytes_dl"] = sra.stat().st_size
    fq = wd / "fq"
    sh(["fasterq-dump", "--split-3", "-e", a.prep_threads, "-t", wd / "tmp", "-O", fq, sra], T, "fasterq_dump")
    if sra.parent == wd: sra.unlink()
    shutil.rmtree(wd / "tmp", ignore_errors=True)
    r1, r2, r0 = fq / f"{run}_1.fastq", fq / f"{run}_2.fastq", fq / f"{run}.fastq"
    if r1.exists() and r2.exists():
        r0.unlink(missing_ok=True); files = [r1, r2]
    else:
        files = [r0 if r0.exists() else r1]
    M["layout"] = "PAIRED" if len(files) == 2 else "SINGLE"
    outs = [wd / f"c_{i + 1}.fq" for i in range(len(files))]
    cmd = ["deacon", "filter", "-d", DEACON_IDX, *files, "-o", outs[0], "-s", wd / "deacon.json", "-t", a.prep_threads]
    if len(files) == 2:
        cmd += ["-O", outs[1]]
    sh(cmd, T, "host_filter")
    shutil.rmtree(fq)
    d = json.load(open(wd / "deacon.json"))
    M["deacon"] = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
    sk = wd / "sketch"                                  # 全部去宿主 reads 的 sylph sketch：以后可以换任何基因组库重新算物种谱
    sh(["sylph", "sketch", "-t", a.prep_threads, "-d", sk, "-S", run]
       + (["-1", outs[0], "-2", outs[1]] if len(outs) == 2 else ["-r", outs[0]]), T, "sketch")
    got = list(sk.glob("*.sylsp"))
    if not got:
        raise RuntimeError("sylph: no sketch")
    od.mkdir(parents=True, exist_ok=True)
    shutil.copy(got[0], od / f"{run}.sylsp"); shutil.rmtree(sk)
    cat = wd / f"{run}.fastq"
    per = a.max_reads // len(outs) if a.max_reads else 0   # 双端各取前一半，合起来不超过 max_reads
    with open(cat, "wb") as o:
        for i, f in enumerate(outs):                    # HUMAnN 不用配对信息：两端直接接在一起，read 名加 /1 /2
            cmd = f"head -n {per * 4} {f}" if per else f"cat {f}"
            cmd += f" | awk 'NR%4==1{{print $1\"/{i + 1}\"; next}} {{print}}'"
            subprocess.run(["bash", "-c", cmd], stdout=o, check=True)
            f.unlink()
    M["reads_after_host"] = int(M["deacon"].get("seqs_out", 0)) or None
    M["reads_to_humann"] = count_reads(cat)
    return cat


MPA_LOCK = threading.Lock()      # MetaPhlAn 的 bowtie2 索引常驻内存约 20 GB，30 GB 的机器上同一时刻只能跑一个
MPA_OPTS = ["--bowtie2db", DB / "metaphlan_vJun23", "--index", "mpa_vJun23_CHOCOPhlAnSGB_202403",
            "-t", "rel_ab_w_read_stats", "--offline"]


MERGED = {}                      # MetaPhlAn 库里“多个种合并成一个 SGB”的表（从 pkl 的 merged_taxon 导出），main 里读入


def to_rel_ab(src, dst):
    """把 rel_ab_w_read_stats 的物种谱改写成 MetaPhlAn 默认的 rel_ab 四列格式（clade、taxid、相对丰度、additional_species）。
    HUMAnN 3.9 的预筛只认 rel_ab 格式：直接给它带读数统计的表，它会把 coverage 列当成相对丰度（11-20 查出的错误）。"""
    with open(src) as i, open(dst, "w") as o:
        for l in i:
            if l.startswith("#clade_name"):
                o.write("#clade_name\tNCBI_tax_id\trelative_abundance\tadditional_species\n")
            elif l.startswith("#estimated_reads_mapped_to_known_clades"):
                continue
            elif l.startswith("#"):
                o.write(l)
            else:
                f = l.rstrip("\n").split("\t")
                o.write("\t".join([f[0], f[1], f[2], MERGED.get(f[0] + "\t" + f[1], "")]) + "\n")


def humann(run, cat, wd, od, a, T, M):
    hd = wd / "humann"
    tmp = hd / f"{run}_humann_temp"; tmp.mkdir(parents=True)
    stats = od / "metaphlan_bugs_list.tsv"              # MetaPhlAn 用全部 reads 算的物种谱（带读数统计），留作结果
    if stats.exists() and "rel_ab_w_read_stats" in open(stats).read(2000):
        M["metaphlan_reused"] = True                    # 以前算过的物种谱直接用，不重跑 MetaPhlAn
    elif a.require_mpa:                                 # 只复用已有物种谱的机器（CS）：缺谱就报错，不在这里跑 MetaPhlAn
        raise RuntimeError("no reusable MetaPhlAn profile (--require-mpa)")
    else:
        # MetaPhlAn 单独跑，加锁串行
        t0 = time.time()
        with MPA_LOCK:
            T["metaphlan_wait"] = round(time.time() - t0, 1)
            sh(["metaphlan", cat, *MPA_OPTS, "-o", wd / "mpa_stats.tsv", "--input_type", "fastq",
                "--bowtie2out", wd / "mpa_bowtie2.txt", "--nproc", a.threads], T, "metaphlan", stdout=subprocess.DEVNULL)
        (wd / "mpa_bowtie2.txt").unlink(missing_ok=True)
        shutil.copy(wd / "mpa_stats.tsv", stats)
    if a.mpa_only:                                      # 只算物种谱：HUMAnN 以后单独并行跑（那时直接复用这份物种谱）
        return
    bugs = tmp / f"{run}_metaphlan_bugs_list.tsv"       # 交给 HUMAnN 的是改写成 rel_ab 格式的同一份物种谱
    to_rel_ab(stats, bugs)
    M["bypass_translated"] = bool(a.bypass_translated)
    M["prescreen_fix"] = True
    sh(["humann", "--input", cat, "--output", hd, "--output-basename", run, "--threads", max(1, a.threads // a.jobs),
        "--nucleotide-database", DB / "chocophlan", "--protein-database", DB / "uniref",
        "--taxonomic-profile", bugs, *(["--bypass-translated-search"] if a.bypass_translated else []),
        "--o-log", hd / "humann.log"], T, "humann", stdout=subprocess.DEVNULL)
    shutil.copy(bugs, od / "metaphlan_rel_ab.tsv")      # HUMAnN 实际读到的那份
    with open(hd / f"{run}_genefamilies.tsv", "rb") as i, gzip.open(od / "genefamilies.tsv.gz", "wb", 6) as o:
        shutil.copyfileobj(i, o)
    shutil.copy(hd / f"{run}_pathabundance.tsv", od / "pathabundance.tsv")
    shutil.copy(hd / f"{run}_pathcoverage.tsv", od / "pathcoverage.tsv")
    shutil.copy(hd / "humann.log", od / "humann.log")
    for l in open(hd / "humann.log"):                   # 比对上的比例，日志里各一行
        for key, name in (("Unaligned reads after nucleotide alignment:", "unaligned_after_nuc_pct"),
                          ("Unaligned reads after translated alignment:", "unaligned_after_trans_pct")):
            if key in l:
                M[name] = float(l.split(key)[1].split("%")[0])
        if "Total species selected from prescreen:" in l:
            M["prescreen_species"] = int(l.split(":")[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prep-threads", type=int, default=2)
    ap.add_argument("--ahead", type=int, default=3, help="max samples prepared ahead waiting for HUMAnN")
    ap.add_argument("--max-reads", type=int, default=0, help="max reads per run fed to HUMAnN, 0 = no cap")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1, help="samples computed at once; the MetaPhlAn step is always serial (memory)")
    ap.add_argument("--bypass-translated", action="store_true", help="skip translated protein search (HUMAnN --bypass-translated-search)")
    ap.add_argument("--mpa-only", action="store_true", help="only download, host removal, sketch and MetaPhlAn, no HUMAnN; runs with a species profile are skipped")
    ap.add_argument("--require-mpa", action="store_true", help="only runs with metaphlan_bugs_list.tsv; reuse the species profile, never run MetaPhlAn")
    ap.add_argument("--merged", default=str(DB / "mpa_vJun23_merged_taxon.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--feeders", type=int, default=1, help="threads preparing in parallel (download, host removal)")
    ap.add_argument("--dl-conns", type=int, default=1, help=">1 uses aria2c multi-connection download of .sra (default single-connection curl)")
    ap.add_argument("--sra-dir", default="", help="dir with pre-downloaded <run>.sra; used directly if present (not downloaded or deleted), otherwise downloaded")
    a = ap.parse_args()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    MERGED.update(json.load(open(a.merged)))
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

    def meta(run):
        p = out / run / "meta.json"
        return json.load(open(p)) if p.exists() else {}

    def save(run, M):
        (out / run).mkdir(exist_ok=True)
        json.dump(M, open(out / run / "meta.json", "w"), indent=1)

    def fixed(run):                                      # 11-20 预筛修正之后的记录才算数；之前的 done 要重算 HUMAnN
        m = meta(run)
        return m if m.get("prescreen_fix") or m.get("fix_attempt") else {}

    todo = [r for r in (l.strip() for l in open(a.runs)) if r
            and fixed(r).get("status") != "done" and fixed(r).get("attempts", 0) < a.attempts]
    if a.mpa_only:
        todo = [r for r in (l.strip() for l in open(a.runs)) if r and not (out / r / "metaphlan_bugs_list.tsv").exists()]
    elif a.require_mpa:
        todo = [r for r in todo if (out / r / "metaphlan_bugs_list.tsv").exists()]
        bad = sorted({meta(r).get("max_reads") for r in todo} - {a.max_reads})
        if bad:                                          # 物种谱和 HUMAnN 的 reads 截断要一致
            print(f"WARNING: some profiles were made with max_reads={bad}, now --max-reads={a.max_reads}", flush=True)
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} runs to do", flush=True)
    ready = queue.Queue(maxsize=a.ahead)

    pending, plock, left = list(todo), threading.Lock(), [a.feeders]

    def feeder():
        while True:
            with plock:
                run = pending.pop(0) if pending and not (out / "STOP").exists() else None
                if run is None:
                    left[0] -= 1
                    last = left[0] == 0
            if run is None:
                if last:                                # 最后一个准备线程结束时才放结束标记（锁外放，队列满时不卡别的线程）
                    ready.put(None)
                return
            M = dict(run=run, attempts=fixed(run).get("attempts", 0) + 1, max_reads=a.max_reads, timings={}, fix_attempt=True,
                     mpa_max_reads=meta(run).get("max_reads"))
            try:
                cat = prepare(run, work / run, out / run, a, M["timings"], M)
                ready.put((run, cat, M))
            except Exception as e:
                M.update(status="failed", error=str(e)[-1000:]); save(run, M)
                shutil.rmtree(work / run, ignore_errors=True)
                print(f"{run} prepare FAILED {str(e)[-200:]}", flush=True)

    for _ in range(a.feeders):                          # 多个准备线程并行下载+去宿主（核多的机器上 HUMAnN 不再等准备）
        threading.Thread(target=feeder, daemon=True).start()
    n, nlock = [0], threading.Lock()

    def worker():
        while (item := ready.get()) is not None:
            run, cat, M = item
            od = out / run; od.mkdir(exist_ok=True)
            try:
                if M["reads_to_humann"] < 1000:
                    raise RuntimeError(f"only {M['reads_to_humann']} reads after host removal")
                humann(run, cat, work / run, od, a, M["timings"], M)
                M["status"] = "done"
                if a.mpa_only:
                    M.update(status="mpa_done", attempts=0)
            except Exception as e:
                M.update(status="failed", error=str(e)[-1000:])
            M["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save(run, M)
            shutil.rmtree(work / run, ignore_errors=True)
            with nlock:
                n[0] += 1
                print(f"[{n[0]}/{len(todo)}] {run} {M['status']} reads {M.get('reads_to_humann')} "
                      f"species {M.get('prescreen_species')} unal {M.get('unaligned_after_nuc_pct', 0):.0f}% "
                      f"metaphlan {M['timings'].get('metaphlan', 0) / 60:.1f} humann {M['timings'].get('humann', 0) / 60:.1f} min  "
                      f"{M.get('error', '')[-200:]}", flush=True)
        ready.put(None)                                 # 把结束标记传给下一个 worker

    ws = [threading.Thread(target=worker) for _ in range(a.jobs)]
    for w in ws:
        w.start()
    for w in ws:
        w.join()
    print("ALL_DONE" if not (out / "STOP").exists() else "STOPPED", flush=True)


if __name__ == "__main__":
    main()
