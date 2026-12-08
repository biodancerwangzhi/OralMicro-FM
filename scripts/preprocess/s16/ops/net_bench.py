#!/usr/bin/env python3
"""Network benchmark for downloading oral microbiome raw data (Python stdlib + curl only).

Subcommands:
  select  sample test runs from data/external/catalog/oral_catalog.tsv, write data/netbench/test_runs.tsv
          (test_runs.tsv + this script can be copied to a cloud server; the catalog is not needed)
  run     measure speed on this machine, write data/netbench/results_{site}.tsv
  report  summarize all results_*.tsv and estimate full download time per option

Endpoints:
  ena_https  https://ftp.sra.ebi.ac.uk/...fastq.gz   (ENA, UK)
  ena_ftp    ftp://ftp.sra.ebi.ac.uk/...fastq.gz     (ENA, UK)
  ncbi_s3    https://sra-pub-run-odp.s3.amazonaws.com (NCBI SRA public mirror on AWS us-east-1, .sra format)
  aspera     ENA fasp protocol (needs ascp and --ascp-key; 16S whole files only)

Method:
  16S  multi mode: download several small files at concurrency c (many small samples)
  WGS  seg mode:   split one large file into p byte ranges downloaded in parallel (large samples)
  Each test runs at most --max-time seconds; throughput = actual bytes / wall time; content goes to /dev/null.

Examples:
  python3 scripts/preprocess/s16/ops/net_bench.py select
  python3 scripts/preprocess/s16/ops/net_bench.py run --site local
  python3 scripts/preprocess/s16/ops/net_bench.py run --site tencent_hk --endpoints ena_https,ncbi_s3
  python3 scripts/preprocess/s16/ops/net_bench.py report
"""
import argparse
import csv
import json
import os
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts").is_dir())
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paths import CATALOG as CATALOG_DIR, ARCHIVE  # noqa: E402
CATALOG = CATALOG_DIR / "oral_catalog.tsv"
ENDPOINTS = {
    "ena_https": lambda r: "https://" + r["ena_path"],
    "ena_ftp": lambda r: "ftp://" + r["ena_path"],
    "ncbi_s3": lambda r: f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{r['run']}/{r['run']}",
}
CURL_FMT = "%{size_download} %{time_connect} %{time_starttransfer} %{http_code}"
csv.field_size_limit(10**9)


def write_tsv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def head_size(url, timeout=30):
    """HEAD 请求取文件大小（FTP 也支持），失败返回 0。"""
    try:
        out = subprocess.run(["curl", "-sIL", "--max-time", str(timeout), url],
                             capture_output=True, text=True, timeout=timeout + 5).stdout
    except subprocess.TimeoutExpired:
        return 0
    sizes = [int(l.split(":", 1)[1]) for l in out.splitlines()
             if l.lower().startswith("content-length:") and l.split(":", 1)[1].strip().isdigit()]
    return sizes[-1] if sizes else 0


def curl_get(url, rng=None, max_time=60):
    """下载到 /dev/null，返回 (字节数, 连接耗时, 首字节耗时, 状态码)。超时也返回已下载字节。"""
    cmd = ["curl", "-sL", "-o", "/dev/null", "-w", CURL_FMT, "--max-time", str(max_time),
           "--connect-timeout", "20", "--retry", "0"]
    if rng:
        cmd += ["-r", f"{rng[0]}-{rng[1]}"]
    try:
        out = subprocess.run(cmd + [url], capture_output=True, text=True, timeout=max_time + 30).stdout
        b, tc, tt, code = out.split()
        return int(float(b)), float(tc), float(tt), code
    except (ValueError, subprocess.TimeoutExpired):
        return 0, 0.0, 0.0, "ERR"


# ---------------------------------------------------------------- select
def step_select(a):
    rand = random.Random(a.seed)
    pools = {"16S": [], "WGS": []}
    with open(CATALOG, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            t = {"AMPLICON": "16S", "WGS": "WGS"}.get(row["library_strategy"])
            if not t or row["is_human"] != "yes" or not row["fastq_ftp"] or not row["base_count"]:
                continue
            pools[t].append(row)
    out = []
    for t, n in (("16S", a.n16s), ("WGS", a.nwgs)):
        pool = pools[t]
        if t == "WGS":  # 选中等以上大小，保证每段下载能跑满 max-time
            pool = [r for r in pool if int(r["base_count"]) > 2e9]
        for row in rand.sample(pool, n):
            paths = row["fastq_ftp"].split(";")
            size = sum(head_size("https://" + p) for p in paths)
            out.append({"run": row["run_accession"], "type": t, "bases": row["base_count"],
                        "ena_path": paths[0], "ena_size": head_size("https://" + paths[0]),
                        "all_fastq_bytes": size,
                        "bytes_per_base": round(size / int(row["base_count"]), 4) if size else ""})
            print(t, out[-1]["run"], out[-1]["all_fastq_bytes"], out[-1]["bytes_per_base"])
    p = a.out / "test_runs.tsv"
    write_tsv(p, out, list(out[0]))
    # 供百度网盘"离线下载"手动测试的链接
    (a.out / "baidu_links.txt").write_text("\n".join("https://" + r["ena_path"] for r in out) + "\n")
    print("wrote", p, "and baidu_links.txt")


# ---------------------------------------------------------------- run
def size_for(ep, r, a):
    if ep.startswith("ena") and r.get("ena_size"):
        return int(r["ena_size"])
    return head_size(ENDPOINTS[ep](r))


def test_multi(ep, runs, conc, a):
    """并发 conc 下载多个 16S 文件（整文件，单个上限 max_bytes）。"""
    def one(r):
        return curl_get(ENDPOINTS[ep](r), (0, a.max_bytes - 1), a.max_time)
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(one, runs))
    return res, time.time() - t0


def test_seg(ep, r, parts, a):
    """把一个大文件的前 max_bytes 字节切 parts 段并行下载。"""
    size = size_for(ep, r, a)
    total = min(size, a.max_bytes) if size else a.max_bytes
    step = total // parts
    rngs = [(i * step, total - 1 if i == parts - 1 else (i + 1) * step - 1) for i in range(parts)]
    t0 = time.time()
    with ThreadPoolExecutor(parts) as ex:
        res = list(ex.map(lambda g: curl_get(ENDPOINTS[ep](r), g, a.max_time), rngs))
    return res, time.time() - t0


def ascp_get(r, a):
    """ascp 下载一个文件到临时目录，最多 max_time 秒（超时则统计已下载的部分），返回 (字节, 0, 0, 状态)。"""
    tmp = tempfile.mkdtemp(prefix="netbench_")
    src = "era-fasp@fasp.sra.ebi.ac.uk:" + r["ena_path"].replace("ftp.sra.ebi.ac.uk/", "")
    cmd = [a.ascp, "-QT", "-l", a.ascp_rate, "-P33001", "-i", a.ascp_key, src, tmp]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.max_time, stdin=subprocess.DEVNULL)
        code = "200" if p.returncode == 0 else "ERR"
    except subprocess.TimeoutExpired:
        code = "TIMEOUT"
    b = sum(f.stat().st_size for f in Path(tmp).iterdir() if f.is_file())
    shutil.rmtree(tmp, ignore_errors=True)
    return b, 0.0, 0.0, code


def test_aspera_multi(runs, conc, a):
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(lambda r: ascp_get(r, a), runs))
    return res, time.time() - t0


def test_aspera_one(r, a):
    t0 = time.time()
    res = [ascp_get(r, a)]
    return res, time.time() - t0


def step_run(a):
    runs = read_tsv(a.out / "test_runs.tsv")
    r16 = [r for r in runs if r["type"] == "16S"]
    rwgs = [r for r in runs if r["type"] == "WGS"]
    levels = [int(x) for x in a.parallel.split(",")]
    rows = []

    def record(ep, t, mode, p, res, dt, n):
        b = sum(x[0] for x in res)
        ok = sum(1 for x in res if x[3] in ("200", "206", "226", "350", "150") or x[0] > 0)
        tc = [x[1] for x in res if x[1] > 0]
        tt = [x[2] for x in res if x[2] > 0]
        row = {"site": a.site, "endpoint": ep, "type": t, "mode": mode, "parallel": p, "n_files": n,
               "ok": ok, "bytes": b, "seconds": round(dt, 2),
               "MBps": round(b / dt / 1e6, 3) if dt else 0,
               "connect_s": round(statistics.median(tc), 3) if tc else "",
               "ttfb_s": round(statistics.median(tt), 3) if tt else "",
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        rows.append(row)
        print(f"{ep:10s} {t:4s} {mode:5s} p={p:<3d} {row['MBps']:>8} MB/s  ok={ok}/{len(res)} "
              f"connect={row['connect_s']} ttfb={row['ttfb_s']}", flush=True)

    for ep in a.endpoints.split(","):
        if ep == "aspera":
            if not (a.ascp and Path(a.ascp).exists() and a.ascp_key and Path(a.ascp_key).exists()):
                print("aspera: skipped (ascp or --ascp-key not found)")
                continue
            for p in levels:  # 16S: 并发 p 个 ascp 进程; WGS: ascp 单进程本身多线程 UDP, 只测一次
                if r16:
                    res, dt = test_aspera_multi(r16, p, a)
                    record(ep, "16S", "multi", p, res, dt, len(r16))
            for r in rwgs:
                res, dt = test_aspera_one(r, a)
                record(ep, "WGS", "seg", 1, res, dt, 1)
            continue
        for p in levels:
            if r16:
                res, dt = test_multi(ep, r16, p, a)
                record(ep, "16S", "multi", p, res, dt, len(r16))
            for r in rwgs:
                res, dt = test_seg(ep, r, p, a)
                record(ep, "WGS", "seg", p, res, dt, 1)
    out = a.out / f"results_{a.site}.tsv"
    if out.exists():  # 同一机器分多次测不同端点时合并，覆盖本次重测的端点
        tested = {r["endpoint"] for r in rows}
        rows = [r for r in read_tsv(out) if r["endpoint"] not in tested] + rows
    write_tsv(out, rows, list(rows[0]))
    print("wrote", out)


# ---------------------------------------------------------------- report
# 全量数据量（人源口腔、有 fastq 的 run，见 1数据搜集探究.md），单位: 碱基
TOTAL_BASES = {"16S": 12.86e12, "WGS": 102.23e12}


def step_report(a):
    runs = read_tsv(a.out / "test_runs.tsv")
    bpb = {}
    for t in TOTAL_BASES:
        v = [float(r["bytes_per_base"]) for r in runs if r["type"] == t and r["bytes_per_base"]]
        bpb[t] = statistics.median(v) if v else 0.5
    total_bytes = {t: TOTAL_BASES[t] * bpb[t] for t in TOTAL_BASES}
    print("Estimated total fastq.gz size: " + ", ".join(f"{t} {b / 1e12:.1f} TB (bytes/base={bpb[t]:.3f})"
                                         for t, b in total_bytes.items()))
    rows = []
    for p in sorted(a.out.glob("results_*.tsv")):
        rows += read_tsv(p)
    manual = a.out / "manual_results.tsv"  # 百度网盘等手工测试: site endpoint type mode parallel MBps
    if manual.exists():
        rows += read_tsv(manual)
    best = {}
    for r in rows:
        k = (r["site"], r["endpoint"], r["type"])
        if float(r["MBps"]) > float(best.get(k, {"MBps": -1})["MBps"]):
            best[k] = r
    out = []
    for (site, ep, t), r in sorted(best.items()):
        mbps = float(r["MBps"])
        days = total_bytes[t] / (mbps * 1e6) / 86400 if mbps > 0 else float("inf")
        out.append({"site": site, "endpoint": ep, "type": t, "best_parallel": r["parallel"],
                    "MBps": mbps, "TB_total": round(total_bytes[t] / 1e12, 1),
                    "days_full_download": round(days, 1)})
    out.sort(key=lambda x: (x["type"], -x["MBps"]))
    print(f"{'site':12s} {'endpoint':10s} {'type':4s} {'p':>3s} {'MB/s':>8s} {'TB':>6s} {'days':>8s}")
    for x in out:
        print(f"{x['site']:12s} {x['endpoint']:10s} {x['type']:4s} {x['best_parallel']:>3s} "
              f"{x['MBps']:>8.2f} {x['TB_total']:>6} {x['days_full_download']:>8}")
    write_tsv(a.out / "report.tsv", out, list(out[0]) if out else ["site"])
    print("wrote", a.out / "report.tsv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "run", "report"])
    ap.add_argument("--out", type=Path, default=ARCHIVE / "netbench")
    ap.add_argument("--site", default="local", help="machine label, e.g. local / tencent_gz / tencent_hk / aws_use1")
    ap.add_argument("--endpoints", default="ena_https,ena_ftp,ncbi_s3,aspera")
    ap.add_argument("--parallel", default="1,4,8", help="list of concurrency/segment counts")
    ap.add_argument("--max-bytes", type=int, default=200_000_000, help="max bytes per file / per test")
    ap.add_argument("--max-time", type=int, default=60, help="max seconds per curl")
    conn = Path.home() / ".aspera" / "connect"
    ap.add_argument("--ascp", default=os.environ.get("ASCP", str(conn / "bin" / "ascp")), help="ascp path")
    ap.add_argument("--ascp-key", default=os.environ.get("ASPERA_KEY", str(conn / "etc" / "aspera_bypass_rsa.pem")),
                    help="ENA anonymous RSA private key (the ascli built-in bypass key)")
    ap.add_argument("--ascp-rate", default="300m", help="ascp target rate -l")
    ap.add_argument("--n16s", type=int, default=8)
    ap.add_argument("--nwgs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    {"select": step_select, "run": step_run, "report": step_report}[a.cmd](a)


if __name__ == "__main__":
    main()
