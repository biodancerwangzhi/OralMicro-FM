#!/usr/bin/env python3
"""Local: pull finished derep results from the server batch by batch (through the FlClash proxy).

Each batch: ssh runs export_batch.sh on the server to export and split -> 12 parallel rsync pull the parts
-> concatenate, check md5 -> delete local and server parts. When fewer new runs than a batch are finished,
wait (--wait) or exit. If download is too slow or ssh fails repeatedly, test speeds and switch nodes in
FlClash (external controller 9090, proxy group LDC).

Usage: nohup python3 scripts/preprocess/s16/ops/pull_batches.py > data/server/pull_batches.log 2>&1 &
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROXY_CMD = "nc -X connect -x 127.0.0.1:7890 %h %p"
SSH = ["ssh", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30",
       "-o", f"ProxyCommand={PROXY_CMD}"]
API = "http://127.0.0.1:9090"
GROUP = "LDC"
REMOTE = "sudo -u biodancer -H bash -c"
FAIL = {"max": 5, "n": 0, "last": 0.0}  # 连续 max 次 ssh 连不上就测速换节点（两次换节点至少隔 10 分钟）


def log(*x):
    print(time.strftime("%m-%d %H:%M:%S"), *x, flush=True)


def conn_failed():
    """记一次 ssh 连接失败；连续失败够次数时测速换节点。"""
    FAIL["n"] += 1
    if FAIL["n"] < FAIL["max"] or time.time() - FAIL["last"] < 600:
        return
    log(f"ssh failed {FAIL['n']} times in a row; testing and switching node")
    try:
        n, s = best_node(current_node())
        log(f"Using {n} ({s:.2f} MB/s)")
        reset_conns()
    except Exception as e:
        log(f"Node switch failed: {e}")
    FAIL["n"], FAIL["last"] = 0, time.time()


def remote(cmd, timeout=300):
    """以 biodancer 身份在服务器执行，返回 stdout（失败返回 None）。"""
    try:
        r = subprocess.run(SSH + ["oralfm", f"{REMOTE} {shq('cd ~ && ' + cmd)}"],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        conn_failed()
        return None
    if r.returncode == 255:  # ssh 自身的错误（连不上、握手超时），不是远端命令失败
        conn_failed()
        return None
    FAIL["n"] = 0
    return r.stdout if r.returncode == 0 else None


def status(b):
    """服务器上该批的状态；ssh 连不上时返回 None（调用方重试）。"""
    out = remote(f"cat /data/export/{b}.status 2>/dev/null || echo NONE", timeout=60)
    return out.strip() if out else None


def shq(s):
    return "'" + s.replace("'", "'\\''") + "'"

# ---------------------------------------------------------------- FlClash 节点


def api(path, method="GET", data=None):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        body = r.read()
        return json.loads(body) if body else None


def node_path(n):
    return "/proxies/" + urllib.parse.quote(n, safe="")


def current_node():
    return api(node_path(GROUP))["now"]


def select(n):
    api(node_path(GROUP), "PUT", {"name": n})


def stream_speed(secs=12, n=2):
    """经代理开 n 条 ssh 流从服务器读随机数据，返回 MB/s。"""
    ps = [subprocess.Popen(SSH + ["oralfm", "head -c 2000000000 /dev/urandom"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) for _ in range(n)]
    tot = [0] * n

    def rd(i):
        while True:
            b = ps[i].stdout.read(65536)
            if not b:
                break
            tot[i] += len(b)
    for i in range(n):
        threading.Thread(target=rd, args=(i,), daemon=True).start()
    time.sleep(4)
    a, t0 = sum(tot), time.time()
    time.sleep(secs)
    b, dt = sum(tot), time.time() - t0
    for p in ps:
        p.kill()
    return (b - a) / dt / 1e6


def best_node(cur):
    """延迟测试筛出可用节点，取前 8 个加当前节点实测吞吐，返回 (节点, MB/s)。"""
    allp = api("/proxies")["proxies"]
    names = allp[GROUP]["all"]

    def delay(n):
        try:
            q = "/delay?timeout=5000&url=" + urllib.parse.quote("https://www.gstatic.com/generate_204")
            return n, api(node_path(n) + q).get("delay")
        except Exception:
            return n, None
    with ThreadPoolExecutor(16) as ex:
        ok = sorted((d, n) for n, d in ex.map(delay, names) if d)
    cand = [cur] + [n for _, n in ok if n != cur][:8]
    res = []
    for n in cand:
        try:
            select(n)
            s = stream_speed()
        except Exception:
            s = 0
        log(f"  node {s:6.2f} MB/s  {n}")
        res.append((s, n))
    s, n = max(res)
    select(n)
    return n, s


def reset_conns():
    """切换节点后关闭旧连接，让 rsync 立即重连到新节点。"""
    try:
        api("/connections", "DELETE")
    except Exception:
        pass

# ---------------------------------------------------------------- 拉取一批


def dir_bytes(d):
    return sum(f.stat().st_size for f in d.iterdir() if f.is_file())


def rsync_one(src, dst, stop):
    for i in range(30):
        if stop.is_set():
            return False
        r = subprocess.run(["rsync", "-a", "--partial", "--timeout=120",
                            "-e", " ".join(SSH[:-1] + [shq(SSH[-1])]), f"oralfm:{src}", f"{dst}/"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            log("ok", Path(src).name)
            return True
        log(f"retry {i + 1} {Path(src).name}: {r.stderr.strip()[-120:]}")
        time.sleep(10)
    log("FAILED", Path(src).name)
    return False


def pull(b, rdir, ldir, a):
    ls = remote(f"ls {rdir}")
    if not ls:
        raise RuntimeError(f"Cannot list {rdir}")
    files = ls.split()
    ldir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(rsync_one, f"{rdir}/{f}", ldir, stop) for f in files]
        last_b, last_t, last_switch = dir_bytes(ldir), time.time(), 0.0
        while not all(f.done() for f in futs):
            time.sleep(30)
            now, cur_b = time.time(), dir_bytes(ldir)
            if now - last_t < a.check_secs:
                continue
            mbps = (cur_b - last_b) / (now - last_t) / 1e6
            log(f"{b}: {cur_b / 1e9:.2f} GB, {mbps:.2f} MB/s, node {current_node()}")
            if mbps < a.min_mbps and now - last_switch > 600:
                log(f"Speed {mbps:.2f} < {a.min_mbps} MB/s; testing and switching node")
                n, s = best_node(current_node())
                log(f"Using {n} ({s:.2f} MB/s)")
                reset_conns()
                last_switch = time.time()
            last_b, last_t = dir_bytes(ldir), time.time()
        if not all(f.result() for f in futs):
            raise RuntimeError("Some parts failed to pull; rerun the script to resume")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def assemble(b, ldir, outdir):
    out = outdir / f"{b}.zip"
    tmp = outdir / f"{b}.zip.tmp"
    parts = sorted(ldir.glob(f"{b}.zip.part??"))
    log(f"{b}: concatenating {len(parts)} parts")
    with open(tmp, "wb") as fo:
        for p in parts:
            with open(p, "rb") as fi:
                shutil.copyfileobj(fi, fo, 16 << 20)
    want = (ldir / f"{b}.zip.md5").read_text().split()[0]
    got = md5(tmp)
    if want != got:
        raise RuntimeError(f"{b} md5 mismatch want={want} got={got} (parts kept; delete .tmp and rerun)")
    tmp.replace(out)
    shutil.copy(ldir / f"{b}.zip.runs.tsv", outdir / f"{b}.zip.runs.tsv")
    shutil.rmtree(ldir)
    log(f"{b}: DONE md5 ok {got} {out.stat().st_size / 1e9:.2f} GB")

# ---------------------------------------------------------------- 主循环


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/mnt/e/OralMicro-FM/data/server")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--start", type=int, default=2, help="first batch (b01) already present; start from b02")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--min-mbps", type=float, default=3.0, help="switch node below this speed")
    p.add_argument("--check-secs", type=int, default=180)
    p.add_argument("--min-free-gb", type=float, default=60)
    p.add_argument("--wait", type=int, default=0, help="seconds to wait before retrying when less than a batch (0 = exit)")
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--fail-switch", type=int, default=5, help="switch node after this many consecutive ssh failures")
    a = p.parse_args()
    FAIL["max"] = a.fail_switch
    outdir = Path(a.out)
    nn, done = a.start, 0
    while True:
        b = f"derep_b{nn:02d}"
        if (outdir / f"{b}.zip").exists():
            nn += 1
            continue
        free = shutil.disk_usage(outdir).free / 1e9
        if free < a.min_free_gb:
            log(f"Only {free:.0f} GB free locally (< {a.min_free_gb}); stopping")
            return 2
        st = status(b)
        if st not in ("READY", "RUNNING"):
            log(f"{b}: server export started (runs {(nn - 1) * a.n + 1}-{nn * a.n})")
            # 在服务器后台运行，ssh 断开也不影响导出
            remote(f"setsid nohup bash OralMicro-FM/scripts/preprocess/s16/ops/export_batch.sh {nn:02d} {a.n} "
                   f"> /dev/null 2>&1 < /dev/null &", timeout=60)
            time.sleep(30)
            st = status(b)
        while st == "RUNNING" or st is None:
            time.sleep(60)
            st = status(b)
        log(f"{b}: server status {st}")
        if st == "SKIP":
            if not a.wait:
                log(f"{b}: fewer than {a.n} newly finished runs; not downloading this time")
                return 0
            log(f"{b}: less than one batch; checking again in {a.wait}s")
            time.sleep(a.wait)
            continue
        if st != "READY":
            log(f"{b}: server export failed (status={st or 'none'}); see /data/export/{b}.log")
            return 1
        rdir = f"/data/export/parts_{b}"
        pull(b, rdir, outdir / f"{b}_parts", a)
        assemble(b, outdir / f"{b}_parts", outdir)
        # 本地校验通过后删除服务器分块；runs.tsv 留在服务器，供下一批排除
        remote(f"rm -rf {rdir} && echo PULLED > /data/export/{b}.status")
        done += 1
        if a.max_batches and done >= a.max_batches:
            return 0
        nn += 1


if __name__ == "__main__":
    raise SystemExit(main())
