"""zOTU counts and sequences of the bench runs (data/preprocess/bench/tasks/all_runs.txt): query for the native-input annotation."""
import gzip, os
runs = set(open(os.path.expanduser("~/OralMicro-FM/data/preprocess/bench/tasks/all_runs.txt")).read().split())
keep, n = set(), 0
with gzip.open("/home/biodancer/OralMicro-FM/data/preprocess/tables_16s/zotu_counts.tsv.gz", "rt") as f, gzip.open("bench_zotu_counts.tsv.gz", "wt") as o:
    o.write(f.readline())
    for line in f:
        r = line.split("\t", 1)[0]
        if r in runs:
            o.write(line); keep.add(line.split("\t")[2]); n += 1
m = 0
with gzip.open("/home/biodancer/OralMicro-FM/data/preprocess/tables_16s/zotus.fa.gz", "rt") as f, open("bench_zotus.fa", "w") as o:
    w = False
    for line in f:
        if line[0] == ">":
            w = line[1:].split()[0] in keep; m += w
        if w: o.write(line)
print(f"runs {len(runs)} rows {n} zotus {len(keep)} written {m}")
