"""MAPseq output + zOTU counts of the bench runs -> tax_long.tsv (run, pipeline, lineage, count), the layout build_mgnify_feat.py reads.
The lineage is what MAPseq prints after its own confidence cutoffs (the #cutoff line of the SILVA taxonomy file), as in MGnify pipeline 5.0.
zOTUs without a hit become Root (unclassified). `pipeline` is set to 5.0 only because the reader wants a number; this is our re-annotation."""
import gzip, collections
lin = {}
for line in open("full.mseq"):
    if line[0] == "#": continue
    p = line.rstrip("\n").split("\t")
    names = [p[i] for i in range(13, len(p), 3)]
    while names and names[-1].split("__")[-1] == "": names.pop()   # drop empty deepest ranks, keep empty middle ones (k__)
    lin[p[0]] = ";".join(names) if names else "Root"
agg = collections.Counter(); nohit = tot = 0
with gzip.open("bench_zotu_counts.tsv.gz", "rt") as f:
    f.readline()
    for line in f:
        r, st, z, n = line.split("\t"); n = int(n); tot += n
        l = lin.get(z)
        if l is None: l = "Root"; nohit += n
        agg[(r, l)] += n
with open("tax_long.tsv", "w") as o:
    o.write("run\tpipeline\tlineage\tcount\n")
    for (r, l), n in sorted(agg.items()): o.write(f"{r}\t5.0\t{l}\t{n}\n")
print(f"zotus with hit {len(lin)}; reads {tot}; reads on zotus without hit {nohit/tot:.4f}; rows {len(agg)}")
