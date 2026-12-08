#!/usr/bin/env python3
"""Turn a server state.sqlite snapshot into a local state, so s02_build_tables.py can tell which studies are ready.

Runs with status=done on the server whose *.derep.fa.gz is not yet in the local derep dir (batch not pulled yet)
are set back to pending. So only studies with all runs present locally are treated as ready by build_tables.

Usage:
  python scripts/preprocess/s16/ops/local_state.py --snapshot /tmp/state_snap.sqlite --out /mnt/data/oralfm/w16
  (result written to OUT/state.sqlite; derep dir defaults to OUT/16S)
"""
import argparse
import shutil
import sqlite3
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", required=True, help="consistent snapshot of the server state.sqlite (from sqlite backup)")
    ap.add_argument("--out", required=True, help="local OUT dir in stream_pipeline layout")
    ap.add_argument("--derep-dir", help="default OUT/16S")
    a = ap.parse_args()

    out = Path(a.out)
    derep = Path(a.derep_dir) if a.derep_dir else out / "16S"
    have = {p.name[:-len(".derep.fa.gz")] for p in derep.glob("*.derep.fa.gz")}

    tmp = out / "state.sqlite.tmp"
    shutil.copyfile(a.snapshot, tmp)
    con = sqlite3.connect(tmp)
    done = [r[0] for r in con.execute("SELECT run FROM runs WHERE type='16S' AND status='done'")]
    missing = [r for r in done if r not in have]
    con.executemany("UPDATE runs SET status='pending' WHERE run=?", [(r,) for r in missing])
    con.commit()
    con.close()
    tmp.replace(out / "state.sqlite")
    print(f"local derep {len(have)}, server done {len(done)}, missing locally -> pending {len(missing)}, "
          f"extra locally (not done on server) {len(have - set(done))}")


if __name__ == "__main__":
    main()
