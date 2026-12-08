"""11-18：把 63 个新 run 的嵌入追加到 bench/emb 末尾（行号与 data/feat/runs.txt 对齐，37,344 → 37,407）。
fm_gs_selected_* / fm_gs_untrained_mean 原来是指向 runs_paper/f03/emb 的链接，f03 换成 hybrid 后指错了；
改成实文件，内容取种级存档 runs_paper/f03_species_1112/emb（已核对和种级选定格重算一致）。原文件备份在 bench/emb_bak_1118/。"""
import os, shutil, numpy as np
H = os.path.expanduser("~/OralMicro-FM"); E = f"{H}/bench/emb"; S = "/tmp/bench63/emb"; BK = f"{H}/bench/emb_bak_1118"
SP = f"{H}/runs_paper/f03_species_1112/emb"
os.makedirs(BK, exist_ok=True)
N0, N = 37344, len([l for l in open(f"{H}/data/preprocess/bench/feat/runs.txt") if l.strip()])
assert N == N0 + 63
plain = ["fm_hyb_sel_mean", "fm_hyb_sel_cls", "fm_hyb_untrained_mean", "fm_hyb_lr25m30_mean", "fm_hyb_lr25m30_cls",
         "mgm_base_mean", "mgm_base_last"] + [f"mgm2_{s}_base_{p}" for s in ("small", "medium", "large", "xlarge") for p in ("cls", "mean_pool")] \
        + [f"wp{s}_base_{p}" for s in ("6m", "45m", "170m") for p in ("mean", "last")]
src = {k: f"{E}/{k}.npy" for k in plain}
src.update({"fm_gs_selected_mean": f"{SP}/f03_selected_mean.npy", "fm_gs_selected_cls": f"{SP}/f03_selected_cls.npy",
            "fm_gs_untrained_mean": f"{SP}/f03_untrained_mean.npy"})
new_of = {k: k for k in src}; new_of["fm_gs_untrained_mean"] = "fm_gs_untrained_sp_mean"
for k, p in src.items():
    dst = f"{E}/{k}.npy"
    if os.path.islink(dst):
        open(f"{BK}/{k}.symlink.txt", "w").write(os.readlink(dst) + "\n"); os.remove(dst)
    elif not os.path.exists(f"{BK}/{k}.npy"):
        shutil.copy2(dst, f"{BK}/{k}.npy")
    old = np.load(p); assert old.shape[0] == N0, (k, old.shape)
    add = np.load(f"{S}/{new_of[k]}.npy")[20:]; assert add.shape == (63, old.shape[1]) and np.isfinite(add).all()
    np.save(dst + ".tmp.npy", np.vstack([old, add]).astype(old.dtype)); os.replace(dst + ".tmp.npy", dst)
    print(f"{k:28s} {old.shape} -> {N} rows  (from {os.path.relpath(p, H)})")
