"""time_key、train_stats、count_matrix、knn_scores：从 scripts/c_model_pretraining/t01_temporal.py（已归档） 原样拷出（那个文件
自带旧版 data / model，不能和 scripts/model 同时 import），算法没有改。"""
import re
import numpy as np, pandas as pd
from scipy import sparse

SITE_WORDS = re.compile(r"cheek|tooth|tongue|saliva|plaque|mucosa|gingiv|palate|left|right|upper|lower|site",
                        re.I)


def time_key(tp, date):
    """Best-effort order inside one subject: date, then a number in the raw label, then the label."""
    d = pd.to_datetime(date, errors="coerce") if isinstance(date, str) else pd.NaT
    if pd.notna(d):
        return (0, d.value, "")
    s = str(tp).strip().lower() if isinstance(tp, str) else ""
    if re.fullmatch(r"(base|baseline|bsl|before|befor|pre|h|o|a|t0|0)", s):
        return (1, -1.0, s)
    if re.fullmatch(r"(after|post|b)", s):
        return (1, 1e9, s)
    n = re.search(r"\d+(\.\d+)?", s)
    if n:
        v = float(n.group())
        v *= 30 if re.search(r"m(onth)?", s) and "min" not in s else 1
        return (1, v, s)
    return (2, 0.0, s)


def train_stats(C, rows):
    """Presence matrix of pretraining-train runs -> prevalence and P(j | i) co-occurrence."""
    n = np.diff(C.offsets)[rows]
    idx = np.concatenate([np.arange(C.offsets[r], C.offsets[r + 1]) for r in rows])
    P = sparse.csr_matrix((np.ones(len(idx), np.float32), (np.repeat(np.arange(len(rows)), n), C.tok[idx])),
                          shape=(len(rows), C.V))
    P.data[:] = 1.0
    df = np.asarray(P.sum(0)).ravel()
    co = (P.T @ P).toarray()                                 # V x V counts, V ~ 1.1k
    cond = co / np.maximum(df[:, None], 1)                   # row i: P(j | i)
    return df / len(rows), cond


def count_matrix(C, rows):
    """Dense run x vocab count matrix (float32) of corpus rows."""
    n = np.diff(C.offsets)[rows]
    idx = np.concatenate([np.arange(C.offsets[r], C.offsets[r + 1]) for r in rows])
    X = np.zeros((len(rows), C.V), np.float32)
    np.add.at(X, (np.repeat(np.arange(len(rows)), n), C.tok[idx]), C.cnt[idx].astype(np.float32))
    return X


def knn_scores(C, a_rows, pool, ks=(20, 100), chunk=256):
    """Nearest pretraining-train runs of each A run (cosine on Hellinger or on presence);
    score of taxon j = similarity-weighted share of the k neighbours that contain j."""
    Xp = count_matrix(C, pool)
    Pp = (Xp > 0).astype(np.float32)
    feats = {"hell": np.sqrt(Xp / np.maximum(Xp.sum(1, keepdims=True), 1)), "pres": Pp.copy()}
    for v in feats.values():
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    del Xp
    Xa = count_matrix(C, a_rows)
    qa = {"hell": np.sqrt(Xa / np.maximum(Xa.sum(1, keepdims=True), 1)), "pres": (Xa > 0).astype(np.float32)}
    out = {}
    for sim, F in feats.items():
        Q = qa[sim] / np.maximum(np.linalg.norm(qa[sim], axis=1, keepdims=True), 1e-12)
        for k in ks:
            S = np.zeros((len(a_rows), C.V), np.float32)
            for s in range(0, len(a_rows), chunk):
                sm = Q[s:s + chunk] @ F.T                   # [chunk, n_pool]
                nn = np.argpartition(-sm, k, axis=1)[:, :k]
                w = np.take_along_axis(sm, nn, 1)
                w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
                S[s:s + chunk] = np.einsum("ik,ikv->iv", w, Pp[nn])
            out[f"knn_{sim}{k}"] = {int(r): S[i] for i, r in enumerate(a_rows)}
    return out


