"""Model weights: find them in the local cache, otherwise download from Zenodo and check md5.

Cache: $ORALFM_CACHE, else the OS user cache (~/.cache/oralmicro-fm on Linux).
Layout: <cache>/models/<name>/{best.pt, vocab.tsv, resolvable.tsv, MD5SUMS}
"""
import hashlib, os, shutil
from pathlib import Path

import pooch

# One entry per released model. url / md5 are filled in when the Zenodo record is published.
MODELS = {
    "oralmicro_fm-v1": {
        "url": "https://zenodo.org/records/24944059/files/model_oralmicro_fm.tar.gz?download=1",
        "md5": "faf501de2f6b8f009c58d36397479389",
        "files": {                # md5 of the extracted files (from models/oralmicro_fm/MD5SUMS)
            "best.pt": "4af196a02451236c17ba72173ec4c11b",
            "vocab.tsv": "2760c732ffad0eeb3030b6c8312bc950",
            "resolvable.tsv": "f2843b583d416bf24b712217bd3803a8",
        },
        # where each file sits inside the release tar / the project's models/oralmicro_fm dir
        "src": {"best.pt": "best.pt", "vocab.tsv": "corpus_vocab/vocab.tsv",
                "resolvable.tsv": "corpus_vocab/resolvable.tsv"},
    },
}
DEFAULT = "oralmicro_fm-v1"


def cache_dir():
    d = os.environ.get("ORALFM_CACHE")
    return Path(d).expanduser() if d else Path(pooch.os_cache("oralmicro-fm"))


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _check(d, spec):
    bad = [f for f, h in spec["files"].items() if not (d / f).exists() or _md5(d / f) != h]
    return bad


def _install(src_dir, d, spec):
    """Copy the files of a model directory (release layout) into the cache dir d and verify them."""
    tmp = d.with_name(d.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f, rel in spec["src"].items():
        shutil.copyfile(Path(src_dir) / rel, tmp / f)
    bad = _check(tmp, spec)
    if bad:
        shutil.rmtree(tmp)
        raise RuntimeError(f"md5 mismatch for {bad} from {src_dir}")
    (tmp / "MD5SUMS").write_text("".join(f"{h}  {f}\n" for f, h in spec["files"].items()))
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)


def model_path(name=DEFAULT, source=None, verify=False):
    """Directory of a cached model; fetches it first if missing.

    source: a local model directory (e.g. <project>/models/oralmicro_fm) to copy from instead of Zenodo.
    $ORALFM_MODEL_SRC sets the same thing. verify=True re-checks md5 of an existing cache entry.
    """
    if name not in MODELS:
        raise KeyError(f"unknown model {name}; known: {', '.join(MODELS)}")
    spec = MODELS[name]
    d = cache_dir() / "models" / name
    if (d / "MD5SUMS").exists() and not (verify and _check(d, spec)):
        return d
    source = source or os.environ.get("ORALFM_MODEL_SRC")
    if source:
        _install(Path(source).expanduser(), d, spec)
        return d
    if not spec["url"]:
        raise RuntimeError(f"{name} is not on Zenodo yet; pass source=<model dir> or set ORALFM_MODEL_SRC")
    try:
        import tqdm  # noqa: F401
        pb = True
    except ImportError:
        pb = False
    files = pooch.retrieve(spec["url"], known_hash=f"md5:{spec['md5']}", path=cache_dir() / "downloads",
                           fname=f"{name}.tar.gz", processor=pooch.Untar(), progressbar=pb)
    root = Path(os.path.commonpath(files))
    root = next((p for p in [root, *root.parents] if (p / spec["src"]["best.pt"]).exists()), root)
    _install(root, d, spec)
    return d
