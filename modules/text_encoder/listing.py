"""modules/text_encoder/listing.py - which model files this node can offer as the text encoder, found by what the file is (its GGUF header), not by its name.
Looked through: the Ollama store under "models" (manifests/ and blobs/, named as Ollama names them, "ollama/<name>"), and every GGUF under text_models and image_models (following symlinks, case-insensitive .gguf).
A file fits when its header says the architecture and sizes the encoder needs (settings text_encoder.fits: architecture, hidden size, and at least the deepest layer read).
Community builds, quantisations and name add-ons (MTP, abliterated, ...) do not matter; only the header does.
The owner decides past that: text_encoder.accept names files offered whatever their header says; text_encoder.offer "all" offers every GGUF found, each marked with what is known of its fit.
Used by the node (listing) and by the encoder service (a name back to its file). Standard library only."""
import os, re, json
from functools import lru_cache
from pathlib import Path

def _ollama(models: Path) -> list:
    """(name, blob path) of every model in an Ollama store: manifests/<host>/<namespace>/<repo>/<tag>, named as Ollama shows it."""
    out, mdir = [], models / "manifests"
    for mp in sorted(p for p in mdir.rglob("*") if p.is_file()) if mdir.exists() else []:
        parts = mp.relative_to(mdir).parts
        try:
            layer = next(l for l in json.loads(mp.read_text()).get("layers", []) if l.get("mediaType") == "application/vnd.ollama.image.model")
        except (ValueError, StopIteration, OSError):
            continue
        blob = models / "blobs" / layer["digest"].replace(":", "-")
        host = [x for x in parts[:-2] if x not in ("registry.ollama.ai", "library")]
        if blob.exists():
            out.append(("ollama/" + "/".join([*host, parts[-2]]) + ("" if parts[-1] == "latest" else f":{parts[-1]}"), blob))
    return out

def _walk_gguf(base: Path) -> list:
    """Walks base following symlinks and matching .gguf case-insensitively."""
    if not base.is_dir(): return []
    found, seen = [], set()
    for root, dirs, fnames in os.walk(base, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(fnames):
            if not fn.lower().endswith(".gguf"): continue
            if "mmproj" in fn.lower(): continue
            if re.search(r"-0*[2-9]\d*-of-\d+\.gguf$", fn, re.I): continue
            p = Path(root) / fn
            try:
                rp = str(p.resolve())
                if rp in seen: continue
                seen.add(rp)
            except OSError:
                continue
            found.append(p)
    return found

def files(roots: dict) -> list:
    """(name, path) of every GGUF under {"models": ..., "image_models": ...}, following symlinks and matching .gguf case-insensitively."""
    out = _ollama(Path(roots["models"])) if roots.get("models") else []
    for root in ("models", "image_models"):
        raw_r = roots.get(root)
        if not raw_r: continue
        base = Path(raw_r)
        for p in _walk_gguf(base):
            out.append((f"{root}/{p.relative_to(base).as_posix()}", p))
    return out

def path_of(name: str, roots: dict) -> Path:
    """A listed name back to its file; a name this node does not list is refused."""
    found = dict(files(roots)).get(name)
    if not found: raise ValueError(f"not an encoder model this node lists: {name}")
    return found

@lru_cache(maxsize=256)
def header(path: str, mtime: float) -> dict:
    """What the GGUF header says, the parts the encoder cares about. mtime: a changed file is read again."""
    from modules.llama.gguf_lite import Reader
    try: r = Reader(path)
    except Exception as e: return {"error": f"{type(e).__name__}: {e}"}
    arch = r.fields.get("general.architecture")
    return {"architecture": arch, "hidden": r.fields.get(f"{arch}.embedding_length"), "layers": r.fields.get(f"{arch}.block_count"), "name": r.fields.get("general.name") or ""}

def fit(h: dict, want: dict) -> tuple:
    """("yes" | "no" | "unknown", why) for whether a GGUF header fits want = {architecture, hidden, min_layers}."""
    if h.get("error"): return "unknown", h["error"]
    arch, hid, lay = h.get("architecture"), h.get("hidden"), h.get("layers")
    if not (arch and hid and lay): return "unknown", f"incomplete GGUF header (arch={arch}, hidden={hid}, layers={lay})"
    archs = [str(x).lower() for x in (want.get("architecture") or ["qwen3"])]
    bad = []
    if str(arch).lower() not in archs: bad.append(f"arch {arch} not in {archs}")
    if want.get("hidden") and int(hid) != int(want["hidden"]): bad.append(f"hidden {hid} != {want['hidden']}")
    if want.get("min_layers") and int(lay) < int(want["min_layers"]): bad.append(f"layers {lay} < {want['min_layers']}")
    return ("no", "; ".join(bad)) if bad else ("yes", f"{arch} hidden={hid} layers={lay}")

def models() -> list:
    """The node's listing for text_encode (called by the adapter's listing): what fits, what the owner accepts, or everything when the owner says so."""
    from core import settings
    roots = {"models": settings.location("text_models"), "image_models": settings.location("image_models")}
    want = settings.get("text_encoder.fits", {}) or {"architecture": ["qwen3"], "hidden": 4096, "min_layers": 28}
    accept, offer = set(settings.get("text_encoder.accept", []) or []), settings.get("text_encoder.offer", "fitting")
    out = []
    for name, p in files(roots):
        try: st = p.stat()
        except OSError: continue
        ok, why = fit(header(str(p), st.st_mtime), want)
        if ok == "yes" or name in accept or offer == "all":
            out.append({"name": name, "capabilities": ["text_encode"], "size": st.st_size, "format": "gguf", "mtime": st.st_mtime, "fits": "owner" if name in accept and ok != "yes" else ok, "why": why})
    return out
