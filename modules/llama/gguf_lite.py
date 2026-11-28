"""modules/llama/gguf_lite.py - reads a GGUF file's metadata and tensor table with the standard library only, so model facts work on a phone with no numpy. Tensor data is never read: only the header, a few MB at most."""
import io, re, struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_KEEP_ARRAY = 4096   # longer arrays (tokenizer vocabularies) are skipped, not kept

class Reader:
    def __init__(self, path):
        """path: a file, or the bytes of a file's start (a header fetched with a Range request); bytes that end before the header does raise ValueError."""
        with (open(path, "rb") if isinstance(path, str) else io.BytesIO(path)) as f:
            self.f = f
            if f.read(4) != b"GGUF": raise ValueError(f"{path} is not a GGUF file")
            self.version = self._u32()
            n_tensors, n_kv = self._u64(), self._u64()
            self.fields = {}
            for _ in range(n_kv):
                k = self._str()
                self.fields[k] = self._value(self._u32())
            self.tensors = [self._tensor() for _ in range(n_tensors)]
        del self.f

    def _read(self, fmt: str):
        try: return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        except struct.error: raise ValueError("the bytes end before the header does")
    def _u32(self): return self._read("<I")
    def _u64(self): return self._read("<Q")
    def _str(self) -> str: return self.f.read(self._u64()).decode("utf-8", "ignore")

    def _value(self, t: int):
        if t == 8: return self._str()
        if t == 9:
            et, n = self._u32(), self._u64()
            if n > _KEEP_ARRAY:
                if et == 8:
                    for _ in range(n): self.f.seek(self._u64(), 1)
                else: self.f.seek(n * struct.calcsize(_SCALAR[et]), 1)
                return None
            return [self._value(et) for _ in range(n)]
        return self._read(_SCALAR[t])

    def _tensor(self) -> dict:
        name, dims = self._str(), self._u32()
        n = 1
        for _ in range(dims): n *= self._u64()
        self._u32(); self._u64()   # element type and data offset: not needed for model facts
        return {"name": name, "n_elements": n}

# --- Pairing a model with a projector (what both headers say) ---

PREC = re.compile(r"[-_.](?:ud-)?(?:i?q\d\w*|bf16|f16|f32|fp16|mxfp4\w*)$", re.I)   # a quantization or precision at the end of a file name

def pairing(f: dict) -> dict:
    """What a header says about pairing a model with a vision projector.
    arch; named: general.name / basename without "mmproj", sizes or precision (a hint only); width: for a model its embedding_length, for a projector the width it feeds the model (clip.vision.projection_dim, else clip.audio.projection_dim) - llama-server refuses a pair whose two differ;
    ptype: a projector's type (clip.projector_type); mrope: a model with multi-axis positions (rope.dimension_sections), which Qwen2/2.5-VL projectors need; deep: a model with deepstack layers / a projector that feeds them (Qwen3-VL);
    vision, audio: what a projector encodes; inside: a model file that carries its own vision part (Ollama's own engine stores gemma3, qwen2.5vl, llama4 so), which llama-server cannot use without a separate projector."""
    arch = f.get("general.architecture")
    named = re.sub(r"[-_ .]+", "-", PREC.sub("", re.sub(r"(?i)mmproj[-_ ]?|[-_ ]?\b\d+(\.\d+)?[bm]\b", "", str(f.get("general.name") or f.get("general.basename") or "")))).strip("-").lower()
    width = f.get("clip.vision.projection_dim") or f.get("clip.audio.projection_dim") if arch == "clip" else f.get(f"{arch}.embedding_length")
    return {"arch": arch, "named": named, "width": width, "ptype": str(f.get("clip.projector_type") or f.get("clip.vision.projector_type") or ""), "mrope": f"{arch}.rope.dimension_sections" in f, "deep": any(f.get("clip.vision.is_deepstack_layers") or []) or bool(f.get(f"{arch}.n_deepstack_layers")), "vision": bool(f.get("clip.has_vision_encoder") or any(k.startswith("clip.vision.") for k in f)), "audio": bool(f.get("clip.has_audio_encoder") or any(k.startswith("clip.audio.") for k in f)), "inside": arch != "clip" and any(".vision." in k or k.startswith("vision.") for k in f)}

def fits(me: dict, it: dict):
    """Whether projector facts `it` can feed model facts `me` (both from pairing): the same width, deepstack on both or neither, and a Qwen2/2.5-VL projector only with a model that has multi-axis positions. None: a width is not said, so only the other two were checked."""
    if me["deep"] != it["deep"] or (re.search(r"qwen2(\.5)?vl", it["ptype"]) and not me["mrope"]): return False
    return None if not (me["width"] and it["width"]) else me["width"] == it["width"]

def why_not(me: dict, it: dict) -> str:
    """Why a projector does not fit a model, in a few words (the first check it fails)."""
    return "feeds deepstack layers it does not have" if it["deep"] and not me["deep"] else "has no deepstack part, which it needs" if me["deep"] and not it["deep"] else "needs multi-axis positions it does not have" if re.search(r"qwen2(\.5)?vl", it["ptype"]) and not me["mrope"] else f"""gives width {it["width"]}""" if it["width"] else "does not say its width, and nothing else ties it to this model"

def source_repos(f: dict) -> list:
    """Repositories a model's header names as its source or base ("owner/name"), in the order the converter writes them: general.source.huggingface.repository, then general.source.url and general.base_model.N.repo_url when they are Hugging Face addresses."""
    urls = [f.get("general.source.url"), *(f.get(f"general.base_model.{i}.repo_url") for i in range(int(f.get("general.base_model.count") or 0)))]
    return list(dict.fromkeys([*([str(f["general.source.huggingface.repository"])] if f.get("general.source.huggingface.repository") else []), *(m.group(1) for u in urls if u and (m := re.match(r"https://huggingface\.co/([^/]+/[^/?#]+)", str(u))))]))
