#!/usr/bin/env python3
from __future__ import annotations
import gc, hashlib, io, os, subprocess, sys, threading, time
from pathlib import Path
import soundfile as sf, torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from jarvis.arabic_text import prepare

torch.set_num_threads(min(4, os.cpu_count() or 4))

DEFAULT_CKPT = Path(os.getenv("CHATTERBOX_CKPT_DIR", str(Path.home() / "jarvis" / "data" / "models" / "chatterbox-eg")))
DEFAULT_HF_REPO = os.getenv("CHATTERBOX_HF_REPO", "NAMAA-Space/NAMAA-Egyptian-TTS")
VOICE_DIR = Path(os.getenv("CHATTERBOX_VOICE_DIR", str(Path.home() / "jarvis" / "voices" / "ahmed")))
DEFAULT_REF = Path(os.getenv("CHATTERBOX_REF_WAV", str(VOICE_DIR / "ref.wav")))
IDLE_UNLOAD_SEC = float(os.getenv("CHATTERBOX_IDLE_UNLOAD_SEC", "180"))

app = FastAPI(title="Jarvis Arabic Clone TTS v2")
_lock = threading.Lock()
_model = None
_cond_sha = ""
_last_used = 0.0
_busy = 0

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def prepare_reference_wav() -> Path | None:
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    if DEFAULT_REF.is_file() and DEFAULT_REF.stat().st_size > 1024:
        sha_f = DEFAULT_REF.with_suffix(".wav.sha256")
        cur = _sha256(DEFAULT_REF)
        if sha_f.is_file() and sha_f.read_text().strip().split()[0] != cur:
            raise RuntimeError("ref.wav SHA-256 mismatch against ref.wav.sha256")
        if not sha_f.is_file():
            sha_f.write_text(f"{cur}  {DEFAULT_REF.name}\n", encoding="utf-8")
        return DEFAULT_REF
    clips = sorted(
        [p for p in VOICE_DIR.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".flac"} and p.name != DEFAULT_REF.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not clips:
        return None
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(clips[0]), "-t", "25", "-ac", "1", "-ar", "24000", "-af", "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11", str(DEFAULT_REF)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    DEFAULT_REF.with_suffix(".wav.sha256").write_text(f"{_sha256(DEFAULT_REF)}  {DEFAULT_REF.name}\n", encoding="utf-8")
    return DEFAULT_REF

def _load_local_multilingual(ckpt_dir: Path, device: str = "cpu"):
    from safetensors.torch import load_file as load_safetensors
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.tokenizers import MTLTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder

    map_location = torch.device("cpu") if device in ("cpu", "mps") else None

    ve = VoiceEncoder()
    if (ckpt_dir / "ve.pt").exists():
        ve_state = torch.load(ckpt_dir / "ve.pt", map_location=map_location, weights_only=True)
    elif (ckpt_dir / "ve.safetensors").exists():
        ve_state = load_safetensors(str(ckpt_dir / "ve.safetensors"))
    else:
        raise FileNotFoundError(f"Missing ve.pt or ve.safetensors in {ckpt_dir}")
    ve.load_state_dict(ve_state)
    ve.to(device).eval()

    t3 = T3(T3Config.multilingual())
    t3_state = load_safetensors(str(ckpt_dir / "t3_mtl23ls_v2.safetensors"))
    if "model" in t3_state:
        t3_state = t3_state["model"][0]
    t3.load_state_dict(t3_state)
    t3.to(device).eval()

    s3gen = S3Gen()
    s3gen_state = load_safetensors(str(ckpt_dir / "s3gen.safetensors"))
    s3gen.load_state_dict(s3gen_state, strict=True)
    s3gen.to(device).eval()

    for tok_name in (
        "mtl_tokenizer.json",
        "tokenizer.json",
        "grapheme_mtl_merged_expanded_v1.json",
    ):
        tok_path = ckpt_dir / tok_name
        if tok_path.exists():
            tokenizer = MTLTokenizer(str(tok_path))
            break
    else:
        raise FileNotFoundError(f"No tokenizer JSON found in {ckpt_dir}")

    conds = None
    builtin_voice = ckpt_dir / "conds.pt"
    if builtin_voice.exists():
        conds = Conditionals.load(builtin_voice, map_location=map_location).to(device)

    return ChatterboxMultilingualTTS(t3, s3gen, ve, tokenizer, device, conds=conds)


def get_model(ref_path: str | None = None):
    global _model, _cond_sha, _last_used
    with _lock:
        if _model is None:
            import perth
            if getattr(perth, "PerthImplicitWatermarker", None) is None:
                perth.PerthImplicitWatermarker = getattr(perth, "DummyWatermarker", None) or type(
                    "NoopWatermarker", (), {"apply_watermark": lambda self, wav, sample_rate=None, **kw: wav}
                )
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            t0 = time.time()
            snaps = sorted((Path.home() / ".cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots").glob("*"))
            ckpt = DEFAULT_CKPT if DEFAULT_CKPT.exists() else (snaps[-1] if snaps else None)
            if ckpt is not None and ckpt.exists():
                if (ckpt / "s3gen.safetensors").exists() and not (ckpt / "s3gen.pt").exists():
                    _model = _load_local_multilingual(ckpt, "cpu")
                else:
                    _model = ChatterboxMultilingualTTS.from_local(str(ckpt), "cpu")
            else:
                _model = ChatterboxMultilingualTTS.from_pretrained("cpu")
            if os.getenv("CHATTERBOX_INT8", "0") == "1":
                try:
                    _model.t3.tfmr = torch.ao.quantization.quantize_dynamic(
                        _model.t3.tfmr, {torch.nn.Linear}, dtype=torch.qint8
                    )
                    print("[chatterbox_worker] quantized t3.tfmr to int8", flush=True)
                except Exception as q_exc:
                    print(f"[chatterbox_worker] int8 quant skipped: {q_exc}", flush=True)
            else:
                print("[chatterbox_worker] keeping t3.tfmr in fp32 (CHATTERBOX_INT8=0)", flush=True)
            print(f"[chatterbox_worker] loaded in {time.time() - t0:.1f}s", flush=True)
        ref = prepare_reference_wav()
        if ref is not None:
            cur = _sha256(ref)
            if cur != _cond_sha and hasattr(_model, "prepare_conditionals"):
                _model.prepare_conditionals(str(ref), exaggeration=0.35)
                _cond_sha = cur
        _last_used = time.time()
        return _model

class SynthRequest(BaseModel):
    text: str
    clone: bool = True
    exaggeration: float = 0.35
    cfg_weight: float = 0.5
    temperature: float = 0.6
    repetition_penalty: float = 2.0
    min_p: float = 0.05
    top_p: float = 1.0
    reference_path: str | None = None

@app.get("/health")
def health():
    ref = prepare_reference_wav()
    return {
        "loaded": _model is not None,
        "busy": _busy > 0,
        "ckpt_exists": DEFAULT_CKPT.exists(),
        "hf_repo": DEFAULT_HF_REPO,
        "ref_exists": ref is not None,
        "ref_path": str(DEFAULT_REF),
        "ref_sha256": _sha256(ref)[:16] if ref else None,
        "conds_cached": bool(_cond_sha),
    }

@app.post("/synthesize")
def synthesize(req: SynthRequest):
    global _last_used, _busy
    with _lock:
        _busy += 1
    try:
        m = get_model()
        ref = prepare_reference_wav() if req.clone else None
        clean = prepare(req.text)
        t0 = time.time()
        orig_inf = m.t3.inference
        max_tok = max(120, min(360, len(clean) * 8))
        def _capped_inference(*args, **kwargs):
            kwargs["max_new_tokens"] = min(int(kwargs.get("max_new_tokens") or max_tok), max_tok)
            return orig_inf(*args, **kwargs)
        try:
            m.t3.inference = _capped_inference
            kw = {
                "language_id": "ar",
                "exaggeration": req.exaggeration,
                "cfg_weight": req.cfg_weight,
                "temperature": req.temperature,
                "repetition_penalty": req.repetition_penalty,
                "min_p": req.min_p,
                "top_p": req.top_p,
            }
            if ref is not None and not _cond_sha:
                kw["audio_prompt_path"] = str(ref)
            wav = m.generate(text=clean, **kw)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"synthesis failed: {exc}") from exc
        finally:
            m.t3.inference = orig_inf
        _last_used = time.time()
        buf = io.BytesIO()
        sf.write(buf, wav.squeeze(0).cpu().numpy(), m.sr, format="WAV")
        print(f"[chatterbox_worker] {len(clean)} chars in {time.time() - t0:.1f}s", flush=True)
        return Response(buf.getvalue(), media_type="audio/wav")
    finally:
        with _lock:
            _busy = max(0, _busy - 1)
            _last_used = time.time()

if __name__ == "__main__":
    import uvicorn
    def _reaper():
        global _model, _cond_sha
        while True:
            time.sleep(30)
            with _lock:
                if _model is not None and _busy == 0 and IDLE_UNLOAD_SEC > 0 and (time.time() - _last_used) > IDLE_UNLOAD_SEC:
                    _model, _cond_sha = None, ""
                    gc.collect()
                    print("[chatterbox_worker] unloaded idle model to free RAM", flush=True)
    threading.Thread(target=_reaper, daemon=True).start()
    uvicorn.run(app, host=os.getenv("CHATTERBOX_HOST", "127.0.0.1"), port=int(os.getenv("CHATTERBOX_PORT", "8001")))
