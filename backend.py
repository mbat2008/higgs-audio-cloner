import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import uuid
import wave
import zipfile
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from tts_pipeline import (
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    ReferenceLibrary,
    build_sampling_params,
    chunk_text_for_tts,
    preprocess_text_for_tts,
    stitch_pcm16_chunks,
)

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = BASE_DIR / "voices"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"

VOICES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

VOICES_DB = VOICES_DIR / "voices.json"
HISTORY_DB = OUTPUTS_DIR / "history.json"
CHIAKI_LIBRARY = ReferenceLibrary(VOICES_DIR / "chiaki_library" / "index.json")

SGLANG_URL = os.environ.get("SGLANG_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_MODEL = os.environ.get("HIGGS_MODEL", "mbat2008/chiaki-higgs-v3-native")
SAMPLE_RATE = 24000
BYTES_PER_SEC_PCM16 = SAMPLE_RATE * 2  # 24kHz mono 16-bit PCM = 48,000 bytes/sec
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm", ".opus"}

app = FastAPI(title="Higgs Audio v3 Studio")


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response

# Official 43 inline acting tags supported by Higgs Audio v3
INLINE_TAGS = {
    "emotion": [
        {"label": "Affection", "tag": "<|emotion:affection|>"},
        {"label": "Amusement", "tag": "<|emotion:amusement|>"},
        {"label": "Anger", "tag": "<|emotion:anger|>"},
        {"label": "Arousal", "tag": "<|emotion:arousal|>"},
        {"label": "Awe", "tag": "<|emotion:awe|>"},
        {"label": "Bitterness", "tag": "<|emotion:bitterness|>"},
        {"label": "Confusion", "tag": "<|emotion:confusion|>"},
        {"label": "Contemplation", "tag": "<|emotion:contemplation|>"},
        {"label": "Contentment", "tag": "<|emotion:contentment|>"},
        {"label": "Determination", "tag": "<|emotion:determination|>"},
        {"label": "Disgust", "tag": "<|emotion:disgust|>"},
        {"label": "Elation", "tag": "<|emotion:elation|>"},
        {"label": "Enthusiasm", "tag": "<|emotion:enthusiasm|>"},
        {"label": "Fear", "tag": "<|emotion:fear|>"},
        {"label": "Helplessness", "tag": "<|emotion:helplessness|>"},
        {"label": "Longing", "tag": "<|emotion:longing|>"},
        {"label": "Pride", "tag": "<|emotion:pride|>"},
        {"label": "Relief", "tag": "<|emotion:relief|>"},
        {"label": "Sadness", "tag": "<|emotion:sadness|>"},
        {"label": "Shame", "tag": "<|emotion:shame|>"},
        {"label": "Surprise", "tag": "<|emotion:surprise|>"},
    ],
    "style": [
        {"label": "Whispering", "tag": "<|style:whispering|>"},
        {"label": "Shouting", "tag": "<|style:shouting|>"},
        {"label": "Singing", "tag": "<|style:singing|>"},
    ],
    "prosody": [
        {"label": "Pause", "tag": "<|prosody:pause|>"},
        {"label": "Long Pause", "tag": "<|prosody:long_pause|>"},
        {"label": "Expressive High", "tag": "<|prosody:expressive_high|>"},
        {"label": "Expressive Low", "tag": "<|prosody:expressive_low|>"},
        {"label": "Speed Very Slow", "tag": "<|prosody:speed_very_slow|>"},
        {"label": "Speed Slow", "tag": "<|prosody:speed_slow|>"},
        {"label": "Speed Fast", "tag": "<|prosody:speed_fast|>"},
        {"label": "Speed Very Fast", "tag": "<|prosody:speed_very_fast|>"},
        {"label": "Pitch High", "tag": "<|prosody:pitch_high|>"},
        {"label": "Pitch Low", "tag": "<|prosody:pitch_low|>"},
    ],
    "sfx": [
        {"label": "Laughter", "tag": "<|sfx:laughter|>Haha"},
        {"label": "Chuckle", "tag": "<|sfx:laughter|>Hehe"},
        {"label": "Cough", "tag": "<|sfx:cough|>Ahem"},
        {"label": "Sigh", "tag": "<|sfx:sigh|>Haah"},
        {"label": "Crying", "tag": "<|sfx:crying|>Sob"},
        {"label": "Screaming", "tag": "<|sfx:screaming|>Aah"},
        {"label": "Burping", "tag": "<|sfx:burping|>Burp"},
        {"label": "Humming", "tag": "<|sfx:humming|>Hmm"},
        {"label": "Sniff", "tag": "<|sfx:sniff|>Sniff"},
        {"label": "Sneeze", "tag": "<|sfx:sneeze|>Achoo"},
    ],
}

DEFAULT_VOICE = {
    "id": "default",
    "name": "Default Voice",
    "description": "Built-in Higgs Audio v3 default voice.",
    "builtin": True,
    "audio_file": None,
    "samples": [],
    "combined_duration_sec": 0.0,
    "max_ref_seconds": 24.0,
    "ref_text": "",
    "default_prefix": "",
    "pitch_semitones": 0.0,
    "speed": 1.0,
    "gain_db": 0.0,
    "created_at": 0,
}


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_voices_list():
    custom = load_json(VOICES_DB, [])
    for v in custom:
        v.setdefault("samples", [])
        v.setdefault("max_ref_seconds", 24.0)
        v.setdefault("combined_duration_sec", 0.0)
    return [DEFAULT_VOICE] + custom


def get_gpu_stats():
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                return {
                    "name": parts[0],
                    "mem_used_mb": int(parts[1]),
                    "mem_total_mb": int(parts[2]),
                    "util_pct": int(parts[3]),
                }
    except Exception:
        pass
    return None


def estimate_audio_seconds(text: str) -> float:
    pauses = text.count("prosody:pause") * 0.5 + text.count("prosody:long_pause") * 1.2
    clean = re.sub(r"<\|[^|]+\|>", " ", text)
    words = [w for w in clean.split() if w.strip()]
    return round(max(1.5, len(words) / 2.4 + pauses), 1)


def wav_duration_sec(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or SAMPLE_RATE
            return round(frames / rate, 2)
    except Exception:
        return 0.0


def write_pcm16_to_wav(pcm_bytes: bytes, dst_path: Path, sample_rate: int = SAMPLE_RATE):
    if len(pcm_bytes) % 2 == 1:
        pcm_bytes = pcm_bytes[:-1]
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def convert_to_wav_24k(src_path: Path, dst_path: Path, trim_silence: bool = False):
    """Convert any uploaded/recorded audio to 24kHz mono 16-bit PCM WAV."""
    cmd = ["ffmpeg", "-y", "-i", str(src_path)]
    if trim_silence:
        # Gently trim leading/trailing dead air without cutting speech
        cmd += [
            "-af",
            "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1,"
            "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1,areverse",
        ]
    cmd += [
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if trim_silence:
            # Fallback without silenceremove filter if a clip fails filtering
            convert_to_wav_24k(src_path, dst_path, trim_silence=False)
            return
        raise RuntimeError(f"ffmpeg conversion failed: {proc.stderr[-300:]}")


def stitch_voice_samples(voice_id: str, samples: list[dict], max_ref_seconds: float = 24.0):
    """Concatenate enabled 24kHz mono WAV samples with 0.25s silence gaps, capped at max_ref_seconds."""
    samples_dir = VOICES_DIR / f"{voice_id}_samples"
    master_wav = VOICES_DIR / f"{voice_id}.wav"
    max_ref_seconds = max(3.0, min(28.0, float(max_ref_seconds)))
    max_bytes = int(max_ref_seconds * BYTES_PER_SEC_PCM16)
    gap_bytes = b"\x00" * int(0.25 * BYTES_PER_SEC_PCM16)

    combined = bytearray()
    used_transcripts = []
    used_count = 0

    for sample in samples:
        if not sample.get("enabled", True):
            continue
        p = samples_dir / sample["filename"]
        if not p.exists():
            continue
        try:
            with wave.open(str(p), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
        except Exception:
            continue
        if not frames:
            continue

        remaining = max_bytes - len(combined)
        if remaining <= int(0.5 * BYTES_PER_SEC_PCM16):
            break

        if combined:
            if len(gap_bytes) < remaining:
                combined.extend(gap_bytes)
                remaining -= len(gap_bytes)

        if len(frames) > remaining:
            # Ensure even byte alignment for 16-bit PCM
            cut = remaining - (remaining % 2)
            combined.extend(frames[:cut])
        else:
            combined.extend(frames)

        used_count += 1
        if sample.get("transcript"):
            used_transcripts.append(sample["transcript"].strip())

        if len(combined) >= max_bytes:
            break

    if not combined:
        master_wav.unlink(missing_ok=True)
        return None, 0.0, ""

    write_pcm16_to_wav(bytes(combined), master_wav, SAMPLE_RATE)
    dur = round(len(combined) / BYTES_PER_SEC_PCM16, 2)
    return master_wav.name, dur, " ".join(used_transcripts)


def extract_uploaded_samples(voice_id: str, uploaded_files: list[tuple[str, bytes]]) -> list[dict]:
    """Process single audio files, multiple audio files, and/or .zip archives into 24kHz WAV samples."""
    samples_dir = VOICES_DIR / f"{voice_id}_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    new_samples = []

    def add_single_audio(orig_name: str, data: bytes, transcript: str = ""):
        if not data:
            return
        ext = Path(orig_name).suffix.lower() or ".webm"
        sid = f"s_{uuid.uuid4().hex[:8]}"
        raw_path = samples_dir / f"{sid}_raw{ext}"
        wav_path = samples_dir / f"{sid}.wav"
        raw_path.write_bytes(data)
        try:
            convert_to_wav_24k(raw_path, wav_path, trim_silence=True)
            dur = wav_duration_sec(wav_path)
            if dur < 0.2:
                # Re-convert without silence trimming if the clip was super quiet
                convert_to_wav_24k(raw_path, wav_path, trim_silence=False)
                dur = wav_duration_sec(wav_path)
            if dur > 0.05:
                new_samples.append(
                    {
                        "id": sid,
                        "filename": wav_path.name,
                        "original_name": Path(orig_name).name,
                        "duration_sec": dur,
                        "transcript": transcript.strip(),
                        "enabled": True,
                    }
                )
            else:
                wav_path.unlink(missing_ok=True)
        finally:
            raw_path.unlink(missing_ok=True)

    for filename, content in uploaded_files:
        if not content:
            continue
        suffix = Path(filename).suffix.lower()
        if suffix == ".zip":
            tmp_zip = samples_dir / f"upload_{uuid.uuid4().hex[:8]}.zip"
            tmp_zip.write_bytes(content)
            try:
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    # Collect optional .txt transcripts keyed by normalized path without suffix
                    txt_map: dict[str, str] = {}
                    audio_entries = []
                    for info in sorted(zf.infolist(), key=lambda x: x.filename.lower()):
                        if info.is_dir():
                            continue
                        p = Path(info.filename)
                        if any(part.startswith(".") or part == "__MACOSX" for part in p.parts):
                            continue
                        ext = p.suffix.lower()
                        key = str(p.with_suffix("")).lower()
                        if ext == ".txt":
                            try:
                                txt_map[key] = zf.read(info).decode("utf-8", errors="ignore").strip()
                            except Exception:
                                pass
                        elif ext in AUDIO_EXTS:
                            audio_entries.append((info, key))

                    if not audio_entries:
                        raise HTTPException(
                            status_code=400,
                            detail=f"ZIP archive '{filename}' contains no supported audio files ({', '.join(sorted(AUDIO_EXTS))}).",
                        )

                    for info, key in audio_entries:
                        add_single_audio(info.filename, zf.read(info), txt_map.get(key, ""))
            except zipfile.BadZipFile:
                raise HTTPException(status_code=400, detail=f"'{filename}' is not a valid ZIP archive.")
            finally:
                tmp_zip.unlink(missing_ok=True)
        else:
            add_single_audio(filename, content)

    return new_samples


def apply_audio_effects(
    src_path: Path,
    dst_path: Path,
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    gain_db: float = 0.0,
):
    """Apply optional pitch shift, tempo/speed change, and gain via ffmpeg."""
    filters = []
    sr = SAMPLE_RATE

    pitch_semitones = max(-12.0, min(12.0, float(pitch_semitones)))
    speed = max(0.5, min(2.0, float(speed)))
    gain_db = max(-20.0, min(20.0, float(gain_db)))

    if abs(pitch_semitones) > 0.05:
        pitch_factor = 2.0 ** (pitch_semitones / 12.0)
        new_rate = int(round(sr * pitch_factor))
        filters.append(f"asetrate={new_rate}")
        filters.append(f"aresample={sr}")
        total_tempo = speed / pitch_factor
    else:
        total_tempo = speed

    if abs(total_tempo - 1.0) > 0.01:
        t = total_tempo
        while t > 2.0:
            filters.append("atempo=2.0")
            t /= 2.0
        while t < 0.5:
            filters.append("atempo=0.5")
            t /= 0.5
        filters.append(f"atempo={t:.4f}")

    if abs(gain_db) > 0.1:
        filters.append(f"volume={gain_db:.2f}dB")

    if not filters:
        shutil.copyfile(src_path, dst_path)
        return

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-af",
        ",".join(filters),
        "-ar",
        str(sr),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio processing failed: {proc.stderr[-300:]}")


def resolve_voice_reference(voice: dict, text: str, mood: Optional[str] = None) -> tuple[Optional[list[dict]], Optional[dict]]:
    """Resolve locked reference conditioning (dynamic library if applicable, else static voice file)."""
    use_chiaki_lib = (
        voice.get("reference_library") == "chiaki_library"
        or "chiaki" in (voice.get("name") or "").lower()
    )
    if use_chiaki_lib:
        clip = CHIAKI_LIBRARY.select_reference(text=text, mood=mood)
        if clip:
            return (
                [
                    {
                        "audio_path": clip["audio_path"],
                        "text": clip.get("transcript") or "",
                    }
                ],
                {
                    "id": clip["id"],
                    "mood": clip["mood"],
                    "duration": clip["duration"],
                    "transcript": clip.get("transcript", ""),
                },
            )

    if voice.get("audio_file"):
        ref_path = (VOICES_DIR / voice["audio_file"]).resolve()
        if ref_path.exists():
            return (
                [
                    {
                        "audio_path": str(ref_path),
                        "text": voice.get("ref_text") or "",
                    }
                ],
                None,
            )
    return None, None


def build_sglang_payload(
    text: str,
    voice: dict,
    stream: bool = False,
    references: Optional[list[dict]] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    seed: Optional[int] = None,
):
    final_input = text
    prefix = (voice.get("default_prefix") or "").strip()
    if prefix and not final_input.startswith(prefix):
        final_input = f"{prefix} {final_input}"

    sampling = build_sampling_params(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        seed=seed,
        for_transformers=False,
    )

    payload = {
        "model": DEFAULT_MODEL,
        "voice": "default",
        "input": final_input,
        "response_format": "pcm" if stream else "wav",
        **sampling,
    }
    if stream:
        payload["stream"] = True

    if references:
        payload["references"] = references

    do_sample = sampling.get("temperature", DEFAULT_TEMPERATURE) > 0.0
    print(
        f"[SAMPLING] temperature={sampling.get('temperature')} seed={sampling.get('seed', None)} "
        f"do_sample={do_sample} top_p={sampling.get('top_p', 'omitted')} top_k={sampling.get('top_k', 'omitted')}",
        flush=True,
    )
    return final_input, payload


@app.get("/api/status")
async def get_status():
    """Check whether the local SGLang-Omni server is reachable + GPU stats."""
    gpu = get_gpu_stats()
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            for endpoint in ("/health", "/v1/models", "/"):
                try:
                    resp = await client.get(f"{SGLANG_URL}{endpoint}")
                    if resp.status_code < 500:
                        models = []
                        if endpoint == "/v1/models" and resp.status_code == 200:
                            data = resp.json()
                            models = [m.get("id") for m in data.get("data", []) if m.get("id")]
                        return {
                            "online": True,
                            "sglang_url": SGLANG_URL,
                            "model": models[0] if models else Path(DEFAULT_MODEL).name,
                            "models": models,
                            "gpu": gpu,
                        }
                except Exception:
                    continue
    except Exception:
        pass
    return {
        "online": False,
        "sglang_url": SGLANG_URL,
        "model": Path(DEFAULT_MODEL).name,
        "models": [],
        "gpu": gpu,
    }


@app.get("/api/tags")
async def get_tags():
    return INLINE_TAGS


@app.get("/api/library")
async def get_reference_library():
    return CHIAKI_LIBRARY.summary() or {"total_clips": 0, "moods": [], "mood_counts": {}}


@app.get("/api/voices")
async def list_voices():
    return get_voices_list()


@app.post("/api/voices")
async def create_voice(
    name: str = Form(...),
    description: str = Form(""),
    ref_text: str = Form(""),
    default_prefix: str = Form(""),
    pitch_semitones: float = Form(0.0),
    speed: float = Form(1.0),
    gain_db: float = Form(0.0),
    max_ref_seconds: float = Form(24.0),
    audio: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
):
    voice_id = f"voice_{uuid.uuid4().hex[:10]}"
    uploads: list[tuple[str, bytes]] = []
    if audio and audio.filename:
        uploads.append((audio.filename, await audio.read()))
    if files:
        for f in files:
            if f and f.filename:
                uploads.append((f.filename, await f.read()))

    samples = []
    audio_filename = None
    combined_dur = 0.0
    auto_transcript = ""

    if uploads:
        samples = await asyncio.to_thread(extract_uploaded_samples, voice_id, uploads)
        audio_filename, combined_dur, auto_transcript = await asyncio.to_thread(
            stitch_voice_samples, voice_id, samples, max_ref_seconds
        )

    final_ref_text = ref_text.strip() or auto_transcript
    voice = {
        "id": voice_id,
        "name": name.strip() or "Untitled Voice",
        "description": description.strip(),
        "builtin": False,
        "audio_file": audio_filename,
        "samples": samples,
        "combined_duration_sec": combined_dur,
        "max_ref_seconds": float(max_ref_seconds),
        "ref_text": final_ref_text,
        "default_prefix": default_prefix.strip(),
        "pitch_semitones": float(pitch_semitones),
        "speed": float(speed),
        "gain_db": float(gain_db),
        "created_at": int(time.time()),
    }

    custom = load_json(VOICES_DB, [])
    custom.append(voice)
    save_json(VOICES_DB, custom)
    return voice


@app.put("/api/voices/{voice_id}")
async def update_voice(
    voice_id: str,
    name: str = Form(...),
    description: str = Form(""),
    ref_text: str = Form(""),
    default_prefix: str = Form(""),
    pitch_semitones: float = Form(0.0),
    speed: float = Form(1.0),
    gain_db: float = Form(0.0),
    max_ref_seconds: float = Form(24.0),
    remove_audio: bool = Form(False),
    replace_samples: bool = Form(False),
    samples_state_json: str = Form(""),
    audio: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
):
    if voice_id == "default":
        raise HTTPException(status_code=400, detail="Cannot edit the built-in default voice. Create a custom voice instead.")

    custom = load_json(VOICES_DB, [])
    target = next((v for v in custom if v["id"] == voice_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Voice not found")

    target.setdefault("samples", [])
    target["name"] = name.strip() or target["name"]
    target["description"] = description.strip()
    target["ref_text"] = ref_text.strip()
    target["default_prefix"] = default_prefix.strip()
    target["pitch_semitones"] = float(pitch_semitones)
    target["speed"] = float(speed)
    target["gain_db"] = float(gain_db)
    target["max_ref_seconds"] = float(max_ref_seconds)

    samples_dir = VOICES_DIR / f"{voice_id}_samples"

    if remove_audio:
        if target.get("audio_file"):
            (VOICES_DIR / target["audio_file"]).unlink(missing_ok=True)
        shutil.rmtree(samples_dir, ignore_errors=True)
        target["audio_file"] = None
        target["samples"] = []
        target["combined_duration_sec"] = 0.0

    # Apply sample enable/disable/delete edits from the UI
    if samples_state_json and not remove_audio:
        try:
            incoming = json.loads(samples_state_json)
            if isinstance(incoming, list):
                keep_ids = {s["id"] for s in incoming}
                for old in target["samples"]:
                    if old["id"] not in keep_ids:
                        (samples_dir / old["filename"]).unlink(missing_ok=True)
                by_id = {s["id"]: s for s in target["samples"]}
                updated_samples = []
                for item in incoming:
                    old = by_id.get(item["id"])
                    if old:
                        old["enabled"] = bool(item.get("enabled", True))
                        if "transcript" in item:
                            old["transcript"] = str(item["transcript"]).strip()
                        updated_samples.append(old)
                target["samples"] = updated_samples
        except Exception:
            pass

    uploads: list[tuple[str, bytes]] = []
    if audio and audio.filename:
        uploads.append((audio.filename, await audio.read()))
    if files:
        for f in files:
            if f and f.filename:
                uploads.append((f.filename, await f.read()))

    if uploads:
        if replace_samples:
            shutil.rmtree(samples_dir, ignore_errors=True)
            target["samples"] = []
        added = await asyncio.to_thread(extract_uploaded_samples, voice_id, uploads)
        target["samples"].extend(added)

    if target["samples"]:
        audio_filename, combined_dur, auto_transcript = await asyncio.to_thread(
            stitch_voice_samples, voice_id, target["samples"], max_ref_seconds
        )
        target["audio_file"] = audio_filename
        target["combined_duration_sec"] = combined_dur
        if not target["ref_text"] and auto_transcript:
            target["ref_text"] = auto_transcript
    elif not target.get("audio_file"):
        target["combined_duration_sec"] = 0.0

    save_json(VOICES_DB, custom)
    return target


@app.delete("/api/voices/{voice_id}")
async def delete_voice(voice_id: str):
    if voice_id == "default":
        raise HTTPException(status_code=400, detail="Cannot delete the built-in default voice.")
    custom = load_json(VOICES_DB, [])
    target = next((v for v in custom if v["id"] == voice_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Voice not found")
    if target.get("audio_file"):
        (VOICES_DIR / target["audio_file"]).unlink(missing_ok=True)
    shutil.rmtree(VOICES_DIR / f"{voice_id}_samples", ignore_errors=True)
    custom = [v for v in custom if v["id"] != voice_id]
    save_json(VOICES_DB, custom)
    return {"deleted": voice_id}


@app.get("/api/voices/{voice_id}/audio")
async def get_voice_audio(voice_id: str):
    voices = get_voices_list()
    target = next((v for v in voices if v["id"] == voice_id), None)
    if not target or not target.get("audio_file"):
        raise HTTPException(status_code=404, detail="No reference audio for this voice")
    audio_path = VOICES_DIR / target["audio_file"]
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file missing")
    return FileResponse(audio_path, media_type="audio/wav", filename=audio_path.name)


@app.get("/api/voices/{voice_id}/samples/{sample_id}/audio")
async def get_voice_sample_audio(voice_id: str, sample_id: str):
    voices = get_voices_list()
    target = next((v for v in voices if v["id"] == voice_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Voice not found")
    sample = next((s for s in target.get("samples", []) if s["id"] == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail="Sample not found")
    p = VOICES_DIR / f"{voice_id}_samples" / sample["filename"]
    if not p.exists():
        raise HTTPException(status_code=404, detail="Sample audio missing")
    return FileResponse(p, media_type="audio/wav", filename=sample["original_name"])


class GenerateRequest(BaseModel):
    text: str
    voice_id: str = "default"
    mood: Optional[str] = "auto"
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    seed: Optional[int] = None
    pitch_semitones: Optional[float] = None
    speed: Optional[float] = None
    gain_db: Optional[float] = None
    response_format: str = "wav"


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _strip_wav_header(data: bytes) -> bytes:
    """Extract raw PCM16 frames if SGLang-Omni returned a RIFF/WAV payload."""
    if data[:4] == b"RIFF" and len(data) > 44:
        idx = data.find(b"data")
        if idx != -1 and idx + 8 <= len(data):
            return data[idx + 8 :]
    return data


@app.post("/api/generate/stream")
async def generate_speech_stream(req: GenerateRequest):
    """Stream real-time speech synthesis progress via SSE, with clean chunking & locked reference."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    voices = get_voices_list()
    voice = next((v for v in voices if v["id"] == req.voice_id), DEFAULT_VOICE)

    # 1. Preprocess & split into 2-3 sentence chunks (<=380 chars, period-terminated)
    text_chunks = chunk_text_for_tts(text)
    if not text_chunks:
        raise HTTPException(status_code=400, detail="Input text cannot be empty after normalization.")

    # 2. Lock a single best-matching reference clip across all chunks
    locked_refs, ref_meta = resolve_voice_reference(voice, text, mood=req.mood)
    final_input = " ".join(text_chunks)
    est_sec = estimate_audio_seconds(final_input)

    async def event_generator():
        start_time = time.time()
        ref_label = (
            f"{voice['name']} [{ref_meta['mood']}]"
            if ref_meta
            else voice["name"]
        )
        init_stage = (
            f"Encoding locked reference ({ref_label}) for {len(text_chunks)} chunk(s)..."
            if locked_refs
            else f"Preparing {len(text_chunks)} chunk(s) & starting GPU synthesis..."
        )
        yield sse_event(
            "progress",
            {
                "stage": init_stage,
                "percent": 6,
                "generated_sec": 0.0,
                "estimated_sec": est_sec,
                "elapsed_sec": 0.0,
                "chunks": 0,
            },
        )

        pcm_chunks: list[bytes] = []
        total_pcm_bytes = 0
        net_chunks = 0
        first_chunk_time = None
        last_emit = 0.0

        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                for c_idx, chunk_text in enumerate(text_chunks, 1):
                    _, payload = build_sglang_payload(
                        chunk_text,
                        voice,
                        stream=True,
                        references=locked_refs,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        top_k=req.top_k,
                        repetition_penalty=req.repetition_penalty,
                        seed=req.seed,
                    )
                    chunk_buf = bytearray()
                    async with client.stream(
                        "POST", f"{SGLANG_URL}/v1/audio/speech", json=payload
                    ) as resp:
                        if resp.status_code != 200:
                            body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                            yield sse_event(
                                "error",
                                {"detail": f"SGLang-Omni returned error ({resp.status_code}): {body}"},
                            )
                            return

                        async for chunk in resp.aiter_bytes():
                            if not chunk:
                                continue
                            now = time.time()
                            if first_chunk_time is None:
                                first_chunk_time = now
                            chunk_buf.extend(chunk)
                            total_pcm_bytes += len(chunk)
                            net_chunks += 1

                            if now - last_emit >= 0.15:
                                last_emit = now
                                gen_sec = total_pcm_bytes / BYTES_PER_SEC_PCM16
                                elapsed = now - start_time
                                synth_elapsed = max(0.05, now - first_chunk_time)
                                ratio = gen_sec / max(est_sec, 0.5)
                                if ratio <= 1.0:
                                    pct = int(12 + ratio * 76)
                                else:
                                    pct = int(min(94, 88 + (ratio - 1.0) * 6))
                                stage_txt = (
                                    f"Synthesizing chunk {c_idx}/{len(text_chunks)} on GPU..."
                                    if len(text_chunks) > 1
                                    else "Synthesizing audio on GPU..."
                                )
                                yield sse_event(
                                    "progress",
                                    {
                                        "stage": stage_txt,
                                        "percent": pct,
                                        "generated_sec": round(gen_sec, 2),
                                        "estimated_sec": est_sec,
                                        "elapsed_sec": round(elapsed, 1),
                                        "rtf": round(gen_sec / synth_elapsed, 2),
                                        "chunks": net_chunks,
                                    },
                                )
                    if chunk_buf:
                        pcm_chunks.append(_strip_wav_header(bytes(chunk_buf)))
        except httpx.ConnectError:
            yield sse_event(
                "error",
                {
                    "detail": f"Cannot connect to SGLang-Omni at {SGLANG_URL}. Make sure the inference server is running."
                },
            )
            return
        except Exception as e:
            yield sse_event("error", {"detail": f"Request to SGLang-Omni failed: {e}"})
            return

        stitched_pcm = stitch_pcm16_chunks(pcm_chunks, sample_rate=SAMPLE_RATE)
        if not stitched_pcm:
            yield sse_event("error", {"detail": "SGLang-Omni returned empty audio stream."})
            return

        gen_sec = round(len(stitched_pcm) / BYTES_PER_SEC_PCM16, 2)
        pitch = req.pitch_semitones if req.pitch_semitones is not None else voice.get("pitch_semitones", 0.0)
        speed = req.speed if req.speed is not None else voice.get("speed", 1.0)
        gain = req.gain_db if req.gain_db is not None else voice.get("gain_db", 0.0)

        yield sse_event(
            "progress",
            {
                "stage": "Finalizing WAV & vocal tuning...",
                "percent": 96,
                "generated_sec": gen_sec,
                "estimated_sec": gen_sec,
                "elapsed_sec": round(time.time() - start_time, 1),
                "chunks": net_chunks,
            },
        )

        item_id = f"gen_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        raw_wav = OUTPUTS_DIR / f"{item_id}_raw.wav"
        final_wav = OUTPUTS_DIR / f"{item_id}.wav"

        write_pcm16_to_wav(stitched_pcm, raw_wav, SAMPLE_RATE)

        try:
            await asyncio.to_thread(
                apply_audio_effects, raw_wav, final_wav, pitch, speed, gain
            )
        except Exception as e:
            raw_wav.unlink(missing_ok=True)
            yield sse_event("error", {"detail": str(e)})
            return
        finally:
            raw_wav.unlink(missing_ok=True)

        elapsed = round(time.time() - start_time, 2)
        effective_sampling = build_sampling_params(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            for_transformers=False,
        )
        entry = {
            "id": item_id,
            "text": text,
            "final_input": final_input,
            "chunks_count": len(text_chunks),
            "voice_id": voice["id"],
            "voice_name": voice["name"],
            "mood": ref_meta["mood"] if ref_meta else (req.mood or "auto"),
            "ref_clip_id": ref_meta["id"] if ref_meta else None,
            "temperature": effective_sampling.get("temperature"),
            "top_p": effective_sampling.get("top_p"),
            "top_k": effective_sampling.get("top_k"),
            "repetition_penalty": effective_sampling.get("repetition_penalty"),
            "seed": effective_sampling.get("seed"),
            "pitch_semitones": pitch,
            "speed": speed,
            "gain_db": gain,
            "audio_sec": gen_sec,
            "audio_url": f"/api/outputs/{item_id}.wav",
            "elapsed_sec": elapsed,
            "created_at": int(time.time()),
        }

        history = load_json(HISTORY_DB, [])
        history.insert(0, entry)
        history = history[:100]
        save_json(HISTORY_DB, history)

        yield sse_event("complete", entry)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/generate")
async def generate_speech(req: GenerateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    voices = get_voices_list()
    voice = next((v for v in voices if v["id"] == req.voice_id), DEFAULT_VOICE)

    text_chunks = chunk_text_for_tts(text)
    if not text_chunks:
        raise HTTPException(status_code=400, detail="Input text cannot be empty after normalization.")

    locked_refs, ref_meta = resolve_voice_reference(voice, text, mood=req.mood)
    final_input = " ".join(text_chunks)

    start_time = time.time()
    pcm_chunks: list[bytes] = []
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            for chunk_text in text_chunks:
                _, payload = build_sglang_payload(
                    chunk_text,
                    voice,
                    stream=False,
                    references=locked_refs,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    repetition_penalty=req.repetition_penalty,
                    seed=req.seed,
                )
                resp = await client.post(f"{SGLANG_URL}/v1/audio/speech", json=payload)
                if resp.status_code != 200:
                    err_detail = resp.text[:500]
                    raise HTTPException(
                        status_code=resp.status_code,
                        detail=f"SGLang-Omni returned error ({resp.status_code}): {err_detail}",
                    )
                pcm_chunks.append(_strip_wav_header(resp.content))
    except HTTPException:
        raise
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot connect to SGLang-Omni at {SGLANG_URL}. Make sure the inference server is running.",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Request to SGLang-Omni failed: {e}")

    stitched_pcm = stitch_pcm16_chunks(pcm_chunks, sample_rate=SAMPLE_RATE)
    if not stitched_pcm:
        raise HTTPException(status_code=502, detail="SGLang-Omni returned empty audio.")

    item_id = f"gen_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    raw_wav = OUTPUTS_DIR / f"{item_id}_raw.wav"
    final_wav = OUTPUTS_DIR / f"{item_id}.wav"
    write_pcm16_to_wav(stitched_pcm, raw_wav, SAMPLE_RATE)

    pitch = req.pitch_semitones if req.pitch_semitones is not None else voice.get("pitch_semitones", 0.0)
    speed = req.speed if req.speed is not None else voice.get("speed", 1.0)
    gain = req.gain_db if req.gain_db is not None else voice.get("gain_db", 0.0)

    try:
        apply_audio_effects(raw_wav, final_wav, pitch_semitones=pitch, speed=speed, gain_db=gain)
    finally:
        raw_wav.unlink(missing_ok=True)

    elapsed = round(time.time() - start_time, 2)
    gen_sec = round(len(stitched_pcm) / BYTES_PER_SEC_PCM16, 2)
    effective_sampling = build_sampling_params(
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
        for_transformers=False,
    )
    entry = {
        "id": item_id,
        "text": text,
        "final_input": final_input,
        "chunks_count": len(text_chunks),
        "voice_id": voice["id"],
        "voice_name": voice["name"],
        "mood": ref_meta["mood"] if ref_meta else (req.mood or "auto"),
        "ref_clip_id": ref_meta["id"] if ref_meta else None,
        "temperature": effective_sampling.get("temperature"),
        "top_p": effective_sampling.get("top_p"),
        "top_k": effective_sampling.get("top_k"),
        "repetition_penalty": effective_sampling.get("repetition_penalty"),
        "seed": effective_sampling.get("seed"),
        "pitch_semitones": pitch,
        "speed": speed,
        "gain_db": gain,
        "audio_sec": gen_sec,
        "audio_url": f"/api/outputs/{item_id}.wav",
        "elapsed_sec": elapsed,
        "created_at": int(time.time()),
    }

    history = load_json(HISTORY_DB, [])
    history.insert(0, entry)
    history = history[:100]
    save_json(HISTORY_DB, history)

    return entry


@app.get("/api/outputs/{filename}")
async def get_output_audio(filename: str):
    if "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output not found")
    return FileResponse(path, media_type="audio/wav", filename=filename)


@app.get("/api/history")
async def get_history():
    return load_json(HISTORY_DB, [])


@app.delete("/api/history/{item_id}")
async def delete_history_item(item_id: str):
    history = load_json(HISTORY_DB, [])
    history = [h for h in history if h["id"] != item_id]
    save_json(HISTORY_DB, history)
    (OUTPUTS_DIR / f"{item_id}.wav").unlink(missing_ok=True)
    return {"deleted": item_id}


@app.post("/api/shutdown")
async def shutdown_studio():
    """Gracefully stop both SGLang-Omni and the Web Studio to free GPU VRAM."""
    async def _stop():
        await asyncio.sleep(0.4)
        subprocess.Popen([str(BASE_DIR / "stop.sh")])

    asyncio.create_task(_stop())
    return {"status": "shutting_down"}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")
