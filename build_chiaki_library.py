#!/usr/bin/env python3
"""Build a clean, mood-tagged 24kHz mono WAV reference library for Chiaki Nanami.

Steps:
1. Extract the Chiaki Nanami zip archive into ./data/chiaki_raw
2. Convert audio files to 24 kHz mono 16-bit PCM WAV
3. Filter for clean, noise-free clips between 5.0 and 12.0 seconds
4. Transcribe filtered clips with local Whisper and classify mood tags
5. Save metadata index to ./voices/chiaki_library/index.json and index.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

STUDIO_DIR = Path(__file__).resolve().parent
DEFAULT_ZIP = Path(
    "/home/mbat2008/Music/audio samples/"
    "PC _ Computer - Danganronpa 2_ Goodbye Despair - Characters - Chiaki Nanami.zip"
)
RAW_DIR = STUDIO_DIR / "data" / "chiaki_raw"
WAV_WORK_DIR = STUDIO_DIR / "data" / "chiaki_wav_24k"
LIB_DIR = STUDIO_DIR / "voices" / "chiaki_library"
INDEX_JSON = LIB_DIR / "index.json"
INDEX_JSONL = LIB_DIR / "index.jsonl"

SAMPLE_RATE = 24000
MIN_DURATION = 5.0
MAX_DURATION = 12.0
AUDIO_EXTS = {".wav", ".ogg", ".mp3", ".flac", ".m4a", ".opus"}


def extract_zip(zip_path: Path, raw_dir: Path) -> list[Path]:
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            if any(part.startswith(".") or part == "__MACOSX" for part in p.parts):
                continue
            if p.suffix.lower() not in AUDIO_EXTS:
                continue
            dst = raw_dir / p.name
            if not dst.exists():
                dst.write_bytes(zf.read(info))
    return sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(proc.stdout.strip())
    except Exception:
        return 0.0


def convert_to_24k_mono(src: Path, dst: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-af",
        (
            "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,"
            "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08,areverse"
        ),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and dst.exists()


def analyze_audio_quality(wav_path: Path) -> dict:
    """Compute duration, clipping, RMS, noise-floor SNR, and speech-activity ratio."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    n = len(data)
    dur = n / float(sr)
    if n == 0 or dur < MIN_DURATION or dur > MAX_DURATION:
        return {"ok": False, "reason": "duration", "duration": round(dur, 2)}

    abs_data = np.abs(data)
    peak = float(np.max(abs_data))
    clip_ratio = float(np.mean(abs_data >= 0.985))
    rms = float(np.sqrt(np.mean(data * data))) + 1e-12
    rms_db = 20.0 * math.log10(rms)

    # Frame-level energy (25ms frames)
    frame_len = int(sr * 0.025)
    num_frames = n // frame_len
    if num_frames < 20:
        return {"ok": False, "reason": "too_short_frames", "duration": round(dur, 2)}
    frames = data[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1)) + 1e-12
    frame_db = 20.0 * np.log10(frame_rms)

    # Speech level (85th percentile) vs noise floor (10th percentile)
    speech_db = float(np.percentile(frame_db, 85))
    noise_db = float(np.percentile(frame_db, 10))
    snr_db = speech_db - noise_db
    # Active speech ratio: frames within 22dB of speech peak and above -42dB
    active_thresh = max(-42.0, speech_db - 22.0)
    active_ratio = float(np.mean(frame_db >= active_thresh))

    # Reject genuinely clipped (>0.2% samples clipped), overly quiet, BGM/noisy, or sparse clips
    if clip_ratio > 0.002:
        return {"ok": False, "reason": "clipped", "duration": round(dur, 2), "peak": peak, "clip_ratio": clip_ratio}
    if rms_db < -38.0 or rms_db > -6.0:
        return {"ok": False, "reason": "rms_out_of_range", "duration": round(dur, 2), "rms_db": round(rms_db, 2)}
    if noise_db > -36.0 and snr_db < 18.0:
        return {"ok": False, "reason": "noisy_or_bgm", "duration": round(dur, 2), "snr_db": round(snr_db, 2), "noise_db": round(noise_db, 2)}
    if active_ratio < 0.42:
        return {"ok": False, "reason": "too_sparse", "duration": round(dur, 2), "active_ratio": round(active_ratio, 2)}

    # Quality score: prefer clean low noise floor, good dynamic speech, balanced 6.5-10s duration
    dur_score = 1.0 - abs(dur - 8.0) / 5.0
    clean_score = min(40.0, max(0.0, snr_db)) / 40.0
    level_score = 1.0 - min(1.0, abs(rms_db - (-20.0)) / 18.0)
    quality_score = round(0.45 * clean_score + 0.30 * active_ratio + 0.15 * dur_score + 0.10 * level_score, 4)

    return {
        "ok": True,
        "duration": round(dur, 2),
        "rms_db": round(rms_db, 2),
        "peak": round(peak, 4),
        "snr_db": round(snr_db, 2),
        "noise_db": round(noise_db, 2),
        "active_ratio": round(active_ratio, 3),
        "quality_score": quality_score,
    }


def classify_mood(transcript: str, rms_db: float, active_ratio: float) -> str:
    """Classify a Chiaki Nanami line into a mood tag based on text + acoustic cues."""
    t = transcript.lower()

    serious_kw = [
        "culprit", "killer", "murder", "murderer", "evidence", "truth", "contradict",
        "contradiction", "trial", "alibi", "blackened", "suspect", "crime", "weapon",
        "dead", "body", "impossible", "wait a minute", "hold on", "that's wrong",
        "explain", "prove", "proof", "reason", "motive", "monokuma", "despair",
        "survive", "kill", "lie", "lying", "mistake", "wrong", "incident", "witness",
        "case", "clue", "poison", "knife", "victim", "suspicious", "traitor", "blackout",
        "disregarding", "diversion", "conference room",
    ]
    gaming_kw = [
        "game", "games", "gamer", "gaming", "video game", "video games", "play",
        "playing", "player", "genre", "genres", "console", "controller", "level",
        "stage", "boss", "score", "rpg", "arcade", "beat", "strategy", "cheat",
        "characters in the game", "quest", "multiplayer", "hobby", "puzzle", "action",
        "ultimate gamer",
    ]
    emotional_kw = [
        "sorry", "thank", "thanks", "friends", "friend", "trust", "together",
        "everyone", "sad", "cry", "happy", "glad", "promise", "goodbye", "farewell",
        "please", "don't worry", "it's okay", "it's alright", "feel", "heart", "wish",
        "care", "protect", "miss", "alone", "smile", "warm", "kind", "important",
        "never forget", "forget about you", "relieved", "scared", "burden", "doubt any of my friends",
    ]
    sleepy_kw = [
        "sleepy", "sleep", "tired", "yawn", "nap", "hey", "um", "uh", "well", "hmm",
        "i think", "maybe", "probably", "guess", "nice to meet", "hello", "morning",
        "okay", "alright", "yeah", "wonder", "huh", "oh well", "leave this to you",
        "mailbox", "in person",
    ]

    scores = {
        "serious_trial": sum(2 for k in serious_kw if re.search(rf"\b{re.escape(k)}\b", t)),
        "focused_gaming": sum(3 for k in gaming_kw if re.search(rf"\b{re.escape(k)}\b", t)),
        "soft_emotional": sum(3 for k in emotional_kw if re.search(rf"\b{re.escape(k)}\b", t)),
        "sleepy_casual": sum(1 for k in sleepy_kw if re.search(rf"\b{re.escape(k)}\b", t)),
    }

    # Acoustic tie-breakers
    if rms_db > -12.5 and "!" in transcript:
        scores["serious_trial"] += 1
    if rms_db < -13.5:
        scores["sleepy_casual"] += 1

    best_mood = max(scores.items(), key=lambda kv: kv[1])
    if best_mood[1] == 0:
        return "sleepy_casual"
    return best_mood[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--whisper-model", default="base.en")
    parser.add_argument("--filter-only", action="store_true")
    parser.add_argument("--max-clips", type=int, default=80)
    args = parser.parse_args()

    print(f"[1/4] Extracting {args.zip.name} -> {RAW_DIR} ...")
    raw_files = extract_zip(args.zip, RAW_DIR)
    print(f"      Found {len(raw_files)} raw audio files.")

    print(f"[2/4] Probing durations & converting 5-12s candidates to 24kHz mono WAV...")
    WAV_WORK_DIR.mkdir(parents=True, exist_ok=True)

    # Fast pre-filter with ffprobe (allow 4.8-14.0s raw so trimmed clip lands in 5.0-12.0s)
    candidates: list[Path] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(probe_duration, p): p for p in raw_files}
        for fut in as_completed(futs):
            p = futs[fut]
            d = fut.result()
            if 4.8 <= d <= 14.0:
                candidates.append(p)
    candidates.sort()
    print(f"      {len(candidates)} files have raw duration in [4.8s, 14.0s]. Converting...")

    converted: list[tuple[Path, Path]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {}
        for src in candidates:
            dst = WAV_WORK_DIR / f"{src.stem}.wav"
            futs[ex.submit(convert_to_24k_mono, src, dst)] = (src, dst)
        for fut in as_completed(futs):
            src, dst = futs[fut]
            if fut.result():
                converted.append((src, dst))
    converted.sort(key=lambda x: x[0].name)

    print(f"[3/4] Analyzing audio quality (5.0-12.0s, clean, unclipped)...")
    accepted = []
    reject_reasons: dict[str, int] = {}
    for src, wav_path in converted:
        metrics = analyze_audio_quality(wav_path)
        if metrics["ok"]:
            accepted.append((src, wav_path, metrics))
        else:
            r = metrics["reason"]
            reject_reasons[r] = reject_reasons.get(r, 0) + 1

    accepted.sort(key=lambda x: x[2]["quality_score"], reverse=True)
    print(f"      Accepted {len(accepted)} clean clips (rejected: {reject_reasons}).")

    if args.max_clips and len(accepted) > args.max_clips:
        accepted = accepted[: args.max_clips]
        print(f"      Keeping top {len(accepted)} highest-quality clips.")

    if args.filter_only:
        for src, wav_path, m in accepted[:15]:
            print(f"        {wav_path.name}: {m['duration']}s rms={m['rms_db']}dB snr={m['snr_db']}dB score={m['quality_score']}")
        return

    # Copy accepted WAVs into LIB_DIR
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    for old_wav in LIB_DIR.glob("*.wav"):
        old_wav.unlink()

    lib_items = []
    for src, wav_path, metrics in accepted:
        dst = LIB_DIR / wav_path.name
        shutil.copyfile(wav_path, dst)
        lib_items.append((src.name, dst, metrics))

    print(f"[4/4] Transcribing {len(lib_items)} clips with local Whisper ({args.whisper_model}) on CPU...")
    import librosa
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    hf_model_id = (
        args.whisper_model
        if "/" in args.whisper_model
        else f"openai/whisper-{args.whisper_model}"
    )
    processor = AutoProcessor.from_pretrained(hf_model_id, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_model_id, local_files_only=True)
    model.eval()

    records = []
    for idx, (orig_name, wav_path, metrics) in enumerate(lib_items, 1):
        audio_16k, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        inputs = processor(audio_16k, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            pred_ids = model.generate(inputs["input_features"], max_new_tokens=224)
        raw_text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        transcript = re.sub(r"\s+", " ", (raw_text or "").strip())
        # Filter out non-speech, shouty/profane, or too-short transcripts
        words = [w for w in re.findall(r"[A-Za-z0-9']+", transcript)]
        low_t = transcript.lower()
        if len(words) < 5 or any(bad in low_t for bad in ("pig shit", "ahh!", "aaaah")):
            wav_path.unlink(missing_ok=True)
            continue

        mood = classify_mood(transcript, metrics["rms_db"], metrics["active_ratio"])
        rec = {
            "id": wav_path.stem,
            "audio_path": str(wav_path.resolve()),
            "rel_audio_path": str(wav_path.relative_to(STUDIO_DIR)),
            "original_name": orig_name,
            "transcript": transcript,
            "duration": metrics["duration"],
            "mood": mood,
            "quality_score": metrics["quality_score"],
            "rms_db": metrics["rms_db"],
            "snr_db": metrics["snr_db"],
            "active_ratio": metrics["active_ratio"],
        }
        records.append(rec)
        if idx % 10 == 0 or idx == len(lib_items):
            print(f"      Transcribed {idx}/{len(lib_items)} (kept {len(records)})...")

    # Pick cleanest neutral-sleepy default clip
    sleepy_clips = [r for r in records if r["mood"] == "sleepy_casual"]
    default_clip = (
        max(sleepy_clips, key=lambda r: r["quality_score"])
        if sleepy_clips
        else (max(records, key=lambda r: r["quality_score"]) if records else None)
    )

    mood_counts: dict[str, int] = {}
    for r in records:
        mood_counts[r["mood"]] = mood_counts.get(r["mood"], 0) + 1

    index_payload = {
        "character": "Chiaki Nanami",
        "sample_rate": SAMPLE_RATE,
        "default_clip_id": default_clip["id"] if default_clip else None,
        "mood_counts": mood_counts,
        "total_clips": len(records),
        "clips": records,
    }
    INDEX_JSON.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    with INDEX_JSONL.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done! Saved {len(records)} clips to {LIB_DIR}")
    print(f"Mood distribution: {mood_counts}")
    if default_clip:
        print(f"Default clip: {default_clip['id']} ({default_clip['duration']}s) -> {default_clip['transcript']}")


if __name__ == "__main__":
    main()
