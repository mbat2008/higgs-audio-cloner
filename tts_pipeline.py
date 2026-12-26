"""Higgs Audio v3 TTS preprocessing, chunking, sampling, and dynamic reference selection."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

# Conservative sampling defaults matching generation_config.json for voice stability
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.85
DEFAULT_TOP_K = 50
DEFAULT_REPETITION_PENALTY = 1.12

DEFAULT_GENERATION_CONFIG = {
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "pad_token_id": 151643,
    "do_sample": True,
    "temperature": DEFAULT_TEMPERATURE,
    "top_p": DEFAULT_TOP_P,
    "top_k": DEFAULT_TOP_K,
    "repetition_penalty": DEFAULT_REPETITION_PENALTY,
}


def build_sampling_params(
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    seed: Optional[int] = None,
    *,
    for_transformers: bool = False,
) -> dict:
    """Build validated sampling kwargs for SGLang-Omni or transformers.model.generate().

    When temperature == 0.0, switches cleanly to greedy decoding (do_sample=False)
    and omits temperature/top_p/top_k for transformers so generate() never errors out.
    """
    temp = DEFAULT_TEMPERATURE if temperature is None else max(0.0, float(temperature))
    p = DEFAULT_TOP_P if top_p is None else min(1.0, max(0.01, float(top_p)))
    k = DEFAULT_TOP_K if top_k is None else int(top_k)
    rep = (
        DEFAULT_REPETITION_PENALTY
        if repetition_penalty is None
        else min(2.0, max(0.01, float(repetition_penalty)))
    )

    if for_transformers:
        if temp == 0.0:
            params: dict = {
                "do_sample": False,
                "repetition_penalty": rep,
            }
        else:
            params = {
                "do_sample": True,
                "temperature": temp,
                "top_p": p,
                "top_k": k,
                "repetition_penalty": rep,
            }
        return params

    # SGLang-Omni /v1/audio/speech payload fields
    if temp == 0.0:
        params = {
            "temperature": 0.0,
            "repetition_penalty": rep,
        }
    else:
        params = {
            "temperature": temp,
            "top_p": p,
            "top_k": k,
            "repetition_penalty": rep,
        }
    if seed is not None:
        seed_int = int(seed)
        if seed_int >= 0:
            params["seed"] = seed_int
    return params

# Chunking limits to eliminate boundary hitches
MAX_SENTENCES_PER_CHUNK = 3
MAX_CHARS_PER_CHUNK = 380

VALID_MOODS = (
    "auto",
    "sleepy_casual",
    "focused_gaming",
    "serious_trial",
    "soft_emotional",
)

MOOD_LABELS = {
    "auto": "Auto (Match Text/Tags)",
    "sleepy_casual": "Sleepy / Casual (Default)",
    "focused_gaming": "Focused / Gaming",
    "serious_trial": "Serious / Trial",
    "soft_emotional": "Soft / Emotional",
}

TAG_RE = re.compile(r"<\|[^|]+\|>")


def preprocess_text_for_tts(text: str) -> str:
    """Normalize ellipses, em-dashes, and irregular punctuation while preserving Higgs inline tags."""
    if not text:
        return ""

    # Temporarily protect <|...|> inline acting tags
    tags: list[str] = []

    def _mask_tag(m: re.Match) -> str:
        idx = len(tags)
        tags.append(m.group(0))
        return f" __HIGGSTAG{idx}__ "

    masked = TAG_RE.sub(_mask_tag, text.strip())

    # Normalize Unicode quotes and whitespace
    masked = (
        masked.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    # Treat line breaks as sentence/clause breaks
    masked = re.sub(r"\n+", ". ", masked)

    # Normalize ellipses ("...", "…", ".."):
    # End-of-text or followed by an uppercase letter -> period; otherwise -> comma
    masked = re.sub(r"(?:\u2026|\.{2,})\s*$", ".", masked)
    masked = re.sub(r"(?:\u2026|\.{2,})\s+(?=[A-Z\"'])", ". ", masked)
    masked = re.sub(r"\s*(?:\u2026|\.{2,})\s*", ", ", masked)

    # Normalize em-dashes ("—"), en-dashes ("–"), and double/triple hyphens ("--") into commas
    masked = re.sub(r"\s*(?:\u2014|\u2013|-{2,})\s*", ", ", masked)

    # Clean up duplicate/awkward punctuation combinations
    masked = re.sub(r"\s+([,.;:!?])", r"\1", masked)
    masked = re.sub(r",\s*,+", ", ", masked)
    masked = re.sub(r",\s*([.!?])", r"\1", masked)
    masked = re.sub(r"([.!?])\s*,+", r"\1 ", masked)
    masked = re.sub(r"\.{2,}", ".", masked)
    masked = re.sub(r"\s+", " ", masked).strip()

    # Restore inline tags cleanly
    for idx, tag in enumerate(tags):
        masked = masked.replace(f"__HIGGSTAG{idx}__", tag)
    masked = re.sub(r"\s+", " ", masked).strip()
    return masked


def _ensure_period_ending(chunk: str) -> str:
    """Ensure a chunk ends cleanly on terminal punctuation (period by default)."""
    chunk = chunk.strip()
    if not chunk:
        return chunk
    # Strip trailing non-terminal punctuation like commas, semicolons, colons, hyphens
    chunk = re.sub(r"[,;:\-\u2014\u2013]+\s*$", "", chunk).strip()
    if not chunk:
        return chunk
    if not chunk.endswith((".", "!", "?")):
        chunk += "."
    return chunk


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split a single sentence longer than max_chars at clause or word boundaries."""
    if len(sentence) <= max_chars:
        return [_ensure_period_ending(sentence)]

    parts: list[str] = []
    # First split on comma/semicolon clauses
    clauses = re.split(r"(?<=[,;])\s+", sentence)
    cur = ""
    for clause in clauses:
        candidate = f"{cur} {clause}".strip() if cur else clause
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                parts.append(_ensure_period_ending(cur))
                cur = ""
            if len(clause) <= max_chars:
                cur = clause
            else:
                # Word-wrap fallback
                words = clause.split()
                buf = ""
                for w in words:
                    cand_w = f"{buf} {w}".strip() if buf else w
                    if len(cand_w) <= max_chars:
                        buf = cand_w
                    else:
                        if buf:
                            parts.append(_ensure_period_ending(buf))
                        buf = w
                cur = buf
    if cur:
        parts.append(_ensure_period_ending(cur))
    return parts


def chunk_text_for_tts(
    text: str,
    max_sentences: int = MAX_SENTENCES_PER_CHUNK,
    max_chars: int = MAX_CHARS_PER_CHUNK,
) -> list[str]:
    """Preprocess text and split at sentence boundaries into 2-3 sentence chunks (<=380 chars)."""
    clean = preprocess_text_for_tts(text)
    if not clean:
        return []

    # Split into sentences at terminal punctuation followed by whitespace
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if not raw_sentences:
        return [_ensure_period_ending(clean)]

    # Expand any single oversized sentence
    sentences: list[str] = []
    for s in raw_sentences:
        if len(s) > max_chars:
            sentences.extend(_split_oversized_sentence(s, max_chars))
        else:
            sentences.append(_ensure_period_ending(s))

    chunks: list[str] = []
    cur_sents: list[str] = []
    cur_len = 0

    for sent in sentences:
        add_len = len(sent) + (1 if cur_sents else 0)
        if cur_sents and (len(cur_sents) >= max_sentences or cur_len + add_len > max_chars):
            chunks.append(_ensure_period_ending(" ".join(cur_sents)))
            cur_sents = [sent]
            cur_len = len(sent)
        else:
            cur_sents.append(sent)
            cur_len += add_len

    if cur_sents:
        chunks.append(_ensure_period_ending(" ".join(cur_sents)))

    return chunks


def stitch_pcm16_chunks(
    pcm_chunks: list[bytes],
    sample_rate: int = 24000,
    pause_ms: int = 120,
    fade_ms: int = 8,
) -> bytes:
    """Concatenate PCM16 mono chunks with gentle boundary fades and a clean inter-chunk pause."""
    valid = [c[: len(c) - (len(c) % 2)] for c in pcm_chunks if c and len(c) >= 2]
    if not valid:
        return b""
    if len(valid) == 1:
        return valid[0]

    fade_samples = max(1, int(sample_rate * fade_ms / 1000))
    gap = np.zeros(int(sample_rate * pause_ms / 1000), dtype=np.int16)

    out_parts: list[np.ndarray] = []
    for idx, raw in enumerate(valid):
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        n = len(arr)
        f = min(fade_samples, n // 4)
        if f > 1:
            if idx > 0:
                arr[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
            if idx < len(valid) - 1:
                arr[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
        out_parts.append(np.clip(arr, -32768, 32767).astype(np.int16))
        if idx < len(valid) - 1:
            out_parts.append(gap)

    return np.concatenate(out_parts).tobytes()


def infer_mood_from_text(text: str) -> str:
    """Infer the best Chiaki mood tag from Higgs inline tags and text cues."""
    t = text.lower()

    # Check explicit Higgs inline acting tags first
    if any(
        k in t
        for k in (
            "emotion:sadness",
            "emotion:affection",
            "emotion:longing",
            "emotion:helplessness",
            "emotion:relief",
            "style:whispering",
            "sfx:crying",
            "sfx:sigh",
        )
    ):
        return "soft_emotional"
    if any(
        k in t
        for k in (
            "emotion:determination",
            "emotion:anger",
            "emotion:fear",
            "emotion:surprise",
            "emotion:bitterness",
            "style:shouting",
        )
    ):
        return "serious_trial"
    if any(
        k in t
        for k in (
            "emotion:enthusiasm",
            "emotion:elation",
            "emotion:pride",
            "emotion:amusement",
        )
    ):
        return "focused_gaming"

    # Keyword scoring fallback
    serious_kw = (
        "culprit", "killer", "murder", "evidence", "truth", "contradiction",
        "trial", "alibi", "blackened", "suspect", "wrong", "prove", "impossible",
        "monokuma", "despair", "hope", "survive", "wait a minute", "hold on",
    )
    gaming_kw = (
        "game", "games", "gamer", "gaming", "play", "playing", "genre", "console",
        "controller", "level", "boss", "rpg", "arcade", "strategy", "score", "win",
        "beat", "quest", "hobby", "multiplayer", "speedrun",
    )
    emotional_kw = (
        "sorry", "thank", "friends", "believe", "trust", "together", "everyone",
        "sad", "happy", "glad", "promise", "goodbye", "please", "don't worry",
        "it's okay", "heart", "miss", "smile", "warm", "care", "protect",
    )

    scores = {
        "serious_trial": sum(1 for k in serious_kw if k in t),
        "focused_gaming": sum(1 for k in gaming_kw if k in t),
        "soft_emotional": sum(1 for k in emotional_kw if k in t),
    }
    best_mood, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score > 0:
        return best_mood
    return "sleepy_casual"


class ReferenceLibrary:
    """Loads a mood-tagged reference audio index and selects the best clip for a mood."""

    def __init__(self, index_path: Path):
        self.index_path = index_path
        self._mtime: float = -1.0
        self._data: Optional[dict] = None

    def _load(self) -> Optional[dict]:
        if not self.index_path.exists():
            return None
        mtime = self.index_path.stat().st_mtime
        if self._data is None or mtime != self._mtime:
            try:
                self._data = json.loads(self.index_path.read_text(encoding="utf-8"))
                self._mtime = mtime
            except Exception:
                return None
        return self._data

    def summary(self) -> Optional[dict]:
        data = self._load()
        if not data:
            return None
        return {
            "character": data.get("character"),
            "total_clips": data.get("total_clips", 0),
            "mood_counts": data.get("mood_counts", {}),
            "default_clip_id": data.get("default_clip_id"),
            "moods": [
                {"id": m, "label": MOOD_LABELS[m]} for m in VALID_MOODS
            ],
        }

    def select_reference(
        self,
        text: str,
        mood: Optional[str] = None,
    ) -> Optional[dict]:
        """Select the best matching reference clip (audio_path + transcript) for the mood."""
        data = self._load()
        if not data:
            return None
        clips = [c for c in data.get("clips", []) if Path(c.get("audio_path", "")).exists()]
        if not clips:
            return None

        requested_mood = (mood or "auto").strip().lower()
        if requested_mood not in VALID_MOODS or requested_mood == "auto":
            target_mood = infer_mood_from_text(text)
        else:
            target_mood = requested_mood

        matching = [c for c in clips if c.get("mood") == target_mood]
        if matching:
            # Pick highest-quality clip for this mood
            chosen = max(matching, key=lambda c: c.get("quality_score", 0.0))
            return chosen

        # Fallback to cleanest neutral-sleepy default clip
        default_id = data.get("default_clip_id")
        if default_id:
            for c in clips:
                if c.get("id") == default_id:
                    return c
        sleepy = [c for c in clips if c.get("mood") == "sleepy_casual"]
        if sleepy:
            return max(sleepy, key=lambda c: c.get("quality_score", 0.0))
        return max(clips, key=lambda c: c.get("quality_score", 0.0))
