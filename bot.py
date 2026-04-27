"""
Armenian Whisper Telegram Bot
==============================
python-telegram-bot 20.x (async/await)
Whisper large-v3 via HuggingFace Transformers

Usage:
    python bot.py

Send a voice message or audio file to the bot — it replies with the
Armenian transcription.

Requirements:
    pip install python-telegram-bot==20.3 transformers torch python-dotenv
    sudo apt install ffmpeg
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import sys
import tempfile
import json 
import google.generativeai as genai
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from telegram import BotCommand, Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from transformers import (
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

try:
    from peft import PeftModel
except Exception:
    PeftModel = None 

# ─── Load environment ─────────────────────────────────────────────────────────
load_dotenv()

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")

if GEMINI_API_KEY:
    configure_fn = getattr(genai, "configure", None)
    if callable(configure_fn):
        configure_fn(api_key=GEMINI_API_KEY)

BOT_TOKEN         = os.getenv("TELEGRAM_BOT_TOKEN")
MODEL_PATH        = os.getenv("MODEL_PATH", "openai/whisper-large-v3")
BASE_MODEL_NAME   = os.getenv("BASE_MODEL_NAME", "openai/whisper-large-v3")
LANGUAGE          = os.getenv("LANGUAGE", "hy")          # ISO 639-1 for Armenian
LANGUAGE_NAME     = os.getenv("LANGUAGE_NAME", "Armenian")
MAX_AUDIO_SECONDS = float(os.getenv("MAX_AUDIO_SECONDS", "120"))
CHUNK_SECONDS     = float(os.getenv("CHUNK_SECONDS", "28"))
CHUNK_OVERLAP_SEC = float(os.getenv("CHUNK_OVERLAP_SEC", "1.0"))
MAX_NEW_TOKENS    = int(os.getenv("MAX_NEW_TOKENS", "384"))
SHORT_AUDIO_SEC   = float(os.getenv("SHORT_AUDIO_SEC", "8.0"))
SHORT_MAX_NEW_TOKENS = int(os.getenv("SHORT_MAX_NEW_TOKENS", "72"))
SHORT_NUM_BEAMS   = int(os.getenv("SHORT_NUM_BEAMS", "1"))
SHORT_MIN_NEW_TOKENS = int(os.getenv("SHORT_MIN_NEW_TOKENS", "10"))
SHORT_RETRY_MAX_NEW_TOKENS = int(os.getenv("SHORT_RETRY_MAX_NEW_TOKENS", "120"))
SHORT_RETRY_NUM_BEAMS = int(os.getenv("SHORT_RETRY_NUM_BEAMS", "4"))
SHORT_MIN_ARMENIAN_RATIO = float(os.getenv("SHORT_MIN_ARMENIAN_RATIO", "0.55"))
TELEGRAM_MAX_MESSAGE_CHARS = int(os.getenv("TELEGRAM_MAX_MESSAGE_CHARS", "3900"))
SPELL_CORRECT_ENABLED = os.getenv("SPELL_CORRECT_ENABLED", "1") == "1"
SPELL_MANIFEST_PATH = os.getenv("SPELL_MANIFEST_PATH", "data/pitched.jsonl")
SPELL_CORRECT_CUTOFF = float(os.getenv("SPELL_CORRECT_CUTOFF", "0.82"))
SPELL_MIN_WORD_LEN = int(os.getenv("SPELL_MIN_WORD_LEN", "5"))
SPELL_MAX_EDIT_DISTANCE = int(os.getenv("SPELL_MAX_EDIT_DISTANCE", "2"))
END_PADDING_SEC   = float(os.getenv("END_PADDING_SEC", "0.6"))
LOG_LEVEL         = os.getenv("LOG_LEVEL", "INFO").upper()

# ─── Logging ──────────────────────────────────────────────────────────────────
class RedactSecretsFilter(logging.Filter):
    """Redacts sensitive tokens from emitted log records."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.secrets:
            return True

        rendered = record.getMessage()
        redacted = rendered
        for secret in self.secrets:
            redacted = redacted.replace(secret, "[REDACTED]")

        if redacted != rendered:
            record.msg = redacted
            record.args = ()

        return True


logging.basicConfig(
    format  = "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
    level   = getattr(logging, LOG_LEVEL, logging.INFO),
    stream  = sys.stdout,
)

redaction_filter = RedactSecretsFilter([BOT_TOKEN or ""])
root_logger = logging.getLogger()
for handler in root_logger.handlers:
    handler.addFilter(redaction_filter)

# Hide verbose request URLs in INFO logs; keep warnings/errors.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger("armenian_bot")

_RUNNING_BOT_TASK: asyncio.Task | None = None
ARMENIAN_WORD_RE = re.compile(r"[\u0531-\u0587]+")
MODE_TRANSCRIBE = "transcribe"
MODE_GRAMMAR = "grammar"
MODE_SUMMARIZE = "summarize"
SUPPORTED_MODES = {MODE_TRANSCRIBE, MODE_GRAMMAR, MODE_SUMMARIZE}
COMMON_ASR_REPLACEMENTS = {
    "ողջուհին": "ողջույն",
    "երեւանուն": "երեւանում",
    "համայնքուն": "համայնքում",
    "երեբ": "էրեբ",
}


def _normalize_word(word: str) -> str:
    return word.lower().replace("և", "եւ")


@lru_cache(maxsize=1)
def _get_gemini_model() -> Any | None:
    if not GEMINI_API_KEY:
        return None
    model_cls = getattr(genai, "GenerativeModel", None)
    if not callable(model_cls):
        logger.warning("google.generativeai.GenerativeModel is unavailable")
        return None
    return model_cls(GEMINI_MODEL_NAME)


async def get_gemini_response(user_text: str) -> str:
    cleaned = " ".join((user_text or "").split()).strip()
    if not cleaned:
        return ""

    model: Any | None = _get_gemini_model()
    if model is None:
        return cleaned

    prompt = (
        "You are post-processing Armenian ASR output. "
        "Fix grammar and spelling while preserving meaning. "
        "Do not remove the words but try to understand the context. "
        "Return only the corrected Armenian text with no explanation.\n\n"
        f"Transcript: {cleaned}"
    )

    try:
        response = await model.generate_content_async(prompt)
        generated = getattr(response, "text", "")
        polished = " ".join((generated or "").split()).strip()
        return polished or cleaned
    except Exception as exc:
        logger.warning("Gemini post-process failed: %s", exc)
        return cleaned

def _restore_case(candidate: str, original: str) -> str:
    if original.isupper():
        return candidate.upper()
    if original and original[0].isupper():
        return candidate[:1].upper() + candidate[1:]
    return candidate


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            ))
        prev = curr
    return prev[-1]


@lru_cache(maxsize=1)
def _load_spell_lexicon() -> tuple[dict[str, int], dict[str, list[str]]]:
    manifest_path = Path(SPELL_MANIFEST_PATH)
    if not manifest_path.exists():
        return {}, {}

    freqs: Counter[str] = Counter()
    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue

                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue

                for word in ARMENIAN_WORD_RE.findall(text):
                    norm = _normalize_word(word)
                    if len(norm) >= 2:
                        freqs[norm] += 1
    except Exception as exc:
        logger.warning("Spell lexicon load failed: %s", exc)
        return {}, {}

    freq_map = dict(freqs)
    prefix_index: dict[str, list[str]] = {}
    for word in freq_map:
        prefix = word[:3]
        prefix_index.setdefault(prefix, []).append(word)

    for words in prefix_index.values():
        words.sort(key=lambda w: freq_map.get(w, 0), reverse=True)

    return freq_map, prefix_index


def _spell_correct_armenian(text: str) -> str:
    cleaned = text.replace("\ufffd", "").strip()
    if not cleaned or not SPELL_CORRECT_ENABLED:
        return cleaned

    freq_map, prefix_index = _load_spell_lexicon()
    if not freq_map:
        return cleaned

    vocab_set = set(freq_map)

    parts = re.split(r"([\u0531-\u0587]+)", cleaned)
    changed = False
    for i in range(1, len(parts), 2):
        original = parts[i]
        norm = _normalize_word(original)

        replacement = COMMON_ASR_REPLACEMENTS.get(norm)
        if replacement:
            corrected = _restore_case(replacement, original)
            if corrected != original:
                parts[i] = corrected
                changed = True
            continue

        if len(norm) < SPELL_MIN_WORD_LEN or norm in vocab_set:
            continue

        candidates = prefix_index.get(norm[:3], [])
        if not candidates:
            continue

        best_word = ""
        best_rank: tuple[int, int] | None = None
        for candidate in candidates:
            if abs(len(candidate) - len(norm)) > 1:
                continue

            dist = _edit_distance(norm, candidate)
            if dist > SPELL_MAX_EDIT_DISTANCE:
                continue

            rank = (dist, -freq_map.get(candidate, 0))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_word = candidate

        if not best_word:
            continue

        corrected = _restore_case(best_word, original)
        if corrected != original:
            parts[i] = corrected
            changed = True

    corrected_text = "".join(parts)
    return corrected_text if changed else cleaned


def _apply_common_phrase_fixes(text: str) -> str:
    out = text.strip()
    out = re.sub(r"^\s*[-–—]\s*", "", out)
    out = re.sub(r"\b[Ոո][՞՜՛]?ղջուհին\b", "Ողջույն", out)
    out = re.sub(r"(^|[.!?։,՝]\s+)ե\s+ապրում են\b", r"\1Ես ապրում եմ", out)
    out = re.sub(r"\bմի քաղաքի\b", "մի քաղաք", out)
    out = re.sub(
        r"\b[Էէ]րեբ(?:\s+[\u0531-\u0587]+){0,2}\s+համայնքում\b",
        "Էրեբունի համայնքում",
        out,
    )
    out = re.sub(r"\b[Եե]ր(?:և|եւ)անում\b", "Երևանում", out)
    out = re.sub(r"\b[Էէ]րեբունի\b", "Էրեբունի", out)
    out = out.replace("Երևանում, Էրեբունի", "Երևանում՝ Էրեբունի")
    out = re.sub(r"(ինչպե՞ս ես)[,՝]\s+[Եե]ս", r"\1։ Ես", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def _looks_repetitive(text: str) -> bool:
    """Heuristic guard for degenerate repeated outputs on very short audio."""
    compact = " ".join(text.split())
    if len(compact) < 18:
        return False

    words = compact.split(" ")
    if len(words) >= 6:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.35:
            return True

    if len(compact) >= 24:
        # Detect repeated short pattern (e.g. "wordwordword..." or "մմմմ...")
        for size in range(1, min(8, len(compact) // 3) + 1):
            pattern = compact[:size]
            repeats = len(compact) // size
            if repeats >= 4 and pattern * repeats == compact[: size * repeats]:
                return True

    return False


def _armenian_char_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0

    armenian = sum(1 for ch in letters if "\u0531" <= ch <= "\u0587")
    return armenian / len(letters)


def _text_quality_score(text: str, duration_sec: float) -> float:
    compact = "".join(text.split())
    expected_len = max(10.0, duration_sec * 8.0)
    length_ratio = len(compact) / expected_len if expected_len > 0 else 1.0
    len_score = 1.0 - (0.5 * abs(1.0 - length_ratio))
    overlong_penalty = max(0.0, length_ratio - 1.5) * 0.9
    arm_score = _armenian_char_ratio(text)
    rep_penalty = 0.8 if _looks_repetitive(text) else 0.0
    return (1.5 * arm_score) + len_score - rep_penalty - overlong_penalty


def _get_mode(context: ContextTypes.DEFAULT_TYPE) -> str:
    chat_data = context.chat_data or {}
    mode = str(chat_data.get("mode", MODE_TRANSCRIBE)).strip().lower()
    if mode not in SUPPORTED_MODES:
        mode = MODE_TRANSCRIBE
    if context.chat_data is not None:
        context.chat_data["mode"] = mode
    return mode


def _set_mode(context: ContextTypes.DEFAULT_TYPE, mode: str) -> None:
    if context.chat_data is not None:
        context.chat_data["mode"] = mode


def _summarize_text(text: str, max_sentences: int = 2) -> str:
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return cleaned

    sentences = [s.strip() for s in re.split(r"(?<=[.!?։])\s+", cleaned) if s.strip()]
    if len(sentences) <= max_sentences:
        return cleaned

    scored: list[tuple[int, int, int]] = []
    for idx, sentence in enumerate(sentences):
        words = len(ARMENIAN_WORD_RE.findall(sentence))
        scored.append((idx, words, len(sentence)))

    scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
    selected_indices = sorted(idx for idx, _, _ in scored[:max_sentences])
    summary = " ".join(sentences[i] for i in selected_indices).strip()
    return summary or cleaned


def _apply_mode_to_text(text: str, mode: str) -> str:
    if mode == MODE_TRANSCRIBE:
        return text

    polished = _apply_common_phrase_fixes(_spell_correct_armenian(text))
    if mode == MODE_GRAMMAR:
        return polished
    if mode == MODE_SUMMARIZE:
        return _summarize_text(polished)
    return polished


def _mode_prefix(mode: str) -> str:
    if mode == MODE_GRAMMAR:
        return "✍️"
    if mode == MODE_SUMMARIZE:
        return "📌"
    return "📝"


def _split_text_for_telegram(text: str, max_chars: int) -> list[str]:
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return [""]

    out: list[str] = []
    remaining = cleaned
    limit = max(200, max_chars)

    while len(remaining) > limit:
        split_at = remaining.rfind("\n\n", 0, limit + 1)
        if split_at < int(limit * 0.5):
            split_at = remaining.rfind(". ", 0, limit + 1)
        if split_at < int(limit * 0.5):
            split_at = remaining.rfind(" ", 0, limit + 1)
        if split_at <= 0:
            split_at = limit

        chunk = remaining[:split_at].strip()
        if not chunk:
            chunk = remaining[:limit]
            split_at = limit

        out.append(chunk)
        remaining = remaining[split_at:].lstrip()

    if remaining:
        out.append(remaining)

    return out


async def _reply_mode_text(message, mode: str, text: str) -> None:
    prefix = _mode_prefix(mode)
    part_header_budget = 24
    chunk_budget = max(500, TELEGRAM_MAX_MESSAGE_CHARS - part_header_budget)
    chunks = _split_text_for_telegram(text, chunk_budget)

    total = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        if total == 1:
            payload = f"{prefix} {chunk}".strip()
        else:
            payload = f"{prefix} ({idx}/{total}) {chunk}".strip()
        await message.reply_text(payload)

# ─── Validation ───────────────────────────────────────────────────────────────
if not BOT_TOKEN:
    logger.error("TELEGRAM_BOT_TOKEN not set in .env — aborting.")
    sys.exit(1)
BOT_TOKEN_STR: str = BOT_TOKEN


# ─── Model loader ─────────────────────────────────────────────────────────────
class WhisperTranscriber:
    """
    Loads Whisper processor + model once at startup.
    Runs inference on CUDA (fp16) only.
    """

    def __init__(self, model_path: str) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required. CPU fallback is disabled.")

        self.device = "cuda"
        self.dtype = torch.float16
        self.model_source, self.processor_dir, self.adapter_dir = self._resolve_loading_plan(model_path)

        logger.info("Loading processor from: %s", self.processor_dir)
        self.processor = self._load_processor(self.processor_dir)
        self.forced_decoder_ids: list[list[int]] | None = None
        try:
            self.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=LANGUAGE,
                task="transcribe",
            )
        except Exception as exc:
            logger.warning("Could not compute forced decoder IDs: %s", exc)

        logger.info("Loading base model from: %s  (device=%s, dtype=%s)", self.model_source, self.device, self.dtype)
        try:
            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.model_source,
                torch_dtype=self.dtype,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
        except Exception as exc:
            if not Path(self.model_source).exists():
                logger.warning(
                    "Hub model load failed (%s). Retrying from local cache only.",
                    exc,
                )
                self.model = WhisperForConditionalGeneration.from_pretrained(
                    self.model_source,
                    torch_dtype=self.dtype,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
            else:
                raise

        if self.adapter_dir:
            if PeftModel is None:
                raise RuntimeError(
                    "MODEL_PATH points to a LoRA adapter but `peft` is not installed. "
                    "Install it with: pip install peft"
                )
            logger.info("Loading LoRA adapter from: %s", self.adapter_dir)
            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)
            self.model.to(self.device)

        self.model.eval()
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None:
            setattr(gen_cfg, "max_length", None)
            setattr(gen_cfg, "min_length", None)
            if self.forced_decoder_ids is not None:
                setattr(gen_cfg, "forced_decoder_ids", self.forced_decoder_ids)

        # Keep generation safely below Whisper decoder hard limit.
        max_target_positions = int(getattr(self.model.config, "max_target_positions", 448))
        self.safe_max_new_tokens = max(1, min(MAX_NEW_TOKENS, max_target_positions - 8))
        if self.safe_max_new_tokens < MAX_NEW_TOKENS:
            logger.info(
                "Capping MAX_NEW_TOKENS from %d to %d (max_target_positions=%d)",
                MAX_NEW_TOKENS,
                self.safe_max_new_tokens,
                max_target_positions,
            )

        vram_gb = torch.cuda.memory_reserved(0) / 1e9
        logger.info("Model ready. VRAM reserved: %.2f GB", vram_gb)

    @staticmethod
    def _resolve_loading_plan(model_path: str) -> tuple[str, str, str | None]:
        """Resolve base model source, processor source, and optional adapter dir."""
        root = Path(model_path)

        def has_model_files(path: Path) -> bool:
            return (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()

        def has_processor_files(path: Path) -> bool:
            return (path / "tokenizer.json").exists() and (
                (path / "preprocessor_config.json").exists() or (path / "processor_config.json").exists()
            )

        def has_adapter_files(path: Path) -> bool:
            return (path / "adapter_model.safetensors").exists() and (path / "adapter_config.json").exists()

        def find_latest_checkpoint_adapter(path: Path) -> Path | None:
            checkpoints_root = path / "checkpoints"
            if not checkpoints_root.exists():
                return None

            candidates: list[tuple[int, Path]] = []
            for child in checkpoints_root.iterdir():
                if not child.is_dir():
                    continue

                m = re.match(r"^checkpoint-(\d+)$", child.name)
                if not m:
                    continue

                if has_adapter_files(child):
                    candidates.append((int(m.group(1)), child))

            if not candidates:
                return None

            candidates.sort(key=lambda x: x[0])
            return candidates[-1][1]

        def adapter_base_model_name(path: Path) -> str | None:
            cfg_path = path / "adapter_config.json"
            if not cfg_path.exists():
                return None
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                return None

            name = cfg.get("base_model_name_or_path")
            if isinstance(name, str) and name.strip():
                return name.strip()
            return None

        # 1) MODEL_PATH points directly to merged/base model dir.
        if root.exists() and has_model_files(root):
            processor_dir = str(root)
            if not has_processor_files(root):
                for candidate in (root / "lora_adapter", root / "merged"):
                    if has_processor_files(candidate):
                        processor_dir = str(candidate)
                        break
            return str(root), processor_dir, None

        # 2) MODEL_PATH points to a parent dir containing merged and/or lora_adapter.
        if root.exists():
            merged = root / "merged"
            adapter = root / "lora_adapter"
            checkpoint_adapter = find_latest_checkpoint_adapter(root)

            if has_model_files(merged):
                processor_dir = str(merged)
                for candidate in (adapter, root):
                    if has_processor_files(candidate):
                        processor_dir = str(candidate)
                        break
                return str(merged), processor_dir, None

            # Final adapter export in MODEL_PATH root: prefer this over old checkpoints.
            if has_adapter_files(root):
                base_model = adapter_base_model_name(root) or BASE_MODEL_NAME
                processor_dir = str(root) if has_processor_files(root) else base_model
                return base_model, processor_dir, str(root)

            # Adapter-only export: load base model + adapter.
            if has_adapter_files(adapter):
                base_model = adapter_base_model_name(adapter) or BASE_MODEL_NAME
                processor_dir = str(adapter) if has_processor_files(adapter) else base_model
                return base_model, processor_dir, str(adapter)

            # Output dir with step checkpoints only (no final adapter merged yet).
            if checkpoint_adapter is not None:
                base_model = adapter_base_model_name(checkpoint_adapter) or BASE_MODEL_NAME
                processor_dir = str(checkpoint_adapter) if has_processor_files(checkpoint_adapter) else base_model
                return base_model, processor_dir, str(checkpoint_adapter)

        # 3) MODEL_PATH points directly to adapter dir.
        if root.exists() and has_adapter_files(root):
            base_model = adapter_base_model_name(root) or BASE_MODEL_NAME
            processor_dir = str(root) if has_processor_files(root) else base_model
            return base_model, processor_dir, str(root)

        # 4) Assume HuggingFace model ID.
        return model_path, model_path, None

    @staticmethod
    def _load_processor(processor_dir: str) -> WhisperProcessor:
        """Load processor, with compatibility fallback for processor_config-only exports."""
        try:
            return WhisperProcessor.from_pretrained(
                processor_dir,
                language=LANGUAGE,
                task="transcribe",
            )
        except Exception as exc:
            source_path = Path(processor_dir)
            if not source_path.exists():
                logger.warning(
                    "Hub processor load failed (%s). Retrying from local cache only.",
                    exc,
                )
                return WhisperProcessor.from_pretrained(
                    processor_dir,
                    language=LANGUAGE,
                    task="transcribe",
                    local_files_only=True,
                )

            cfg_path = source_path / "processor_config.json"
            if not cfg_path.exists():
                raise

            logger.warning(
                "Processor fallback enabled (missing preprocessor_config.json): %s",
                exc,
            )
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            feature_config = config.get("feature_extractor")
            if not feature_config:
                raise

            feature_extractor = WhisperFeatureExtractor.from_dict(feature_config)
            tokenizer = WhisperTokenizer.from_pretrained(processor_dir)
            return WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    def transcribe(self, wav_path: str | Path) -> str:
        """
        Transcribes a 16 kHz mono WAV file.
        Returns the Armenian text string.
        """
        import soundfile as sf
        audio_array, sample_rate = sf.read(str(wav_path), dtype="float32")

        # Ensure mono
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        # Do not truncate here: we want to avoid silent cut-offs.
        # Duration validation happens in the request handler with user-visible feedback.

        # Pad a short tail of silence so last word is not clipped at decode boundary.
        if END_PADDING_SEC > 0:
            pad_samples = int(END_PADDING_SEC * sample_rate)
            if pad_samples > 0:
                import numpy as np
                audio_array = np.concatenate([audio_array, np.zeros(pad_samples, dtype=audio_array.dtype)])

        duration_sec = len(audio_array) / float(sample_rate)
        logger.info(
            "ASR input: %.1fs | chunk=%.1fs | overlap=%.1fs | beams=%d | max_new_tokens=%d",
            duration_sec,
            CHUNK_SECONDS,
            CHUNK_OVERLAP_SEC,
            3,
            self.safe_max_new_tokens,
        )

        chunk_samples = max(1, int(CHUNK_SECONDS * sample_rate))
        overlap_samples = max(0, int(CHUNK_OVERLAP_SEC * sample_rate))
        step_samples = max(1, chunk_samples - overlap_samples)

        segments: list[str] = []
        for start in range(0, len(audio_array), step_samples):
            end = min(start + chunk_samples, len(audio_array))
            chunk = audio_array[start:end]
            if len(chunk) == 0:
                continue

            inputs = self.processor(
                chunk,
                sampling_rate=sample_rate,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_features = inputs.input_features.to(self.device, dtype=self.dtype)
            attention_mask = inputs.attention_mask.to(self.device)

            chunk_duration_sec = len(chunk) / float(sample_rate)
            if chunk_duration_sec < 2.0:
                local_max_new_tokens = min(self.safe_max_new_tokens, 40)
                local_min_new_tokens = min(10, max(2, local_max_new_tokens - 2))
                local_num_beams = 1
            elif chunk_duration_sec < SHORT_AUDIO_SEC:
                target_for_short = max(SHORT_MAX_NEW_TOKENS, int(chunk_duration_sec * 18))
                local_max_new_tokens = min(self.safe_max_new_tokens, target_for_short)
                local_min_new_tokens = max(SHORT_MIN_NEW_TOKENS, int(chunk_duration_sec * 1.8))
                local_min_new_tokens = min(local_min_new_tokens, max(1, local_max_new_tokens - 2))
                local_num_beams = max(2, SHORT_NUM_BEAMS)
            else:
                local_max_new_tokens = self.safe_max_new_tokens
                local_min_new_tokens = max(4, int(chunk_duration_sec * 0.9))
                local_min_new_tokens = min(local_min_new_tokens, max(1, local_max_new_tokens - 2))
                local_num_beams = 3

            gen_kwargs = {
                "input_features": input_features,
                "attention_mask": attention_mask,
                "max_new_tokens": local_max_new_tokens,
                "max_length": None,
                "num_beams": local_num_beams,
            }
            if chunk_duration_sec >= SHORT_AUDIO_SEC:
                gen_kwargs["no_repeat_ngram_size"] = 3
            if local_min_new_tokens > 0:
                gen_kwargs["min_new_tokens"] = local_min_new_tokens

            with torch.no_grad():
                predicted_ids = self.model.generate(**gen_kwargs)

            text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
            initial_text = text
            expected_short_chars = max(22, int(chunk_duration_sec * 12))
            looks_too_long = chunk_duration_sec < SHORT_AUDIO_SEC and len(text) > expected_short_chars
            looks_too_short = chunk_duration_sec < SHORT_AUDIO_SEC and len("".join(text.split())) < max(7, int(chunk_duration_sec * 6))
            low_arm_ratio = chunk_duration_sec < SHORT_AUDIO_SEC and _armenian_char_ratio(text) < SHORT_MIN_ARMENIAN_RATIO

            if text and (_looks_repetitive(text) or looks_too_long or looks_too_short or low_arm_ratio):
                logger.warning(
                    "Segment %d looked low-confidence; retrying with conservative decode",
                    len(segments) + 1,
                )
                retry_kwargs = {
                    "input_features": input_features,
                    "attention_mask": attention_mask,
                    "max_new_tokens": min(
                        self.safe_max_new_tokens,
                        max(SHORT_RETRY_MAX_NEW_TOKENS, local_max_new_tokens + 16),
                    ),
                    "max_length": None,
                    "num_beams": max(SHORT_RETRY_NUM_BEAMS, local_num_beams),
                    "length_penalty": 1.15,
                    "do_sample": False,
                }
                retry_min = max(8, int(chunk_duration_sec * 1.5))
                retry_min = min(retry_min, max(1, int(retry_kwargs["max_new_tokens"]) - 2))
                if retry_min > 0:
                    retry_kwargs["min_new_tokens"] = retry_min

                with torch.no_grad():
                    predicted_ids = self.model.generate(**retry_kwargs)
                retry_text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

                if _text_quality_score(retry_text, chunk_duration_sec) >= _text_quality_score(initial_text, chunk_duration_sec):
                    text = retry_text
                else:
                    text = initial_text

            if text:
                segments.append(text)
                logger.info(
                    "Segment %d: %.1fs -> %d chars",
                    len(segments),
                    chunk_duration_sec,
                    len(text),
                )

            if end >= len(audio_array):
                break

        merged = " ".join(segments).strip()
        corrected = _spell_correct_armenian(merged)
        final_text = _apply_common_phrase_fixes(corrected)
        logger.info("ASR output: %d segments | %d chars", len(segments), len(final_text))
        return final_text


# ─── Audio converter ─────────────────────────────────────────────────────────
def convert_to_wav(input_path: str | Path, output_path: str | Path) -> None:
    """
    Converts any audio format to 16 kHz mono PCM WAV using FFmpeg.
    Raises RuntimeError if FFmpeg is not installed or conversion fails.
    """
    cmd = [
        "ffmpeg",
        "-y",                       # Overwrite output silently
        "-i", str(input_path),
        "-ar", "16000",             # Resample to 16 kHz
        "-ac", "1",                 # Mono
        "-sample_fmt", "s16",       # 16-bit PCM
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg conversion failed:\n{result.stderr}"
        )


# ─── Helpers ──────────────────────────────────────────────────────────────────
async def send_typing(update: Update) -> None:
    """Send a 'recording audio' typing indicator to the user."""
    if update.message is None:
        return
    await update.message.chat.send_action(ChatAction.TYPING)


# ─── Handlers ─────────────────────────────────────────────────────────────────
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    mode = _get_mode(context)
    await update.message.reply_text(
        "🎙 Ողջույն! Ես «Ձայնագիր» ճանաչողության բոտ եմ:\n\n"
        "• Ուղարկեք ձայնային հաղորդագրություն\n"
        "• Կամ ձայնային ֆայլ (.ogg / .mp3 / .wav / .m4a)\n\n"
        "Եվ ես կվերծանեմ հայերեն խոսքի:\n\n"
        "Ռեժիմների հրամաններ:\n"
        "/transcribe - ուղիղ վերծանում\n"
        "/grammar - ուղղագրություն/կետադրություն\n"
        "/summarize - կարճ ամփոփում\n\n"
        f"Ընթացիկ ռեժիմը: /{mode}"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    mode = _get_mode(context)
    await update.message.reply_text(
        "Աջակցվող ֆորմատներ: Ձայնային հաղորդագրություններ, .ogg, .mp3, .wav, .m4a, .flac\n"
        f"Մաքսիմալ երկարություն: {int(MAX_AUDIO_SECONDS)} seconds\n"
        f"Chunking: {CHUNK_SECONDS:.1f}s, overlap {CHUNK_OVERLAP_SEC:.1f}s\n"
        f"Մոդել: {MODEL_PATH}\n"
        f"Սարքը: {'CUDA ✅' if torch.cuda.is_available() else 'CPU ⚠️'}\n\n"
        "Մոդերի հրամաններ:\n"
        "/transcribe\n"
        "/grammar\n"
        "/summarize\n\n"
        f"Ընթացիկ ռեժիմը: /{mode}"
    )


async def cmd_transcribe(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    _set_mode(context, MODE_TRANSCRIBE)
    await update.message.reply_text("✅ Ռեժիմը փոխվեց: /transcribe")


async def cmd_grammar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    _set_mode(context, MODE_GRAMMAR)
    await update.message.reply_text("✅ Ռեժիմը փոխվեց: /grammar")


async def cmd_summarize(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    _set_mode(context, MODE_SUMMARIZE)
    await update.message.reply_text("✅ Ռեժիմը փոխվեց: /summarize")


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handles both voice messages (update.message.voice)
    and audio file attachments (update.message.audio).
    """
    transcriber: WhisperTranscriber = context.bot_data["transcriber"]
    if update.message is None:
        return
    message = update.message
    mode = _get_mode(context)
    logger.info("Active mode: %s", mode)

    # Resolve file object from either voice or audio message
    if message.voice:
        file_obj  = message.voice
        file_ext  = ".ogg"
    elif message.audio:
        file_obj  = message.audio
        original  = message.audio.file_name or "audio.ogg"
        file_ext  = Path(original).suffix or ".ogg"
    else:
        await message.reply_text("Խնդրում եմ ուղարկեք ձայնային հաղորդագրություն կամ աջակցվող ձայնային ֆայլ:")
        return

    # Duration guard (Telegram provides duration_seconds for voice)
    duration = getattr(file_obj, "duration", None)
    if duration is not None:
        logger.info("Telegram-reported duration: %ss", duration)
    if duration is not None and duration > MAX_AUDIO_SECONDS:
        await message.reply_text(
            f"⚠️ Աուդիոն շատ երկար է ({duration}վրկ). Մաքսմիալը {int(MAX_AUDIO_SECONDS)}վրկ է."
        )
        return

    await send_typing(update)

    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_path = Path(tmp_dir) / f"input{file_ext}"
        wav_path = Path(tmp_dir) / "audio.wav"

        try:
            # Download from Telegram servers
            tg_file = await file_obj.get_file()
            await tg_file.download_to_drive(str(raw_path))
            logger.info("Downloaded: %s (%.1f KB)", raw_path.name, raw_path.stat().st_size / 1024)

            # Convert to 16 kHz mono WAV
            convert_to_wav(raw_path, wav_path)
            logger.info("Converted to WAV: %s", wav_path)

            # Log actual converted duration to detect upstream truncation.
            try:
                import soundfile as sf
                info = sf.info(str(wav_path))
                wav_duration = float(info.frames) / float(info.samplerate)
                logger.info("WAV duration after conversion: %.2fs", wav_duration)
                if wav_duration > MAX_AUDIO_SECONDS:
                    await message.reply_text(
                        f"⚠️ Աուդիոն շատ երկար է ({wav_duration:.1f}վրկ). Մաքսմիալը {int(MAX_AUDIO_SECONDS)}վրկ է."
                    )
                    return
            except Exception:
                logger.warning("Could not read WAV metadata for duration diagnostics")

            # Transcribe
            await send_typing(update)
            text = manual_validation(transcriber.transcribe(wav_path))
            logger.info("Transcription: %s", text)

            if text:
                text = await get_gemini_response(text)
                logger.info("AI: %s", text)
                rendered = _apply_mode_to_text(text, mode)
                await _reply_mode_text(message, mode, rendered)
            else:
                await message.reply_text("❓ Չի հայտնաբերվել խոսք: Խնդրում եմ փորձեք կրկին.")

        except RuntimeError as e:
            logger.error("FFmpeg error: %s", e)
            await message.reply_text(
                "❌ Failed to convert audio. Ensure FFmpeg is installed:\n"
                "`sudo apt install ffmpeg`"
            )
        except Exception as e:
            logger.exception("Transcription error: %s", e)
            await message.reply_text(f"❌ Վերծանման սխալ:\n{e}")


# ─── Entry point ─────────────────────────────────────────────────────────────
async def register_commands(app) -> None:
    commands = [
        BotCommand("start", "Start bot"),
        BotCommand("help", "Help and settings"),
        BotCommand("transcribe", "Mode: transcription"),
        BotCommand("grammar", "Mode: grammar correction"),
        BotCommand("summarize", "Mode: summary"),
    ]
    try:
        await app.bot.set_my_commands(commands)
    except Exception as exc:
        logger.warning("Could not set Telegram commands: %s", exc)


async def run_bot_async() -> None:
    logger.info("=" * 60)
    logger.info("Armenian Whisper Telegram Bot starting")
    logger.info("Model path : %s", MODEL_PATH)
    if not torch.cuda.is_available():
        logger.error("CUDA is required. CPU fallback is disabled.")
        sys.exit(1)

    logger.info("Device     : CUDA")
    logger.info("GPU        : %s", torch.cuda.get_device_name(0))
    logger.info("VRAM       : %.1f GB", torch.cuda.get_device_properties(0).total_memory / 1e9)
    logger.info("=" * 60)

    # Load model once at startup (not per-request)
    transcriber = WhisperTranscriber(MODEL_PATH)

    app = (
        ApplicationBuilder()
        .token(BOT_TOKEN_STR)
        .build()
    )

    # Store transcriber in bot_data so all handlers can access it
    app.bot_data["transcriber"] = transcriber

    # Register handlers
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help",  cmd_help))
    app.add_handler(CommandHandler("transcribe", cmd_transcribe))
    app.add_handler(CommandHandler("grammar", cmd_grammar))
    app.add_handler(CommandHandler("summarize", cmd_summarize))
    app.add_handler(MessageHandler(filters.VOICE,              handle_audio))
    app.add_handler(MessageHandler(filters.AUDIO,              handle_audio))

    if app.updater is None:
        raise RuntimeError("Application updater is unavailable.")
    updater = app.updater

    await app.initialize()
    await register_commands(app)
    await app.start()
    await updater.start_polling(
        allowed_updates=["message"],
        drop_pending_updates=True,
    )

    logger.info("Bot is running. Press Ctrl+C to stop.")
    try:
        await asyncio.Event().wait()
    finally:
        await updater.stop()
        await app.stop()
        await app.shutdown()


def manual_validation(text: str) -> str:
    """
    Placeholder for any manual validation or filtering of ASR output before sending to user.
    """

    

    return text

def main() -> None:
    global _RUNNING_BOT_TASK

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        if _RUNNING_BOT_TASK and not _RUNNING_BOT_TASK.done():
            logger.info("Bot task is already running in this event loop.")
            return

        logger.info("Detected an active event loop; starting bot in background task.")
        _RUNNING_BOT_TASK = loop.create_task(run_bot_async())
        return

    try:
        asyncio.run(run_bot_async())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")


if __name__ == "__main__":
    main()