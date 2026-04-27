from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ARMENIAN_LETTER_RE = re.compile(r"[\u0531-\u0556\u0561-\u0587]")


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def has_repeated_char_run(text: str, max_allowed_run: int) -> bool:
    if max_allowed_run <= 0:
        return False

    run = 0
    prev = ""
    for ch in text:
        if ch == prev:
            run += 1
        else:
            prev = ch
            run = 1
        if run > max_allowed_run:
            return True
    return False


def count_words(text: str) -> int:
    return len([w for w in text.split(" ") if w])


def resolve_project_audio_path(project_root: Path, raw_path: str) -> str | None:
    value = (raw_path or "").strip()
    if not value:
        return None

    p = Path(value)
    candidates: list[Path] = []

    if p.is_absolute():
        candidates.append(p)
        candidates.append(project_root / str(p).lstrip("/"))
    else:
        candidates.append(project_root / p)

    if value.startswith("/data/"):
        candidates.append(project_root / value.lstrip("/"))

    for c in candidates:
        if c.exists():
            return str(c.resolve())

    return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
    return rows


def infer_source(row: dict[str, Any], audio_path: str) -> str:
    dataset = str(row.get("dataset", "")).strip().lower()
    if dataset:
        return dataset

    low = audio_path.lower()
    if "hossep-dolatian-data" in low:
        return "hossep-dolatian-data"
    if "audiobooks-encoded-data" in low:
        return "audiobooks-encoded-data"
    if "fleurs-hy-am" in low or "google/fleurs" in low:
        return "google/fleurs"
    if "/pitched/" in low or "/data/pitched/" in low:
        return "pitched"
    return "unknown"


def _normalize_variety_token(value: str) -> str:
    low = str(value or "").strip().lower()
    if not low:
        return ""

    if low in {
        "ea",
        "eastern",
        "eastern-armenian",
        "eastern_armenian",
        "armenian-eastern",
        "hy-ea",
    }:
        return "EA"

    if low in {
        "wa",
        "western",
        "western-armenian",
        "western_armenian",
        "armenian-western",
        "hy-wa",
    }:
        return "WA"

    return ""


def _infer_from_path_like(value: str) -> str:
    low = str(value or "").strip().lower().replace("\\", "/")
    if not low:
        return ""

    # Prefer strict path/component checks to avoid accidental matches in words.
    if "/ea/" in low or "/eastern/" in low or re.search(r"(^|[^a-z])ea([^a-z]|$)", low):
        return "EA"
    if "/wa/" in low or "/western/" in low or re.search(r"(^|[^a-z])wa([^a-z]|$)", low):
        return "WA"
    return ""


def infer_armenian_variety(row: dict[str, Any], audio_path: str) -> str:
    for key in ("condition", "dialect", "variety", "accent", "language_variant", "armenian_variant"):
        token = _normalize_variety_token(str(row.get(key, "")))
        if token:
            return token

    for key in ("subset", "split", "partition", "group", "audio_filepath", "source_wav", "source_txt"):
        token = _infer_from_path_like(str(row.get(key, "")))
        if token:
            return token

    return _infer_from_path_like(audio_path)


def infer_hossep_condition(row: dict[str, Any], audio_path: str) -> str:
    return infer_armenian_variety(row, audio_path)


def normalize_rows(
    rows: list[dict[str, Any]],
    project_root: Path,
    min_duration: float,
    max_duration: float,
    armenian_target: str,
    min_text_chars: int,
    max_text_chars: int,
    min_chars_per_sec: float,
    max_chars_per_sec: float,
    min_words_per_sec: float,
    max_words_per_sec: float,
    max_repeated_char_run: int,
    require_armenian_letters: bool,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    out: list[dict[str, Any]] = []
    dropped = 0
    dropped_reasons: Counter[str] = Counter()

    for row in rows:
        text = normalize_text(str(row.get("text", "")))
        resolved_audio = resolve_project_audio_path(project_root, str(row.get("audio_filepath", "")))

        try:
            duration = float(row.get("duration", -1.0))
        except Exception:
            duration = -1.0

        if not text:
            dropped += 1
            dropped_reasons["empty_text"] += 1
            continue
        if resolved_audio is None:
            dropped += 1
            dropped_reasons["missing_audio"] += 1
            continue
        if not (min_duration <= duration <= max_duration):
            dropped += 1
            dropped_reasons["duration_out_of_range"] += 1
            continue

        text_len = len(text)
        if not (min_text_chars <= text_len <= max_text_chars):
            dropped += 1
            dropped_reasons["text_len_out_of_range"] += 1
            continue

        if require_armenian_letters and not ARMENIAN_LETTER_RE.search(text):
            dropped += 1
            dropped_reasons["no_armenian_letters"] += 1
            continue

        chars_per_sec = text_len / duration if duration > 0 else 0.0
        if not (min_chars_per_sec <= chars_per_sec <= max_chars_per_sec):
            dropped += 1
            dropped_reasons["chars_per_sec_out_of_range"] += 1
            continue

        words_per_sec = count_words(text) / duration if duration > 0 else 0.0
        if not (min_words_per_sec <= words_per_sec <= max_words_per_sec):
            dropped += 1
            dropped_reasons["words_per_sec_out_of_range"] += 1
            continue

        if has_repeated_char_run(text, max_repeated_char_run):
            dropped += 1
            dropped_reasons["excessive_char_repeat"] += 1
            continue

        source = infer_source(row, resolved_audio)
        variety = infer_armenian_variety(row, resolved_audio)
        if armenian_target != "mixed":
            if armenian_target == "ea-only" and variety == "WA":
                dropped += 1
                dropped_reasons["filtered_wa_for_ea_target"] += 1
                continue
            if armenian_target == "wa-only" and variety == "EA":
                dropped += 1
                dropped_reasons["filtered_ea_for_wa_target"] += 1
                continue

            # Keep strict filtering for Hossep because it is intentionally dialect-mixed.
            if source == "hossep-dolatian-data" and not variety:
                dropped += 1
                dropped_reasons["hossep_unknown_variety"] += 1
                continue

        out.append(
            {
                "text": text,
                "audio_filepath": resolved_audio,
                "duration": round(duration, 6),
            }
        )

    return out, dropped, dict(sorted(dropped_reasons.items()))


def summarize_sources(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        counts[infer_source(row, str(row.get("audio_filepath", "")))] += 1
    return dict(sorted(counts.items()))


def summarize_hossep_conditions(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        audio_path = str(row.get("audio_filepath", ""))
        if infer_source(row, audio_path) != "hossep-dolatian-data":
            continue
        condition = infer_hossep_condition(row, audio_path) or "UNKNOWN"
        counts[condition] += 1
    return dict(sorted(counts.items()))


def split_rows(rows: list[dict[str, Any]], val_ratio: float, seed: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []

    for row in rows:
        key = f"{seed}:{row['audio_filepath']}"
        frac = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) / float(16**32)
        if frac < val_ratio:
            val.append(row)
        else:
            train.append(row)

    if not val and len(rows) >= 10:
        val = [train.pop()]

    return train, val


def dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["audio_filepath"], row["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact train/val manifests from data directory sources")
    parser.add_argument("--pitched-manifest", type=Path, default=Path("data/pitched.jsonl"))
    parser.add_argument(
        "--external-train-manifest",
        type=Path,
        default=Path("data/transcription_outputs/prepared_manifests/combined_recommended_train.minimal.jsonl"),
    )
    parser.add_argument(
        "--external-val-manifest",
        type=Path,
        default=Path("data/transcription_outputs/prepared_manifests/combined_recommended_val.minimal.jsonl"),
    )
    parser.add_argument("--pitched-val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=str, default="stt-ai-arm-data-dir-v1")
    parser.add_argument("--min-duration", type=float, default=0.15)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--min-text-chars", type=int, default=2)
    parser.add_argument("--max-text-chars", type=int, default=320)
    parser.add_argument("--min-chars-per-sec", type=float, default=2.5)
    parser.add_argument("--max-chars-per-sec", type=float, default=18.0)
    parser.add_argument("--min-words-per-sec", type=float, default=0.35)
    parser.add_argument("--max-words-per-sec", type=float, default=3.5)
    parser.add_argument("--max-repeated-char-run", type=int, default=8)
    parser.add_argument(
        "--require-armenian-letters",
        action="store_true",
        help="Drop rows without Armenian letters in transcript text.",
    )
    parser.add_argument(
        "--quality-profile",
        type=str,
        choices=["standard", "strict", "strict-v2"],
        default="standard",
        help="standard keeps current behavior; strict and strict-v2 remove likely noisy alignments more aggressively.",
    )
    parser.add_argument(
        "--armenian-target",
        type=str,
        default="mixed",
        choices=["mixed", "ea-only", "wa-only"],
        help="Filter Hossep samples by Armenian variety; mixed keeps both EA and WA.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/transcription_outputs/compact_manifests"))
    args = parser.parse_args()

    min_duration = float(args.min_duration)
    max_duration = float(args.max_duration)
    min_text_chars = int(args.min_text_chars)
    max_text_chars = int(args.max_text_chars)
    min_chars_per_sec = float(args.min_chars_per_sec)
    max_chars_per_sec = float(args.max_chars_per_sec)
    min_words_per_sec = float(args.min_words_per_sec)
    max_words_per_sec = float(args.max_words_per_sec)
    max_repeated_char_run = int(args.max_repeated_char_run)
    require_armenian_letters = bool(args.require_armenian_letters)

    if args.quality_profile == "strict":
        min_text_chars = max(min_text_chars, 4)
        max_text_chars = min(max_text_chars, 300)
        min_chars_per_sec = max(min_chars_per_sec, 3.0)
        max_chars_per_sec = min(max_chars_per_sec, 17.5)
        min_words_per_sec = max(min_words_per_sec, 0.5)
        max_words_per_sec = min(max_words_per_sec, 3.2)
        max_repeated_char_run = min(max_repeated_char_run, 6)
        require_armenian_letters = True
    elif args.quality_profile == "strict-v2":
        min_duration = max(min_duration, 0.5)
        max_duration = min(max_duration, 22.0)
        min_text_chars = max(min_text_chars, 8)
        max_text_chars = min(max_text_chars, 240)
        min_chars_per_sec = max(min_chars_per_sec, 4.2)
        max_chars_per_sec = min(max_chars_per_sec, 15.8)
        min_words_per_sec = max(min_words_per_sec, 0.65)
        max_words_per_sec = min(max_words_per_sec, 2.8)
        max_repeated_char_run = min(max_repeated_char_run, 4)
        require_armenian_letters = True

    if min_duration <= 0:
        raise ValueError("min-duration must be > 0")
    if max_duration < min_duration:
        raise ValueError("max-duration must be >= min-duration")

    if min_text_chars < 1:
        raise ValueError("min-text-chars must be >= 1")
    if max_text_chars < min_text_chars:
        raise ValueError("max-text-chars must be >= min-text-chars")
    if min_chars_per_sec <= 0:
        raise ValueError("min-chars-per-sec must be > 0")
    if max_chars_per_sec < min_chars_per_sec:
        raise ValueError("max-chars-per-sec must be >= min-chars-per-sec")
    if min_words_per_sec <= 0:
        raise ValueError("min-words-per-sec must be > 0")
    if max_words_per_sec < min_words_per_sec:
        raise ValueError("max-words-per-sec must be >= min-words-per-sec")
    if max_repeated_char_run < 1:
        raise ValueError("max-repeated-char-run must be >= 1")

    project_root = Path.cwd().resolve()

    pitched_path = (project_root / args.pitched_manifest).resolve()
    ext_train_path = (project_root / args.external_train_manifest).resolve()
    ext_val_path = (project_root / args.external_val_manifest).resolve()

    if not pitched_path.exists():
        raise FileNotFoundError(f"Missing pitched manifest: {pitched_path}")

    pitched_raw = read_jsonl(pitched_path)
    pitched_rows, pitched_dropped, pitched_drop_reasons = normalize_rows(
        pitched_raw,
        project_root=project_root,
        min_duration=min_duration,
        max_duration=max_duration,
        armenian_target="mixed",
        min_text_chars=min_text_chars,
        max_text_chars=max_text_chars,
        min_chars_per_sec=min_chars_per_sec,
        max_chars_per_sec=max_chars_per_sec,
        min_words_per_sec=min_words_per_sec,
        max_words_per_sec=max_words_per_sec,
        max_repeated_char_run=max_repeated_char_run,
        require_armenian_letters=require_armenian_letters,
    )
    pitched_train, pitched_val = split_rows(
        pitched_rows,
        val_ratio=float(args.pitched_val_ratio),
        seed=args.seed,
    )

    external_train: list[dict[str, Any]] = []
    external_val: list[dict[str, Any]] = []
    external_dropped = 0
    external_drop_reasons: dict[str, int] = {}

    if ext_train_path.exists() and ext_val_path.exists():
        ext_train_raw = read_jsonl(ext_train_path)
        ext_val_raw = read_jsonl(ext_val_path)
        external_train, dropped_train, dropped_train_reasons = normalize_rows(
            ext_train_raw,
            project_root=project_root,
            min_duration=min_duration,
            max_duration=max_duration,
            armenian_target=args.armenian_target,
            min_text_chars=min_text_chars,
            max_text_chars=max_text_chars,
            min_chars_per_sec=min_chars_per_sec,
            max_chars_per_sec=max_chars_per_sec,
            min_words_per_sec=min_words_per_sec,
            max_words_per_sec=max_words_per_sec,
            max_repeated_char_run=max_repeated_char_run,
            require_armenian_letters=require_armenian_letters,
        )
        external_val, dropped_val, dropped_val_reasons = normalize_rows(
            ext_val_raw,
            project_root=project_root,
            min_duration=min_duration,
            max_duration=max_duration,
            armenian_target=args.armenian_target,
            min_text_chars=min_text_chars,
            max_text_chars=max_text_chars,
            min_chars_per_sec=min_chars_per_sec,
            max_chars_per_sec=max_chars_per_sec,
            min_words_per_sec=min_words_per_sec,
            max_words_per_sec=max_words_per_sec,
            max_repeated_char_run=max_repeated_char_run,
            require_armenian_letters=require_armenian_letters,
        )
        external_dropped = dropped_train + dropped_val
        external_drop_reasons = dict(sorted((Counter(dropped_train_reasons) + Counter(dropped_val_reasons)).items()))

    train_rows = dedupe_rows(external_train + pitched_train)
    val_rows = dedupe_rows(external_val + pitched_val)

    train_audio = {r["audio_filepath"] for r in train_rows}
    val_rows = [r for r in val_rows if r["audio_filepath"] not in train_audio]

    output_dir = (project_root / args.output_dir).resolve()
    train_out = output_dir / "from_data_dir_train.minimal.jsonl"
    val_out = output_dir / "from_data_dir_val.minimal.jsonl"
    report_out = output_dir / "from_data_dir_report.json"

    write_jsonl(train_out, train_rows)
    write_jsonl(val_out, val_rows)

    report = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "pitched_manifest": str(pitched_path),
        "external_train_manifest": str(ext_train_path),
        "external_val_manifest": str(ext_val_path),
        "counts": {
            "pitched_raw": len(pitched_raw),
            "pitched_kept": len(pitched_rows),
            "pitched_dropped": pitched_dropped,
            "pitched_drop_reasons": pitched_drop_reasons,
            "pitched_train": len(pitched_train),
            "pitched_val": len(pitched_val),
            "external_train_kept": len(external_train),
            "external_val_kept": len(external_val),
            "external_dropped": external_dropped,
            "external_drop_reasons": external_drop_reasons,
            "final_train": len(train_rows),
            "final_val": len(val_rows),
        },
        "composition": {
            "final_train_sources": summarize_sources(train_rows),
            "final_val_sources": summarize_sources(val_rows),
            "final_train_hossep_conditions": summarize_hossep_conditions(train_rows),
            "final_val_hossep_conditions": summarize_hossep_conditions(val_rows),
        },
        "outputs": {
            "train_manifest": str(train_out),
            "val_manifest": str(val_out),
            "report": str(report_out),
        },
        "constraints": {
            "min_duration": min_duration,
            "max_duration": max_duration,
            "min_text_chars": min_text_chars,
            "max_text_chars": max_text_chars,
            "min_chars_per_sec": min_chars_per_sec,
            "max_chars_per_sec": max_chars_per_sec,
            "min_words_per_sec": min_words_per_sec,
            "max_words_per_sec": max_words_per_sec,
            "max_repeated_char_run": max_repeated_char_run,
            "require_armenian_letters": require_armenian_letters,
            "quality_profile": args.quality_profile,
            "pitched_val_ratio": float(args.pitched_val_ratio),
            "armenian_target": args.armenian_target,
            "seed": args.seed,
        },
    }
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Saved compact manifests:")
    print(train_out)
    print(val_out)
    print("Rows:", len(train_rows), "train /", len(val_rows), "val")


if __name__ == "__main__":
    main()
