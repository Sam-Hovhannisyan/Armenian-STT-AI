from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import soundfile as sf


ARMENIAN_RE = re.compile(r"[\u0531-\u0587]")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class PrepConfig:
    project_root: Path
    output_dir: Path
    min_duration: float
    max_duration: float
    min_armenian_chars: int
    val_ratio: float
    split_seed: str


def to_posix_under_project(project_root: Path, path: Path) -> str:
    rel = path.resolve().relative_to(project_root.resolve())
    return "/" + rel.as_posix()


def read_text_file(path: Path) -> str:
    encodings = ["utf-8", "utf-8-sig", "cp1251", "cp1252"]
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def clean_text(text: str) -> str:
    text = text.replace("\ufeff", " ")
    text = text.replace("\u200b", " ")
    text = text.replace("\u2060", " ")
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def audio_duration_seconds(path: Path) -> float | None:
    try:
        info = sf.info(str(path))
    except Exception:
        return None

    if info.samplerate <= 0:
        return None
    return float(info.frames) / float(info.samplerate)


def should_reject(text: str, duration: float | None, cfg: PrepConfig) -> list[str]:
    reasons: list[str] = []

    if not text:
        reasons.append("empty_text")
    else:
        armenian_chars = len(ARMENIAN_RE.findall(text))
        if armenian_chars < cfg.min_armenian_chars:
            reasons.append("too_few_armenian_chars")

    if duration is None:
        reasons.append("duration_unreadable")
    else:
        if duration < cfg.min_duration or duration > cfg.max_duration:
            reasons.append("duration_out_of_range")

    return reasons


def split_train_val(records: list[dict[str, Any]], val_ratio: float, seed: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not records:
        return [], []

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for rec in records:
        key = f"{seed}:{rec['audio_filepath']}"
        frac = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) / float(16**32)
        if frac < val_ratio:
            val.append(rec)
        else:
            train.append(rec)

    if not val and len(records) >= 10:
        val = [train.pop()]

    return train, val


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def to_minimal_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    minimal: list[dict[str, Any]] = []
    for rec in records:
        minimal.append(
            {
                "text": rec["text"],
                "audio_filepath": rec["audio_filepath"],
                "duration": rec["duration"],
            }
        )
    return minimal


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "rows": 0,
            "hours": 0.0,
            "avg_duration_sec": 0.0,
            "avg_text_chars": 0.0,
        }

    durations = [float(r["duration"]) for r in records]
    text_chars = [len(str(r["text"])) for r in records]
    return {
        "rows": len(records),
        "hours": round(sum(durations) / 3600.0, 3),
        "avg_duration_sec": round(sum(durations) / len(durations), 3),
        "avg_text_chars": round(sum(text_chars) / len(text_chars), 3),
    }


def prepare_audiobooks(cfg: PrepConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    dataset_root = cfg.project_root / "data" / "audiobooks-encoded-data"
    texts_dir = dataset_root / "texts"
    audios_dir = dataset_root / "audios"

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for txt_path in sorted(texts_dir.glob("*.txt")):
        utt_id = txt_path.stem
        wav_path = audios_dir / f"{utt_id}.wav"

        if not wav_path.exists():
            rejected.append(
                {
                    "dataset": "audiobooks-encoded-data",
                    "source_txt": str(txt_path.relative_to(cfg.project_root)),
                    "source_wav": str(wav_path.relative_to(cfg.project_root)),
                    "reason": "missing_audio",
                }
            )
            continue

        text = clean_text(read_text_file(txt_path))
        duration = audio_duration_seconds(wav_path)
        reasons = should_reject(text, duration, cfg)

        if reasons:
            rejected.append(
                {
                    "dataset": "audiobooks-encoded-data",
                    "utt_id": utt_id,
                    "source_txt": str(txt_path.relative_to(cfg.project_root)),
                    "source_wav": str(wav_path.relative_to(cfg.project_root)),
                    "text": text,
                    "duration": duration,
                    "reason": ",".join(reasons),
                }
            )
            continue

        accepted.append(
            {
                "text": text,
                "audio_filepath": to_posix_under_project(cfg.project_root, wav_path),
                "duration": round(float(duration), 6),
                "dataset": "audiobooks-encoded-data",
                "subset": "default",
                "utt_id": utt_id,
                "source_txt": str(txt_path.relative_to(cfg.project_root)),
                "source_wav": str(wav_path.relative_to(cfg.project_root)),
            }
        )

    stats = {
        "total_txt": len(list(texts_dir.glob("*.txt"))),
        "total_wav": len(list(audios_dir.glob("*.wav"))),
        "accepted": summarize(accepted),
        "rejected_rows": len(rejected),
    }
    return accepted, rejected, stats


def parse_hossep_metadata(project_root: Path, txt_path: Path) -> tuple[str, str, str]:
    rel_parts = txt_path.relative_to(project_root / "data" / "hossep-dolatian-data").parts
    issue_tier = rel_parts[0] if len(rel_parts) > 0 else "unknown"
    condition = rel_parts[1] if len(rel_parts) > 1 else "unknown"
    dialect = rel_parts[2] if len(rel_parts) > 2 else "unknown"
    return issue_tier, condition, dialect


def prepare_hossep(cfg: PrepConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    dataset_root = cfg.project_root / "data" / "hossep-dolatian-data"

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    txt_files = sorted(dataset_root.rglob("*.txt"))
    for txt_path in txt_files:
        wav_path = txt_path.with_suffix(".wav")
        issue_tier, condition, dialect = parse_hossep_metadata(cfg.project_root, txt_path)
        utt_id = txt_path.stem

        if not wav_path.exists():
            rejected.append(
                {
                    "dataset": "hossep-dolatian-data",
                    "issue_tier": issue_tier,
                    "source_txt": str(txt_path.relative_to(cfg.project_root)),
                    "source_wav": str(wav_path.relative_to(cfg.project_root)),
                    "reason": "missing_audio",
                }
            )
            continue

        text = clean_text(read_text_file(txt_path))
        duration = audio_duration_seconds(wav_path)
        reasons = should_reject(text, duration, cfg)

        if reasons:
            rejected.append(
                {
                    "dataset": "hossep-dolatian-data",
                    "issue_tier": issue_tier,
                    "condition": condition,
                    "dialect": dialect,
                    "utt_id": utt_id,
                    "source_txt": str(txt_path.relative_to(cfg.project_root)),
                    "source_wav": str(wav_path.relative_to(cfg.project_root)),
                    "text": text,
                    "duration": duration,
                    "reason": ",".join(reasons),
                }
            )
            continue

        accepted.append(
            {
                "text": text,
                "audio_filepath": to_posix_under_project(cfg.project_root, wav_path),
                "duration": round(float(duration), 6),
                "dataset": "hossep-dolatian-data",
                "subset": issue_tier,
                "condition": condition,
                "dialect": dialect,
                "utt_id": utt_id,
                "source_txt": str(txt_path.relative_to(cfg.project_root)),
                "source_wav": str(wav_path.relative_to(cfg.project_root)),
            }
        )

    by_tier: dict[str, list[dict[str, Any]]] = {
        "data-few-issues": [],
        "data-moderate-issues": [],
        "data-severe-issues": [],
    }
    for rec in accepted:
        by_tier.setdefault(rec["subset"], []).append(rec)

    stats = {
        "total_txt": len(txt_files),
        "total_wav": len(list(dataset_root.rglob("*.wav"))),
        "accepted": summarize(accepted),
        "accepted_by_tier": {k: summarize(v) for k, v in by_tier.items()},
        "rejected_rows": len(rejected),
    }
    return accepted, rejected, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare external Armenian datasets into train-ready JSONL manifests.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("data/transcription_outputs/prepared_manifests"))
    parser.add_argument("--min-duration", type=float, default=0.15)
    parser.add_argument("--max-duration", type=float, default=120.0)
    parser.add_argument("--min-armenian-chars", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--split-seed", type=str, default="stt_ai_arm_2026")
    args = parser.parse_args()

    cfg = PrepConfig(
        project_root=args.project_root.resolve(),
        output_dir=(args.project_root / args.output_dir).resolve(),
        min_duration=float(args.min_duration),
        max_duration=float(args.max_duration),
        min_armenian_chars=int(args.min_armenian_chars),
        val_ratio=float(args.val_ratio),
        split_seed=args.split_seed,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    audio_rows, audio_rejected, audio_stats = prepare_audiobooks(cfg)
    hossep_rows, hossep_rejected, hossep_stats = prepare_hossep(cfg)

    few = [r for r in hossep_rows if r["subset"] == "data-few-issues"]
    moderate = [r for r in hossep_rows if r["subset"] == "data-moderate-issues"]
    severe = [r for r in hossep_rows if r["subset"] == "data-severe-issues"]

    recommended = audio_rows + few
    robust = audio_rows + few + moderate
    all_rows = audio_rows + hossep_rows

    outputs: dict[str, Path] = {
        "audiobooks_all": cfg.output_dir / "audiobooks_encoded_all.jsonl",
        "audiobooks_rejected": cfg.output_dir / "audiobooks_encoded_rejected.jsonl",
        "hossep_all": cfg.output_dir / "hossep_dolatian_all.jsonl",
        "hossep_few": cfg.output_dir / "hossep_dolatian_few_issues.jsonl",
        "hossep_moderate": cfg.output_dir / "hossep_dolatian_moderate_issues.jsonl",
        "hossep_severe": cfg.output_dir / "hossep_dolatian_severe_issues.jsonl",
        "hossep_rejected": cfg.output_dir / "hossep_dolatian_rejected.jsonl",
        "recommended_all": cfg.output_dir / "combined_recommended_all.jsonl",
        "recommended_train": cfg.output_dir / "combined_recommended_train.jsonl",
        "recommended_val": cfg.output_dir / "combined_recommended_val.jsonl",
        "robust_all": cfg.output_dir / "combined_robust_all.jsonl",
        "robust_train": cfg.output_dir / "combined_robust_train.jsonl",
        "robust_val": cfg.output_dir / "combined_robust_val.jsonl",
        "all_all": cfg.output_dir / "combined_all_quality_tiers.jsonl",
        "all_train": cfg.output_dir / "combined_all_quality_tiers_train.jsonl",
        "all_val": cfg.output_dir / "combined_all_quality_tiers_val.jsonl",
        "report": cfg.output_dir / "preparation_report.json",
    }

    write_jsonl(outputs["audiobooks_all"], audio_rows)
    write_jsonl(outputs["audiobooks_rejected"], audio_rejected)
    write_jsonl(outputs["hossep_all"], hossep_rows)
    write_jsonl(outputs["hossep_few"], few)
    write_jsonl(outputs["hossep_moderate"], moderate)
    write_jsonl(outputs["hossep_severe"], severe)
    write_jsonl(outputs["hossep_rejected"], hossep_rejected)
    write_jsonl(outputs["recommended_all"], recommended)
    write_jsonl(outputs["robust_all"], robust)
    write_jsonl(outputs["all_all"], all_rows)

    rec_train, rec_val = split_train_val(recommended, cfg.val_ratio, cfg.split_seed)
    rob_train, rob_val = split_train_val(robust, cfg.val_ratio, cfg.split_seed)
    all_train, all_val = split_train_val(all_rows, cfg.val_ratio, cfg.split_seed)

    write_jsonl(outputs["recommended_train"], rec_train)
    write_jsonl(outputs["recommended_val"], rec_val)
    write_jsonl(outputs["robust_train"], rob_train)
    write_jsonl(outputs["robust_val"], rob_val)
    write_jsonl(outputs["all_train"], all_train)
    write_jsonl(outputs["all_val"], all_val)

    minimal_outputs: dict[str, Path] = {}
    for key, path in outputs.items():
        if key.endswith("rejected") or key == "report":
            continue

        minimal_path = path.with_name(path.stem + ".minimal.jsonl")
        minimal_outputs[f"{key}_minimal"] = minimal_path

    source_records: dict[str, list[dict[str, Any]]] = {
        "audiobooks_all": audio_rows,
        "hossep_all": hossep_rows,
        "hossep_few": few,
        "hossep_moderate": moderate,
        "hossep_severe": severe,
        "recommended_all": recommended,
        "recommended_train": rec_train,
        "recommended_val": rec_val,
        "robust_all": robust,
        "robust_train": rob_train,
        "robust_val": rob_val,
        "all_all": all_rows,
        "all_train": all_train,
        "all_val": all_val,
    }

    for key, records in source_records.items():
        minimal_key = f"{key}_minimal"
        if minimal_key in minimal_outputs:
            write_jsonl(minimal_outputs[minimal_key], to_minimal_records(records))

    report = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "settings": {
            "min_duration": cfg.min_duration,
            "max_duration": cfg.max_duration,
            "min_armenian_chars": cfg.min_armenian_chars,
            "val_ratio": cfg.val_ratio,
            "split_seed": cfg.split_seed,
        },
        "datasets": {
            "audiobooks_encoded": audio_stats,
            "hossep_dolatian": hossep_stats,
            "recommended_for_training": summarize(recommended),
            "robust_for_training": summarize(robust),
            "all_quality_tiers": summarize(all_rows),
            "recommended_split": {
                "train": summarize(rec_train),
                "val": summarize(rec_val),
            },
            "robust_split": {
                "train": summarize(rob_train),
                "val": summarize(rob_val),
            },
            "all_split": {
                "train": summarize(all_train),
                "val": summarize(all_val),
            },
        },
        "outputs": {k: str(v.relative_to(cfg.project_root)) for k, v in outputs.items()},
        "minimal_outputs": {k: str(v.relative_to(cfg.project_root)) for k, v in minimal_outputs.items()},
    }

    outputs["report"].write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Prepared dataset manifests:")
    for k, path in outputs.items():
        print(f" - {k}: {path}")
    print("\nKey summary:")
    print(json.dumps(report["datasets"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
