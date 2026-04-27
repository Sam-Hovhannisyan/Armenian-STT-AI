from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from datasets import Audio, Dataset, load_from_disk
from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    BitsAndBytesConfig,
    Seq2SeqTrainer,
    TrainerCallback,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.trainer_utils import get_last_checkpoint


@dataclass
class TrainConfig:
    train_manifest: Path
    val_manifest: Path
    output_dir: Path
    base_model: str
    language: str
    task: str
    max_duration_sec: float
    max_steps: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    dataloader_num_workers: int
    dataloader_persistent_workers: bool
    gradient_accumulation_steps: int
    learning_rate: float
    warmup_steps: int
    eval_steps: int
    save_steps: int
    logging_steps: int
    generation_max_length: int
    generation_num_beams: int
    generation_length_penalty: float
    generation_no_repeat_ngram_size: int
    seed: int
    torch_num_threads: int
    processed_cache_dir: Path | None
    save_total_limit: int
    max_artifacts_gb: float


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0

    total = 0
    for root, _, files in os.walk(path):
        root_path = Path(root)
        for name in files:
            file_path = root_path / name
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def parse_optional_path(value: str) -> Path | None:
    v = (value or "").strip().lower()
    if v in {"", "none", "null", "off", "false"}:
        return None
    return Path(value)


class DiskBudgetCallback(TrainerCallback):
    def __init__(self, paths: list[Path], max_gb: float) -> None:
        self.paths = paths
        self.max_bytes = int(max_gb * (1024**3))

    def _check(self) -> None:
        used = sum(directory_size_bytes(p) for p in self.paths)
        if used > self.max_bytes:
            used_gb = used / (1024**3)
            limit_gb = self.max_bytes / (1024**3)
            raise RuntimeError(f"Artifact budget exceeded: {used_gb:.2f} GB > {limit_gb:.2f} GB")

    def on_train_begin(self, args: Seq2SeqTrainingArguments, state: Any, control: Any, **kwargs: Any) -> None:
        self._check()

    def on_save(self, args: Seq2SeqTrainingArguments, state: Any, control: Any, **kwargs: Any) -> None:
        self._check()

    def on_log(self, args: Seq2SeqTrainingArguments, state: Any, control: Any, **kwargs: Any) -> None:
        self._check()


class EvalPlateauStopCallback(TrainerCallback):
    """Stop training when eval metric stops improving for N evaluations."""

    def __init__(self, metric_name: str, patience_evals: int, min_delta: float, greater_is_better: bool) -> None:
        self.metric_name = metric_name
        self.patience_evals = max(1, int(patience_evals))
        self.min_delta = float(min_delta)
        self.greater_is_better = bool(greater_is_better)
        self.best: float | None = None
        self.bad_evals = 0

    def _is_improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.greater_is_better:
            return value > (self.best + self.min_delta)
        return value < (self.best - self.min_delta)

    def on_evaluate(self, args: Seq2SeqTrainingArguments, state: Any, control: Any, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not metrics:
            return
        if self.metric_name not in metrics:
            return

        try:
            current = float(metrics[self.metric_name])
        except Exception:
            return

        if self._is_improved(current):
            self.best = current
            self.bad_evals = 0
            return

        self.bad_evals += 1
        if self.bad_evals >= self.patience_evals:
            print(
                f"Early stop: {self.metric_name} did not improve for {self.bad_evals} eval(s). "
                f"Best={self.best} current={current} min_delta={self.min_delta}"
            )
            control.should_training_stop = True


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


def load_manifest_records(manifest_path: Path, cfg: TrainConfig, project_root: Path) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    dropped = 0

    with manifest_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue

            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                dropped += 1
                continue

            text = str(obj.get("text", "")).strip()
            resolved_audio = resolve_project_audio_path(project_root, str(obj.get("audio_filepath", "")))

            try:
                duration = float(obj.get("duration", -1.0))
            except Exception:
                duration = -1.0

            is_valid = bool(text) and resolved_audio is not None and (0.15 <= duration <= cfg.max_duration_sec)
            if not is_valid:
                dropped += 1
                continue

            kept.append(
                {
                    "text": text,
                    "audio_filepath": resolved_audio,
                    "duration": duration,
                    "line_no": line_no,
                }
            )

    print(f"Loaded {manifest_path.name}: kept={len(kept)} dropped={dropped}")
    return kept


class OnTheFlyWhisperDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict[str, Any]], processor: WhisperProcessor) -> None:
        self.processor = processor
        self.ds = Dataset.from_list(records)
        self.ds = self.ds.cast_column("audio_filepath", Audio(sampling_rate=16000))

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.ds[idx]
        audio = row["audio_filepath"]

        input_features = self.processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
        ).input_features[0]
        labels = self.processor.tokenizer(row["text"]).input_ids

        return {
            "input_features": input_features,
            "labels": labels,
        }


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor: WhisperProcessor) -> None:
        self.processor = processor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        bos = self.processor.tokenizer.bos_token_id
        if bos is not None and labels.shape[1] > 0 and torch.all(labels[:, 0] == bos):
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA from prepared Armenian manifests")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/whisper-large-v3-armenian/lora_adapter_v2"))
    parser.add_argument("--base-model", type=str, default="openai/whisper-large-v3")
    parser.add_argument("--language", type=str, default="hy")
    parser.add_argument("--task", type=str, default="transcribe")
    parser.add_argument("--max-duration-sec", type=float, default=30.0)
    parser.add_argument("--max-steps", type=int, default=2200)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 8) // 2)),
        help="Number of CPU worker processes for DataLoader.",
    )
    parser.add_argument(
        "--dataloader-persistent-workers",
        action="store_true",
        help="Keep DataLoader workers alive between iterations.",
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--generation-max-length", type=int, default=160)
    parser.add_argument("--generation-num-beams", type=int, default=1)
    parser.add_argument("--generation-length-penalty", type=float, default=1.0)
    parser.add_argument("--generation-no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--torch-num-threads",
        type=int,
        default=0,
        help="Optional cap for torch CPU threads. Use 0 to keep PyTorch defaults.",
    )
    parser.add_argument(
        "--processed-cache-dir",
        type=str,
        default="none",
        help="Optional precomputed dataset cache directory. Use 'none' to disable.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="auto",
        help="Checkpoint path, 'auto' for last checkpoint in output_dir/checkpoints, or 'none'.",
    )
    parser.add_argument(
        "--init-adapter",
        type=str,
        default="none",
        help="Optional adapter path to initialize LoRA weights without restoring trainer state.",
    )
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument(
        "--max-artifacts-gb",
        type=float,
        default=50.0,
        help="Hard cap for generated training artifacts (logs/checkpoints/output) in GB.",
    )
    parser.add_argument(
        "--save-full-state",
        action="store_true",
        help="Save optimizer/scheduler state in checkpoints (larger disk usage).",
    )
    parser.add_argument(
        "--disable-load-best-model-at-end",
        action="store_true",
        help="Do not restore best checkpoint at end of training.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run evaluation only.",
    )
    parser.add_argument(
        "--early-stop-patience-evals",
        type=int,
        default=0,
        help="Stop training after this many evals without metric improvement. 0 disables early stop.",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="Minimum metric improvement needed to reset early-stop patience.",
    )
    parser.add_argument(
        "--early-stop-metric",
        type=str,
        default="eval_wer",
        help="Eval metric key to monitor for early stop (for example eval_wer).",
    )
    parser.add_argument(
        "--early-stop-greater-is-better",
        action="store_true",
        help="Use when monitored metric improves by increasing; default assumes lower is better.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this fine-tuning workflow.")

    if args.dataloader_num_workers < 0:
        raise ValueError("dataloader-num-workers must be >= 0")
    if args.torch_num_threads < 0:
        raise ValueError("torch-num-threads must be >= 0")
    if args.generation_num_beams < 1:
        raise ValueError("generation-num-beams must be >= 1")
    if args.generation_no_repeat_ngram_size < 0:
        raise ValueError("generation-no-repeat-ngram-size must be >= 0")
    if args.torch_num_threads > 0:
        torch.set_num_threads(int(args.torch_num_threads))
        print("Torch CPU threads:", torch.get_num_threads())

    project_root = Path.cwd().resolve()
    cfg = TrainConfig(
        train_manifest=(project_root / args.train_manifest).resolve(),
        val_manifest=(project_root / args.val_manifest).resolve(),
        output_dir=(project_root / args.output_dir).resolve(),
        base_model=args.base_model,
        language=args.language,
        task=args.task,
        max_duration_sec=float(args.max_duration_sec),
        max_steps=int(args.max_steps),
        per_device_train_batch_size=int(args.per_device_train_batch_size),
        per_device_eval_batch_size=int(args.per_device_eval_batch_size),
        dataloader_num_workers=max(0, int(args.dataloader_num_workers)),
        dataloader_persistent_workers=bool(args.dataloader_persistent_workers and int(args.dataloader_num_workers) > 0),
        gradient_accumulation_steps=int(args.gradient_accumulation_steps),
        learning_rate=float(args.learning_rate),
        warmup_steps=int(args.warmup_steps),
        eval_steps=int(args.eval_steps),
        save_steps=int(args.save_steps),
        logging_steps=int(args.logging_steps),
        generation_max_length=int(args.generation_max_length),
        generation_num_beams=int(args.generation_num_beams),
        generation_length_penalty=float(args.generation_length_penalty),
        generation_no_repeat_ngram_size=int(args.generation_no_repeat_ngram_size),
        seed=int(args.seed),
        torch_num_threads=int(args.torch_num_threads),
        processed_cache_dir=(project_root / parse_optional_path(args.processed_cache_dir)).resolve()
        if parse_optional_path(args.processed_cache_dir)
        else None,
        save_total_limit=max(1, int(args.save_total_limit)),
        max_artifacts_gb=float(args.max_artifacts_gb),
    )

    if cfg.save_steps % cfg.eval_steps != 0:
        raise ValueError("save_steps must be a round multiple of eval_steps.")

    if not cfg.train_manifest.exists() or not cfg.val_manifest.exists():
        raise FileNotFoundError("Train/validation manifests were not found.")

    print("Loading processor:", cfg.base_model)
    processor = WhisperProcessor.from_pretrained(cfg.base_model, language=cfg.language, task=cfg.task)

    train_rows: int
    val_rows: int

    if cfg.processed_cache_dir and cfg.processed_cache_dir.exists():
        print("Loading processed dataset cache:", cfg.processed_cache_dir)
        ds = load_from_disk(str(cfg.processed_cache_dir))
        train_dataset: Any = ds["train"]
        val_dataset: Any = ds["validation"]
        train_rows = len(train_dataset)
        val_rows = len(val_dataset)
    else:
        if cfg.processed_cache_dir:
            print("Processed cache path not found; running in on-the-fly mode without creating cache:", cfg.processed_cache_dir)
        print("Loading manifests in on-the-fly mode")
        train_records = load_manifest_records(cfg.train_manifest, cfg, project_root)
        val_records = load_manifest_records(cfg.val_manifest, cfg, project_root)
        train_dataset = OnTheFlyWhisperDataset(train_records, processor)
        val_dataset = OnTheFlyWhisperDataset(val_records, processor)
        train_rows = len(train_dataset)
        val_rows = len(val_dataset)

    print("Train rows:", train_rows)
    print("Validation rows:", val_rows)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print("Loading model:", cfg.base_model)
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
    )

    model.config.use_cache = False
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=cfg.language, task=cfg.task)
    model.generation_config.suppress_tokens = []
    model.generation_config.language = cfg.language
    model.generation_config.task = cfg.task
    model.generation_config.num_beams = cfg.generation_num_beams
    model.generation_config.length_penalty = cfg.generation_length_penalty
    model.generation_config.no_repeat_ngram_size = cfg.generation_no_repeat_ngram_size

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )

    init_adapter: Path | None = None
    init_adapter_arg = args.init_adapter.strip().lower()
    if init_adapter_arg not in {"", "none", "null"}:
        raw_init = Path(args.init_adapter)
        if raw_init.is_absolute():
            init_adapter = raw_init.resolve()
        else:
            init_adapter = (project_root / raw_init).resolve()

        if not init_adapter.exists():
            raise FileNotFoundError(f"init-adapter path not found: {init_adapter}")

    if init_adapter is not None:
        print("Initializing LoRA weights from adapter:", init_adapter)
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_text = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_text = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        pred_text = [p.strip() for p in pred_text]
        label_text = [l.strip() for l in label_text]

        return {
            "wer": float(jiwer_wer(label_text, pred_text)),
            "cer": float(jiwer_cer(label_text, pred_text)),
        }

    checkpoints_dir = cfg.output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    training_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "warmup_steps": cfg.warmup_steps,
        "max_steps": cfg.max_steps,
        "eval_strategy": "steps",
        "save_strategy": "steps",
        "eval_steps": cfg.eval_steps,
        "save_steps": cfg.save_steps,
        "logging_steps": cfg.logging_steps,
        "predict_with_generate": True,
        "generation_max_length": cfg.generation_max_length,
        "generation_num_beams": cfg.generation_num_beams,
        "fp16": True,
        "gradient_checkpointing": True,
        "remove_unused_columns": False,
        "disable_tqdm": True,
        "report_to": [],
        "save_total_limit": cfg.save_total_limit,
        "save_only_model": not args.save_full_state,
        "seed": cfg.seed,
        "dataloader_num_workers": cfg.dataloader_num_workers,
        "dataloader_pin_memory": True,
    }

    if cfg.dataloader_num_workers > 0:
        training_kwargs["dataloader_persistent_workers"] = cfg.dataloader_persistent_workers

    if args.disable_load_best_model_at_end:
        training_kwargs["load_best_model_at_end"] = False
    else:
        training_kwargs["load_best_model_at_end"] = True
        training_kwargs["metric_for_best_model"] = "wer"
        training_kwargs["greater_is_better"] = False

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    training_runs_dir = project_root / "data" / "transcription_outputs" / "training_runs"
    disk_budget_callback = DiskBudgetCallback(
        paths=[cfg.output_dir, checkpoints_dir, training_runs_dir],
        max_gb=cfg.max_artifacts_gb,
    )

    callbacks: list[TrainerCallback] = [disk_budget_callback]
    if not args.eval_only and int(args.early_stop_patience_evals) > 0:
        callbacks.append(
            EvalPlateauStopCallback(
                metric_name=str(args.early_stop_metric),
                patience_evals=int(args.early_stop_patience_evals),
                min_delta=float(args.early_stop_min_delta),
                greater_is_better=bool(args.early_stop_greater_is_better),
            )
        )
        print(
            "Enabled early stop callback:",
            {
                "metric": args.early_stop_metric,
                "patience_evals": int(args.early_stop_patience_evals),
                "min_delta": float(args.early_stop_min_delta),
                "greater_is_better": bool(args.early_stop_greater_is_better),
            },
        )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    resume_ckpt: str | None = None
    resume_arg = args.resume_from_checkpoint.strip().lower()
    if resume_arg not in {"", "none"}:
        if resume_arg == "auto":
            resume_ckpt = get_last_checkpoint(str(checkpoints_dir))
        else:
            resume_ckpt = str((project_root / args.resume_from_checkpoint).resolve())

    if args.eval_only and resume_ckpt:
        print("Eval-only mode ignores resume checkpoint:", resume_ckpt)
        resume_ckpt = None

    if resume_ckpt:
        print("Resuming from checkpoint:", resume_ckpt)
    else:
        print("No checkpoint resume requested or found; starting from current model state.")

    train_metrics: dict[str, Any] = {}
    if args.eval_only:
        print("Eval-only mode: skipping training")
    else:
        print("Starting training")
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        train_metrics = train_result.metrics

    print("Running final evaluation")
    eval_metrics = trainer.evaluate()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)

    summary = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "config": {
            **asdict(cfg),
            "train_manifest": str(cfg.train_manifest),
            "val_manifest": str(cfg.val_manifest),
            "output_dir": str(cfg.output_dir),
            "processed_cache_dir": str(cfg.processed_cache_dir) if cfg.processed_cache_dir else None,
            "resume_from_checkpoint": resume_ckpt,
            "init_adapter": str(init_adapter) if init_adapter else None,
            "load_best_model_at_end": not args.disable_load_best_model_at_end,
            "eval_only": bool(args.eval_only),
            "early_stop_patience_evals": int(args.early_stop_patience_evals),
            "early_stop_min_delta": float(args.early_stop_min_delta),
            "early_stop_metric": str(args.early_stop_metric),
            "early_stop_greater_is_better": bool(args.early_stop_greater_is_better),
        },
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "train_rows": train_rows,
        "val_rows": val_rows,
    }

    summary_path = cfg.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved adapter and summary to:", cfg.output_dir)


if __name__ == "__main__":
    main()
