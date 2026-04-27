#!/usr/bin/env python3
"""
Merge LoRA weights into a base Whisper model for faster-whisper compatibility.

Usage:
    python merge_lora_weights.py [ADAPTER_PATH] [OUTPUT_PATH]

Examples:
    # Merge lora_adapter_v9 to models/whisper-large-v3-armenian/merged_v9
    python merge_lora_weights.py models/whisper-large-v3-armenian/lora_adapter_v9_accuracy_strictv2 models/whisper-large-v3-armenian/merged_v9

    # Merge with auto-output (creates 'merged' sibling directory)
    python merge_lora_weights.py models/whisper-large-v3-armenian/lora_adapter
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration

try:
    from peft import PeftModel
except ImportError:
    print("ERROR: peft not installed. Install with: pip install peft")
    sys.exit(1)

logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def get_base_model_name(adapter_path: Path) -> str:
    """Extract base_model_name_or_path from adapter_config.json."""
    config_path = adapter_path / "adapter_config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            base_name = config.get("base_model_name_or_path")
            if isinstance(base_name, str) and base_name.strip():
                return base_name.strip()
        except Exception as e:
            logger.warning(f"Could not read adapter_config.json: {e}")
    
    # Fallback
    return "openai/whisper-large-v3"


def find_latest_checkpoint(adapter_path: Path) -> Path | None:
    """Find the latest checkpoint directory with adapter files."""
    checkpoints_dir = adapter_path / "checkpoints"
    if not checkpoints_dir.exists():
        return None
    
    candidates = []
    for checkpoint in checkpoints_dir.iterdir():
        if not checkpoint.is_dir():
            continue
        if (checkpoint / "adapter_model.safetensors").exists():
            # Extract checkpoint number from name (e.g., "checkpoint-200" -> 200)
            try:
                step = int(checkpoint.name.split("-")[-1])
                candidates.append((step, checkpoint))
            except ValueError:
                continue
    
    if not candidates:
        return None
    
    # Return path to latest checkpoint
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def merge_lora(adapter_path: str | Path, output_path: str | Path | None = None) -> None:
    """
    Merge LoRA adapter into base Whisper model.
    
    Args:
        adapter_path: Path to LoRA adapter directory (can be root or checkpoint dir)
        output_path: Output directory for merged model. If None, creates 'merged' sibling.
    """
    adapter_path = Path(adapter_path)
    
    if not adapter_path.exists():
        logger.error(f"Adapter path does not exist: {adapter_path}")
        sys.exit(1)
    
    # Check for adapter files at root
    actual_adapter_path = adapter_path
    if not (adapter_path / "adapter_model.safetensors").exists():
        # Try to find latest checkpoint
        checkpoint_path = find_latest_checkpoint(adapter_path)
        if checkpoint_path is None:
            logger.error(f"No adapter_model.safetensors found in {adapter_path} or its checkpoints/")
            sys.exit(1)
        actual_adapter_path = checkpoint_path
        logger.info(f"Found checkpoint: {checkpoint_path.name}")
    
    # Determine output path
    if output_path is None:
        parent = adapter_path.parent
        output_path = parent / "merged"
    else:
        output_path = Path(output_path)
    
    output_path.mkdir(parents=True, exist_ok=True)
    # Get base model name from adapter config
    base_model_name = get_base_model_name(actual_adapter_path)
    logger.info(f"Base model: {base_model_name}")
    logger.info(f"LoRA adapter: {actual_adapter_path}")
    logger.info(f"Output path: {output_path}")
    
    # Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load base model
    logger.info("Loading base model...")
    base_model = WhisperForConditionalGeneration.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map={"": 0} if device == "cuda" else "cpu",
        low_cpu_mem_usage=True,
    )
    
    # Load LoRA adapter
    logger.info("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, str(actual_adapter_path))
    
    # Merge LoRA weights into base model
    logger.info("Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()
    
    # Save merged model
    logger.info("Saving merged model...")
    merged_model.save_pretrained(str(output_path), safe_serialization=True)
    
    # Also copy processor/tokenizer files if present
    for file in ["tokenizer.json", "processor_config.json", "preprocessor_config.json", "config.json"]:
        src = actual_adapter_path / file
        if src.exists():
            dst = output_path / file
            dst.write_bytes(src.read_bytes())
            logger.info(f"Copied {file}")
    
    logger.info(f"✓ Merge complete! Merged model saved to: {output_path}")
    logger.info(f"\nTo use with faster-whisper, set:")
    logger.info(f"  export MODEL_PATH={output_path}")
    logger.info(f"  export USE_FASTER_WHISPER=1")
    logger.info(f"  python bot.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge LoRA weights into base Whisper model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Merge with auto-output (creates 'merged' sibling)
  python merge_lora_weights.py models/whisper-large-v3-armenian/lora_adapter

  # Merge to specific output directory
  python merge_lora_weights.py models/whisper-large-v3-armenian/lora_adapter_v9_accuracy_strictv2 models/whisper-large-v3-armenian/merged_v9
        """,
    )
    parser.add_argument("adapter_path", help="Path to LoRA adapter directory")
    parser.add_argument("output_path", nargs="?", default=None, help="Output directory for merged model (optional)")
    
    args = parser.parse_args()
    merge_lora(args.adapter_path, args.output_path)
