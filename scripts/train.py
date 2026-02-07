#!/usr/bin/env python3
"""Train a sequence classifier using prompt-based PEFT methods.

Supports Prompt Tuning, Prefix Tuning, and P-Tuning for tasks like
paraphrase detection (MRPC), sentiment analysis (SST-2), and more.

Usage:
    # Using a config file:
    python scripts/train.py --config config/prompt_tuning.yaml

    # Using command-line arguments:
    python scripts/train.py \\
        --model_name_or_path roberta-base \\
        --peft_method prompt_tuning \\
        --num_virtual_tokens 20 \\
        --output_dir outputs/prompt_tuning

    # Using a config file with overrides:
    python scripts/train.py --config config/p_tuning.yaml --num_epochs 10
"""

import argparse
import logging
import sys
from pathlib import Path

from accelerate import Accelerator, DistributedDataParallelKwargs
from transformers import set_seed

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_classification_data
from src.models.peft_classifier import build_peft_config, load_peft_model
from src.training.trainer import train_model
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="HuggingFace model identifier or local path (default: roberta-base).",
    )
    parser.add_argument(
        "--peft_method",
        type=str,
        default=None,
        choices=["prompt_tuning", "prefix_tuning", "p_tuning"],
        help="PEFT method to use (default: prompt_tuning).",
    )
    parser.add_argument(
        "--num_virtual_tokens",
        type=int,
        default=None,
        help="Number of virtual tokens (default: 20).",
    )
    parser.add_argument(
        "--encoder_hidden_size",
        type=int,
        default=None,
        help="Hidden size for prefix/p-tuning encoder (default: 128).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="GLUE task name (default: mrpc).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=None,
        help="Number of training epochs (default: 20).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=None,
        help="Training batch size per device (default: 32).",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=None,
        help="Evaluation batch size per device (default: 32).",
    )
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=None,
        help="Number of warmup steps for LR scheduler (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save model checkpoints.",
    )

    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> dict:
    """Merge YAML config with CLI overrides. CLI arguments take precedence."""
    if args.config:
        config = load_config(args.config)
    else:
        config = {
            "peft_method": "prompt_tuning",
            "model": {"name_or_path": "roberta-base", "num_labels": 2},
            "peft": {"num_virtual_tokens": 20},
            "data": {"task": "mrpc", "dataset_name": "glue", "max_length": None},
            "training": {
                "learning_rate": 1e-3,
                "num_epochs": 20,
                "per_device_train_batch_size": 32,
                "per_device_eval_batch_size": 32,
                "num_warmup_steps": 0,
                "seed": 42,
                "output_dir": "outputs/peft_model",
            },
        }

    # Apply CLI overrides
    if args.model_name_or_path is not None:
        config.setdefault("model", {})["name_or_path"] = args.model_name_or_path
    if args.peft_method is not None:
        config["peft_method"] = args.peft_method
    if args.num_virtual_tokens is not None:
        config.setdefault("peft", {})["num_virtual_tokens"] = args.num_virtual_tokens
    if args.encoder_hidden_size is not None:
        config.setdefault("peft", {})["encoder_hidden_size"] = args.encoder_hidden_size
    if args.task is not None:
        config.setdefault("data", {})["task"] = args.task
    if args.learning_rate is not None:
        config.setdefault("training", {})["learning_rate"] = args.learning_rate
    if args.num_epochs is not None:
        config.setdefault("training", {})["num_epochs"] = args.num_epochs
    if args.per_device_train_batch_size is not None:
        config.setdefault("training", {})["per_device_train_batch_size"] = args.per_device_train_batch_size
    if args.per_device_eval_batch_size is not None:
        config.setdefault("training", {})["per_device_eval_batch_size"] = args.per_device_eval_batch_size
    if args.num_warmup_steps is not None:
        config.setdefault("training", {})["num_warmup_steps"] = args.num_warmup_steps
    if args.seed is not None:
        config.setdefault("training", {})["seed"] = args.seed
    if args.output_dir is not None:
        config.setdefault("training", {})["output_dir"] = args.output_dir

    return config


def main():
    args = parse_args()
    config = merge_config(args)

    # Set seed for reproducibility
    seed = config.get("training", {}).get("seed")
    if seed is not None:
        set_seed(seed)

    # Initialize Accelerator with DDP settings for prompt-based methods
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    # Step 1: Build PEFT configuration
    peft_method = config["peft_method"]
    peft_params = config.get("peft", {})
    peft_config = build_peft_config(peft_method=peft_method, **peft_params)

    # Step 2: Load model and tokenizer
    model_config = config.get("model", {})
    model, tokenizer = load_peft_model(
        model_name_or_path=model_config.get("name_or_path", "roberta-base"),
        peft_config=peft_config,
        num_labels=model_config.get("num_labels", 2),
    )

    # Step 3: Prepare classification dataset
    data_config = config.get("data", {})
    training_config = config.get("training", {})
    data = load_classification_data(
        tokenizer=tokenizer,
        task=data_config.get("task", "mrpc"),
        dataset_name=data_config.get("dataset_name", "glue"),
        max_length=data_config.get("max_length"),
        train_batch_size=training_config.get("per_device_train_batch_size", 32),
        eval_batch_size=training_config.get("per_device_eval_batch_size", 32),
    )

    # Steps 4-5: Train and evaluate
    output_dir = training_config.get("output_dir", "outputs/peft_model")
    eval_metrics = train_model(
        model=model,
        tokenizer=tokenizer,
        accelerator=accelerator,
        train_dataloader=data["train_dataloader"],
        eval_dataloader=data["eval_dataloader"],
        metric=data["metric"],
        num_epochs=training_config.get("num_epochs", 20),
        learning_rate=training_config.get("learning_rate", 1e-3),
        num_warmup_steps=training_config.get("num_warmup_steps", 0),
        output_dir=output_dir,
    )

    accelerator.print(f"\nFinal evaluation metrics: {eval_metrics}")
    accelerator.print(f"Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
