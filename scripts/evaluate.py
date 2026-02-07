#!/usr/bin/env python3
"""Evaluate a trained PEFT prompt-tuned classifier.

Loads a saved PEFT adapter checkpoint and evaluates it on the validation
set of the specified GLUE task.

Usage:
    python scripts/evaluate.py \\
        --base_model roberta-base \\
        --adapter_path outputs/prompt_tuning \\
        --task mrpc
"""

import argparse
import logging
import sys
from pathlib import Path

import evaluate as evaluate_lib
import torch
from accelerate import Accelerator
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.peft_classifier import load_trained_model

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
        "--base_model",
        type=str,
        required=True,
        help="Base model identifier (e.g., roberta-base).",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to saved PEFT adapter checkpoint.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="mrpc",
        help="GLUE task name (default: mrpc).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Evaluation batch size (default: 32).",
    )
    parser.add_argument(
        "--num_labels",
        type=int,
        default=2,
        help="Number of classification labels (default: 2).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator()

    # Load trained model
    model, tokenizer = load_trained_model(
        model_name_or_path=args.base_model,
        adapter_path=args.adapter_path,
        num_labels=args.num_labels,
    )
    model.eval()

    # Load dataset and metric
    datasets = load_dataset("glue", args.task)
    metric = evaluate_lib.load("glue", args.task)

    # Tokenize
    sentence_keys = {
        "mrpc": ("sentence1", "sentence2"),
        "sst2": ("sentence", None),
        "mnli": ("premise", "hypothesis"),
        "qqp": ("question1", "question2"),
    }
    s1_key, s2_key = sentence_keys.get(args.task, ("sentence1", "sentence2"))

    def tokenize_fn(examples):
        if s2_key:
            return tokenizer(examples[s1_key], examples[s2_key], truncation=True)
        return tokenizer(examples[s1_key], truncation=True)

    def collate_fn(examples):
        return tokenizer.pad(examples, padding="longest", return_tensors="pt")

    cols_to_remove = [s1_key]
    if s2_key:
        cols_to_remove.append(s2_key)
    if "idx" in datasets["validation"].column_names:
        cols_to_remove.append("idx")

    tokenized = datasets.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)
    tokenized = tokenized.rename_column("label", "labels")

    eval_split = "validation_matched" if args.task == "mnli" else "validation"
    eval_dataloader = DataLoader(
        tokenized[eval_split],
        shuffle=False,
        collate_fn=collate_fn,
        batch_size=args.batch_size,
    )

    model, eval_dataloader = accelerator.prepare(model, eval_dataloader)

    # Evaluate
    samples_seen = 0
    for step, batch in enumerate(tqdm(eval_dataloader, desc="Evaluating")):
        with torch.no_grad():
            outputs = model(**batch)

        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather((predictions, batch["labels"]))

        if accelerator.num_processes > 1:
            if step == len(eval_dataloader) - 1:
                predictions = predictions[: len(eval_dataloader.dataset) - samples_seen]
                references = references[: len(eval_dataloader.dataset) - samples_seen]
            else:
                samples_seen += references.shape[0]

        metric.add_batch(predictions=predictions, references=references)

    results = metric.compute()
    accelerator.print(f"\nEvaluation results on {args.task}: {results}")


if __name__ == "__main__":
    main()
