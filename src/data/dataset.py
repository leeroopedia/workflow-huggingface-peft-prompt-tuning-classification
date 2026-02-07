"""Dataset loading and preprocessing for GLUE classification tasks.

Handles tokenization, collation, and DataLoader creation for sequence
classification benchmarks such as MRPC (paraphrase detection).
"""

import logging
from typing import Any, Optional

import evaluate
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

# GLUE task to sentence key mapping
TASK_SENTENCE_KEYS = {
    "mrpc": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "qqp": ("question1", "question2"),
    "qnli": ("question", "sentence"),
    "rte": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
    "cola": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
}


def load_classification_data(
    tokenizer: PreTrainedTokenizer,
    task: str = "mrpc",
    dataset_name: str = "glue",
    max_length: Optional[int] = None,
    train_batch_size: int = 8,
    eval_batch_size: int = 8,
) -> dict[str, Any]:
    """Load and tokenize a GLUE classification dataset.

    Args:
        tokenizer: HuggingFace tokenizer for the model.
        task: GLUE task name (e.g., "mrpc", "sst2", "mnli").
        dataset_name: Dataset collection name on HuggingFace Hub.
        max_length: Maximum token sequence length. None uses model default.
        train_batch_size: Batch size for training DataLoader.
        eval_batch_size: Batch size for evaluation DataLoader.

    Returns:
        Dictionary with keys:
            - "train_dataloader": DataLoader for training split
            - "eval_dataloader": DataLoader for validation split
            - "metric": evaluate.Metric for the task
    """
    logger.info(f"Loading dataset: {dataset_name}/{task}")
    datasets = load_dataset(dataset_name, task)

    logger.info(f"Loading evaluation metric: {dataset_name}/{task}")
    metric = evaluate.load(dataset_name, task)

    sentence1_key, sentence2_key = TASK_SENTENCE_KEYS.get(task, ("sentence1", "sentence2"))

    def tokenize_function(examples: dict) -> dict:
        """Tokenize examples with optional sentence pair handling."""
        if sentence2_key is not None:
            return tokenizer(
                examples[sentence1_key],
                examples[sentence2_key],
                truncation=True,
                max_length=max_length,
            )
        return tokenizer(
            examples[sentence1_key],
            truncation=True,
            max_length=max_length,
        )

    def collate_fn(examples: list[dict]) -> dict:
        """Pad examples to the longest sequence in the batch."""
        return tokenizer.pad(examples, padding="longest", return_tensors="pt")

    # Determine columns to remove after tokenization
    columns_to_remove = [sentence1_key]
    if sentence2_key is not None:
        columns_to_remove.append(sentence2_key)
    if "idx" in datasets["train"].column_names:
        columns_to_remove.append("idx")

    logger.info("Tokenizing dataset...")
    tokenized_datasets = datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=columns_to_remove,
    )

    # Rename 'label' to 'labels' as expected by HuggingFace models
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")

    train_dataloader = DataLoader(
        tokenized_datasets["train"],
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=train_batch_size,
    )

    # Use "validation" split, fall back to "validation_matched" for MNLI
    eval_split = "validation_matched" if task == "mnli" else "validation"
    eval_dataloader = DataLoader(
        tokenized_datasets[eval_split],
        shuffle=False,
        collate_fn=collate_fn,
        batch_size=eval_batch_size,
    )

    logger.info(
        f"Dataset ready: {len(tokenized_datasets['train'])} train samples, "
        f"{len(tokenized_datasets[eval_split])} eval samples"
    )

    return {
        "train_dataloader": train_dataloader,
        "eval_dataloader": eval_dataloader,
        "metric": metric,
    }
