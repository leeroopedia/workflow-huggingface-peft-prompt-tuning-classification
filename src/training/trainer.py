"""Training loop and evaluation using HuggingFace Accelerate.

Implements a manual training loop with AdamW optimizer and linear warmup
schedule. Uses Accelerate for device placement, gradient synchronization,
and optional distributed training (DDP, FSDP).
"""

import logging

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer, get_linear_schedule_with_warmup

logger = logging.getLogger(__name__)


def train_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    accelerator: Accelerator,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    metric,
    num_epochs: int = 3,
    learning_rate: float = 1e-3,
    num_warmup_steps: int = 0,
    output_dir: str = "outputs/peft_model",
) -> dict:
    """Run the full training and evaluation loop.

    Args:
        model: PEFT-wrapped model for sequence classification.
        tokenizer: Tokenizer for saving alongside the model.
        accelerator: HuggingFace Accelerator instance.
        train_dataloader: DataLoader for training data.
        eval_dataloader: DataLoader for evaluation data.
        metric: Evaluation metric (e.g., GLUE MRPC).
        num_epochs: Number of training epochs.
        learning_rate: Peak learning rate for AdamW.
        num_warmup_steps: Number of warmup steps for the LR scheduler.
        output_dir: Directory to save the final model checkpoint.

    Returns:
        Dictionary with the final evaluation metrics.
    """
    optimizer = AdamW(params=model.parameters(), lr=learning_rate)

    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=len(train_dataloader) * num_epochs,
    )

    # Prepare with Accelerator for distributed training
    model, train_dataloader, eval_dataloader, optimizer, lr_scheduler = accelerator.prepare(
        model, train_dataloader, eval_dataloader, optimizer, lr_scheduler
    )

    logger.info(f"Starting training for {num_epochs} epochs")
    logger.info(f"  Total training steps: {len(train_dataloader) * num_epochs}")
    logger.info(f"  Learning rate: {learning_rate}")

    best_metric = None
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]")):
            outputs = model(**batch)
            loss = outputs.loss
            total_loss += loss.detach().float()
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        avg_train_loss = total_loss / len(train_dataloader)
        accelerator.print(f"Epoch {epoch + 1}/{num_epochs} - Average train loss: {avg_train_loss:.4f}")

        # Evaluation phase
        eval_metric = evaluate_model(model, eval_dataloader, metric, accelerator)
        accelerator.print(f"Epoch {epoch + 1}/{num_epochs} - Eval metrics: {eval_metric}")
        best_metric = eval_metric

    # Save model
    logger.info(f"Saving model to {output_dir}")
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(output_dir, state_dict=accelerator.get_state_dict(model))
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)

    logger.info("Training complete!")
    return best_metric


def evaluate_model(
    model: PreTrainedModel,
    eval_dataloader: DataLoader,
    metric,
    accelerator: Accelerator,
) -> dict:
    """Evaluate the model on the validation set.

    Args:
        model: PEFT-wrapped model for sequence classification.
        eval_dataloader: DataLoader for evaluation data.
        metric: Evaluation metric instance.
        accelerator: HuggingFace Accelerator instance.

    Returns:
        Dictionary with evaluation metric results (e.g., accuracy, F1).
    """
    model.eval()
    samples_seen = 0

    for step, batch in enumerate(tqdm(eval_dataloader, desc="Evaluating")):
        with torch.no_grad():
            outputs = model(**batch)

        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather((predictions, batch["labels"]))

        # Handle duplicate samples in the last batch for multi-process
        if accelerator.num_processes > 1:
            if step == len(eval_dataloader) - 1:
                predictions = predictions[: len(eval_dataloader.dataset) - samples_seen]
                references = references[: len(eval_dataloader.dataset) - samples_seen]
            else:
                samples_seen += references.shape[0]

        metric.add_batch(predictions=predictions, references=references)

    return metric.compute()
