"""PEFT model configuration and loading for sequence classification.

Supports three prompt-based PEFT methods:
- Prompt Tuning: learns continuous embeddings for virtual tokens
- Prefix Tuning: prepends trainable key-value pairs at every attention layer
- P-Tuning: uses a neural network encoder to generate virtual token embeddings
"""

import logging
from typing import Any

from peft import (
    PeftConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptTuningConfig,
    get_peft_model,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)


def build_peft_config(
    peft_method: str,
    num_virtual_tokens: int = 20,
    encoder_hidden_size: int = 128,
    prompt_tuning_init: str = "RANDOM",
    prompt_tuning_init_text: str | None = None,
    tokenizer_name_or_path: str | None = None,
    prefix_projection: bool = False,
    encoder_reparameterization_type: str = "MLP",
    encoder_num_layers: int = 2,
    encoder_dropout: float = 0.0,
) -> PeftConfig:
    """Build a PEFT configuration for prompt-based classification.

    Args:
        peft_method: One of "prompt_tuning", "prefix_tuning", or "p_tuning".
        num_virtual_tokens: Number of virtual tokens to prepend.
        encoder_hidden_size: Hidden size for prefix/p-tuning encoder.
        prompt_tuning_init: Initialization method for prompt tuning
            ("RANDOM", "TEXT", or "SAMPLE_VOCAB").
        prompt_tuning_init_text: Text for TEXT initialization.
        tokenizer_name_or_path: Tokenizer path for TEXT initialization.
        prefix_projection: Whether to project prefix embeddings.
        encoder_reparameterization_type: "MLP" or "LSTM" for P-Tuning encoder.
        encoder_num_layers: Number of layers in the P-Tuning encoder.
        encoder_dropout: Dropout rate for the P-Tuning encoder.

    Returns:
        Configured PeftConfig instance.

    Raises:
        ValueError: If peft_method is not one of the supported methods.
    """
    if peft_method == "prompt_tuning":
        kwargs: dict[str, Any] = {
            "task_type": "SEQ_CLS",
            "num_virtual_tokens": num_virtual_tokens,
            "prompt_tuning_init": prompt_tuning_init,
        }
        if prompt_tuning_init == "TEXT":
            if not prompt_tuning_init_text or not tokenizer_name_or_path:
                raise ValueError(
                    "prompt_tuning_init_text and tokenizer_name_or_path are "
                    "required when prompt_tuning_init is TEXT"
                )
            kwargs["prompt_tuning_init_text"] = prompt_tuning_init_text
            kwargs["tokenizer_name_or_path"] = tokenizer_name_or_path

        config = PromptTuningConfig(**kwargs)
        logger.info(f"Created PromptTuningConfig with {num_virtual_tokens} virtual tokens")

    elif peft_method == "prefix_tuning":
        config = PrefixTuningConfig(
            task_type="SEQ_CLS",
            num_virtual_tokens=num_virtual_tokens,
            encoder_hidden_size=encoder_hidden_size,
            prefix_projection=prefix_projection,
        )
        logger.info(
            f"Created PrefixTuningConfig with {num_virtual_tokens} virtual tokens, "
            f"encoder_hidden_size={encoder_hidden_size}"
        )

    elif peft_method == "p_tuning":
        config = PromptEncoderConfig(
            task_type="SEQ_CLS",
            num_virtual_tokens=num_virtual_tokens,
            encoder_hidden_size=encoder_hidden_size,
            encoder_reparameterization_type=encoder_reparameterization_type,
            encoder_num_layers=encoder_num_layers,
            encoder_dropout=encoder_dropout,
        )
        logger.info(
            f"Created PromptEncoderConfig with {num_virtual_tokens} virtual tokens, "
            f"encoder_type={encoder_reparameterization_type}"
        )

    else:
        raise ValueError(
            f"Unknown peft_method: '{peft_method}'. "
            f"Choose from: prompt_tuning, prefix_tuning, p_tuning"
        )

    return config


def load_peft_model(
    model_name_or_path: str,
    peft_config: PeftConfig,
    num_labels: int = 2,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a pre-trained model and wrap it with PEFT for classification.

    Args:
        model_name_or_path: HuggingFace model identifier or local path.
        peft_config: PEFT configuration from build_peft_config().
        num_labels: Number of classification labels.

    Returns:
        Tuple of (peft_model, tokenizer).
    """
    logger.info(f"Loading tokenizer: {model_name_or_path}")
    tokenizer_kwargs = {}
    if any(k in model_name_or_path for k in ("gpt", "opt", "bloom")):
        tokenizer_kwargs["padding_side"] = "left"
    else:
        tokenizer_kwargs["padding_side"] = "right"

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    if getattr(tokenizer, "pad_token_id") is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Loading model: {model_name_or_path} (num_labels={num_labels})")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
    )

    logger.info("Applying PEFT configuration...")
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    return model, tokenizer


def load_trained_model(
    model_name_or_path: str,
    adapter_path: str,
    num_labels: int = 2,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a trained PEFT model from a saved adapter checkpoint.

    Args:
        model_name_or_path: Base model identifier.
        adapter_path: Path to the saved PEFT adapter.
        num_labels: Number of classification labels.

    Returns:
        Tuple of (peft_model, tokenizer).
    """
    logger.info(f"Loading base model: {model_name_or_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
    )

    logger.info(f"Loading PEFT adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    return model, tokenizer
