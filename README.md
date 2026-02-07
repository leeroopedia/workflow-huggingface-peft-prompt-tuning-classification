# PEFT Prompt Tuning for Text Classification

> Fine-tune pre-trained language models for text classification using parameter-efficient soft prompt methods — training fewer than 0.1% of parameters while achieving competitive accuracy.

## Overview

### What is this?

This project lets you adapt a pre-trained language model (like RoBERTa) for text classification tasks by training only a small set of "virtual tokens" instead of updating the entire model. These virtual tokens act as a learned task-specific prefix that steers the frozen model toward the desired classification behavior.

### Why use this?

Full fine-tuning of large language models is expensive in both compute and storage. When you need to serve many classification tasks from a single base model, storing a full copy of the model per task is impractical. Prompt-based PEFT methods solve this by:

- **Training <0.1% of parameters** — only the virtual token embeddings and classification head are updated
- **Producing tiny checkpoints** — saved adapters are often just a few KB, compared to hundreds of MB for full models
- **Keeping the base model frozen** — one base model can serve many tasks by swapping small prompt adapters

### When to use this?

Use this workflow when you want to:

- Classify text (sentiment, paraphrase detection, NLI) with minimal compute
- Deploy multiple task-specific classifiers from a single base model
- Experiment with different prompt-based PEFT methods to find the best fit
- Establish a baseline before trying heavier methods like LoRA

**Example use cases:**
- Paraphrase detection on MRPC with a RoBERTa base model
- Sentiment classification on SST-2 with virtual prompt tokens
- Comparing Prompt Tuning, Prefix Tuning, and P-Tuning on the same task

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- A GPU is recommended but not required (CPU training works for small models)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-peft-prompt-tuning-classification.git
cd workflow-huggingface-peft-prompt-tuning-classification
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with Prompt Tuning (simplest method)
python scripts/train.py --config config/prompt_tuning.yaml

# Train with Prefix Tuning (more expressive)
python scripts/train.py --config config/prefix_tuning.yaml

# Train with P-Tuning (encoder-based)
python scripts/train.py --config config/p_tuning.yaml
```

---

## Project Structure

```
workflow-huggingface-peft-prompt-tuning-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # Experiment configurations
│   ├── prompt_tuning.yaml           # Prompt Tuning defaults
│   ├── prefix_tuning.yaml           # Prefix Tuning defaults
│   └── p_tuning.yaml               # P-Tuning defaults
├── src/                             # Source modules
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py              # GLUE dataset loading & tokenization
│   ├── models/
│   │   ├── __init__.py
│   │   └── peft_classifier.py      # PEFT config builders & model loading
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py              # Training loop with Accelerate
│   └── utils/
│       ├── __init__.py
│       └── config.py               # YAML config loading
└── scripts/                         # Entry points
    ├── train.py                     # Main training script
    └── evaluate.py                  # Standalone evaluation script
```

**Why this structure?** This is an ML training workflow, so it follows the standard convention of separating data loading, model definition, and training logic into distinct modules. The `config/` directory holds per-method YAML files so experiments are reproducible and easy to compare. The `scripts/` directory provides clear CLI entry points.

---

## Configuration

Each YAML config file in `config/` specifies the full experiment setup. You can also override any setting via CLI arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `peft_method` | PEFT method: `prompt_tuning`, `prefix_tuning`, or `p_tuning` | `prompt_tuning` |
| `model.name_or_path` | HuggingFace model identifier | `roberta-base` |
| `model.num_labels` | Number of classification labels | `2` |
| `peft.num_virtual_tokens` | Number of virtual tokens to prepend | `20` |
| `peft.encoder_hidden_size` | Hidden size for prefix/p-tuning encoder | `128` |
| `training.learning_rate` | Peak learning rate for AdamW | `1e-3` |
| `training.num_epochs` | Number of training epochs | `20` |
| `training.per_device_train_batch_size` | Training batch size per device | `32` |
| `training.output_dir` | Directory for saving checkpoints | `outputs/peft_model` |

### Method-Specific Parameters

**Prompt Tuning:**
- `peft.prompt_tuning_init`: Initialization method — `RANDOM`, `TEXT`, or `SAMPLE_VOCAB`
- `peft.prompt_tuning_init_text`: Text for `TEXT` initialization

**Prefix Tuning:**
- `peft.prefix_projection`: Whether to project prefix embeddings through an MLP

**P-Tuning:**
- `peft.encoder_reparameterization_type`: `MLP` or `LSTM` encoder
- `peft.encoder_num_layers`: Number of encoder layers (default: 2)
- `peft.encoder_dropout`: Encoder dropout rate (default: 0.0)

---

## Detailed Usage

### Step-by-Step Guide

1. **Choose a PEFT method** — Start with `prompt_tuning` as a baseline, then try `prefix_tuning` or `p_tuning` for potentially better results.

2. **Select a config** — Use one of the provided YAML configs or create your own.

3. **Train:**
   ```bash
   python scripts/train.py --config config/prompt_tuning.yaml
   ```

4. **Evaluate a saved checkpoint:**
   ```bash
   python scripts/evaluate.py \
       --base_model roberta-base \
       --adapter_path outputs/prompt_tuning \
       --task mrpc
   ```

### Advanced Options

**Override config values from CLI:**
```bash
python scripts/train.py \
    --config config/prompt_tuning.yaml \
    --learning_rate 5e-4 \
    --num_epochs 10 \
    --num_virtual_tokens 30
```

**Run without a config file:**
```bash
python scripts/train.py \
    --model_name_or_path roberta-base \
    --peft_method p_tuning \
    --num_virtual_tokens 20 \
    --encoder_hidden_size 128 \
    --output_dir outputs/p_tuning
```

**Multi-GPU training with Accelerate:**
```bash
accelerate launch scripts/train.py --config config/prompt_tuning.yaml
```

**Use a different GLUE task:**
```bash
python scripts/train.py \
    --config config/prompt_tuning.yaml \
    --task sst2
```

---

## How It Works

The workflow follows five steps:

1. **Configure PEFT Method** — Create a `PromptTuningConfig`, `PrefixTuningConfig`, or `PromptEncoderConfig` specifying the number of virtual tokens and method-specific parameters.

2. **Load Model & Tokenizer** — Load a pre-trained `AutoModelForSequenceClassification` and wrap it with `get_peft_model()`, which freezes the base model and makes only the prompt parameters trainable.

3. **Prepare Dataset** — Load a GLUE classification dataset (e.g., MRPC), tokenize sentence pairs, and create DataLoaders with dynamic padding.

4. **Train** — Run a manual training loop using HuggingFace Accelerate with AdamW optimizer and linear warmup schedule. Only the virtual token parameters and classification head receive gradients.

5. **Evaluate & Save** — Compute task metrics (accuracy, F1) on the validation set and save the tiny adapter checkpoint.

---

## References

- [PEFT Library Documentation](https://huggingface.co/docs/peft)
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691) (Lester et al., 2021)
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) (Li & Liang, 2021)
- [GPT Understands, Too](https://arxiv.org/abs/2103.10385) (Liu et al., 2021) — P-Tuning
- [HuggingFace PEFT Repository](https://github.com/huggingface/peft)

---

## License

Apache License 2.0
