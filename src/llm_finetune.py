"""
src/llm_finetune.py
LoRA fine-tuning του Llama 3.2 1B σε subset Mercari dataset (ΧΩΡΙΣ bitsandbytes).
"""

from __future__ import annotations
import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm

from src.data import load_mercari_dataset

# -------------------------
# Dataset preparation
# -------------------------
def make_training_examples(path: str, n_rows: int = 1000) -> Dataset:
    df = load_mercari_dataset(path, n_rows=n_rows)
    # Prompt + answer
    df["prompt"] = df.apply(
        lambda row: f"Product: {row['title']}\nDescription: {row['description']}\nPredict a fair price:",
        axis=1,
    )
    df["answer"] = df["price"].astype(str)
    df["text"] = df["prompt"] + " " + df["answer"]
    return Dataset.from_pandas(df[["text"]])

# -------------------------
# Custom tqdm callback
# -------------------------
class ProgressBarCallback(TrainerCallback):
    def __init__(self, total_steps: int):
        self.pbar = tqdm(total=total_steps, desc="Training", leave=True)

    def on_step_end(self, args, state, control, **kwargs):
        self.pbar.update(1)

    def on_train_end(self, args, state, control, **kwargs):
        self.pbar.close()

# -------------------------
# Fine-tuning (LoRA χωρίς 4bit)
# -------------------------
def finetune(model_name: str, data_path: str, outdir: str, n_rows: int = 1000, epochs: int = 1):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.backends.cuda.matmul.allow_tf32 = True

    # 1) Dataset
    dataset = make_training_examples(data_path, n_rows=n_rows)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_data, eval_data = split["train"], split["test"]

    # 2) Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        toks = tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=256,
        )
        toks["labels"] = toks["input_ids"].copy()
        return toks

    train_data = train_data.map(tokenize, batched=True, remove_columns=train_data.column_names)
    eval_data = eval_data.map(tokenize, batched=True, remove_columns=eval_data.column_names)

    # 3) Model (ΧΩΡΙΣ quantization)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )

    model.gradient_checkpointing_enable()

    # 4) LoRA config
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5) Training args
    args = TrainingArguments(
        output_dir=outdir,
        eval_strategy="no",   # κρατάμε απλό loop, μπορείς να το κάνεις "steps" αν θέλεις
        save_strategy="steps",
        save_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,   # effective batch size ~16
        num_train_epochs=epochs,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        bf16=False,
        save_total_limit=2,
        report_to="none",
    )

    # tqdm steps (χοντρική εκτίμηση)
    num_update_steps_per_epoch = max(1, len(train_data) // (args.per_device_train_batch_size * args.gradient_accumulation_steps))
    total_steps = int(num_update_steps_per_epoch * epochs)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        callbacks=[ProgressBarCallback(total_steps)],
    )

    print("🚀 Starting LoRA fine-tuning (no 4-bit)...")
    trainer.train()
    trainer.save_model(outdir)
    tokenizer.save_pretrained(outdir)
    print(f"✅ Fine-tuning complete. Model saved to {outdir}")

# -------------------------
# CLI
# -------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="data/raw/train.tsv")
    parser.add_argument("--outdir", type=str, default="models/llama1b_finetuned_5k")
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--n-rows", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    finetune(
        model_name=args.model_name,
        data_path=args.data_path,
        outdir=args.outdir,
        n_rows=args.n_rows,
        epochs=args.epochs,
    )

if __name__ == "__main__":
    main()