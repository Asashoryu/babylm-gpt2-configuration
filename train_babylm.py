"""
BabyLM Training Script
"""

import os
import json
import math
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    GPT2TokenizerFast,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    EarlyStoppingCallback,
)
from transformers.trainer_utils import get_last_checkpoint
import numpy as np
from tqdm import tqdm

from babylm_decoder import BabyLMDecoder, create_babylm_decoder


@dataclass
class BabyLMTrainingArguments:
    """Training arguments following the paper specifications"""

    # Model parameters
    vocab_size: int = 30000
    max_length: int = 1024
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12

    # Training parameters (from paper Table 2)
    output_dir: str = "./output"
    train_data_path: str = "./train_data.txt"
    # Path to the evaluation set
    eval_data_path: Optional[str] = None

    initial_learning_rate: float = 5e-4
    batch_size: int = 32
    gradient_accumulation_steps: int = 8
    max_epochs: int = 2  # 2 for restricted, 40 for unrestricted
    early_stopping_patience: Optional[int] = None  # 3 for unrestricted training

    lr_scheduler_type: str = "cosine" # learning rate scheduler (diminishes according to a cosine function)
    warmup_steps: int = 1000 # number of steps for learning rate increase
    weight_decay: float = 0.01
    fp16: bool = True

    # Checkpoint and logging parameters
    save_strategy: str = "steps"  # "steps" or "epoch" or "words" ; a step happens after each gradient update
    save_steps: int = 5000  # Save every N steps
    save_total_limit: int = 5  # Keep only last N checkpoints
    save_every_n_words: Optional[int] = None  # e.g., 10_000_000 for every 10M words

    logging_steps: int = 100 # each N steps, show metrics on console
    eval_steps: int = 1000 # each N steps, run full evaluation on eval set
    evaluation_strategy: str = "steps"

    # Metrics and monitoring
    compute_train_metrics: bool = True
    track_token_accuracy: bool = True
    track_perplexity: bool = True  # Used for the human results evaluation, not for training

    # Data processing
    tokenizer_path: Optional[str] = None
    max_train_samples: Optional[int] = None
    preprocessing_num_workers: int = 4

    # System parameters
    seed: int = 17
    local_rank: int = -1
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True

    # Resume training
    resume_from_checkpoint: Optional[str] = None

    def __post_init__(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        # Calculate effective batch size
        self.effective_batch_size = self.batch_size * self.gradient_accumulation_steps

        # Save config
        config_path = os.path.join(self.output_dir, "training_config.json")
        with open(config_path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)


class TextDataset(Dataset):
    """
    Dataset for BabyLM training with pre-tokenization
    Much faster than on-the-fly tokenization
    """

    def __init__(
        self,
        file_path: str,
        tokenizer: GPT2TokenizerFast,
        max_length: int = 1024,
        max_samples: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        print(f"Loading data from {file_path}...")

        # Read all text
        with open(file_path, 'r', encoding='utf-8') as f:
            texts = f.readlines()

        # Limit samples if specified
        if max_samples is not None:
            texts = texts[:max_samples]

        # Filter empty lines
        texts = [text.strip() for text in texts if text.strip()]

        print(f"Loaded {len(texts)} text samples")

        # Calculate total words for tracking
        self.total_words = sum(len(text.split()) for text in texts)
        print(f"Total words in dataset: {self.total_words:,}")

        # PRE-TOKENIZE EVERYTHING (this is the key optimization!)
        print("Pre-tokenizing dataset (this may take a moment)...")
        self.encodings = []

        # Tokenize in batches for speed
        batch_size = 1000
        for i in tqdm(range(0, len(texts), batch_size), desc="Tokenizing"):
            batch_texts = texts[i:i+batch_size]

            # Tokenize batch
            batch_encodings = tokenizer(
                batch_texts,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            # Store each sample separately
            for j in range(len(batch_texts)):
                self.encodings.append({
                    'input_ids': batch_encodings['input_ids'][j],
                    'attention_mask': batch_encodings['attention_mask'][j],
                })

        print(f"Pre-tokenization complete! Dataset ready for training.")

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        # Just retrieve pre-tokenized data - FAST!
        encoding = self.encodings[idx]

        input_ids = encoding['input_ids']
        attention_mask = encoding['attention_mask']

        # Labels are same as input_ids for language modeling
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # Ignore padding in loss

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }

class MetricsCallback(TrainerCallback):
    """
    Custom callback for tracking training metrics including:
    - Token-level accuracy
    - Perplexity
    - Words processed
    - Training speed
    """

    def __init__(self, args: BabyLMTrainingArguments, tensorboard_writer: SummaryWriter):
        self.args = args
        self.writer = tensorboard_writer
        self.start_time = None
        self.tokens_processed = 0
        self.words_processed = 0
        self.last_checkpoint_words = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        # Log to tensorboard
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f"train/{key}", value, state.global_step)

        # Calculate and log additional metrics
        if self.start_time is not None:
            elapsed_time = time.time() - self.start_time
            tokens_per_sec = self.tokens_processed / elapsed_time if elapsed_time > 0 else 0
            self.writer.add_scalar("train/tokens_per_second", tokens_per_sec, state.global_step)
            self.writer.add_scalar("train/words_processed", self.words_processed, state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        # Track words processed for checkpoint strategy
        if self.args.save_every_n_words is not None:
            words_since_checkpoint = self.words_processed - self.last_checkpoint_words
            if words_since_checkpoint >= self.args.save_every_n_words:
                control.should_save = True
                self.last_checkpoint_words = self.words_processed

        return control


class MyTrainer(Trainer):
    """
    Custom trainer with enhanced metrics tracking
    """

    def __init__(self, track_accuracy=True, track_perplexity=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.track_accuracy = track_accuracy
        self.track_perplexity = track_perplexity

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute loss with optional accuracy tracking
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs, labels=labels, return_dict=True)
        loss = outputs['loss']

        # Track token-level accuracy during training
        if self.track_accuracy and self.args.logging_steps > 0:
            with torch.no_grad():
                logits = outputs['logits']
                # Shift logits and labels for next-token prediction
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()

                # Calculate accuracy
                predictions = shift_logits.argmax(dim=-1)
                mask = shift_labels != -100
                correct = (predictions == shift_labels) & mask
                accuracy = correct.sum().float() / mask.sum().float()

                # Log to state
                self.state.log_history.append({
                    'token_accuracy': accuracy.item(),
                    'step': self.state.global_step,
                })

        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """
        Enhanced evaluation with perplexity tracking
        """
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset

        # Standard evaluation
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        # Add perplexity if tracking
        if self.track_perplexity and f"{metric_key_prefix}_loss" in metrics:
            metrics[f"{metric_key_prefix}_perplexity"] = math.exp(metrics[f"{metric_key_prefix}_loss"])

        return metrics


def setup_tokenizer(args: BabyLMTrainingArguments) -> GPT2TokenizerFast:
    """
    Setup or load tokenizer
    """
    if args.tokenizer_path and os.path.exists(args.tokenizer_path):
        print(f"Loading tokenizer from {args.tokenizer_path}")
        tokenizer = GPT2TokenizerFast.from_pretrained(args.tokenizer_path)
    else:
        print("Creating new tokenizer...")
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

        # Train tokenizer on the data if needed
        if args.vocab_size != tokenizer.vocab_size:
            print(f"Warning: Requested vocab size {args.vocab_size} differs from defaulted tokenizer size {tokenizer.vocab_size}")
            print("Consider training a custom tokenizer for optimal performance (ex. if you need it for Italian language)")
            args.vocab_size = tokenizer.vocab_size

    # Set special tokens
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'

    # Save tokenizer
    tokenizer_save_path = os.path.join(args.output_dir, "tokenizer")
    tokenizer.save_pretrained(tokenizer_save_path) # Create folder output/tokenizer if not exists
    print(f"Tokenizer saved to {tokenizer_save_path}")

    return tokenizer


def train_babylm(args: BabyLMTrainingArguments):
    """
    Main training function
    """

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Setup tokenizer
    tokenizer = setup_tokenizer(args)

    # Create model
    print("\nInitializing BabyLM model...")
    model = create_babylm_decoder(
        vocab_size=args.vocab_size,
        max_length=args.max_length,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        tokenizer=tokenizer
    )

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = TextDataset(
        file_path=args.train_data_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_samples=args.max_train_samples,
    )

    eval_dataset = None
    if args.eval_data_path and os.path.exists(args.eval_data_path):
        eval_dataset = TextDataset(
            file_path=args.eval_data_path,
            tokenizer=tokenizer,
            max_length=args.max_length,
        )

    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=False,

        # Training hyperparameters
        num_train_epochs=args.max_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.initial_learning_rate,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,

        # Mixed precision
        fp16=args.fp16 and torch.cuda.is_available(),

        # Checkpointing
        save_strategy=args.save_strategy if args.save_every_n_words is None else "steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,

        # Evaluation
        evaluation_strategy=args.evaluation_strategy if eval_dataset else "no",
        eval_steps=args.eval_steps if eval_dataset else None,

        # Logging
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        report_to=["tensorboard"],

        # Optimization
        gradient_checkpointing=False,
        optim="adamw_torch",

        # Data loading
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=args.dataloader_pin_memory,

        # Distributed training
        local_rank=args.local_rank,
        ddp_find_unused_parameters=False,

        # Other
        seed=args.seed,
        load_best_model_at_end=True if args.early_stopping_patience else False,
        metric_for_best_model="loss",
        greater_is_better=False,
        save_safetensors=False,
    )

    # Setup tensorboard for results visualization
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "logs"))

    # Setup callbacks
    callbacks = [
        MetricsCallback(args, writer)
    ]

    if args.early_stopping_patience is not None:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        )

    # Create trainer
    trainer = MyTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=callbacks,
        track_accuracy=args.track_token_accuracy,
        track_perplexity=args.track_perplexity,
    )

    # Check for existing checkpoint and resume if found
    last_checkpoint = None
    if args.resume_from_checkpoint:
        last_checkpoint = args.resume_from_checkpoint
    elif os.path.isdir(args.output_dir):
        last_checkpoint = get_last_checkpoint(args.output_dir)

    if last_checkpoint is not None:
        print(f"\nResuming training from checkpoint: {last_checkpoint}")

    # Train
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50 + "\n")

    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    # Save final model
    print("\nSaving final model...")
    trainer.save_model(os.path.join(args.output_dir, "final_model"))

    # Save metrics
    metrics = train_result.metrics
    metrics["total_words_processed"] = train_dataset.total_words * args.max_epochs

    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # Final evaluation
    if eval_dataset is not None:
        print("\nRunning final evaluation...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    # Close tensorboard writer
    writer.close()

    print("\n" + "="*50)
    print("Training completed!")
    print(f"Final model saved to: {os.path.join(args.output_dir, 'final_model')}")
    print("="*50 + "\n")

    return trainer, metrics


if __name__ == "__main__":

    # For 2-epoch training
    args_2epoch = BabyLMTrainingArguments(
        output_dir="./babylm_2epoch",
        train_data_path="./data/childes_10m.train",  # BabyLM 10M dataset
        # eval_data_path="./data/dev.txt",

        # Model architecture
        vocab_size=30000,
        max_length=1024,
        hidden_size=768,
        num_layers=12,
        num_heads=12,

        # Training parameters
        initial_learning_rate=5e-4,
        batch_size=32,
        gradient_accumulation_steps=8,
        max_epochs=2,
        early_stopping_patience=None,

        max_train_samples=1000,

        lr_scheduler_type="cosine",
        warmup_steps=1000,
        weight_decay=0.01,
        fp16=True,

        # Save every 50M words processed
        save_strategy="steps",
        save_steps=5000,
        save_every_n_words=50_000_000,
        save_total_limit=5,

        # Enable metrics tracking
        compute_train_metrics=True,
        track_token_accuracy=True,
        track_perplexity=True,

        # Logging
        logging_steps=100,
        eval_steps=1000,
    )

    # # For unrestricted training (up to 40 epochs with early stopping)
    # args_unrestricted = BabyLMTrainingArguments(
    #     output_dir="./babylm_unrestricted",
    #     train_data_path="./data/childes_10m.train",

    #     # Same architecture
    #     vocab_size=30000,
    #     max_length=1024,
    #     hidden_size=768,
    #     num_layers=12,
    #     num_heads=12,

    #     # Training parameters
    #     initial_learning_rate=5e-4,
    #     batch_size=32,
    #     gradient_accumulation_steps=8,
    #     max_epochs=40,
    #     early_stopping_patience=3,  # Stop if no improvements happened after 3 evaluations

    #     lr_scheduler_type="cosine",
    #     warmup_steps=1000,
    #     weight_decay=0.01,
    #     fp16=True,

    #     # Save every 100M words
    #     save_strategy="steps",
    #     save_steps=5000,
    #     save_every_n_words=100_000_000,
    #     save_total_limit=3,

    #     # Metrics tracking
    #     compute_train_metrics=True,
    #     track_token_accuracy=True,
    #     track_perplexity=True,

    #     # Logging
    #     logging_steps=100,
    #     eval_steps=1000,
    # )

    # Run training
    print("Training 2-epoch model (restricted)...")
    trainer_2e, metrics_2e = train_babylm(args_2epoch)

    # print("\n\nTraining unrestricted model...")
    # trainer_full, metrics_full = train_babylm(args_unrestricted)
