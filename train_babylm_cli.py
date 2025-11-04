"""
Command-line interface for BabyLM training
Allows flexible training configuration via command-line arguments
"""

import argparse
import sys
from train_babylm import BabyLMTrainingArguments, train_babylm


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Train BabyLM Decoder following paper specifications"
    )

    # Model architecture
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument(
        '--vocab_size', type=int, default=30000,
        help='Vocabulary size (default: 30000)'
    )
    model_group.add_argument(
        '--max_length', type=int, default=1024,
        help='Maximum sequence length (default: 1024)'
    )
    model_group.add_argument(
        '--hidden_size', type=int, default=768,
        help='Hidden dimension size (default: 768)'
    )
    model_group.add_argument(
        '--num_layers', type=int, default=12,
        help='Number of transformer layers (default: 12)'
    )
    model_group.add_argument(
        '--num_heads', type=int, default=12,
        help='Number of attention heads (default: 12)'
    )

    # Data
    data_group = parser.add_argument_group('Data')
    data_group.add_argument(
        '--train_data_path', type=str, required=True,
        help='Path to training data file'
    )
    data_group.add_argument(
        '--eval_data_path', type=str, default=None,
        help='Path to evaluation data file (optional)'
    )
    data_group.add_argument(
        '--tokenizer_path', type=str, default=None,
        help='Path to pre-trained tokenizer (optional)'
    )
    data_group.add_argument(
        '--max_train_samples', type=int, default=None,
        help='Maximum number of training samples (for debugging)'
    )

    # Training parameters
    train_group = parser.add_argument_group('Training Parameters')
    train_group.add_argument(
        '--output_dir', type=str, required=True,
        help='Output directory for checkpoints and logs'
    )
    train_group.add_argument(
        '--initial_learning_rate', type=float, default=5e-4,
        help='Initial learning rate (default: 5e-4)'
    )
    train_group.add_argument(
        '--batch_size', type=int, default=32,
        help='Per-device batch size (default: 32)'
    )
    train_group.add_argument(
        '--gradient_accumulation_steps', type=int, default=8,
        help='Gradient accumulation steps (default: 8)'
    )
    train_group.add_argument(
        '--max_epochs', type=int, default=2,
        help='Maximum number of training epochs (default: 2)'
    )
    train_group.add_argument(
        '--early_stopping_patience', type=int, default=None,
        help='Early stopping patience (None for no early stopping)'
    )
    train_group.add_argument(
        '--lr_scheduler_type', type=str, default='cosine',
        choices=['linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant'],
        help='Learning rate scheduler type (default: cosine)'
    )
    train_group.add_argument(
        '--warmup_steps', type=int, default=1000,
        help='Number of warmup steps (default: 1000)'
    )
    train_group.add_argument(
        '--weight_decay', type=float, default=0.01,
        help='Weight decay (default: 0.01)'
    )
    train_group.add_argument(
        '--fp16', action='store_true',
        help='Use mixed precision training (FP16)'
    )
    train_group.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )

    # Checkpointing
    checkpoint_group = parser.add_argument_group('Checkpointing')
    checkpoint_group.add_argument(
        '--save_strategy', type=str, default='steps',
        choices=['no', 'steps', 'epoch'],
        help='Checkpoint save strategy (default: steps)'
    )
    checkpoint_group.add_argument(
        '--save_steps', type=int, default=5000,
        help='Save checkpoint every N steps (default: 5000)'
    )
    checkpoint_group.add_argument(
        '--save_every_n_words', type=int, default=None,
        help='Save checkpoint every N words processed (overrides save_steps)'
    )
    checkpoint_group.add_argument(
        '--save_total_limit', type=int, default=5,
        help='Maximum number of checkpoints to keep (default: 5)'
    )
    checkpoint_group.add_argument(
        '--resume_from_checkpoint', type=str, default=None,
        help='Path to checkpoint to resume training from'
    )

    # Logging and evaluation
    logging_group = parser.add_argument_group('Logging and Evaluation')
    logging_group.add_argument(
        '--logging_steps', type=int, default=100,
        help='Log every N steps (default: 100)'
    )
    logging_group.add_argument(
        '--eval_steps', type=int, default=1000,
        help='Evaluate every N steps (default: 1000)'
    )
    logging_group.add_argument(
        '--evaluation_strategy', type=str, default='steps',
        choices=['no', 'steps', 'epoch'],
        help='Evaluation strategy (default: steps)'
    )

    # Metrics
    metrics_group = parser.add_argument_group('Metrics')
    metrics_group.add_argument(
        '--compute_train_metrics', action='store_true',
        help='Compute training metrics'
    )
    metrics_group.add_argument(
        '--track_token_accuracy', action='store_true',
        help='Track token-level accuracy during training'
    )
    metrics_group.add_argument(
        '--track_perplexity', action='store_true',
        help='Track perplexity during evaluation'
    )

    # System
    system_group = parser.add_argument_group('System')
    system_group.add_argument(
        '--dataloader_num_workers', type=int, default=4,
        help='Number of dataloader workers (default: 4)'
    )
    system_group.add_argument(
        '--local_rank', type=int, default=-1,
        help='Local rank for distributed training'
    )

    return parser.parse_args()


def main():
    """Main training function"""
    args = parse_args()

    # Convert argparse namespace to BabyLMTrainingArguments
    training_args = BabyLMTrainingArguments(
        # Model
        vocab_size=args.vocab_size,
        max_length=args.max_length,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,

        # Data
        output_dir=args.output_dir,
        train_data_path=args.train_data_path,
        eval_data_path=args.eval_data_path,
        tokenizer_path=args.tokenizer_path,
        max_train_samples=args.max_train_samples,

        # Training
        initial_learning_rate=args.initial_learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.early_stopping_patience,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        seed=args.seed,

        # Checkpointing
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_every_n_words=args.save_every_n_words,
        save_total_limit=args.save_total_limit,
        resume_from_checkpoint=args.resume_from_checkpoint,

        # Logging
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        evaluation_strategy=args.evaluation_strategy,

        # Metrics
        compute_train_metrics=args.compute_train_metrics,
        track_token_accuracy=args.track_token_accuracy,
        track_perplexity=args.track_perplexity,

        # System
        dataloader_num_workers=args.dataloader_num_workers,
        local_rank=args.local_rank,
    )

    # Print configuration
    print("\n" + "="*70)
    print("BabyLM Training Configuration")
    print("="*70)
    print(f"Model: {args.num_layers}L-{args.hidden_size}H-{args.num_heads}A")
    print(f"Training data: {args.train_data_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"Learning rate: {args.initial_learning_rate}")
    if args.early_stopping_patience:
        print(f"Early stopping patience: {args.early_stopping_patience}")
    if args.save_every_n_words:
        print(f"Save every: {args.save_every_n_words:,} words")
    print("="*70 + "\n")

    # Train
    try:
        trainer, metrics = train_babylm(training_args)

        print("\n" + "="*70)
        print("Training Summary")
        print("="*70)
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        print("="*70 + "\n")

        return 0

    except Exception as e:
        print(f"\nError during training: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
