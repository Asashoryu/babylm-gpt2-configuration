"""
BabyLM Text Generation Testing Script

This script loads a trained BabyLM model and generates text continuations
from given prompts to evaluate the model's language generation quality.
"""

import torch
import sys
from pathlib import Path
from evaluation_utils import load_babylm_for_evaluation


# ============================================================================
# CONFIGURATION
# ============================================================================

# Model paths (update with your job ID)
MODEL_PATH = "./outputs/babylm_2epoch_2068/final_model"
TOKENIZER_PATH = "./outputs/babylm_2epoch_2068/tokenizer"

# Test prompts - add your own examples here
PROMPTS = [
    "Once upon a time",
    "The best way to learn is",
    "Where's her socks?",  # Example from training data
    "The cat is",
    "I want to",
    "In a galaxy far, far away",
    "How are you doing today?\n",

]

# Generation settings
GENERATION_CONFIG = {
    "max_new_tokens": 50,      # Number of new tokens to generate
    "temperature": 0.7,        # Lower = more conservative, Higher = more creative
    "top_k": 40,              # Sample from top K most likely tokens
    "top_p": 0.95,            # Nucleus sampling threshold
    "num_samples": 1          # Number of completions per prompt
}

# ============================================================================
# FUNCTIONS
# ============================================================================

def validate_paths(model_path: str, tokenizer_path: str) -> bool:
    """
    Validate that model and tokenizer paths exist.

    Args:
        model_path: Path to model checkpoint
        tokenizer_path: Path to tokenizer

    Returns:
        True if paths are valid, False otherwise
    """
    model_exists = Path(model_path).exists()
    tokenizer_exists = Path(tokenizer_path).exists()

    if not model_exists:
        print(f"❌ Model not found at: {model_path}")
    if not tokenizer_exists:
        print(f"❌ Tokenizer not found at: {tokenizer_path}")

    return model_exists and tokenizer_exists


def load_model(model_path: str, tokenizer_path: str):
    """
    Load the BabyLM model and tokenizer.

    Args:
        model_path: Path to model checkpoint
        tokenizer_path: Path to tokenizer

    Returns:
        Evaluator object with loaded model

    Raises:
        SystemExit if model cannot be loaded
    """
    print(f"Loading model from: {model_path}")
    print(f"Loading tokenizer from: {tokenizer_path}")

    try:
        evaluator = load_babylm_for_evaluation(
            checkpoint_path=model_path,
            tokenizer_path=tokenizer_path
        )
        print("✓ Model loaded successfully\n")
        return evaluator

    except Exception as e:
        print(f"\n❌ Error: Failed to load model")
        print(f"\nPlease verify the paths are correct:")
        print(f"  Model: {model_path}")
        print(f"  Tokenizer: {tokenizer_path}")
        print(f"\nError details: {e}")
        sys.exit(1)


def generate_and_display(evaluator, prompts: list, config: dict):
    """
    Generate text completions and display results.

    Args:
        evaluator: BabyLM evaluator object
        prompts: List of prompt strings
        config: Generation configuration dictionary
    """
    # Calculate maximum length needed
    max_prompt_len = max(
        len(evaluator.tokenizer.encode(prompt))
        for prompt in prompts
    )
    max_total_length = max_prompt_len + config["max_new_tokens"]

    print("="*70)
    print(f"GENERATION SETTINGS")
    print("="*70)
    print(f"Max new tokens: {config['max_new_tokens']}")
    print(f"Temperature: {config['temperature']}")
    print(f"Top-K: {config['top_k']}")
    print(f"Top-P: {config['top_p']}")
    print(f"Total max length: {max_total_length} tokens")
    print("="*70 + "\n")

    # Generate completions
    print("Generating text completions...\n")

    all_generations = evaluator.generate_samples(
        prompts=prompts,
        max_length=max_total_length,
        temperature=config["temperature"],
        top_k=config["top_k"],
        top_p=config["top_p"],
        num_samples=config["num_samples"]
    )

    # Display results
    print("\n" + "="*70)
    print("GENERATION RESULTS")
    print("="*70 + "\n")

    for i, generations in enumerate(all_generations):
        print("─" * 70)
        print(f"PROMPT #{i+1}:")
        print(f'  "{prompts[i]}"')
        print()
        print(f"COMPLETION:")

        for j, completion in enumerate(generations):
            if config["num_samples"] > 1:
                print(f"  [{j+1}] {completion}")
            else:
                print(f'  "{completion}"')

        print("─" * 70)
        print()


def main():
    """Main execution function"""

    print("\n" + "="*70)
    print("BabyLM TEXT GENERATION TEST")
    print("="*70 + "\n")

    # Validate paths
    if not validate_paths(MODEL_PATH, TOKENIZER_PATH):
        print("\n❌ Invalid paths. Please update MODEL_PATH and TOKENIZER_PATH.")
        sys.exit(1)

    # Load model
    evaluator = load_model(MODEL_PATH, TOKENIZER_PATH)

    # Generate and display results
    generate_and_display(evaluator, PROMPTS, GENERATION_CONFIG)

    print("\n✓ Generation complete!")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Generation interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
