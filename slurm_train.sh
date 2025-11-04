#!/bin/bash
#SBATCH --job-name=babylm_train
#SBATCH --output=./job_logs/babylm_%j.out
#SBATCH --error=./job_logs/babylm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=48:00:00
# others one could try SBATCH --partition=gpusL40
# others one could try SBATCH --gres=gpu:l40:1
#SBATCH --partition=gpusH100
#SBATCH --gres=gpu:h100:1

# Load modules (uncomment and adjust based on your cluster)
module purge
# module load <CORRECT_CUDA_NAME_HERE>
# module load <CORRECT_PYTHON_NAME_HERE>

# Activate virtual environment
source ./venv_babylm/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Memory optimization settings
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Create necessary directories
mkdir -p job_logs
mkdir -p checkpoints
mkdir -p outputs

# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "=========================================="

# Print GPU information
echo "Running nvidia-smi..."
nvidia-smi
echo "nvidia-smi check complete."
echo "=========================================="

# Configuration
TRAIN_MODE="${1:-2epoch}"  # "2epoch" or "unrestricted"
DATA_PATH="${2:-./data/childes_10m.train}"
EVAL_PATH="${3:-}"

# Memory-optimized settings based on training mode
if [ "$TRAIN_MODE" = "2epoch" ]; then
    OUTPUT_DIR="./outputs/babylm_2epoch_${SLURM_JOB_ID}"
    MAX_EPOCHS=2
    EARLY_STOPPING=""
    SAVE_EVERY_N_WORDS=50000000  # 50M words
    BATCH_SIZE=16                  # Reduced for memory (4)
    GRAD_ACCUM=8                 # Increased to maintain effective batch size (64)
    MAX_LENGTH=1024                # Reduced for memory (512)
    echo "Training mode: 2-epoch (restricted)"
elif [ "$TRAIN_MODE" = "small" ]; then
    OUTPUT_DIR="./outputs/babylm_small_${SLURM_JOB_ID}"
    MAX_EPOCHS=2
    EARLY_STOPPING=""
    SAVE_EVERY_N_WORDS=50000000
    BATCH_SIZE=8
    GRAD_ACCUM=32
    MAX_LENGTH=512
    HIDDEN_SIZE=512               # Smaller model
    NUM_LAYERS=8
    NUM_HEADS=8
    echo "Training mode: Small model (memory-efficient)"
else
    OUTPUT_DIR="./outputs/babylm_unrestricted_${SLURM_JOB_ID}"
    MAX_EPOCHS=40
    EARLY_STOPPING="--early_stopping_patience 3"
    SAVE_EVERY_N_WORDS=100000000  # 100M words
    BATCH_SIZE=4
    GRAD_ACCUM=64
    MAX_LENGTH=512
    echo "Training mode: Unrestricted (up to 40 epochs)"
fi

# Default model size (if not set by "small" mode)
HIDDEN_SIZE=${HIDDEN_SIZE:-768}
NUM_LAYERS=${NUM_LAYERS:-12}
NUM_HEADS=${NUM_HEADS:-12}

echo "Output directory: $OUTPUT_DIR"
echo "Training data: $DATA_PATH"
echo "Validation data: ${EVAL_PATH:-None}"
echo "Batch size: $BATCH_SIZE"
echo "Gradient accumulation: $GRAD_ACCUM"
echo "Max length: $MAX_LENGTH"
echo "Model: ${NUM_LAYERS}L-${HIDDEN_SIZE}H-${NUM_HEADS}A"
echo "=========================================="

# Build eval data argument if provided
EVAL_ARG=""
if [ -n "$EVAL_PATH" ] && [ -f "$EVAL_PATH" ]; then
    EVAL_ARG="--eval_data_path $EVAL_PATH"
fi

# Run training with memory-optimized settings
python train_babylm_cli.py \
    --output_dir "$OUTPUT_DIR" \
    --train_data_path "$DATA_PATH" \
    $EVAL_ARG \
    --max_length "$MAX_LENGTH" \
    --hidden_size "$HIDDEN_SIZE" \
    --num_layers "$NUM_LAYERS" \
    --num_heads "$NUM_HEADS" \
    --initial_learning_rate 5e-4 \
    --batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_epochs "$MAX_EPOCHS" \
    --lr_scheduler_type cosine \
    --warmup_steps 1000 \
    --weight_decay 0.01 \
    --fp16 \
    --save_strategy steps \
    --save_steps 5000 \
    --save_every_n_words "$SAVE_EVERY_N_WORDS" \
    --save_total_limit 5 \
    --logging_steps 100 \
    --eval_steps 1000 \
    --compute_train_metrics \
    --track_token_accuracy \
    --track_perplexity \
    --dataloader_num_workers "$SLURM_CPUS_PER_TASK" \
    --seed 17

# Check exit status
EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "=========================================="
    echo "Training completed successfully!"
    echo "End Time: $(date)"
    echo "=========================================="

    # Optional: Run evaluation on test set
    if [ -f "./data/test.txt" ]; then
        echo "Running evaluation on test set..."
        python evaluate_babylm.py \
            --model_path "$OUTPUT_DIR/final_model" \
            --test_data_path "./data/test.txt" \
            --output_dir "$OUTPUT_DIR/test_results"
    fi
else
    echo "=========================================="
    echo "Training failed with exit code $EXIT_CODE"
    echo "End Time: $(date)"
    echo "=========================================="

    # Print memory info for debugging
    echo ""
    echo "GPU Memory at failure:"
    nvidia-smi

    exit 1
fi

echo "Job finished!"
