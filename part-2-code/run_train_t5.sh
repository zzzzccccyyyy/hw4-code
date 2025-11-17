#!/usr/bin/env bash

# Fixed-run script: uses explicit numeric constants for clarity.
# Edit the constants below if you want different hyperparameters.

## GPU selection: set CUDA_DEVICE env var or edit default below (e.g. "0" or "0,1")
# If you want to select GPU(s) when running the script, either export CUDA_DEVICE before
# calling the script or edit the default value here.
CUDA_DEVICE=0
export CUDA_VISIBLE_DEVICES=${CUDA_DEVICE}

# Limit native thread-pools to avoid CPU oversubscription (can be overridden externally)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

REPETITION_PENALTY=1
LENGTH_PENALTY=0.8
MAX_NEW_TOKENS=600
BEAM_SIZE=4
NO_REPEAT_NGRAM=0
EXPERIMENT_NAME="new_experiment_ec"

echo "Running with the following args:"
echo "  repetition_penalty = ${REPETITION_PENALTY}"
echo "  length_penalty     = ${LENGTH_PENALTY}"
echo "  max_new_tokens     = ${MAX_NEW_TOKENS}"
echo "  beam_size          = ${BEAM_SIZE}"
echo "  no_repeat_ngram    = ${NO_REPEAT_NGRAM}"
echo "  experiment_name    = ${EXPERIMENT_NAME}"
echo "  CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES}"
echo
echo "Command:"
echo "python3 train_t5.py --max_n_epochs 50 --batch_size 64 --test_batch_size 64 --learning_rate 1e-4 --patience_epochs 20 \
    --repetition_penalty ${REPETITION_PENALTY} --length_penalty ${LENGTH_PENALTY} --beam_size ${BEAM_SIZE} --num_warmup_epochs 1 --max_new_tokens ${MAX_NEW_TOKENS} --experiment_name ${EXPERIMENT_NAME} --no_repeat_ngram_size ${NO_REPEAT_NGRAM}"
echo

python3 train_t5.py --max_n_epochs 50 --batch_size 64 --test_batch_size 64 --learning_rate 5e-4 --patience_epochs 20 \
    --repetition_penalty ${REPETITION_PENALTY} --length_penalty ${LENGTH_PENALTY} --beam_size ${BEAM_SIZE} --num_warmup_epochs 1 --max_new_tokens ${MAX_NEW_TOKENS} --experiment_name ${EXPERIMENT_NAME} --no_repeat_ngram_size ${NO_REPEAT_NGRAM}

