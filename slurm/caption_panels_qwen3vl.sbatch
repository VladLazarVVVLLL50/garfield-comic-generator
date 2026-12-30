#!/bin/bash
#SBATCH -J caption_panels_qwen3vl
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o %x.%A_%a.out
#SBATCH -e %x.%A_%a.err
#SBATCH --array=0-3

# Captions all panels with Qwen3-VL-8B, split between 4 parallel jobs.
# Submitting it again continues an interrupted run.
#
# When all 4 jobs are finished, join their results:
#   cat data/sdxl_panels/metadata.full.s?.jsonl > data/sdxl_panels/metadata.full.jsonl
#   cat data/sdxl_panels/dialogue.full.s?.jsonl > data/sdxl_panels/dialogue.full.jsonl

set -e
source slurm/env.sh

run_in_container python -u scripts/captioning/caption_panels_qwen3vl.py \
    --all --num-shards 4 --shard "$SLURM_ARRAY_TASK_ID" \
    --roster text --resume --max-tokens 384 \
    --out-suffix ".full.s$SLURM_ARRAY_TASK_ID"
