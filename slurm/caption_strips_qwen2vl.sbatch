#!/bin/bash
#SBATCH -J caption_strips_qwen2vl
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Captions whole strips with Qwen2-VL.

set -e
source slurm/env.sh

run_in_container python scripts/captioning/caption_strips_qwen2vl.py --batch-size 1 --resume "$@"
