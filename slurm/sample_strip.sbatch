#!/bin/bash
#SBATCH -J sample_strip
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 02:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Three-panel strips: independent panels compared with panels generated together with
# Consistent Self-Attention, from the same starting noise.
#
# Useful options: --strip NAME (a single strip), --seed N, --no-baseline.

set -e
source slurm/env.sh

run_in_container python -u -m garfield_diffusion.cli.sample_strip \
    --config configs/sdxl/lora_v3.yaml \
    --lora-dir outputs/garfield_sdxl_lora_v3/epoch_5 \
    --strips configs/prompts/strips_v3.yaml \
    --out-dir outputs/strips \
    --steps 50 --guidance 7.0 --seed 42 \
    "$@"
