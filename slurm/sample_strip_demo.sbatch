#!/bin/bash
#SBATCH -J sample_strip_demo
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# The strips of the consistency figure in the thesis.

set -e
source slurm/env.sh

run_in_container python -u -m garfield_diffusion.cli.sample_strip \
    --config configs/sdxl/lora_v3.yaml \
    --lora-dir outputs/garfield_sdxl_lora_v3/epoch_5 \
    --strips configs/prompts/strips_thesis.yaml \
    --out-dir outputs/strips_thesis_demo \
    --steps 50 --guidance 7.0 --seed 42 \
    --no-baseline \
    "$@"
