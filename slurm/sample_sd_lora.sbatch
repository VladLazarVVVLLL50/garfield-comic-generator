#!/bin/bash
#SBATCH -J sample_sd_lora
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Strips generated with the Stable Diffusion 1.5 LoRA.

set -e
source slurm/env.sh

run_in_container python -m garfield_diffusion.cli.sample_sd_lora \
    --config configs/sd15/strips_lora.yaml --num 6 "$@"
