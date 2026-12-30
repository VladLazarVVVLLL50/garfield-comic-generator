#!/bin/bash
#SBATCH -J train_sd_lora
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Trains the Stable Diffusion 1.5 LoRA on whole strips.

set -e
source slurm/env.sh

run_in_container python -m garfield_diffusion.cli.train_sd_lora \
    --config configs/sd15/strips_lora.yaml "$@"
