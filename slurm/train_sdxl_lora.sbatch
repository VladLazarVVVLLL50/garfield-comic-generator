#!/bin/bash
#SBATCH -J train_sdxl_lora
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 11:50:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Trains the SDXL LoRA on single panels. The training saves its state before the time limit;
# submit the same job again to continue.
#
# Usage: sbatch slurm/train_sdxl_lora.sbatch [CONFIG]

set -e
source slurm/env.sh

CONFIG=${1:-configs/sdxl/lora_v3.yaml}
run_in_container python -u -m garfield_diffusion.cli.train_sdxl_lora --config "$CONFIG"
