#!/bin/bash
#SBATCH -J sample_sdxl_lora
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Single panels generated with the SDXL LoRA.
#
# Useful options: --no-lora (base SDXL), --from-dataset 6 (captions from the dataset),
# --size 1024 (native SDXL resolution).

set -e
source slurm/env.sh

run_in_container python -u -m garfield_diffusion.cli.sample_sdxl_lora \
    --config configs/sdxl/lora_v3.yaml "$@"
