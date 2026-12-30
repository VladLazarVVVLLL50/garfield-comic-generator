#!/bin/bash
#SBATCH -J sample_bounded
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Bounded Attention experiment: scenes with several characters, each one in its own box.
#
# Useful options: --no-guidance (attention masks only), --no-refine (keep the initial boxes),
# --scene NAME (a single scene).

set -e
source slurm/env.sh

run_in_container python -u -m garfield_diffusion.cli.sample_bounded \
    --config configs/sdxl/lora_v2.yaml \
    --lora-dir outputs/garfield_sdxl_lora_v2/epoch_4 \
    --scenes configs/prompts/bounded_scenes.yaml \
    --out-dir outputs/bounded_attention \
    --steps 50 --guidance 7.0 --seed 42 \
    "$@"
