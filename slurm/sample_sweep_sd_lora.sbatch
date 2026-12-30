#!/bin/bash
#SBATCH -J sample_sweep_sd_lora
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Stable Diffusion 1.5 LoRA with several LoRA scales and guidance values, same prompts and seed.
# Results: outputs/garfield_sd_lora/sweep/

set -e
source slurm/env.sh

NEGATIVE="blurry, deformed, distorted, mutated, melting, extra limbs, low quality, jpeg artifacts, watermark, signature"

sample () {
    local name="$1"; shift
    run_in_container python -m garfield_diffusion.cli.sample_sd_lora \
        --config configs/sd15/strips_lora.yaml --num 6 \
        --out-dir "outputs/garfield_sd_lora/sweep/$name" "$@"
}

sample baseline --lora-scale 0.0 --steps 50
sample negfix   --lora-scale 1.0 --guidance 7.5 --steps 50 --negative "$NEGATIVE"
sample softer   --lora-scale 0.8 --guidance 5.0 --steps 50 --negative "$NEGATIVE"
sample softest  --lora-scale 0.7 --guidance 6.0 --steps 50 --negative "$NEGATIVE"
