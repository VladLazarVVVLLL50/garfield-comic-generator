#!/bin/bash
#SBATCH -J probe_storydiffusion
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Consistent Self-Attention on the base SDXL model: independent panels compared with
# panels generated together. Results: outputs/storydiffusion_probe/

set -e
source slurm/env.sh

run_in_container python -u -m garfield_diffusion.cli.probe_storydiffusion \
    --out-dir outputs/storydiffusion_probe "$@"
