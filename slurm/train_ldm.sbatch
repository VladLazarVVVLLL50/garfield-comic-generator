#!/bin/bash
#SBATCH -J train_ldm
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Trains the U-Net of the latent diffusion model. The VQ-VAE must be trained before, with
# garfield_diffusion.cli.train_vqvae.

set -e
source slurm/env.sh

CONTAINER=$HOME/train.sif
run_in_container python -m garfield_diffusion.cli.train_ldm --config configs/ldm/garfield.yaml "$@"
