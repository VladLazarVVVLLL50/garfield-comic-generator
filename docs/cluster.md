# Running on a SLURM cluster

The models were trained on NVIDIA A100 GPUs, with [SLURM](../slurm) jobs that run inside [Apptainer](../apptainer) containers. Submit all jobs from the root of the repository.

## Setup

```bash
apptainer build ~/caption.sif apptainer/caption.def   # captioning, SDXL and the app
apptainer build ~/train.sif   apptainer/train.def     # models trained from scratch
bash slurm/install.sh                                 # Python packages from requirements.txt
```

[`slurm/env.sh`](../slurm/env.sh) holds the common settings. They can be changed with environment variables:

| Variable | Default |
|---|---|
| `PROJECT_DIR` | the current folder |
| `CONTAINER` | `~/caption.sif` |
| `HF_HOME` | `.hf_cache/` in the project |

The partition (`dgxa100`) is set at the top of each job file.

## Jobs

| Job | Purpose |
|---|---|
| `caption_panels_qwen3vl` | final captions, 4 parallel jobs |
| `caption_strips_llava`, `caption_strips_qwen2vl` | first captions, for whole strips |
| `train_ldm` | latent diffusion from scratch (after `garfield_diffusion.cli.train_vqvae`) |
| `train_sd_lora` | Stable Diffusion 1.5 LoRA |
| `train_sdxl_lora` | SDXL LoRA; submit it again to continue an interrupted training |
| `sample_all_epochs` | same prompts for every epoch |
| `sample_sdxl_lora`, `sample_strip`, `sample_strip_demo` | panels and strips |
| `sample_bounded` | Bounded Attention |
| `sample_sd_lora`, `sample_sweep_sd_lora` | strips with Stable Diffusion 1.5 |
| `probe_sd15_panels`, `probe_sdxl`, `probe_storydiffusion` | short tests before each training |
| `app` | the web app |

```bash
sbatch slurm/train_sdxl_lora.sbatch configs/sdxl/lora_v3.yaml
bash slurm/submit.sh slurm/app.sbatch      # tries another node if the first one is broken
```

The web app prints a public `gradio.live` link in its log. It can also be opened through an SSH tunnel:

```bash
ssh -N -L 7860:<node>:7860 <login node>    # then open http://localhost:7860
```
