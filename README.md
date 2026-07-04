# ADL_mental_privacy
# NeuroAI Project 6B — Privacy/Utility Tradeoff in Brain Encoding

ADL Summer 2026 · University of Leipzig

## Project Summary
Empirical vulnerability assessment of brain encoding models.  
We train an encoder (stimulus → brain response), then a decoder (brain response → stimulus),
and measure how much private information leaks. We implement Gaussian noise injection as a
differential-privacy safeguard and plot the privacy/utility tradeoff.

## Project Paper

https://docs.google.com/document/d/1rh14CmgS5P00gOFr3r32JUHnanFkPbNb_d_HFEwn4zk/edit?usp=sharing

- ethical Neurorights
- safeguards

## Setup

Clone the repository:
```bash
# SSH (recommended)
git clone git@git.informatik.uni-leipzig.de:adl_maeuse/adl_mental_privacy.git

# HTTPS (alternative)
git clone https://git.informatik.uni-leipzig.de/adl_maeuse/adl_mental_privacy.git

cd adl_mental_privacy
```

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate neuroai
```
**Note on GPU:** if you have no CUDA GPU, remove the `pytorch-cuda` line from `environment.yml` before running `conda env create`.

Register as a Jupyter kernel (optional):
```bash
python -m ipykernel install --user --name neuroai --display-name "NeuroAI 6B"
```

## Updating the environment

If you add a new package, update `environment.yml` and let teammates know to run:
```bash
conda env update -f environment.yml --prune
```

## Project Structure

```
adl_mental_privacy/
├── src/                  # reusable modules (models, data generation, metrics)
├── notebooks/            # exploration and final figures
├── figures/              # saved plots
├── data/                 # generated synthetic data (git-ignored)
├── checkpoints/          # saved model weights (git-ignored)
├── environment.yml       # conda environment
└── README.md
```

## Pipeline (planned)

1. `src/data.py`     — synthetic stimulus + brain response generation
2. `src/models.py`   — encoder and decoder architectures
3. `src/train.py`    — training loops
4. `src/metrics.py`  — encoder quality + leakage measures
5. `src/noise.py`    — Gaussian noise injection (privacy safeguard)
6. `notebooks/`      — experiments and figures

## RUNNING PROJECT

```
cd src
python train.py 
```
### config parameters

in config.py - test if decoding is working without any noise injection
how much information could possibly even leak from the voxels?
1. Upper bound check (no encoder/decoder involved at all): can class be linearly read directly off the clean voxels? If this is near chance (0.10 for CIFAR-10), nothing downstream can leak more than that, and the whole pipeline needs rethinking (e.g. fewer PCA components discarded, or different ResNet layer).
2. End-to-end check at σ=0 (QUICK_SIGMA0_ONLY=True): does the full encoder→decoder chain actually reconstruct recognizable images and beat-chance leakage, with zero noise?

- if you dont want to use CACHE
USE_CACHE = FALSE 


## Work packages
**Encoding Decoding Modelle**
- Welche Modelle gibt es
- Was haben andere implementiert

**Safeguards**
- Noise injection
- Simple project with tested methods

**Neuro-rights Neuro-ethics**