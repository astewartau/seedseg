# Prostate gold seed segmentation

`README.md` covers the current pipeline (nnU-Net v2 ensemble exported to ONNX), the web app and the test commands. This file holds what the README doesn't.

## Rules

- Patient identifiers never go in committed files: use study codes (`S001`–`S127` study cohort, `E01`–`E09` independent test set).
- Run scripts from the project root.
- Heavy work runs on Bunya through Slurm (account `a_ai_collab`, A100/H100, never `gpu_viz`). Bunya clone: `~/code/seedseg` (`SEEDSEG_REPO` in `scripts/nnunet/env.sh`; override it for a worktree). v2 data root: `$SCR/projects/prostate/v2`, with `SCR` defaulting to `/scratch/user/uqaste15`.
- v1 code (`scripts/training/`, parts of `scripts/evaluation/` and `scripts/analysis/`) is legacy: it activates the conda env `prostate39`, which no longer exists, and the paper doesn't use v1 models. History and v1 results: `docs/v1-notes.md`.

## Labels

3 classes: 0 background, 1 gold seed marker (the target), 2 prostate (CTV contour). Patients have 3 markers; inference keeps the top-K (default 3) candidates.

## Environments

uv envs built from the hashed lock files in `envs/` (see `envs/README.md`), at `$SCR/projects/prostate/env/<name>` on Bunya. All use Python 3.11.9, torch 2.6.0+cu124 and nnunetv2 2.8.1, and are self-contained (no conda, no `--system-site-packages`).

- `seedseg-train`: nnU-Net (`scripts/nnunet/`), evaluation, re-ranker, labels. `scripts/nnunet/env.sh` puts it on `PATH`.
- `seedseg-deploy`: ONNX export, parity and tests (`scripts/deploy/`).
- `seedseg-deploy-gpu`: GPU parity. The deploy Slurm scripts call the deploy envs' `python` directly.

## Data

Raw DICOM archives, the 2023 preprint snapshot and k-space are on RDM under `/QRISdata/Q0748/data/prostate/`; layout and the DICOM inventory are in `docs/rdm-data.md`.

## Web app gotcha

The dev server (`web/run.sh`) sets `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`, which multi-threaded WASM (SharedArrayBuffer) needs. Any other host must send the same headers.
