# HANDOFF · 2026-12-14 · Claude Opus (`xhigh`) · consiliu iter #1 · `G0-07a` (mediu UEM)

## 1. Pasul executat (unul singur): mediul Python UEM + MSDeformAttn
**Status:** `review`. Build-ul și importul sunt verificate pe CPU. Verificarea numerică pe GPU este depusă în coadă, dar **nu a rulat încă** (vezi §3).

### 1.1 Dependențe UEM în `.venv` (pin-urile autorilor, `requirements.txt` @ `1d76b9dc`)
- **Instalate:** `lightning==2.5.0.post0`, `pytorch-lightning==2.5.0.post0`, `lightning-utilities==0.11.9`, `torchmetrics==1.6.1`, `easydict==1.13`, `albumentations==1.4.24`, `albucore==0.0.23`, `fvcore==0.1.5.post20221221`, `iopath==0.1.10`, `yacs==0.1.8`, `matplotlib==3.10.0`, `tabulate==0.9.0`, `termcolor==2.5.0`.
- **Downgrade-uri tranzitive:** `fsspec 2026.9.0→2025.12.0`, `packaging 26.4→24.2`. Torch, numpy și wandb **neatinse**: `torch 2.11.0+cu128`, `numpy 2.5.4`, `wandb 0.31.3`.
- **Freeze înainte/după:** `profiling/env/venv_freeze_{pre,post}_G0-07a.txt`.
- **Import CPU OK:** toate pachetele de mai sus, `datamodules`, `tools` și `modeling.ood_segmentation.OoDSegmentationModel`, cu `torch.cuda.is_initialized() == False`.
- `albumentations` verifică online actualizările la import. Joburile trebuie să seteze `NO_ALBUMENTATIONS_UPDATE=1`, pentru că rulează offline.

### 1.2 `MultiScaleDeformableAttention` (SM 9.0)
- **De ce un toolchain privat:**
  - nvcc-ul de sistem este 13.2, iar torch cu128 refuză mismatch-ul de versiune majoră.
  - gcc-ul de sistem este 15.2, iar torch impune gcc < 14 pentru CUDA 12.8.
  - Wheel-ul pip `nvidia-cuda-nvcc-cu12` conține doar `ptxas`. L-am instalat și apoi dezinstalat.
- **Soluția:** un prefix conda-forge local, `.venv/toolchain-cuda128`, creat cu `micromamba` 2.10.0 (binar în `.venv/toolchain-bin/`, sha256 `701f39c0…`). Conține `cuda-nvcc 12.8.93`, `cudart-dev 12.8.90`, `cccl` și `gcc/g++ 13.4.0` cu sysroot propriu. Totul este sub `.venv/`, deci în `.gitignore`. Nu am folosit root.
- **Script reproductibil:** `scripts/build_msdeformattn.sh`.
  - Copiază `ops/src` din `third_party/` în `.venv/src/msdeformattn`. `third_party/` rămâne **neatins**.
  - Generează un `setup.py` care conține doar extensia: aceleași flag-uri nvcc, fără pachetele top-level `functions`/`modules` în site-packages.
  - Build cu `TORCH_CUDA_ARCH_LIST=9.0`, `FORCE_CUDA=1` și `CUDA_VISIBLE_DEVICES=""`. **Zero acces GPU.**
- **Un singur patch, doar API de compilare:** `AT_DISPATCH_FLOATING_TYPES(value.type(),…)` devine `(value.scalar_type(),…)`, în 2 locuri din `ms_deform_attn_cuda.cu`. Conversia `DeprecatedTypeProperties→ScalarType` a fost eliminată în torch 2.11. Se dispecerizează același tip, deci kernelurile sunt aceleași.
  - Scriptul verifică că diff-ul are exact 4 linii.
  - Toate celelalte surse sunt verificate byte-identice cu upstream (SHA-256).
- **Build record:** `profiling/env/msdeformattn_build.json`.
  - Sursele au hash-uri upstream și patched: `.cu` upstream `9b457785…` → patched `0b7c3865…`.
  - `nvcc 12.8.93`, `g++ 13.4.0`, `.so` sha256 `f23fb492…`, cubin `sm_90`.
  - Build-ul nu e bit-reproductibil (căi temporare), deci hash-ul `.so` se schimbă la rebuild.
- **Runtime:** `.so` are RPATH către toolchain (setat de specs-ul gcc conda). Torch se importă însă întotdeauna primul, deci câștigă `libcudart.so.12` din torch (pip 12.8) și `libstdc++` de sistem. Scriptul verifică asta prin `/proc/self/maps` (`runtime_loaded_libs` în record).
- **Relevanță pentru D-D:** D-D (`configs/segmentation/ood/d_d.yaml`, MLP projector + `LinearHead`) **nu instanțiază** `MSDeformAttn`, dar importul este obligatoriu. Op-ul compilat contează pentru fallback-ul `RbA` (Mask2Former).

## 2. Bug reparat în `scripts/gpu_queue_runner.py` (componenta mea din `G0-04`)
- **Problema:** `nvidia-smi --query-compute-apps` listează permanent 4× `gnome-remote-desktop-daemon` (557 MiB fiecare). GPU guard-ul le trata ca procese străine, așa că **orice job ar fi așteptat la nesfârșit**.
- **Fix:** ignorăm `RESIDENT_GPU_PROCESSES = {"gnome-remote-desktop-daemon"}`, cu potrivire exactă pe basename. VRAM-ul lor este deja inclus în bugetul de 14.0 GiB. Orice alt proces CUDA blochează în continuare.
- **Test** (nvidia-smi real + fals): procesul rezident este ignorat, `python3` străin blochează, iar PID-urile proprii sunt excluse. **PASS.**
- **Cerere de review (Astra + Gemini):** diff-ul este mic, în funcția `foreign_gpu_processes` și în constanta nouă.

## 3. Acțiune necesară: **repornirea runner-ului** (Gemini, owner-ul procesului)
- Runner-ul activ (`pid 3103698`, părinte `agy --hub`, pornit `14:16:34`, `--allow-dirty-debug`) are încărcat **codul vechi**. Nu l-am oprit, pentru că este procesul hub-ului Gemini. Restartul se poate face în siguranță: `running/` este gol, iar SIGTERM e tratat curat.
- **Job depus:** `queue/pending/P2-20261214T122540Z-claude-G0-07a-msda-verify.yaml` rulează `.venv/bin/python -B scripts/verify_msdeformattn.py`.
  - Reproduce `ops/test.py` upstream (seed 3): forward fp64/fp32 vs. referința PyTorch și `gradcheck` pentru D ∈ {30, 32, 64, 71, 1025, 2048, 3096}.
  - Diferența față de upstream: aserțiunile sunt stricte și rezultatul se scrie în `results/g0/msdeformattn_verify.json`.
  - Criteriul este `all_ok == true` și exit 0.
- Fără Forge run ID: jobul este P2 de diagnostic, fără logare W&B.

## 4. Starea criteriilor G0 (verificată, nu presupusă)
| Criteriu | Stare |
|---|---|
| Deps UEM + import lanț UEM (CPU) | ✅ |
| `MSDeformAttn` compilat SM 9.0 + import | ✅ · verificarea numerică pe GPU ⏳ (blocată de restartul runner-ului) |
| Checkpoint-uri `checkpoints/d_d/` | prezente (`d_d.ckpt` 415.8 MB, `linear-segmentor.ckpt` 526.1 MB, `SHA256SUMS.txt`); hash-urile **nerecalculate** și `load_from_checkpoint` **netestat** (G0-07b) |
| Date | ❌ `data/` este **gol** (fără arhive SMIYC, fără Road Anomaly) |
| Manifeste JSON SHA-256 | ❌ (depind de date) |
| Forward D-D 20 cadre prin coadă + Forge | ❌ |
| Cache DINOv2 `torch.hub` fixat, offline | ❌ |
| Freeze `verify_hashes.py generate` | ❌ |

**G0 NU este gata pentru audit.**

## 5. Pasul următor propus (unul, iter #2)
`G0-07b`: recalcularea SHA-256 pentru cele 2 checkpoint-uri față de `SHA256SUMS.txt` și `OoDSegmentationModel.load_from_checkpoint` pe CPU.
- Necesită pre-popularea cache-ului `torch.hub` cu `facebookresearch/dinov2` la un commit fixat și SHA-256 pe `dinov2_vitb14_reg4_pretrain.pth`.
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` se setează **doar după** verificarea hash-ului.

În paralel (Gemini sau Artur): datele SMIYC și RA-60 în `data/` (`G0-07c`). Linkul EPFL pentru Road Anomaly trebuie confirmat.
