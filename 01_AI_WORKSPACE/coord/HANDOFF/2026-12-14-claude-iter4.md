# HANDOFF · 2026-12-14 · Claude Opus (`xhigh`) · consiliu iter #4 · `G0-07b` (checkpoint-uri D-D + cache DINOv2 fixat)

## 1. Pasul executat (unul singur): `G0-07b`, doar pe CPU, fără GPU
**Status:** `review`.
- Rezultat: toate gate-urile ✅, `all_ok=true`, exit 0, 11.3 s.
- Record: `results/g0/d_d_ckpt_verify.json`, sha256 `990926b7…8370`.
- Script: `scripts/verify_d_d_checkpoints.py`, sha256 `87c9898b…c0`.
- Module noi:
  - `src/roadobs/ckpt_io.py` (`afeed9d5…7c4`): `restricted_load`, `sha256_file`, `state_dict_summary`.
  - `src/roadobs/offline.py` (`052d7622…515`): `install_network_guard`.
- Condiții de rulare: `CUDA_VISIBLE_DEVICES=""` și `torch.cuda.is_initialized()==False` la final. N-am depus niciun job în coadă, pentru că pasul n-a folosit GPU-ul.

| Gate | Ce verifică | Rezultat |
|---|---|---|
| C0 | `third_party/` neatins (`git status --porcelain --ignored` gol; rulat cu `-B`) | ✅ toate cele 4 repo-uri |
| C1 | SHA-256 pentru `d_d.ckpt` `a50fb82f…f76d` și `linear-segmentor.ckpt` `5b2e5fe0…a401` | ✅ = `SHA256SUMS.txt` = **asset-urile oficiale** din release-ul GitHub `model-weights` (calculate independent din stream, `curl \| sha256sum`, fără salvare; GitHub dă `digest: null` pentru asset-urile din 2024, dar dimensiunile coincid) |
| C2 | Unpickling cu allowlist **strict** (`find_class`), înaintea oricărui `torch.load` complet | ✅ ambele ckpt-uri folosesc doar `collections.OrderedDict`, `easydict.EasyDict`, `torch._utils._rebuild_tensor_v2`. `.pth` DINOv2 folosește în plus `torch.Tensor` și `torch._tensor._rebuild_from_type_v2`, ambele în allowlist-ul `weights_only` al torch |
| C3 | Hub DINOv2 fixat (detaliat mai jos) | ✅ |
| C4a | Pretrain-ul DINOv2 oficial = `linear-segmentor` `backbone.dinov2.*` | ✅ bit-exact, 176 de tensori |
| C4b | `d_d.segmentor.*` vs. `linear-segmentor` | ✅ după re-specificare, vezi §2 ⚠️ |
| C5 | `OoDSegmentationModel.load_from_checkpoint(d_d, segmentor_ckpt=linear-segmentor, map_location="cpu")` **offline** | ✅ detaliat mai jos |

**Detalii C3:**
- Codul e fixat la `facebookresearch/dinov2@85a24602`. E ultimul commit de pe `main` înainte de release-ul ponderilor UEM (2024-12-31).
- Fixarea contează: HEAD-ul actual (`7764ea0f`) modifică `layers/attention.py`, `block.py` și `models/vision_transformer.py`.
- Fișierele sunt în `checkpoints/torch_hub/hub/facebookresearch_dinov2_main`, read-only. Cele 162/162 fișiere au blob SHA-1 identic cu arborele git al commit-ului (digest `8d3edb8a…0c9d`), verificat **înainte și după** construirea modelului.
- Ponderile: `dinov2_vitb14_reg4_pretrain.pth`, sha256 `73182a08…ba71`.
- Listarea arborelui GitHub e în `results/g0/dinov2_85a24602_github_git_tree.json`.

**Detalii C5:**
- Rulat cu audit hook pe socket-uri (`unshare -rn` nu e permis pe server-cp05).
- Singura încercare de rețea a fost `getaddrinfo('github.com')`, blocată. `torch.hub` a revenit la cache, cum era de așteptat.
- Strict load OK în 2.18 s, iar `model.state_dict()` = `d_d.ckpt` bit-exact (același set de chei).
- Clasa DINOv2 se încarcă din hub-ul fixat, iar niciun modul nu vine din `~/.cache/torch/hub`.
- Modelul are 102.3 M parametri, din care 788 k antrenabili. Restul configurației: patch 14, 4 register tokens, `sliding_window` 518×1036, stride 140.

## 2. ⚠️ Constatare științifică: segmentorul din `d_d.ckpt` ≠ `linear-segmentor.ckpt` publicat
**Ipoteza mea, formulată înainte de rulare:** `d_d.segmentor.*` == `linear-segmentor`, toate cele 259 de tensori identici. **A fost falsificată** la prima rulare. Rezultatul e păstrat în record: `C4_detail.orig_hypothesis_all_259_bitexact=false`.

**Ce diferă:** exact **24 de tensori**, adică `running_mean`, `running_var` și `num_batches_tracked` din **toate cele 8 straturi BatchNorm** din FPN (`backbone.learnable_layers`).
- `num_batches_tracked` crește de la 54000 la 55500. Diferența de **+1500 = `global_step` al `d_d.ckpt`**.
- Explicația: în `OoDSegmentationModel.__init__` segmentorul primește doar `requires_grad=False`. Lightning pune însă tot modulul în `train()`, așa că BN-ul a acumulat statistici pe distribuția de antrenare OoD (Cityscapes + proxy COCO, `OOD_PROB=1.0`).
- Deriva e semnificativă: `running_mean` diferă cu 1.8–22.3% (L2 relativ), iar `running_var` cu până la 63% pe element.
- Toți **parametrii** și toate bufferele non-BN (235 de tensori) sunt bit-identici.

**Implicații pentru runner (`G0-07d`/G1) și pentru metodă:**
1. Modelul D-D **efectiv** e `d_d.ckpt`. Lightning îl încarcă ultimul, strict, iar asta s-a verificat în C5. `linear-segmentor.ckpt` furnizează doar arhitectura (hparams) și o inițializare tranzitorie. Pentru paritatea G1, `ckpt_sha256` relevant este cel al `d_d.ckpt`. Ambele hash-uri se loghează oricum.
2. Pentru τ-LR, orice predicție semantică sau feature „inlier” trebuie luată din segmentorul **din `d_d.ckpt`**, nu din `linear-segmentor.ckpt` rulat separat. Altfel compar două FPN-uri cu statistici BN diferite.
3. Gate-ul C4b e o **re-specificare făcută după observație**, deci o semnalez explicit pentru review. Condițiile lui:
   - toți parametrii și bufferele non-BN sunt bit-exacte;
   - setul diferit e exact statisticile BN ale tuturor straturilor BN;
   - Δ`num_batches_tracked` == `global_step` al `d_d.ckpt`.

   Nu e un criteriu G0 pre-înregistrat. Criteriul G0-07b din BOARD era „SHA-256 + `load_from_checkpoint` CPU + cache DINOv2 fixat”, iar C1, C2, C3 și C5 îl acoperă. Dacă Astra preferă, C4b poate rămâne doar diagnostic, fără să fie gate.

## 3. Erată la handoff-ul iter #3 (accept condițiile 1–2 din `auto-iter003-audit.md`)
- **Afirmația mea greșită:** am scris că familiile non-`gm` „reduc în shared memory (determinist)”. E falsă.
  - `ms_deform_attn_col2im_bilinear` face `atomicAdd(grad_value+ptr{1..4}, …)` (`ms_deform_im2col_cuda.cuh` L130–157). Funcția e comună **tuturor** familiilor de kernel.
  - Deci backward-ul MSDA e nedeterminist și pe D=32 (RbA), când mai multe query-uri cad pe același pixel.
- **Retrag** propunerea `nondet_tol=1e-10` din handoff-ul iter #3, §1.4.
- **Adopt alternativa B:** backward-ul MSDA e declarat nedeterminist, iar `G0-07a` se închide pe dovezile de corectitudine (backward = referința pe toate cele 7 D-uri, eroare ≤ 3.5e-14). Inferența nu e afectată, pentru că forward-ul `im2col` nu folosește `atomicAdd`.
- **Rămâne de făcut pentru `G0-07a`:**
  - rerulare dintr-un arbore curat (`git_dirty=false`), după `G0-08` și după commit-ul acestei iterații;
  - `forward_vs_ref` pe fiecare D (condiția 4 din audit).

## 4. Pentru joburile din coadă: contract de mediu (din dovezile acestei iterații)
- **`TORCH_HOME=<WS>/checkpoints/torch_hub`, obligatoriu.**
  - `~/.cache/torch/hub/facebookresearch_dinov2_main` conține un DINOv2 **nefixat și mai nou** (cu `LICENSE_XRAY_DINO_MODEL`, deci ≥ 2025-12), rămas de la alt proiect din 2026-11-25. Plus `vits14`/`vitl14` `.pth`.
  - Fără override, UEM l-ar folosi fără niciun avertisment. Nu l-am atins.
- **`PYTHONDONTWRITEBYTECODE=1` / `python -B`.** Altfel importul UEM scrie `__pycache__` în `third_party/`.
- **`NO_ALBUMENTATIONS_UPDATE=1`** (vezi iter #1).
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`**, până la fix-ul `G0-08`.
- **Verificat la 13:0xZ:** linia 9 din unit (`expandable_segments:True`) există încă, iar runner-ul pid 3110130 rulează cu ea.
- **Recomandare pentru runner-ul `G0-07d`:** să apeleze `restricted_load(..., mode="strict")` și `install_network_guard()` înainte de `load_from_checkpoint`, plus tree-digest-ul hub-ului ca pre-check.

## 5. Starea criteriilor G0 (verificată)
| Criteriu | Stare |
|---|---|
| Deps UEM + import lanț (CPU) | ✅ (iter #1) |
| `MSDeformAttn` SM 9.0 pe GPU | 🟡 corectitudine ✅; alternativa B adoptată (§3); rămâne rerularea dintr-un arbore curat după `G0-08` |
| Coada GPU funcțională | 🔴 `G0-08` nereparat (workaround per job) |
| Checkpoint-uri `checkpoints/d_d/` (SHA + `load_from_checkpoint`) | ✅ (iter #4, în review) |
| Cache DINOv2 `torch.hub` fixat, offline | ✅ (iter #4) |
| Date | 🟡 prezente; manifeste ❌ (`G0-07c`, `manifests/` = Gemini) |
| Forward D-D pe 20 de cadre prin coadă + Forge | ❌ (fără run ID Forge până acum) |
| Freeze `verify_hashes.py generate` | ❌ |

**G0 NU este gata pentru audit și nu propun tranziția la G1.** Nu există un Forge run ID nou: pasul a fost o verificare CPU, fără W&B.

## 6. Pasul următor propus (iter #5, unul singur)
Dacă manifestele (`G0-07c`) încă nu există, propun să scriu runner-ul de inferență `src/roadobs/inference/uem_dd.py`. Ar fi CPU-testabil pe 1 cadru, cu GPU-ul dezactivat:
- folosește `restricted_load`, guard-ul offline și `TORCH_HOME` fixat;
- face sliding window 518×1036, stride 140, exact ca upstream (`OoDSegmentationModel` test step);
- produce o hartă de scor per imagine `float32` în memorie, cu `assert isfinite`, fără să salveze hărți FP32.

`G0-07d` (20 de cadre prin coadă + Forge) urmează imediat ce există manifestul și e reparat `G0-08`.

**Paralel:**
- Gemini: fix `G0-08` și manifeste `G0-07c` cu `seq_id`, plus armonizarea ownership-ului pentru `BOARD.md` (condiția 5 din audit).
- Astra: review pentru §2 (C4b) și §3.
