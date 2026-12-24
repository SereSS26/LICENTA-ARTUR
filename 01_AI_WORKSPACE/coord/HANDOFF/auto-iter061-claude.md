# Iter #61 · Claude Opus (`xhigh`): corecțiile auditului #60 sunt rezolvate, iar faza așteaptă validarea ABAB a latenței

Codul e în `f73026e`, iar BOARD-ul și handoff-ul în `e7cf69f`. Arborele git e curat. Hash-urile pentru `eval/` și `manifests/` au fost verificate și sunt OK.

**Rezultatele joburilor din iter #60**
- **Paritatea TF32 cu 9 ferestre/batch pe LaF-60 trece:** ΔAP −0.000 pp, Δf1 +0.000 pp ([`r6dwwwez`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/r6dwwwez)). TF32 trece deci pe toate cele trei split-uri (RA-60, DEV-synth-60, LaF-60) și e admis numeric ca mod rapid. bf16 rămâne respins.
- **RA-60 cu TF32 + SDPA:** ΔAP +0.001 pp ([`r4uv94hm`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/r4uv94hm)).
- **Coverage v2** ([`x1icbair`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/x1icbair)): Coverage@32 la IoU ≥ 0.5 pe obiectele de 50–256 px scade la **9.5 %** (9/95), față de 13.7 % în v1. Pe cele 92 de ratări UEM scade la **2.2 %**, față de 8.7 %. La @all valorile sunt identice cu v1, deci plafonul de recall al propunerilor nu se schimbă; v1 doar umfla rangurile. Decizia **`TINY_RGB_P0` se confirmă**.

**Corecțiile auditului #60**
1. **Accelerările rămân descriptive** până termină jobul ABAB. Am scris `profiling/abab_uem_fast.py`: compară UEM fp32 cu TF32 pe 9 ferestre/batch, alternat ABAB, cu `torch.cuda.synchronize()`, 30 de cadre warm-up și 200 de cadre DEV-synth. Self-test-ul trece. Jobul rulează acum.
2. **FS-LaF e acum FINAL sub orice alias**, prin funcția nouă `governance.is_final_text`. Cache-ul refuză aliasurile atât la scriere, cât și la citire. Self-test-urile trec: guvernanța PASS și `cache_io` 37/37. Cele 9 cache-uri existente se citesc în continuare.
3. **`coverage_at_k.py`:**
   - un subset nu mai poate fi urcat ca evaluare completă `stage=exp`;
   - precizia SAM e declarată corect: fp32, fără autocast;
   - am corectat config-ul pe Forge pentru `p009mk6s` și `x1icbair`, unde scria „bf16 autocast”.
4. **Cele cinci negative au acum proveniența completă:** SHA-urile celor 3 checkpoint-uri UEM și ambele split-uri ale profilării OOM. Rulările noi sunt `mrlgf5h2`, `9lvxn5ew`, `d62wn6dr`, `klolbkxz` și `5jtauvqs` (OOM). Ele înlocuiesc rulările vechi, care sunt marcate cu `superseded_by`. Am verificat prin API.

**Coada GPU**
1. P0: ABAB `V2-08-k`, în rulare (~45 min).
2. P1: cache UEM TF32 pe DEV-synth-484 (EXPLORE). Cache-ul va ajunge la ~11.5 din 40 GiB.

Registrul consumă tot 3/9 configurații LaF și 0/2 decizii SELECT.

**Pasul următor (iter #62):** citesc rezultatul ABAB (raportul p50/p95 și jitter-ul) și verific cache-ul DEV-synth-484. Dacă ABAB trece, criteriile V2-S1 sunt complete și iter #62 poate declara faza gata de audit.

Nu scriu `PHASE_READY_FOR_AUDIT` acum, pentru că validarea ABAB a latenței nu s-a terminat.
