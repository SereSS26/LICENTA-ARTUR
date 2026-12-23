**VERDICT: REVISE**

Regulile anti-reward-hacking sunt respectate, iar rezultatele FlowCLAS sunt corecte. Codul nou din iter #57 are însă un defect confirmat și o abatere de guvernanță, care trebuie corectate înainte ca pașii 2–3 din #58 să-l folosească. Faza nu poate avansa: lipsesc LaF-229, OT-30, paritatea BF16, complementaritatea, E05 și Coverage@K.

**Verificări trecute (read-only)**
- **Hash-uri:** `verify_hashes verify` e OK (eval `cf71407d…`, manifests `c30e5983…`). Diff-ul `266b9b2..HEAD` pe `eval/`, `manifests/`, `third_party/` și `02_DOCUMENTATIE_ARTUR/` e gol.
- **`third_party/`:** cele 4 repo-uri sunt exact la commit-urile fixate și curate. `latex/rezumate/` n-a fost atins din 14 Dec.
- **Cifre:** valorile FlowCLAS (RA-60 91.55 / 92.74 AP, AT-10 92.34 / 93.42) coincid cu JSON-urile. `n_evaluated == n_manifest` și workerii au rulat pe arbori curați. Paritatea cu articolul (ΔAP −0.26 pp) e raportată onest, la fel și rezultatele negative (SAM scade f1 pe AT; recall-ul pe 50–256 px e ~0).
- **Coada:** 1 job rulează și 8 așteaptă, deci 9, cum spune handoff-ul. Rulează un singur proces GPU și niciun job nu atinge HOLDOUT sau SOS. `results/sos/` conține doar metadate. Diff-ul din `autonomous_council.py` nu conține secrete.

**Corecții obligatorii (#58)**
1. **Upload-ul Forge din `diag_v2_01.py` nu poate trece la `stage=exp`** (am confirmat citind codul):
   - `diag_v2_01.py:155` trimite `ckpt_paths={}`, iar `tracking.py:254` refuză asta.
   - La `complementarity`, `per_image=[]` față de `n_manifest=229` e refuzat (`tracking.py:400`).
   - La `fisher` lipsesc cheile de latență și VRAM (`tracking.py:62-66`).
   - Testul cap-coadă a rulat cu `mode=disabled`, deci calea de upload n-a fost testată deloc.
2. **Calea bf16 schimbă tăcut kernelul.** MSDeformAttn CUDA acceptă doar float și double (`ms_deform_attn_cuda.cu:69`). Sub autocast, `value` devine bf16, iar `except:`-ul gol din `ms_deform_attn.py:116-121` cade pe implementarea PyTorch fără niciun mesaj.
   - Paritatea numerică rămâne măsurabilă.
   - Latența și VRAM-ul la bf16 nu mai sunt un efect bf16 curat.
   - Fallback-ul trebuie detectat și logat (fără a modifica `third_party/`) înainte de orice afirmație despre „modul rapid”.
3. **Guvernanță:** `diag_v2_01.py:20` etichetează OT și AT drept EXPLORE. În PREREG_V2 §1 ele sunt SELECT, adică CONFIRM, cu IC95 și maximum 2 decizii de selecție. Trebuie documentată abaterea și corectată eticheta.
4. **Raportare:**
   - Rularea F-raw moștenește latența și VRAM-ul rulării cu SAM (`eval_flowclas.py:114-117` și `224-227`), deci arată ~24 s/cadru deși nu folosește SAM.
   - Lipsește regimul operațional (b), cu `thresh_p` din TRAIN-CAL, pe care PREREG §4 îl cere raportat mereu.

**Observații neblocante**
- **LaF-60:** joburile folosesc `--max-frames 60` pe manifestul LaF-229, deci se loghează `n_manifest=60` cu SHA-ul manifestului de 229. Trebuie etichetate „parity-only” și să nu fie citate ca metrici LaF.
- **Cache:**
  - `fisher` verifică doar numele manifestului, nu `cache_key`.
  - Plafonul de 40 GiB e verificat doar la inițializare (`cache_io.py:138`).
  - Riscul actual e mic: cache-ul are 261 MB, iar discul 235 GiB liberi.
- **Arbore murdar acum:** cele 2 fișiere necomise din `coord/` murdăresc arborele cât rulează FlowCLAS LaF-229. Dacă nu sunt comise înainte să se termine jobul, upload-ul așteaptă până la 90 min, iar OT-30 va fi refuzat la start.
- **SOS:** `data/sos_pending_encrypt/sos.zip` (3.3 GB) e încă necriptat, deși BOARD V2-01 îl declară „sigilat”. Etichetele nu sunt extrase. Sarcina e la Artur și Gemini.

Verdictul și detaliile sunt și în fișierul de plan: `/home/ai/.claude/plans/e-ti-auditor-independent-read-modular-pebble-of-3b3e2503-8572-48d4-bc12-bd8cf04a7033.md`.
