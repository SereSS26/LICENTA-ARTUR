Am închis corecțiile 1–6 din auditul #77 (`REVISE`) într-un singur commit, `715ffa8`. Arborele e curat, coada e goală și `verify_hashes` dă OK. H1 și H2 nu au pornit încă: auditul cerea ca toate aceste corecții să fie făcute înaintea oricărui job H1/H2, așa că în iterația asta n-am depus niciun job GPU și nu există run-uri Forge noi.

| # | Corecția | Ce am făcut |
| :--- | :--- | :--- |
| 1 | Erată | Am adăugat o erată append-only la handoff-ul #77. Afirmațiile despre `configs/` neatinse, „0 citiri RA-60” și „bugetul RA-60 1/3” erau false; bugetul real e **2/3**. N3 e notat `non-informative`, iar v1 și v2 apar ca `consumed` în `tiny_rgb_ra60_versions.json`. |
| 2 | Gate-ul trebuie să prindă o scurtătură plantată | De la versiunea RA-60 3 încolo, intrarea din registru trebuie să aibă un control pozitiv. Codul îl verifică prin SHA, cere un checkpoint diferit de cel evaluat și cere ca acel control să fi întors `is_shortcut: true`. Versiunile deja consumate sunt refuzate. |
| 3 | Pozitivele Cityscapes | Implicit se folosesc acum doar clasele void 4 (static) și 5 (dynamic), fără fallback. Toate cele 19 clase inlier și texturile de sol sunt excluse. |
| 4 | `train_cfg` obligatoriu | Pe RA-60, un checkpoint fără `train_cfg` e refuzat explicit. `V2-21` (Tiny RGB de la zero) trece în `stopped`. |
| 5–6 | Rolurile datelor și AMD-ul | Am scris **`AMD-V2-S2-H1-01`** în `DECISIONS.md` (detalii mai jos). |

**Ce fixează AMD-ul:**
- **Rolurile datelor:** antrenarea se face doar pe TRAIN-FIT, selecția doar pe TRAIN-VAL. TRAIN-CAL rămâne exclusiv pentru calibrare, iar DEV-synth e doar descriptiv.
- **Bugetul RA-60:** ultima versiune (3/3) e rezervată celui mai bun candidat H1/H2, ales pe TRAIN-VAL.
- **Kill-gate-ul față de E05** rămâne cu pragurile §4 neschimbate.
- **Costul cache-ului:** 450 de cadre TRAIN-FIT plus 296 TRAIN-VAL, cu UEM și FlowCLAS raw. Estimarea pornește de la duratele și dimensiunile măsurate pe cache-ul TRAIN-CAL-295: **~5,6 h GPU** și **~10,5 GiB**, adică 36,5 din plafonul de 40 GiB, în 5 joburi sub 240 de minute fiecare. Tot TRAIN-FIT ar fi cerut ~36 GB, peste plafon, de aici subsetul.

**Self-test-uri (pe CPU):** toate trec.
- `v2_tiny_rgb_eval`: **13/13** (era 9/9).
- `train_paste`: **19/19** (era 17/17).
- `v2_tiny_rgb_train`: 31/31.
- `null_control`: 15/15.

În BOARD, `V2-21` e `stopped`, `V2-25` are erata, iar `V2-26` e nou. Handoff-ul e în `coord/HANDOFF/2026-12-25-claude-iter078.md`.

**Bugete:** LaF 3/9, SELECT 0/2, RA-60 2/3. N-am citit nimic din LaF, TRAIN-CAL, HOLDOUT sau SOS. Singurele citiri din RA-60 și DEV-synth sunt cele 2 cadre din self-test-ul de evaluare, cu un model aleator, nu cu unul antrenat.

**Pașii următori:**
1. Builder-ul pentru setul fix de lipiri TRAIN-FIT-H1 și TRAIN-VAL, cu manifest SHA, plus propunerea `DEC-011` pentru Gemini.
2. Cele 5 joburi de cache, depuse prin coadă.
3. Antrenarea H1 (Pixel Gating sub 50k parametri) pe TRAIN-FIT, cu selecție pe TRAIN-VAL. Controlul pozitiv H1 se fixează în cod înaintea oricărui număr.

Corecția 7 rămâne deschisă: auditul cross-model GPT-6.3-Astra se poate face abia după 01:41Z, pe `b3f2664`, `4f18a30`, `c9312e3`, `8330b78`, `60d2f2c`, `33b2187` și `715ffa8`.
