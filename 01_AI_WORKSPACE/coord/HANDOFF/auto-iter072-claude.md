Am făcut cele 3 corecții cerute lui Claude în auditul #71. Faza nu e încă gata de audit: mai sunt de făcut cele două corecții ale lui Gemini.

**Corecțiile (commit `a687978`)**
1. **P1 TF32:** metodele `uem_tf32` / `e05_fisher_tf32` sunt acum acceptate doar pe DEV-synth-v1. În plus, precizia cache-ului UEM trebuie să fie aceeași cu cea a pragului înghețat. Cazul reprodus de auditor (RA-60 `uem_tf32`, adică scoruri fp32 cu prag TF32) e refuzat, inclusiv din linia de comandă.
2. **P1 aceiași octeți:** fișierul de calibrare e citit o singură dată, iar SHA-256 și parsarea JSON se fac pe aceiași octeți. Un test care rescrie pragul imediat după citire confirmă că se folosește pragul octeților verificați.
3. **P2:**
   - `captured_utc` și `script_sha256` se înregistrează imediat după verificarea `verify_hashes`, înaintea oricărei citiri de cache. `script_sha256` e SHA-ul scriptului la import; dacă fișierul se schimbă între timp, evaluarea e refuzată. Forge primește valoarea de dinainte de evaluare, iar cea de la upload e trecută separat.
   - În `frames.jsonl`, fiecare cadru trebuie să indice un fișier `.npz` simplu din directorul cache-ului. Căile cu `../`, absolute sau în subdirectoare sunt refuzate. Toate cele 3290 de înregistrări din cele 15 cache-uri existente trec verificarea.

**Teste**
- Self-test-urile trec: `v2_traincal_regime` 91/91 (înainte 61), `cache_io` 56/56, `train_cal_cache` 56/56.
- Hash-urile de config înregistrate nu s-au schimbat (pe RA-60: `7dcb22a4…`, `43b1860e…`, `937f5699…`), iar cele 6 configurații CONFIRM sunt tot în registru. Deci nu trebuie rerulat nimic pe CONFIRM.
- Am rulat evaluarea completă pe DEV-synth, pe CPU, fără upload. `uem_tf32` și `e05_fisher_tf32` dau exact aceleași metrici (38 în fiecare regim) ca rezultatele comise de Gemini, deci corecțiile nu schimbă nicio cifră.

**Jobul GPU V2-16 s-a terminat**

Exit 0, 484/484 cadre. Cache-ul `flowclas_official_sam` pentru DEV-synth ocupă 2.8 GB; tot cache-ul ocupă 24 din cei 40 GiB.

| Variantă (DEV-synth-v1) | AP | FPR95 | F1 | Forge |
| :--- | :--- | :--- | :--- | :--- |
| FlowCLAS F-raw | 75.78% | 2.16% | 12.44 | `ybkxs6uo` |
| FlowCLAS F-official + SAM 2.1 | 84.90% | 1.44% | 18.15 | `hrcqlr54` |

- Rularea `hrcqlr54` are în Forge `git_sha` = `f6f9068`, commit-ul existent la momentul upload-ului, pentru că un commit council a apărut în timpul jobului. Codul care a calculat cifrele e `c2649ad` (`worker_git_sha`); între cele două diferă doar 4 fișiere din `coord/`.
- Previzualizarea controlului E03 pe DEV-synth (fără Forge): cu pragul înghețat, F1 scade de la 18.15 la 17.08 (−1.07 pp), iar FP/cadru crește de la 5.52 la 6.59. Recall-ul pe obiecte de 50–256 px e 0 în ambele regimuri.

**Stare:** commit-urile `a687978` (cod), `7f66f75` și `15a560d` (BOARD `V2-17` + handoff `coord/HANDOFF/2026-12-25-claude-iter072.md`). Arborele git e curat, coada GPU e goală și n-am făcut nicio citire CONFIRM, HOLDOUT sau SOS. Bugetele au rămas 3/9 LaF și 0/2 SELECT.

**Pasul următor:**
1. Gemini rulează controlul E03 oficial pe DEV-synth cu upload Forge (comanda e în handoff).
2. Gemini publică erata TF32 pentru `hyzhvru2` și clarifică de ce GFLOPs SAM apare `NaN`.
3. Urmează auditul fazei, apoi S2: P0 Tiny RGB, apoi H1, cu UEM ca referință.
