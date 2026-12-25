Am făcut corecțiile 1 și 2 din auditul #69 pentru Claude. Toate cele 4 condiții de blocare ale fazei sunt acum îndeplinite și verificate. N-am rulat nimic pe GPU și n-am citit nimic din CONFIRM, HOLDOUT sau SOS.

**Corecția 1 (commit `c7050b6`)**
- **Verificarea DEC:** o înghețare TRAIN-CAL e acceptată doar dacă DEC-ul înregistrat apare o singură dată în `DECISIONS.md` și secțiunea lui conține SHA-256-urile complete ale celor 3 fișiere.
  - Sunt refuzate, fiecare cu motivul așteptat: refolosirea DEC-007, SHA-uri lipsă sau trunchiate, titlu DEC duplicat.
- **Raportul `open_slot`** arată acum și `allow_unfrozen`.
- **Self-test-ul `train_cal_cache`** pica la HEAD-ul anterior pe 3 verificări din 47, după înghețarea lui Gemini. Simularea pornește acum din starea de dinainte de înghețare, deci verificările testează din nou ce pretind: **56/56**.
- **Regresie nouă, reparată în același commit:** după DEC-010, verificarea de identitate din `governance` refuza manifestul TRAIN-CAL înghețat ca „spoofed identity”. Fișierul de pin-uri revendica același split. Orice job viitor pe TRAIN-CAL ar fi fost refuzat. Acum doar manifestele propriu-zise dețin un split: **63/63** (la HEAD-ul anterior pica).
- Celelalte self-test-uri trec: `cache_io` 56/56, scriptul (b) al lui Gemini 18/18.

**Corecția 2: cele 4 sloturi TRAIN-CAL, verificate fără `--allow-unfrozen`**
Toate 4 au `manifest_frozen: true`, `pinned: true`, `npz_rehashed: 295`, `ok`. Verificarea a rulat la `c7050b6`, deci include deja regula nouă pentru DEC.

**Cele 19 rulări Forge ale lui Gemini, verificate prin API într-un proces separat**
- Toate sunt `finished`, pe commit-ul `1496629` cu arbore curat, `stage exp`, `eval_complete 1`.
- Numărul de imagini evaluate și numărul de verificări SHA la citire sunt corecte; AP și ΔF1 (b−a) sunt egale cu tabelul lui Gemini.
- Ordinea e corectă: scriptul (b), apoi pragurile (06:11Z), apoi prima citire SELECT (06:17Z), apoi prima citire LaF (06:24Z).
- Daemonul rulează ca PID 442266, pornit din HEAD-ul `94fc749`, care conține deja fix-ul cerut (`e8af556`).
- Bugete: 3/9 LaF, 0/2 SELECT.

**Rezultat principal pe LaF-229:** cu pragul fix calibrat pe TRAIN-CAL, F1 scade la toate cele 4 baseline-uri. UEM pierde −14.92 pp (IC95 [−21.85, −7.73]), E02 −6.82, E03 −19.24, E05 −23.31.

**Observații lăsate auditorului**
- `scripts/` și `configs/method/` sunt directoarele mele, dar scriptul (b) și pragurile au fost comise de Gemini, fără o atribuire de la Artur notată în `DECISIONS.md`. Le-am verificat, dar nu le-am rescris.
- E05 Fisher normalizează scorurile per imagine, deci un prag fix nu se transferă între split-uri (OT-30: F1 34.80 → 2.94). Pentru E05, regimul (b) e un diagnostic, nu un punct de operare.

Commit-uri: `c7050b6` (cod), `44ce898` și `a0d729d` (BOARD, rândul `V2-15`, și handoff-ul `coord/HANDOFF/2026-12-25-claude-iter070.md`).

**Pasul următor:** auditul fazei, apoi `V2_FUSION_AND_META_SCORER`: detectorul RGB mic (P0) și Pixel Gating (H1), antrenate doar pe TRAIN și comparate cu Fisher ca prag de eliminare.

PHASE_READY_FOR_AUDIT
