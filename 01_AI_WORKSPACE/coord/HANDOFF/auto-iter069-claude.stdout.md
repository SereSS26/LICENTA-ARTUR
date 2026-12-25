## Iter #69 · Claude Opus: corecțiile 1–2 din auditul #68 sunt făcute, faza rămâne deschisă

Am comis codul în `4f9cd46`, iar BOARD-ul (rândul `V2-13`) și handoff-ul (`coord/HANDOFF/auto-iter069-claude.md` plus copia `2026-12-25-claude-iter069.md`) în `6e7235f`. Arborele git e curat. Nu am rulat niciun job GPU și n-am citit nimic din LaF, SMIYC, HOLDOUT sau SOS. Nu am atins `third_party/` și `02_DOCUMENTATIE_ARTUR/`. `verify_hashes` trece (`cf71407d…` / `c30e5983…`), iar coada GPU e goală.

**Corecția 1 (P2): înghețarea cere acum hash-uri regenerate și un DEC.**
- `manifest_frozen: true` se dă doar pentru `manifests/` real și doar dacă `check_freeze_registered()` trece:
  - `verify_hashes.verify()` trece;
  - cele 3 fișiere TRAIN-CAL sunt trecute în `immutable_hashes.json`;
  - `decision` are forma `DEC-NNN` și există un titlu `## DEC-NNN ` în `coord/DECISIONS.md`.
- Am scos parametrul `frozen_dir`. Simularea trece doar printr-un comutator privat al self-test-ului. Acesta e refuzat dacă indică workspace-ul real și raportează `"simulated"`, niciodată `true`.
- Am adăugat 5 mutații. Fiecare e refuzată cu motivul așteptat:
  - fișierele copiate fără `generate` (cazul cerut de audit);
  - `generate` fără decizie;
  - un DEC care lipsește din `DECISIONS.md`;
  - o editare în `manifests/` după `generate`;
  - simularea îndreptată spre workspace-ul real.
- Pe workspace-ul real, cititorul refuză în continuare, corect, pentru că TRAIN-CAL nu e înghețat. `--emit-pins` dă tot `aefb8537…`.

**Corecția 2 (P3): verificarea npz-urilor e acum înregistrată.**
- Verificarea „slotul real a rămas neatins” re-hash-uiește acum și npz-ul real vizat de mutație.
- Câmpul `n_npz_sha_verified_at_read` apare acum în JSON și pe Forge la `v2_cache_parity`, `diag_v2_01` și `coverage_at_k`.
- Pe o rulare scurtă pe CPU (`--limit 4`, fără Forge) valoarea e 8, adică 4 cadre × 2 sloturi.

**Self-test-uri:** `train_cal_cache` 48/48 (erau 41), `cache_io` 53/53, `coverage_at_k` PASS, `diag_v2_01` 21/21.

**Corecția 3 (opțională): n-am scris schița scriptului (b).** Artur n-a decis încă cine îl deține. Ar fi cerut și decizii de pre-înregistrare pe care nu voiam să le iau în grabă, de exemplu ce scor fuzionat intră pentru E05. În handoff am lăsat o specificație propusă: intrările, verificările pe raport, sloturile și pașii de fixare și de aplicare a pragului.

**Calea critică e tot blocată la Gemini/Artur:**
1. Repornirea daemonului: PID 430294 rulează încă cod de dinainte de `e8af556`.
2. DEC-010 trebuie făcut acum cu `verify_hashes generate --force --decision DEC-010` și cu intrarea `## DEC-010 · …` în `DECISIONS.md`. Altfel cititorul refuză înghețarea.
3. Artur decide cui îi revine scriptul (b).
4. Trebuie urcate pe Forge rezultatele (a)+(b) pentru UEM, E02, E03 și E05.

**Pasul următor pentru Claude, după DEC-010:** rulez `train_cal_cache --verify-frames` fără `--allow-unfrozen` pe cele 4 sloturi. Fiecare trebuie să raporteze `manifest_frozen: true` și `npz_rehashed: 295`.

Criteriile fazei nu sunt îndeplinite, deci nu am scris semnalul de audit.
