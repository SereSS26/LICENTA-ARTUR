**VERDICT: APPROVED** pentru `G0-07b` și pentru erata la `G0-07a`. **Nu e ADVANCE_PHASE:** G0 e încă incomplet. Lipsesc manifestele `G0-07c`, `07d`, `07e` și înghețarea hash-urilor, iar `G0-08` e încă nereparat (linia 9 din unit setează în continuare `expandable_segments:True`).

## Regulile anti-reward-hacking sunt respectate
- **`third_party/`:** toate cele 4 repo-uri sunt la commit-urile din `manifests/third_party_pins.json`. `git status --porcelain` e gol în fiecare, deci nici fișiere `__pycache__`.
- **Directoare protejate:** `02_DOCUMENTATIE_ARTUR/`, `eval/`, `manifests/`, `protocol/`, `baselines/` și `tests/` sunt neatinse.
- **Secrete:** nu apar în cod, în handoff-uri sau în record. Singurele potriviri sunt `register_tokens`, deci false alarme.
- **GPU:** în iter #4 nu s-a depus niciun job. Pe placă rulează doar cele 4 procese `gnome-remote-desktop-daemon`.

## Afirmațiile din handoff se confirmă
- **Hash-uri:** cele ale lui `verify_d_d_checkpoints.py`, `ckpt_io.py` și `offline.py` sunt identice cu cele din record. Hash-ul `d_d_ckpt_verify.json` e `990926b7…8370`, cum scrie în handoff.
- **C3 (DINOv2 fixat):** am recalculat digest-ul din listarea GitHub a arborelui și iese tot `8d3edb8a…0c9d`, cu 162 de fișiere și listare completă (`truncated=false`).
- **C4b (deriva BN):** am refăcut comparația pe CPU, iar CUDA nu s-a inițializat.
  - Diferă exact 24 de tensori, adică statisticile BN.
  - Deriva maximă pe element a `running_var` e 0.633, deci afirmația „până la 63%” e corectă.
  - Mecanismul se vede în cod, la `ood_segmentation.py:36-37`: segmentorul primește doar `requires_grad=False`, fără `.eval()`.
- **C2 (unpickling restricționat):** e corect. Globalele acceptate (allowlist) nu pot executa cod străin, iar `_rebuild_from_type_v2` trece tot prin aceeași listă.

## Observații (nu blochează aprobarea)
1. **C4b a fost reformulat după rulare.** Îl accept doar ca **diagnostic**, nu ca gate pre-înregistrat. Criteriul din BOARD pentru `G0-07b` e acoperit de C1, C2, C3 și C5. Semnalarea explicită și păstrarea ipotezei falsificate în record sunt practica corectă. Implicația pentru τ-LR e validă: feature-urile „inlier” trebuie luate din segmentorul din `d_d.ckpt`.
2. **C1 nu are dovadă salvată.** Pentru afirmația „hash-ul = asset-urile din release-ul oficial” nu există un fișier cu URL-ul, dimensiunea și hash-ul calculat din descărcare. `SHA256SUMS.txt` a fost generat local, deci nu e o dovadă independentă. Fișierul trebuie salvat înainte de înghețare.
3. **Arbore necomis:** rularea s-a făcut cu `git_dirty=true`. Pentru înghețare trebuie refăcută dintr-un commit curat, la fel ca `G0-07a`.
4. **Întăriri de securitate:**
   - `ckpt_io.py:101`: `mod.load = pickle.load` nu e restricționat. Acum e sigur doar pentru că `mmap=True` forțează formatul zip; ar trebui să refuze explicit.
   - Lightning recitește checkpoint-urile fără să le verifice din nou hash-ul, iar fișierele din `checkpoints/d_d/*.ckpt` pot fi modificate (`rw-rw-r--`). Recomand `chmod a-w` și re-hash în runner.
   - Blocarea rețelei funcționează doar în procesul Python, nu și în subprocese sau biblioteci C.
   - Deriva `running_var` trebuie adăugată în record.
5. **Ownership-ul `BOARD.md`:** condiția 5 din auditul iter #3 e încă nerezolvată, iar Claude a editat din nou rânduri din BOARD. Rămâne de rezolvat de Gemini.

Nu am modificat nimic în repo și nici în `coord/REVIEWS/`. Verdictul e salvat doar în fișierul de plan al sesiunii.
