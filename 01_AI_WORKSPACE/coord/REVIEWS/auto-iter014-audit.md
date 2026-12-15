**VERDICT: APPROVED** (nu `ADVANCE_PHASE`)

Iter #14 respectă regulile anti-reward-hacking și afirmațiile din handoff sunt corecte. Faza G2 nu se poate închide încă: D2a n-a început, iar ratificările pentru D1, D2b, D2c și pentru amendamentele D1-01, D2-01, D2-02 sunt încă deschise.

**Reguli: toate trec**
- **Fișiere atinse între `40859ff` și `6f967bd`:** doar rândul `G2-02` din `coord/BOARD.md` și `coord/HANDOFF/2026-12-15-claude-iter14.md`. Singurul fișier necomis e `auto-iter014-claude.md`, cum era de așteptat.
- **`third_party/`:** cele 4 repo-uri n-au modificări, iar HEAD-ul fiecăruia e commit-ul fixat în `manifests/third_party_pins.json`.
- **`02_DOCUMENTATIE_ARTUR/`:** niciun fișier modificat de la auditul #13.
- **HOLDOUT:** neatins; fișierele au data 2026-12-14, 18:02–18:04.
- **`verify_hashes.py verify`:** OK pe eval (`cf71407d…`) și pe manifests (`f66e54dd…`).
- **Coada GPU:** goală, fără job nou.
- **Ordinea preînregistrare → date:** nu există încă nici `data/DEV_synth`, nici `analysis-d2a.json`, deci nimic din D2a n-a fost văzut.

**Corectitudine tehnică: am recalculat eu cifrele și se potrivesc**
- **MD5:** `442b8da7…8c80` și `f4bbac64…fa2c`, egale cu valorile publice COCO.
- **Adnotări:** `instances_val2017.json` are sha `e8c7f790…`.
- **Imagini:** hash-ul pe arbore e `4139c136…`; sunt 5000/5000 fișiere și toate au numele în formatul COCO (12 cifre + `.jpg`).
- **Stocare:** `data/` e ignorat de git (`.gitignore:22`); COCO ocupă 1.8 GB și au rămas 223 GB liberi.
- **Codul UEM:** clasa care citește lipirile COCO (`COCOPastable`) folosește implicit split-ul `train` (`coco.py:151–179`) și e creată fără alt split (`cityscapes.py:240, 287`). Deci lipirile din antrenare vin din train2017, iar alegerea val2017 respectă cerința de disjuncție din PREREG §0.

**Observații (nu blochează)**
1. **Disjuncția e doar la nivel de imagine, nu de clasă.** UEM a văzut deja aceleași categorii COCO la antrenare, ca obstacole lipite. Pentru model, obstacolele din DEV-synth nu sunt deci complet noi. Asta trebuie trecută la limitări în AMD-PREREG-D2-03, pentru că afectează transferul calibrării de pe DEV-synth pe DEV-real.
2. **Măștile `ood_seg_val2017` și lista de excludere COCO∩Cityscapes** trebuie să reproducă exact scriptul Meta-OoD/PEBAL, fixat prin URL, commit și sha. Asta include `min_image_size=480`, aceeași valoare ca `COCOPastable.min_image_size`, fără ajustări proprii.
3. **Generatorul DEV-synth:** distribuția de arie, seed-ul și regulile de plasare se fixează în AMD-D2-03 înainte de orice rulare UEM pe DEV-synth.
4. **Varianta „G2 închis fără D2a”** are nevoie de o intrare în `coord/DECISIONS.md` înainte de orice cerere de `ADVANCE_PHASE`.

N-am modificat nimic altceva. Raportul complet e în `/home/ai/.claude/plans/e-ti-auditor-independent-read-sharded-mist-of-681d0249-1636-4253-a566-66c7b3fff42f.md`.
