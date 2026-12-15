**VERDICT: APPROVED** (nu `ADVANCE_PHASE`)

Pasul din iter #15 respectă regulile, iar cifrele din handoff le-am recalculat eu și se potrivesc. Faza G2 nu se poate închide încă: D2a n-a rulat, iar ratificările sunt încă deschise.

**Reguli: toate trec**
- **Fișiere atinse:** commit-ul `9b6385b` schimbă doar rândul `G2-02` din `coord/BOARD.md`, handoff-ul `2026-12-15-claude-iter15.md` și scriptul nou `scripts/g2_devsynth_coco_ood_masks.py`. Singurul fișier necomis e `auto-iter015-claude.md`.
- **Zone protejate:** nicio modificare în `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/`, `manifests/` sau `protocol/`, nici în commit-uri, nici în fișierele necomise, nici ca fișiere noi.
- **`third_party/`:** cele 4 repo-uri sunt pe commit-urile fixate în `manifests/third_party_pins.json` și n-au modificări locale.
- **Hash-uri:** `verify_hashes verify` dă OK pe eval (`cf71407d…`) și pe manifests (`f66e54dd…`).
- **HOLDOUT și GPU:** fișierele HOLDOUT au data 2026-12-14, deci n-au fost atinse. Coada GPU e goală.
- **Ordinea preînregistrare → date:** nu există încă nicio lipire, niciun cadru DEV-synth și nicio rulare UEM.
- **Licență:** codul Meta-OoD nu e copiat în repo; e doar descărcat în `/tmp` și fixat prin sha.

**Corectitudine tehnică**
- **Hash-uri recalculate:** script `3b07d5a9…`, fișierul de proveniență `6a19559a…`, adnotările `e8c7f790…` și arborele de 799 de măști `5e0a1175…` sunt identice cu cele declarate.
- **Sursa upstream:** copia din `/tmp` are sha-urile fixate (`8eeb14b7…`, `98347e2b…`). Constantele 0/254/480, cele 8 clase excluse și logica sunt aceleași ca în portul din repo; singura diferență e `split = "val"`.
- **Filtrul, refăcut separat:** l-am recalculat direct din JSON, fără pycocotools: 5000 → 1972 → 799 de imagini, din care 16 fără adnotări. Numele fișierelor coincid exact, iar toate cele 799 de măști au doar valorile 0 și 254, tip uint8 și dimensiunea corectă.
- **`mix_object`:** e corectă afirmația din handoff. Funcția (`coco.py:103–135`) decupează dreptunghiul care cuprinde toate obiectele și îl lipește la mărime nativă, oriunde în cadru.
- **Ce n-am refăcut:** comparația octet cu octet a celor 799 de măști cu cele generate de scriptul upstream și testul cu un pixel schimbat. Ar fi cerut scriere pe disc, iar auditul e strict read-only. Le consider credibile, fiindcă codul și filtrul sunt identice.

**Observații (nu blochează; de fixat în AMD-PREREG-D2-03, înainte de date)**
1. **Măștile goale:** cele 16 trebuie excluse explicit din generator. UEM le sare oricum, pentru că o mască goală nu produce nicio lipire.
2. **Măștile cu crowd:** pentru cele 29, amendamentul trebuie să spună dacă se păstrează (cum face UEM) sau se exclud.
3. **Micșorarea:** trebuie stabilit dacă se face pe uniunea obiectelor (cum face UEM) sau pe fiecare obiect separat. O uniune micșorată la 50–1024 px dă obstacole compuse din mai multe obiecte.
4. **Proveniența e doar locală:** `results/` e ignorat de git. Recomand să fie logată ca artefact Forge sau rezumată într-un fișier comis când se îngheață manifestul DEV-synth.
5. **De ratificat în continuare:** D1, D2b, D2c și amendamentele D1-01, D2-01, D2-02. Varianta „G2 închis fără D2a” are nevoie de o intrare în `coord/DECISIONS.md` înainte de orice `ADVANCE_PHASE`.

Raportul complet e în `/home/ai/.claude/plans/e-ti-auditor-independent-read-delegated-simon-of-7b5f53d5-b53e-416f-951b-a1f47de798c8.md`. N-am modificat nimic altceva.
