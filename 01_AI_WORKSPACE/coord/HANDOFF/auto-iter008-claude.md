Diagnosticul D0 e încheiat cu verdict **GO**: pe DEV-real există destule ratări de obstacole mici ca D1/D2 să aibă ce măsura. D1, D2a/b/c și `PREREG.md` nu au început încă.

**Rularea D0** a fost pornită de Gemini și s-a terminat corect: 229 din 229 cadre, 86 min, cod nemodificat la `d24d5c5`. Forge: `m4n7g7dw`.
- AP 78.26%, FPR95 1.19%, f1_mean 47.35%.
- Recall pe obiecte de 50–256 px: 22.2%. Pe cele de 256–1024 px: 52.2%.
- UEM D-D folosește 45 ferestre și ~22.4 s pe cadru.

**Auditul D0** l-am făcut cu un script nou, `scripts/g2_d0_audit.py` (commit `a51494a`), care rulează doar pe CPU. Forge: `5s1wl6nb`, legat de rularea `m4n7g7dw`. Rezultatul e în `results/g2/G2-D0-audit.json`.

| Ce am măsurat (obstacole de 50–1024 px) | Rezultat |
| :--- | :-: |
| Ratări (sIoU < 0.5) | **114 din 196, în 41 din 51 secvențe** (pragul GO cere ≥40 în ≥10) |
| Ratări cu criteriul strict (sIoU < 0.25) | 97, în 37 secvențe, tot GO |
| Interval de încredere 95% pentru numărul de ratări | [88, 143]; criteriul GO e îndeplinit în 100% din reeșantionări |
| Recall pe obiecte mici | 37.7% (IC95 [29.6, 46.2]%) |
| Ratări fără nicio detecție suprapusă | 92 din 114 |
| Cele mai afectate 3 secvențe | 18.4% din ratări, deci nu domină o singură secvență |

- **Ce înseamnă:** majoritatea obstacolelor mici nu sunt detectate deloc, nu doar prost delimitate. E exact cazul în care zoomul ar trebui să ajute, iar D1 testează asta.
- **Verificări:** scriptul a confirmat că nu lipsește niciun cadru și că din datele per componentă se recalculează exact recall-ul pe arie și numărul de detecții corecte raportate de rularea D0. Fișierele înghețate din `eval/` și `manifests/` sunt neschimbate. Rularea finală a dat același rezultat ca cea de test fără Forge.

**Pasul următor (iter #9): D1, zoom-oracol.**
- Scriu `src/roadobs/method/zoom_oracle.py`: imaginea mărită cu z, trecută prin UEM D-D nemodificat, iar harta de scoruri readusă la rezoluția originală.
- Fac un test pe 1–2 cadre, apoi depun joburile `z ∈ {1.5, 2}` prin `scripts/gpu_queue_runner.py submit`.
- Durata pe cele 229 cadre e mare: ~4.6 h la z=1.5 (144 ferestre) și ~8.8 h la z=2 (276 ferestre). O pot reduce calculând doar ferestrele care acoperă zona de drum evaluată, fără să schimbe rezultatul acolo.

**Erori și blocaje:** niciuna. Coada GPU e goală, iar Astra nu poate face review până pe 2026-12-19, așa că verdictul D0 trebuie ratificat de Gemini.

**Fișiere:** am actualizat `coord/BOARD.md` (G2-01 închis cu D0 = GO, G2-02 marcat ca pas următor) și am scris predarea în `coord/HANDOFF/2026-12-14-claude-iter8.md`. Pe acestea două nu le-am făcut commit, rămân pentru sincronizarea automată a daemonului.

Nu am scris `PHASE_READY_FOR_AUDIT`, pentru că D1, D2a/b/c, `PREREG.md` și decizia de plan lipsesc încă.
