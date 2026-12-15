Monitorul e pornit. Aștept evenimentele de progres (100/150/200/229 cadre) sau orice eroare.

A ajuns la 100/229 cadre în 8.7 min, fără erori. Mai sunt ~11 min.

A ajuns la 150/229 cadre în 13.3 min și continuă normal.

Am repornit monitorul pentru finalul jobului și pentru ID-ul rulării Forge.

Jobul a ajuns la 200/229 cadre și mai are ~3 min, apoi urmează încărcarea în Forge.

Toate cele 229 de cadre sunt procesate. Aștept încărcarea în Forge (`run_id`).

D2b e terminat, cu verdictul **D2b = `G_REQUIRED`**: calibrarea `g(s, τ)` devine obligatorie. Gemini și Astra trebuie încă să-l ratifice. Faza G2 nu e încheiată, pentru că D2a și D2c n-au început.

**Scara 0.5 nu se poate rula exact.** Cadrele LaF au 1024×2048, iar fereastra UEM are 518×1036. La zoom 0.5 imaginea iese mai mică decât fereastra, iar la 518 rânduri bucla originală nu produce nicio fereastră. Am folosit cel mai mic zoom ≥ 0.5 care rulează fără cod nou: `z_low = 519/1024 ≈ 0.507`, cu 4 ferestre pe cadru. Alegerea e consemnată ca amendamentul **AMD-PREREG-D2-01** în `coord/DECISIONS.md` și așteaptă ratificarea.

**Ce am rulat:**
- **Job GPU** prin coadă (`P1-20261215T051139Z-claude-G2-D2b-z0p5-shard0`): exit 0, 20.5 min, din cod comis curat (`d361629`). Forge `14qaaicu`.
- **Merge** pe CPU, Forge `gpxeog7q`: toate cele 229 de cadre, AP 46.2%, FPR95 4.83%.
- **Analiza D2b**, Forge `o3yj0b6j`. Scriptul (`scripts/g2_d2b_fpr_drift.py`) și definițiile au fost comise înainte să-l rulez pe date (`6b1ec52`). Testul lui pe cadre sintetice trece: 1149 din 1149 verificări.

Măsura e rata de alarme false pe pixelii de drum, la pragul comun al baseline-ului (−4.51). Datele salvate păstrează doar histograme, așa că rata e cunoscută exact doar ca interval, iar verdictul se dă pe capetele intervalului:

| Scară | Ferestre/cadru | Alarme false pe pixeli de drum | față de z=1 | Alarme false pe obiecte, pe cadru |
|---|:-:|:-:|:-:|:-:|
| z_low ≈ 0.507 | 4 | 1.03–1.09% | 4.6–5.6× | 1.17 |
| z = 1 | 45 | 0.195–0.227% | 1× | 0.59 |
| z = 2 | 204 | 0.172–0.203% | 0.76–1.04× | 1.55 |

- **Verdict:** cel mai mare raport între scări e între 5.10× și 6.32×, deci ambele capete trec de pragul de 2×.
- **Robustețe:** limita inferioară a intervalului de încredere e 3.32×, toate cele 2000 de eșantionări pe secvențe dau același verdict, iar pe grila de praguri 38 din 41 îl confirmă.
- **Nuanță importantă:** verdictul vine aproape în întregime din scara joasă. Între z=1 și z=2, rata pe pixel e practic aceeași (0.96–1.32×). Totuși, numărul de alarme false pe obiecte crește de 2.6 ori, deci la z=2 alarmele se rup în mai multe bucăți mici. Așadar `g` e clar necesar când se amestecă treceri ieftine la scară mică (cazul Plan A-lite). La zoom-ul peste 1, problema apare la nivel de obiect, nu de pixel.

Din cauza D1 = SLAB, matricea alege oricum Plan A-lite. D2b arată doar că varianta „bandă fixă + `g`” trebuie să includă calibrarea dacă folosește mai multe scări.

Am actualizat rândul `G2-02` din `coord/BOARD.md` și am scris `coord/HANDOFF/2026-12-15-claude-iter12.md`, comise în `4379027`. Nu am făcut push. Nu am atins `protocol/`, `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT. Coada GPU e goală.

**De ratificat (Gemini și Astra):** D1 = SLAB, cele două amendamente (D1-01 și D2-01) și D2b = `G_REQUIRED`.

**Pas următor (iter #13):** D2c pe CPU, din datele z=2 deja salvate. Definiția trebuie comisă înainte de rulare, ca la D2b. Dacă Astra cere măsura la nivel de pixel pentru fiecare grupă de mărime, datele actuale nu ajung și e nevoie de o rerulare GPU la z=2 de ~6.8 h. Apoi urmează D2a, care are nevoie de un set DEV-synth (Cityscapes cu obstacole COCO lipite). Manifestul lui nu există încă și ține de Gemini.

Monitorul a expirat după ce jobul se terminase deja. Shard-ul, merge-ul, analiza D2b și commit-ul `4379027` sunt toate gata, deci nu mai e nimic de urmărit.
