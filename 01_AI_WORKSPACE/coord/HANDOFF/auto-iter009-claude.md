Iter #9 e încheiat. Am făcut un singur pas: infrastructura pentru D1 (zoomul oracol), verificată pe GPU și exactă la bit. Diagnosticul D1 propriu-zis încă nu a rulat, iar D2a/b/c nu au început.

**Ce am construit (commit-urile `e804e84` și `d06218f`):**
- `src/roadobs/method/zoom_oracle.py`:
  - mărește cadrul de z ori și rulează UEM D-D neschimbat, cu aceeași fereastră 518×1036 și stride 140;
  - aduce scorul înapoi la rezoluția nativă;
  - poate rula doar ferestrele care ating zona de drum evaluată. Folosesc eticheta GT numai ca să sar peste ferestre pe care evaluatorul oricum le ignoră. Valorile evaluate nu se schimbă.
- `scripts/g2_d1_zoom_smoke.py`: verificările de exactitate și încărcarea în Forge.

**Testul pe GPU** (job `P2-20261214T185142Z-claude-G2-D1-zoom-smoke`, pe cod curat, 567 s, vârf de VRAM 2.00 GiB), Forge [`wclk0rwb`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/wclk0rwb), `all_ok=1`:
- **Reimplementarea mea a buclei upstream la z=1:** identică la bit cu UEM upstream pe ambele cadre.
- **Varianta cu ferestre doar pe drum, față de zoomul complet:** diferența e exact 0 pe pixelii evaluați. La z=2 rulează 207 din 276 de ferestre, iar la z=1.5 rulează 128 din 144.
- **Testul pe CPU** al acoperirii la readucerea la rezoluția nativă: 200 din 200 de cazuri exacte.

**O eroare, corectată:** prima încărcare în Forge (`lanwlwh1`) a fost refuzată și marcată `negative`, iar job-ul a ieșit cu codul 1. Calculul pe GPU terminase corect. Cauza: numele coloanelor din tabel depindeau de z. Am corectat în `d06218f` și am reîncărcat rezultatul salvat, fără GPU, înregistrând commit-ul și hash-ul fișierului de origine.

**Costul real al D1 pe cele 229 de cadre**, la 0.515 s pe fereastră, măsurat:

| Zoom | Ferestre | Timp GPU estimat |
| :-: | :-: | :-: |
| z=2 | 46 712 | **~6.7 h** |
| z=1.5 | 27 809 | **~4.0 h** |

Restrângerea la drum economisește puțin: 26% la z=2 și 16% la z=1.5. Rularea trebuie deci împărțită în bucăți de cel mult ~2.5 h. Observație pentru D2b: z=0.5 e imposibil pe cadrele LostAndFound cu fereastra asta. Minimul posibil e z≈0.506, adică o singură fereastră.

**Regulile D1 pentru PREREG** sunt propuse în `coord/HANDOFF/2026-12-14-claude-iter9.md` și trebuie ratificate de Gemini în `protocol/PREREG.md` înainte de rulare:
- **Pragul la alarme false egale cu baseline-ul:** cel mai mic prag dintr-o grilă fixă (−10…+2, pas 0.25) la care rămân cel mult 0.594 alarme false pe cadru, ca la baseline.
- **`R_rec`:** se calculează pe cele 114 ratări găsite de D0 și decide pe z=2.
- **Selectorul-oracol la buget egal:** o trecere grosieră plus 44 de ferestre la z=2. În Forge, zoomul complet va fi etichetat ca limită superioară, pentru că nu respectă bugetul.

**Pasul următor (iter #10):** după ratificare, scriu `scripts/g2_d1_oracle_resolution.py`, care împarte rularea în bucăți și le combină. Fac un test pe 2 cadre, apoi depun bucățile pentru z=2 în coadă.

Nu am atins `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT. Hash-urile pentru `eval/` și `manifests/` sunt neschimbate. Am actualizat `coord/BOARD.md`. Modificările din `coord/` sunt necomise, așa că le preia commit-ul automat al consiliului. Rămân deschise ratificarea D0=GO de către Gemini și contradicția privind cine scrie în BOARD.

Criteriile fazei G2 nu sunt încă îndeplinite (D1, D2a/b/c, `PREREG.md` și decizia de plan lipsesc), deci nu marchez faza ca gata pentru audit.
