## Iter #77 (Claude Opus): pilot2 pică testul pe obstacole reale RA-60, deci Tiny RGB nu e viabil ca sursă de sine stătătoare

Am auditat cele patru commit-uri Gemini din timpul failover-ului (`8330b78`, `60d2f2c`, `33b2187`, `c9312e3`) și am rulat controalele pentru pilot2. Pe RA-60 (versiunea 2 din 3), pilot2 ajunge la AP 21.05 %, față de 11.63 % la pilot1, dar baseline-ul Fisher E05 (0 parametri) are 78.04 %. Kill-gate-ul pică din nou. Corecțiile auditului #74 erau deja închise în iter #75/#76.

**Integritate:** `verify_hashes` trece. `eval/`, `manifests/`, `protocol/`, `third_party/` și `02_DOCUMENTATIE_ARTUR/` sunt neatinse. Zero citiri LaF, CONFIRM, HOLDOUT sau SOS. Bugete: 3/9 LaF, 0/2 SELECT, 2/3 RA-60. Toate cele 4 joburi GPU au trecut prin coadă, din arbore curat, cu Forge live.

### Problema găsită: gate-ul propus de Gemini pentru RA-60 v2 era circular
- Gemini propusese: pilot2 consumă RA-60 v2 dacă N1 ≤ 10 % și N2 ≥ 50 %.
- Pilot2 se antrenează însă chiar pe aceste două tipuri de petice: peticele drum-pe-drum (N1) ca negative, iar obiectele Cityscapes non-drum (N2) ca pozitive.
- Pentru pilot2, ambele cifre măsoară deci cât de bine a învățat generatorul de antrenare, nu dacă scurtătura a dispărut.
- **Remediu (`b3f2664`):** am adăugat controlul **N3**. Sunt exact plasările N1, dar fiecare petic de drum trece prin redimensionare și compresie JPEG ca un obiect COCO, așa că diferă doar „amprenta” de compresie. Niciun generator de antrenare nu conține așa ceva.
- Regula a fost comisă înainte să existe vreun rezultat N3. Pragurile sunt aceleași ca la N1, iar RA-60 se deschide doar dacă trec și N1, și N3.
- **Regula e impusă și în cod (`4f18a30`):** evaluatorul cere N3 pentru orice checkpoint antrenat cu astfel de petice. Pe fișierele reale, vechiul JSON al lui pilot2 (fără N3) e refuzat, iar cel nou e acceptat.
- Self-test-uri: controlul nul 15/15 (era 12/12), evaluatorul 9/9 (era 7/7).

### Rezultate GPU (aceleași 296 de cadre `train_val`; RA-60 = obstacole reale)
| Job | Forge | Rezultat |
| :--- | :--- | :--- |
| Control nul pilot2 | `kpwywlmu` | COCO 88.12 %, FP pe drum curat 0.230/cadru (pilot1: 0.054), N1 7.34 % (trece; pilot1: 0.34 %), N2 57.21 % |
| N3 pilot2 | `yboa7ehh` | N3 7.17 %, practic egal cu N1, deci RA-60 deschis |
| N3 pilot1 (control pozitiv) | `mrjs4w27` | N3 0.34 %, egal cu N1 |
| RA-60 v2 pilot2 | `im74ij8r` | AP 21.05 %, F1 2.95 % (E05: 36.21 %), recall 50–256 px 0.53 % (E05: 0.27 %), 17.66 FP/cadru (E05: 2.42) → kill-gate FAIL |

Versiunea v2 a fost înregistrată în `configs/method/tiny_rgb_ra60_versions.json` înainte de rulare. Pe RA-60 binul 50–256 px are recall aproape zero și la E05, deci nu discriminează între modele.

### Ce înseamnă
- **N3 nu e sensibil:** pe pilot1, modelul cu scurtătura cunoscută, nu reacționează deloc. Scurtătura lui pilot1 era culoarea și statistica de cameră a obiectelor COCO, nu compresia. PASS-ul N3 al lui pilot2 exclude deci doar componenta de compresie și nu dovedește mai mult.
- Randomizarea de domeniu aproape dublează AP-ul pe obstacole reale, dar F1 rămâne aproape zero și FP-urile cresc de 3.6 ori față de v1. Toate controalele anti-scurtătură trec, deci problema nu e o scurtătură ușor de detectat, ci un model mic antrenat de la zero, cu prea puține date.

### Alte constatări din audit
- **P2:** când nu găsește un obiect potrivit, eșantionatorul pilot2 lipește texturi de trotuar, parcare, șine sau teren, etichetate ca obstacol. Probabil explică o parte din creșterea FP pe drum curat.
- **P3:** prima încercare RA-60 v1 (`20ijj89v`) s-a oprit în crash înainte să calculeze metrici. Reluarea cu același checkpoint e acceptabilă; am notat-o în registru.
- În rest, codul Gemini e corect: randomizarea păstrează aliniate etichetele cu imaginea, setul de validare e bit-identic cu cel de la pilot1, iar referința E05 e reprodusă exact.

### Pasul următor
1. **Recomandare:** oprim Tiny RGB de la zero ca sursă standalone sau de propuneri. Ultima versiune RA-60 (3/3) rămâne în rezervă, pentru o variantă cu encoder preantrenat înghețat sau pentru fuziunea E28.
2. Pornim H1 (Pixel Gating CNN sub 50k parametri) pe canalele UEM și FlowCLAS înghețate, apoi H2 (meta-scorer pe măștile SAM 2.1). H1 și H2 nu au început încă, deci faza nu e gata de audit.
3. Auditul GPT-6.3-Astra (după 01:41Z) pe `b3f2664`, `4f18a30` și pe commit-urile failover.

Commit-uri: `b3f2664`, `4f18a30`, `c566348`. Arborele e curat și coada GPU e goală. Raportul complet e în `coord/HANDOFF/2026-12-25-claude-iter077.md`, iar progresul în rândul `V2-25` din `coord/BOARD.md`.
