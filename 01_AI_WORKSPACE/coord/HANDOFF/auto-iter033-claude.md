Am terminat pasul V-01c-2b-1: codul care, pe fiecare cadru, alege ferestrele fine pentru toate cele 11 brațe. A fost doar pe CPU: fără date, fără job GPU și fără run Forge. Am împărțit V-01c-2b în două, pentru că driverul întreg plus verificările nu încap într-o iterație de 30 de minute (iter #23 a expirat exact așa).

**Ce am comis**
- **`e92504a`:** `src/roadobs/method/arms.py` (nou, sha `b1c3187a…`) și amendamentul **AMD-METHOD-V-01c-2b-1** în `coord/DECISIONS.md`.
  - Din trecerea grosieră calculează harta calibrată, orizontul (sau rezerva fixată 415.76 când fit-ul nu reușește), ROI-ul și numărul de rânduri cu `ln τ` tăiat.
  - Construiește hărțile de valoare, iar `voi` folosește mereu tăierea din parametrii înghețați. Apoi selectează ferestrele pentru fiecare braț.
  - Măsoară costul CPU al fiecărui braț desfășurat, care va intra în măsurătoarea de latență ABAB.
  - Grupează brațele ca acumulatorii să rămână sub 6 GiB pe grup.
  - Înregistrează pe fiecare braț câte ferestre se mediază în medie pe un pixel și câte obiecte mici (50–1024 px) acoperă complet. Acestea din urmă sunt doar informative.
- **`365e691`:** rândul **M-11** în `coord/BOARD.md` și handoff-ul `coord/HANDOFF/2026-12-16-claude-iter33.md`.

**Dovezi**
- Self-test-ul trece **37/37** în ~25 s. Hărțile și selecția celor 11 brațe dau exact aceleași valori ca apelurile directe din codul deja fixat. Paritatea σ cu scriptul de fit e acum verificare permanentă pe cele 4 fold-uri.
- Am rulat cap-coadă la mărimea reală, pe modelul-surogat: brațele calculate în grup sunt identice la bit cu cele calculate singure.
- Martorii negativi (cod stricat doar în memorie) sunt toți prinși:

  | Mutație | Verificări picate |
  | :--- | :--- |
  | fără tăierea `ln τ` | 2 |
  | pixel „fin” cu un singur copil acoperit | 1 |
  | gruparea ignoră bugetul | 3 |
  | rezervă greșită pentru orizont | 1 |

  Prima versiune a testelor nu prindea primele două mutații; le-am întărit înainte de commit.
- `verify_hashes` dă OK pentru `eval/` și `manifests/`.

**Ce a mers prost pe parcurs:** prima rulare a self-test-ului a depășit 10 minute. Datele sintetice erau zgomot pixel cu pixel, iar evaluatorul vedea ~10⁴ componente la fiecare din cele 49 de praguri. Am făcut intrările netede, ca hărțile reale, și testul folosește 7 praguri; driverul le va folosi pe toate 49. Am notat capcana în memorie.

**Cifre vizibile înaintea datelor** (cadru sintetic, nu date reale)
- Selecția greedy la `K = 41` costă ~1.08 s CPU pe cadru, cam cât 2 forward-uri pe vGPU. Contează în latență.
- Brațele greedy la `K = 41` mediază ~10 ferestre pe pixel în ROI, `sahi` 1.66, iar `uniform_K18` ~1. Deci la buget egal brațele vor diferi mai ales prin ansamblare.
- Toate cele 11 brațe încap într-un grup (4.41 GiB de acumulatori). Estimez vârful VRAM la ~6 GiB, sub plafonul de 14 GiB; driverul îl va măsura.

**Auditurile anterioare:** observațiile 1–2 din auditul #32 sunt închise. Observația 2 din auditul #31 era deja acoperită de cod, care refuză la rulare orice fereastră adăugată în afara ordinii.

**Run IDs și erori:** niciun run nou. DEV-real nu e citit, 0 din 20 de configurații consumate, HOLDOUT neatins.

**Pasul următor (iter #34, V-01c-2b-2):** driverul GPU `scripts/method_v01c_arms.py`.
- Trecerea grosieră, selecția, fuziunea și înregistrarea pe fiecare braț, cu toate cele 49 de praguri.
- Verificările R1 pe GPU, cu cod de ieșire ≠ 0 dacă pică.
- Latența ABAB a fiecărui braț desfășurat singur, inclusiv costul CPU al selecției.
- Self-test cu upload Forge complet pe modul `disabled`.

După el urmează V-01c-3: regula de decizie H-v1, comisă înaintea oricărui cadru DEV-real.

Faza METHOD nu e gata pentru audit: selectorul VoI n-a fost încă evaluat pe date.
