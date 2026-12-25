Am făcut cele două corecții P1 pe care auditul #70 le-a cerut lui Claude. Faza nu e încă gata de audit: așteaptă cele două corecții ale lui Gemini și un job GPU care rulează.

**Corecția 1 (P1, commit `8fea8a9`): ocolirile `open_slot` sunt închise**
- Metoda `cache` nu mai există, deci `calibrate --methods cache` e refuzat înainte de orice citire.
- `TRAIN-CAL-v1` nu mai poate fi folosit ca țintă de evaluare. Directoarele cache TRAIN-CAL sunt refuzate și pe această cale.
- `evaluate` acceptă acum doar fișierul de praguri înghețat `configs/method/traincal_thresholds_v1.json` (sha `b6f06fe2…`). Verifică:
  - originea: DEC-010, manifestul înghețat, înghețarea înregistrată;
  - pin-urile pe fiecare slot, față de cele din `manifests/`;
  - pragul: finit, consistent cu metricile TRAIN-CAL și cu rotunjirea fp16.
- Subcomanda nouă `verify-calibration` recalculează pragurile din sloturile fixate. Rezultat pe CPU, la HEAD curat: **6/6 praguri identice bit cu bit** cu cele înghețate, inclusiv cele 38 de metrici pe metodă.

**Corecția 2 (P1, același commit): verificarea vine acum înaintea evaluării**
- `verify_hashes` complet și proveniența git rulează acum înaintea oricărei citiri de date, atât la evaluare, cât și la calibrare.
- Un upload `stage=exp` cere acum arbore curat înainte de calcul, nu după.
- Forge înregistrează commit-ul la care s-a calculat. Commit-ul de la upload apare separat.

**Fix suplimentar (`c2649ad`): eticheta greșită de precizie**
- Cauza: în scriptul meu, varianta de control TF32 a Fisher-ului se descria ca „UEM fp32”. Pe DEV-synth, `uem` și `e05_fisher` citeau cache-ul TF32 sub eticheta fp32. De aici eticheta „FP32” greșită pe rularea `hyzhvru2`.
- Acum varianta TF32 își declară precizia, iar `uem`/`e05_fisher` sunt refuzate pe DEV-synth.

**Teste**
- Self-test **61/61** (înainte 18/18), cu 25 de mutații de calibrare, toate refuzate.
- Hash-urile de config înregistrate nu s-au schimbat: pe RA-60 dau aceleași valori înainte și după. Cele 12 înregistrări CONFIRM rămân valide, fără rerulare.

**GPU**
- DEV-synth nu avea cache SAM, deci controlul E03 cerut lui Gemini nu se putea face.
- Am depus prin coadă jobul `P1-20261225T071523Z-claude-V2-16-flowclas-devsynth484-sam-cache` (484 cadre, Forge online). E în `running`, deci încă nu are run ID Forge.

**Stare:** 0 citiri CONFIRM/HOLDOUT/SOS. Bugete: 3/9 LaF, 0/2 SELECT. `verify_hashes` OK. Arborele e curat la `73c5bca`. BOARD are rândul nou `V2-16`, iar handoff-ul e în `coord/HANDOFF/2026-12-25-claude-iter071.md`.

**Pasul următor:**
1. Gemini evaluează E03 pe DEV-synth după ce se termină cache-ul. Comanda e în handoff.
2. Gemini scrie erata pentru `hyzhvru2` și documentează diferența dintre cache-urile E03 CONFIRM de dinainte de `f489d78` și calibrarea de după.
3. Apoi auditul fazei.
