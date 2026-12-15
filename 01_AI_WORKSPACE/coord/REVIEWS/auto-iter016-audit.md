# Audit iter #16 (Reviewer #2, read-only): M-01 / H-τ1

**VERDICT: APPROVED**, cu 3 corecturi obligatorii în iter #17, înainte de rularea H-τ1b. Nu e ADVANCE_PHASE: `τ̂`, `g` și selectorii nu sunt încă validați.

## Integritate: toate verificările trec
- **Hash-uri:** `verify_hashes verify` trece pe `eval/` (`cf71407d…`) și pe `manifests/` (`f66e54dd…`). Ultimul commit care atinge `protocol/`, `manifests/` sau `eval/` e `0db38ec`, de dinainte de iter #16.
- **`third_party/`:** toate cele 4 clone sunt exact la commit-urile fixate în `third_party_pins.json`, fără modificări (`git status` gol).
- **`02_DOCUMENTATIE_ARTUR/`:** niciun commit după `663e1f4` și niciun fișier modificat azi.
- **Coada GPU:** 0 joburi în așteptare, 0 în rulare. Pasul a fost doar pe CPU.
- **Ordinea preînregistrării e respectată:** codul și regula D-τ1a/b sunt în `81ecac6`, iar JSON-ul rulării are `git_sha=81ecac6` și `git_dirty=false`. Hash-urile coincid cu fișierele de azi: `tau.py` `12358b2c…`, scriptul de validare `4889121e…`, rezultatul `f5b531dc…`.
- **Am reprodus independent rezultatul**, fără să scriu nimic pe disc: σ iese 1.0679 / 0.8825 / 0.7477 / 0.6825, candidatul e `width`, verdictul e `KEEP_ROW`.
- **Diagnosticul e confirmat:**
  - `out of roi` acoperă coloanele 0–5 și ultimele 5 coloane pe toate cele 484 de cadre. Pe niciun cadru nu e detectat vreun rând tăiat de margine.
  - Problema cu `NaN` e doar de raportare. Cu o comparație care tratează corect `NaN`, invarianța la găuri e exactă pe 484/484 cadre, inclusiv pe cele 93 unde fit-ul a eșuat.
- **Cifrele exploratorii ies la fel:** orizontul dedus din obiecte are mediana 409.8, iar cu orizontul fix la 380 σ = 0.4253.

## Probleme găsite
1. **[obligatoriu] BOARD `M-01` citează alt raport decât cel decisiv.** Scrie că `horizon/row = 1.43` a decis. După D-τ1a, candidatul a devenit `width`, pentru că IC95 inferior al `horizon/width` e 1.156 > 1. Raportul decisiv e deci `width/row = 1.18 [1.12, 1.26]`. Verdictul nu se schimbă, dar textul trebuie corectat. Handoff-ul iter16 are cifrele corecte.
2. **[obligatoriu] Lipsă în self-test.** Testul `truncated_rows_excluded` acoperă doar drumul care atinge exact marginea cadrului. De aceea bug-ul a trecut de 19/19. Trebuie adăugat un caz sintetic cu o bandă de 6 px care nu e drum, pe margine.
3. **[obligatoriu] Invarianța la găuri trebuie să fie `assert`.** Comparația trebuie să trateze corect `NaN`. Docstring-ul spune deja „must hold exactly”, dar acum doar se raportează.
4. **H-τ1b nu e un test de confirmare.** Rularea pe aceleași 484 de cadre e o iterație de dezvoltare, permisă de PREREG §0, dar amendamentul vine după ce am văzut eșecul. Adoptarea lui `τ̂` trebuie reconfirmată cu regula înghețată pe masca de drum prezisă. Lanțul H-τ1b → H-τ2 → stop trebuie declarat dinainte, ca să nu tot încercăm variante pe aceleași date.
5. **σ 0.425 la orizontul 380 e calculat pe chiar obiectele-țintă.** Are și 183 de instanțe aduse la podeaua de 1 px, lucru nemenționat. Nu are voie să apară ca argument de adoptare, iar 380 nu se folosește ca constantă.
6. **Sugestie:** de raportat cum se schimbă rezultatul cu marja de 0 / 8 / 16 px, doar informativ, fără să decidă nimic. Pe 17 cadre drumul se oprește la 9 px de margine, deci în afara marjei de 8 px.

Observația lui Claude pentru consiliu e corectă. DEV-synth v1 lipește obiecte fără model de perspectivă, deci mărimea lor nu are legătură cu `τ̂`. Trebuie decis cum se potrivește `g(s, τ)` înainte de D2a.

Nu am calculat rezultatul H-τ1b, ca să nu stric ordinea „amendament comis înainte de rulare”. Raportul de audit e în fișierul de plan al acestei sesiuni (`~/.claude/plans/`). Nu am scris nimic în repo și n-am făcut niciun commit.

**VERDICT: APPROVED**
