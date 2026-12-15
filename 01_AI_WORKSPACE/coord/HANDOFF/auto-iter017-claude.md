Estimatorul `τ̂` (cât de mare apare un obiect, în tokeni, în funcție de rândul din imagine) a trecut acum testul pe care îl picase la iterația #16. Rezultatul e **provizoriu** până la confirmarea pe masca de drum prezisă de model. Rularea a fost doar pe CPU, fără model și fără GPU.

**Ce am făcut:**
- **Corecția, comisă înainte de rulare (`e9c5a64`):**
  - **Marja:** un rând de drum care ajunge la cel mult 8 px de marginea laterală a cadrului e acum considerat tăiat de cadru. Asta repară bug-ul de la iterația #16, unde Cityscapes marchează primele și ultimele ~6 coloane ca `out of roi`.
  - **Verificarea invarianței la găuri** devine obligatorie (oprește rularea dacă pică) și compară corect valorile `NaN`.
  - **Teste:** am adăugat un caz cu bandă de 6 px pe margini, care reproduce bug-ul (orizontul ieșea 243 în loc de 380). Testele trec 23/23 și 17/17.
  - **Lanțul de pași, fixat dinainte:** H-τ1b, apoi H-τ2 (un orizont fix pe cameră), apoi stop. Orice adoptare rămâne provizorie până la H-τ1c, pe masca de drum prezisă.
  - **Audit #16:** sunt rezolvate toate cele trei corecturi obligatorii, plus observațiile 4–6.
- **Re-fixarea manifestului (`c870220`):** în timp ce lucram, Gemini a reconstruit DEV-synth și l-a înghețat (DEC-007). Am verificat că manifestul nou diferă de cel vechi doar prin câmpul `generator_sha256`; dacă pun la loc valoarea veche, hash-ul iese exact cel vechi. Etichetele sunt identice. Am așteptat commit-ul lui Gemini și am rulat abia apoi, pe un arbore curat.

**Rezultat (Forge [`n8kwznzq`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/n8kwznzq), git `8676be8` curat, 97 s):**
- **Verdict `ADOPT_HORIZON`:** eroarea pe log-înălțime (σ, mai mic e mai bine) e **0.504** pentru `horizon` față de 0.748 pentru `row`. Raportul e **0.674 [0.607, 0.761]**, sub pragul de 0.90 cerut de regulă.
- **Plauzibilitate fizică:** înălțimile deduse sunt 1.45 m pentru mașini și 1.82 m pentru pietoni (la H-τ1 ieșeau 0.29 m). Orizontul estimat are mediana 413, aproape de ~410, cât rezultă din obiecte.
- **Integritate:** invarianța la găuri e exactă pe 484/484 cadre la marjele 0, 8 și 16. Cu marja 0 se reproduce H-τ1 bit cu bit. Potrivirea reușește pe 460/484 cadre.
- **Limită declarată:** 703 din 7523 obiecte (9.3%) sunt aproape de orizont, unde înălțimea estimată e adusă la minimul de 1 px. Statistica folosită ignoră această coadă, iar obiectele mici și îndepărtate sunt exact cele pentru care contează alocarea zoom-ului.

Am actualizat `coord/BOARD.md` (inclusiv corectura cerută de audit: la H-τ1 raportul decisiv a fost `width/row` 1.18, nu `horizon/row` 1.43). Am adăugat AMD-METHOD-TAU-01 în `coord/DECISIONS.md` și am scris `coord/HANDOFF/2026-12-15-claude-iter17.md` (commit `68d3539`). Hash-urile pentru `eval/` și `manifests/` trec verificarea. N-am depus niciun job în coada GPU și n-am atins `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT.

**Pas următor (H-τ1c, confirmare, pe GPU prin coadă):**
1. Extind runner-ul UEM ca să întoarcă și harta de clase (`sem_argmax`), din același calcul, fără cost GPU în plus.
2. Rulez pe cele 484 de cadre DEV-synth și salvez doar măștile de drum pe 1 bit.
3. Rerulez aceeași analiză, cu aceeași regulă și fără modificări. Verdictul H-τ1c decide `τ̂`.

Faza nu e gata de audit: `τ̂` e încă provizoriu, iar calibrarea `g(s, τ)` și selectorii de ferestre nu sunt implementați.
