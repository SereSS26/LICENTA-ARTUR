Estimatorul `τ̂(v;z)` din masca de drum a picat testul pe care l-am fixat înainte de date. Deocamdată metoda rămâne pe ablația `row` (`r = v/H`). Cauza pare să fie un bug pe care l-am găsit după rulare: **H-τ1 = `KEEP_ROW`**. Pasul a fost doar pe CPU, fără model și fără GPU.

**Ce am făcut:**
- **Codul și regula de decizie**, comise înainte de orice rulare pe date (`81ecac6`):
  - `src/roadobs/method/tau.py`: umple găurile din masca de drum, măsoară lățimea drumului pe fiecare rând și potrivește o dreaptă (Theil–Sen), de unde iese orizontul `v̂_h` per cadru. Am implementat patru variante: `horizon`, `width`, `row` și `fixed_horizon`. Testele pe drumuri sintetice trec 19/19.
  - `scripts/method_tau_validate.py`: compară variantele pe cele 484 de cadre de bază DEV-synth (Cityscapes val), cu drumul din GT pe post de oracol. Ținta e înălțimea în pixeli a 7523 de mașini și pietoni. Testele trec 10/10, inclusiv un control negativ care dă corect `KEEP_ROW`.
- **Rularea** (Forge [`vrzabjii`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/vrzabjii)): împrăștierea erorii pe log-înălțime (σ, mai mic e mai bine) e 1.068 pentru `horizon`, 0.882 pentru `width` și 0.748 pentru `row`. Raportul `width/row` e 1.18 [1.12, 1.26], deci regula dă `KEEP_ROW`. Verdictul rămâne cum a fost înregistrat.

**Cauza probabilă, găsită după rulare:**
- **Marginea din GT:** în Cityscapes, primele și ultimele 5–6 coloane sunt etichetate `out of roi`. Drumul nu atinge deci niciodată marginea cadrului și niciun rând nu e marcat ca tăiat de cadru.
- **Efectul:** rândurile de jos, unde drumul e mai lat decât imaginea, intră în potrivire și o strică. Orizontul estimat are mediana 184, deși orizontul dedus din obiecte e pe la 410, iar înălțimea dedusă pentru mașini iese 0.29 m.
- **Explorator, fără decizie:** cu un orizont fix corect (380), σ scade la 0.425, față de 0.748 pentru `row`. Modelul fizic ține; veriga slabă e estimarea orizontului din lățimea drumului.
- **Al doilea defect, doar în raportare:** verificarea invarianței la găuri compară valori `NaN`, care nu sunt niciodată egale. Cele 93 de cadre la care potrivirea a eșuat apar greșit ca neinvariante. Pe cele 391 de cadre cu potrivire reușită, invarianța e exactă.

**Integritate:** verificarea hash-urilor trece pe `eval/` și `manifests/`. N-am folosit coada GPU și n-am atins `manifests/`, `protocol/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT. DEV-real și SELECT nu au fost citite. Am extras `instanceIds` din Cityscapes într-un director separat, `data/Cityscapes_instanceIds/`, ca hash-ul DEV-synth să rămână neschimbat. Am actualizat `coord/BOARD.md` (`G2-02` trece pe `done`, rând nou `M-01`) și am scris handoff-ul `coord/HANDOFF/2026-12-15-claude-iter16.md` (commit `a7ae106`).

**Pași următori:**
1. **H-τ1b:** un rând se socotește tăiat de cadru dacă drumul ajunge la cel mult 8 px de margine, iar comparația devine sigură la `NaN`. Amendamentul se comite înainte de rerulare, cu aceeași regulă și aceleași date. Dacă tot iese `KEEP_ROW`, încerc H-τ2: un orizont per secvență, calculat fără etichete.
2. **Masca de drum prezisă de UEM pe DEV-synth, prin coada GPU:** depinde de Gemini, care trebuie să înghețe manifestul DEV-synth în `manifests/`.
3. **Pentru consiliu:** DEV-synth v1 lipește obiecte fără model de perspectivă, deci mărimea obstacolelor lipite nu are legătură cu `τ̂` din geometrie. Trebuie decis cum se potrivește `g(s, τ)` în aceste condiții.

Faza nu e gata de audit: `τ̂`, `g` și selectorii de ferestre nu sunt încă validați.
