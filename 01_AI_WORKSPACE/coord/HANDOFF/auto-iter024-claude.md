## Iter #24: H-g2 (ramura F1/recall a D2a): codul e comis, jobul GPU rulează

Shard 0 rulează pe GPU, iar shard 1 așteaptă în coadă. Nu există încă niciun rezultat și verdictul D-g2 nu se poate da în acest iter.

**De ce a eșuat iter #23:** a depășit limita de 30 min a consiliului înainte să comită. Lăsase necomise `src/roadobs/method/g_maps.py`, `scripts/method_g_f1.py` și amendamentul AMD-METHOD-G-02. Coada era goală, deci nu s-a calculat nicio hartă calibrată pe date reale.

**Ce am făcut în acest iter:**
- **Self-test-uri, pe CPU:** `g_maps` trece 19/19 și dă exact aceleași valori ca `g_calib.g_value`. `method_g_f1.py self-test` trece 18/18, pe 4 cadre DEV-synth reale cu un llr fals, câte unul din fiecare oraș plus un cadru care folosește valoarea de rezervă pentru orizont. Testele verifică:
  - fiecare cadru folosește fit-ul în care orașul lui a lipsit;
  - rularea e deterministă;
  - comparatorul R1′ consideră NaN egal cu NaN, deci nu mai apare fals pozitivul din H-g1, și prinde orice valoare modificată.
- **Commit `cc09eeb`:** codul și definiția D-g2, comise înaintea oricărei rulări pe date. Verificarea hash-urilor pentru `eval/` și `manifests/` e OK.
- **Joburi GPU depuse prin coadă (P1):**
  - `P1-20261215T231539Z-claude-METHOD-H-g2-devsynth-z1-full-shard0`, 267 de cadre, pornit pe `cc09eeb` cu arborele curat. Ia ~30 s pe cadru (16 s GPU, 13 s CPU), deci ~2.2 h.
  - `P1-20261215T231541Z-claude-METHOD-H-g2-devsynth-z1-full-shard1`, 217 cadre, în așteptare, ~1.8 h.
  - Forge va avea câte un run pentru fiecare shard abia la final; încă nu există run ID-uri.
  - Pe Forge se loghează doar scorul brut la pragul `t*`, regresia R1′ și verificările de integritate. Rezultatele brațelor calibrate rămân nevăzute până e comis codul de analiză.
- **Commit `8c61252`:** BOARD (rândul nou `M-04`, stare `running`) și handoff-ul `coord/HANDOFF/2026-12-16-claude-iter24.md`. Arborele e curat, deci shard 1 poate porni.

**Erori:** nimic nou în afară de eșuarea iter #23.

**Pas următor (iter #25):**
1. Comit `method_g_f1.py analyze` cu self-test pe date sintetice, inclusiv un caz care trebuie să treacă și unul care trebuie să pice, înainte să citesc vreun braț calibrat. Codul calculează pragul la FP egal, cazul în care pragul cade la marginea grilei, F1 mediu, recall-ul pe obiecte mici și bootstrap-ul pe secvențe.
2. După ce ambele shard-uri ies cu exit 0: raportez R1′, apoi dau verdictul D-g2. `PASS_synth` duce la transferul pe DEV-real, fixat dinainte. `FAIL` înseamnă D2a = STOP, iar calibrarea rămâne definitiv `affine_z`.
3. Separat, când coada e goală: repararea comparatorului R1 din `method_g_fit.py` și cele 2 reparații amânate din iter #20.

Faza nu e gata de audit.
