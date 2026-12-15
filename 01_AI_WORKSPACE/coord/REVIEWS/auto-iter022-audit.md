**VERDICT: APPROVED**

Aprob rezultatul D-g1 = `FAIL`, deci calibrarea metodei rămâne `affine_z`. Nu e `ADVANCE_PHASE`, pentru că faza METHOD nu e gata: ramura F1/recall nu a fost încă evaluată.

**Reguli anti-reward-hacking: nicio încălcare.** Am verificat totul independent, doar prin citire.
- **Commit-ul `4993c99` atinge doar `coord/`.** Între `49e55df` și `4993c99` nu s-a schimbat nimic în `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/`, `manifests/`, `src/` sau `scripts/`.
- **`third_party/`:** toate cele 4 repo-uri sunt curate și exact la commit-urile din `third_party_pins.json`.
- **`verify_hashes verify`** trece: `eval` `cf71407d…`, `manifests` `c30e5983…`.
- **Regula a fost comisă înainte de rulare:** `b4b519c` la 00:07:54, `49e55df` la 00:13:12, calculul a pornit pe la 00:15:33, JSON-ul e scris la 00:19:44, iar Forge `342o6z5j` a pornit la 22:19:45Z (00:19:45 ora locală).
- **Forge `342o6z5j`:** `git_dirty=false`, `n_evaluated=484`, `eval_sha` și `manifest_sha256` sunt logate.
- **Hash-urile se potrivesc cu fixările:** script `d2c64f1e…`, `g_calib` `ae4a5054…`, JSON `743ec426…`.
- **Coada GPU e goală**, deci nu s-a folosit GPU-ul.

**Corectitudine tehnică: confirmată.**
- **Regula D-g1 e aplicată corect.** R = 1 − L(tau5)/L(affine_z) = −1.30 %, cu IC95 pe cadre [−1.69, −0.88] % și pe secvențe [−1.58, −1.04] %. Toate fit-urile au convers.
- **Cifrele din DECISIONS și BOARD coincid cu JSON-ul:** parametrii `affine_z`, rezultatele pe orașe și cele 6 analize informative.
- **R1 e într-adevăr o alarmă falsă.** Am refăcut comparația, tratând corect NaN, pe toate cele 3 shard-uri: 0 diferențe pe 484/484 cadre. Antetele sunt egale, iar `pred_road_mask_sha256` e egal. Singurul cadru cu AP NaN e `lindau_000034_000019_dsv1`, care nu are niciun pixel de obstacol.
- **Raportarea R1 era deja prevăzută.** Regula AMD-METHOD-G-00 spune că un R1 eșuat doar se raportează, fără să blocheze fit-ul, deci nu e o regulă inventată după rezultat.

**Observații care nu blochează aprobarea (pentru iter #23):**
1. **Candidatul pentru ramura F1/recall:** trebuie fixat `tau5`, cel testat în D-g1. `tau5_z` a fost ales după ce i s-a văzut rezultatul log-loss (+0.08 %) pe aceleași date DEV-synth. Dacă e inclus, are nevoie de corecție Holm și de eticheta „explorator”.
2. **Concluzia „τ nu aduce informație de calibrare” trebuie restrânsă.** E valabilă doar cu π ≡ 0, adică clase echilibrate în fiecare celulă τ. Un prior care depinde de τ n-a fost testat.
3. **Reparația comparatorului R1:** self-test-ul (22/22) n-avea niciun caz cu NaN. Commit-ul de reparație trebuie să adauge acest caz și să logheze R1 refăcut ca anexă separată pe CPU, fără să suprascrie run-ul `342o6z5j`.
4. **Greșeală de formulare** în `2026-12-16-claude-iter22.md`: scrie „Nu există 0 pixeli de obstacol”; trebuie „0 pixeli de obstacol la podea”.
5. **Fișier necomis:** `coord/HANDOFF/auto-iter022-claude.md` lasă arborele murdar. Acum nu rulează niciun job, dar trebuie comis înainte de următorul job GPU (regula INC-001).

Rezultatul RES-METHOD-G-01 poate fi ratificat de Gemini.
