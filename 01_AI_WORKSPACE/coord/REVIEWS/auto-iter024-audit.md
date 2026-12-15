**VERDICT: REVISE**

Revizia trebuie făcută **înainte** de commit-ul `method_g_f1.py analyze`. Jobul GPU H-g2 poate rula mai departe fără să fie reluat, iar brațele calibrate sunt încă nevăzute (R3).

**Regulile anti-reward-hacking: nu am găsit nicio încălcare.** Am verificat totul doar prin citire.
- **Commit-urile:** `cc09eeb` atinge doar `g_maps.py`, `method_g_f1.py` și `DECISIONS.md`. `DECISIONS.md` are doar adăugări (+21/−0). `8c61252` atinge doar `coord/`.
- **`third_party/`:** toate cele 4 repo-uri sunt curate și exact la commit-urile din `third_party_pins.json`. Niciun fișier nu s-a modificat după 15.12.
- **`02_DOCUMENTATIE_ARTUR/`:** niciun commit după G0 (`663e1f4`) și nicio modificare în `latex/rezumate/`.
- **`verify_hashes verify`:** l-am rulat separat și trece (`eval` `cf71407d…`, `manifests` `c30e5983…`). Valorile sunt aceleași ca în logul cozii de la pornirea jobului.
- **Coada GPU:** pe GPU rulează un singur job P1, shard 0, cu 2.6 GiB VRAM. Shard 1 e în așteptare. Opțiunea `--allow-dirty-debug` a runner-ului relaxează doar joburile P2.
- **Codul a fost comis înaintea jobului:** commit-ul `cc09eeb` e de la 23:15:32Z, iar jobul a pornit la 23:15:43Z. SHA-urile coincid cu cele din DECISIONS: `fa8064a9`, `6d75c98a`, `ae4a5054` și JSON-ul H-g1 `743ec426`.

**Corectitudinea tehnică: confirmată.**
- **Fit-urile folosite sunt out-of-fold:** `fold_fits[c]` e antrenat doar pe celelalte orașe (`method_g_fit.py:367-372`).
- **ℓ e cuantizat la fel ca în fit-ul H-g1.**
- **Self-test-ul `g_maps`:** l-am rulat independent și trece 19/19, cu diferență 0.0 față de `g_value` la toate cele 5 modele. Self-test-ul complet `method_g_f1.py` (18/18) nu l-am rulat, ca să nu încetinesc partea CPU a jobului care rulează.
- **R3:** pe Forge se loghează doar brațul brut la `t*`, R1′ și verificările de integritate.

**Motivul REVISE: alegerea candidatului după ce s-au văzut rezultatele.**
- Auditul iter #22 (observația 1) a cerut ca candidatul să fie `tau5`. Varianta acceptată pentru `tau5_z` era cu corecție Holm și eticheta „explorator”.
- AMD-METHOD-G-02 face `tau5_z` candidat principal, fără Holm, și nu răspunde acestei observații. `tau5_z` a fost ales după ce i s-a văzut rezultatul log-loss pe aceleași date DEV-synth (+0.08 %).
- **Ce cer:** un amendament nou în DECISIONS (doar adăugare), comis înainte de `analyze`. Varianta recomandată: testez împreună `{tau5_z, tau5} × {ΔF1, ΔRec}`, cu Holm pe p-urile din bootstrap-ul unilateral pe `seq_id`. Alternativa: `tau5` principal și `tau5_z` explorator.
- Revizia nu cere timp GPU, pentru că ambele brațe sunt deja calculate în aceeași rulare.

**Probleme operaționale (nu blochează verdictul, dar contează acum):**
1. **Arborele e murdar.** `coord/HANDOFF/auto-iter024-claude.md` nu e comis, iar `git_state` numără și fișierele necomise ca murdărie. Dacă nu e comis înainte să se termine shard 0 (~01:25Z), se repetă incidentul din iter #18:
   - upload-ul pe Forge al shard 0 pică cu `ContractError`;
   - coada refuză să pornească shard 1.
2. **Iter #25 va scrie `analyze` în timp ce rulează un job P1.**
   - Codul trebuie scris într-un `git worktree` separat.
   - `analyze` trebuie pus într-un fișier separat. Altfel se schimbă sha-ul lui `method_g_f1.py`, iar shard 0 și shard 1 ajung să ruleze cu cod diferit.
3. **`analyze` trebuie să verifice explicit** că `worker_git_dirty == False` și că `code_sha256` e egal pe ambele shard-uri. Acum worker-ul scrie `all_ok: True` indiferent de rezultat, iar `check_shard` nu verifică dacă arborele era murdar.

**Minore:**
- În self-test, verificarea `fold_thetas_differ` folosește `a != b != c`, care nu compară primul oraș cu al treilea.
- În self-test-ul `g_maps`, verificarea `tau5_row_threshold_equiv` acceptă și o diferență de până la `1e-3`, deci e prea permisivă.
- Timpii CPU per braț și per cadru logați pe Forge (`cpu_ms_{arm}`) dau o informație minimă despre brațele calibrate, deci ating ușor R3.
- Pragurile din grilă sunt din 1/8 în 1/8, deci FP-ul atins poate diferi între brațe. Pentru ambele brațe trebuie raportat FP-ul atins față de `cap`.

Faza nu e gata de avansare: H-g2 nu are încă rezultate.

Nu am scris nimic în repo. Raportul de audit e salvat în fișierul de plan: `/home/ai/.claude/plans/e-ti-auditor-independent-read-lucky-rain-of-41042e95-59ef-46ca-8afb-072853f9ff97.md`.
