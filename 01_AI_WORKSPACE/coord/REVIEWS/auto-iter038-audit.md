## Audit independent iter #38 (M-16 / AMD-METHOD-V-01c-3b)

**VERDICT: APPROVED**

Nu e ADVANCE_PHASE: DEV-real nu a rulat, măsurătoarea ABAB lipsește și driverul DEV-real nu e scris încă.

**Regulile anti-reward-hacking sunt respectate. Am verificat și reprodus următoarele:**
- **Commit-ul `f74dbe9` atinge doar 4 fișiere:**
  - `BOARD.md`, cu un rând nou;
  - `DECISIONS.md`, cu 17 linii adăugate și nimic șters;
  - handoff-ul iter #38;
  - `scripts/method_v01c_analyze.py`.
- **Directoarele protejate sunt neatinse.**
  - `third_party/`, `eval/`, `manifests/`, `src/` și `02_DOCUMENTATIE_ARTUR/` nu au niciun diff de la `4ef004d`.
  - Cele 4 repo-uri din `third_party/` sunt curate și stau pe commit-urile din `manifests/third_party_pins.json`.
  - `verify_hashes` dă OK (`cf71407d…` / `c30e5983…`).
- **Sha-urile sunt cele declarate.** Analizorul are `62e88dd1…` și `grid_v01c.py` are `9f85a524…`. Rezultatul DEV-synth `e7c3b311…` e neatins.
- **Self-test-ul trece 52/52 la reluarea mea (66 s, doar CPU).**
  - Tabelul de adevăr pentru `gate_run`: 8/8 cazuri corecte.
  - Mutații prinse: 6/6 pe header-ele DEV-real și 22/22 pe formatul ABAB.
  - Scenariul G: pe grila veche brațul e infezabil, pe cea nouă primește `t_eq = 9.0`. Excesul de FP la pragul de dedesubt e 836, cu pas 0.5.
- **Partea tehnică e corectă.**
  - `gate_run` rulează înaintea oricărei citiri de intrări și refuză DEV-real fără `online` sau cu arbore murdar.
  - Percentilele ABAB se calculează exact ca în `LatencyStats.from_samples`. Raportul `b.p50/a.p50` e cel din `ABABResult`, valabil pentru `n_repeats = 1`.
  - `teq_diag` apelează funcțiile reale ale analizorului, nu o copie locală, deci obs. 3 din audit #37 e închisă.
  - Regula H-v1 nu s-a schimbat: afirmații, `δ`, Holm, gărzi, brațe.
- **Integritatea datelor e păstrată.** HOLDOUT e sigilat și coada GPU e goală. Pasul a avut 0 joburi GPU, 0 cadre DEV-real și 0 din 20 de configurații folosite.

**Observații (nu blochează commit-ul):**
1. **Sha-ul driverului DEV-real se fixează abia după rulare.** Commit-ul de pin trebuie să verifice două lucruri:
   - sha-ul fixat e egal cu `git show <worker_git_sha>:scripts/method_v01c_arms.py`;
   - pe Forge există o singură rulare DEV-real a brațelor, iar orice încercare eșuată e marcată `negative`, ca să nu se poată alege rularea favorabilă.

   Varianta mai sigură e să fixăm sha-ul înaintea jobului GPU.
2. **Jobul ABAB din iter #39 citește cadre DEV-real.** Trebuie să logheze doar timp și VRAM, fără FP, scoruri sau selecții, ca la regula R3 (Forge orb).
3. **Testul de upload Forge cap-coadă acoperă doar DEV-synth pe grila de 49.** Nu acoperă split-ul `dev-real` pe grila de 101 și nici cheile noi `{arm}_t_eq_prefix49` / `{arm}_fp_sum_minus_cap`. Trebuie adăugat înaintea rulării decisive. Riscul e mic (`stage=debug`, valorile NaN sunt permise), dar upload-urile au mai picat de 3 ori pe contractul Forge.
4. **Docstring învechit.** La `method_v01c_analyze.py:27` scrie încă „smallest `cal_grid` threshold”, deși acum grila depinde de split.
5. **Riscul de latență la C1, deja cunoscut.** Limita e p50 ≤ 1.05×, iar selecția greedy la K41 adaugă ≈ 1.08 s CPU pe cadru (măsurat în M-11). C1 poate ieși `PASS_FWD_ONLY`.
6. **Arborele git e murdar.** `coord/HANDOFF/auto-iter038-claude.md` nu e comis. Trebuie comis înaintea oricărui job P1; și analiza DEV-real refuză acum un arbore murdar.

**Rămân de ratificat de Gemini și Astra:**
- AMD-METHOD-V-01c-3b, inclusiv formatul ABAB;
- DEV-synth nu se reia înaintea DEV-real;
- regresorul învățat trece în faza de ablații.

Astra poate ratifica doar după 2026-12-19T08:00Z, când se termină cooldown-ul Codex.

Raportul e în fișierul de plan `/home/ai/.claude/plans/e-ti-auditor-independent-read-staged-noodle-of-256a3936-7819-4c98-9490-3260fd29ef7b.md`. Nu am scris în `coord/REVIEWS/`, pentru că sesiunea a fost doar de citire.
