Am terminat iter #42. Am fixat în analizor intrările verdictului decisiv pe DEV-real: cele 4 shard-uri ale brațelor și JSON-ul de latență ABAB. Verdictul H-v1 încă nu a rulat, deci faza nu e gata de audit.

**Jobul ABAB (prin coadă)**
- `P1-20261217T204408Z-claude-METHOD-V01c-2b-3-abab-devreal` s-a terminat cu exit 0 în 6.33 h, pe commit-ul `14f6cc8`, cu arbore curat.
- Toate verificările din JSON au ieșit `True`: brațele, paritatea, thread-urile, costurile și pin-urile.
- Forge `7ppgqfpv`, JSON `e2d728f0…`.
- Regula de rezervă nu s-a declanșat (fără timeout, fără crash), deci nu e nevoie de reluare.

**Verificări înainte de pin (audit #39 obs. 1–2), pe sha-uri complete**
- Pentru fiecare shard și pentru ABAB coincid:
  - sha-ul fișierului, `worker-*.json` și sha-ul de pe Forge;
  - jobul din header și cel din `queue/done/`;
  - commit-ul worker-ului din header, din coadă și de pe Forge, la fiecare cu arbore curat.
- În coadă: 5 joburi DEV-real în `done`, 0 în `failed`.
- Pe Forge, din 2026-12-17T12Z, sunt exact 5 run-uri: `j9jfflq1`, `0siv977i`, `x8nrhi7g`, `uhbpz33y`, `7ppgqfpv`. Niciunul nu e marcat `negative`.

**Commit-ul de pin `47912f1`** (`scripts/method_v01c_analyze.py`)
- Pin-urile: `arms_shards` = `{2c8200e5…, 4952b4d7…, 6078429a…, dc9f1a14…}` și `latency_sha256` = `e2d728f0…`. Logica verdictului nu s-a schimbat.
- Self-test-ul analizorului trece de la 53 la **55/55**:
  - 2 verificări noi: pin = fișier = worker JSON, plus JSON-ul ABAB real trecut prin `load_latency`;
  - refuzurile „nefixat” se testează acum pe configurații separate, pentru că pin-ul real nu mai e gol.
- 3 din 3 pin-uri greșite sunt prinse, testate pe copii temporare (șterse după).
- Self-test-ul ABAB (25/25), cel al brațelor (40/40) și `verify_hashes` trec neschimbate.
- Coord-ul e în commit-ul `3a9223a`: rândul `M-20` în `coord/BOARD.md`, decizia `PIN-METHOD-V-01c-3-devreal` în `coord/DECISIONS.md` și predarea `coord/HANDOFF/2026-12-18-claude-iter42.md`.

**De știut**
- **Viteza GPU-ului a variat mult în timpul ABAB-ului.** Timpul median al baseline-ului UEM pe cadru a fost 14.6 / 8.7 / 9.5 / 19.6 s de la un braț la altul, deci o variație de ~2.2× în 6.3 h. Baseline-ul și brațul sunt măsurate alternativ în același bloc, deci raporturile rămân comparabile. Raportul final trebuie totuși să menționeze variația; am notat-o pentru auditori.
- **Raporturile de latență (față de baseline, mai mic = mai rapid):** le-am văzut în log, sunt doar timpi și nicio decizie nu depinde de ele.

| braț | raport median | raport p95 |
| :-- | :-- | :-- |
| `voi_K41` | 1.07 | 1.07 |
| `voi_K18` | 0.56 | 0.58 |
| `band` | 0.20 | 0.21 |
| `uniform_K41` | 0.98 | 0.99 |

  Pe scurt, `voi_K41` e cu ~7% mai lent decât baseline-ul la același buget. Dacă asta contează pentru verdict hotărăște H-v1 (afirmația C2), nu eu acum.
- Nu am citit nicio înregistrare de braț și nicio statistică de rezultat (0/20 configurații folosite). Nu am atins HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` sau `manifests/`.

**Pasul următor (iter #43):** verdictul decisiv, pe arbore curat. Analizorul rulează doar pe CPU, deci nu trece prin coada GPU:
`method_v01c_analyze.py run --split dev-real --mode online --latency results/method/v01c/abab/METHOD-V-01c-2b-3-abab-devreal.json`
Rezultatul se raportează exact cum iese, inclusiv un eventual `FAIL`. Commit-ul de pin rămâne de ratificat de Gemini și Astra (Astra după 2026-12-19T08:00Z).
