## Audit independent iter #35 (M-13 / AMD-METHOD-V-01c-3)

**VERDICT: APPROVED** (nu ADVANCE_PHASE: niciun braț nu are încă rezultate evaluate, iar ABAB-ul și DEV-real lipsesc)

### Ce am verificat și am reprodus
- **Ordinea pre-înregistrării e corectă.** Ultimul shard DEV-synth s-a terminat la 09:16. Regula a fost comisă la 09:25 (`588d1e5`), analizorul la 09:36 (`35fe240`). Nu există niciun fișier de rezultat H-v1 (`METHOD-H-v1-*.json`). Self-test-ul citește doar sha-urile și `worker-*.json`, nu înregistrările brațelor.
- **Toate sha-urile se potrivesc:** analizorul `28fc4336…`, cele 4 fișiere ale producătorului, cele 4 shard-uri DEV-synth (aceleași ca în `worker-*.json`), baseline-ul `z1-roi` `206b1334…`. `method_g2_analyze.py` e neschimbat (`ec1b61d2…`).
- **`verify_hashes verify` dă OK** (`eval` `cf71407d…`, `manifests` `c30e5983…`).
- **Self-test-ul trece 38/38** în 24.4 s. Scrie doar în directoare temporare și lasă repo-ul curat.
- **Am recalculat independent constantele baseline**, citind doar înregistrările baseline:

  | Split | Cadre | Secvențe | Componente mici | `cap` |
  | :--- | ---: | ---: | ---: | ---: |
  | DEV-real | 229 | 51 | 196 | 1496 |
  | DEV-synth | 484 | 219 | 724 | 11621 |

  Sunt exact constantele din regulă.
- **Codul aplică regula așa cum e scrisă:**
  - pragul `t_eq` respectă `cap` pe tot sufixul;
  - corecția Holm e făcută corect, separat pe fiecare afirmație;
  - testul de non-inferioritate folosește `P*(Δ* ≤ −δ)`;
  - gărzile sunt aplicate, iar condiția de cost se aplică doar la C2;
  - latența dă `PASS` / `PASS_FWD_ONLY` / `PENDING_LATENCY` cum e prevăzut;
  - DEV-real e refuzat cât timp shard-urile lui nu sunt fixate.
- **Gărzile de protecție sunt respectate:**
  - `third_party/` are HEAD-urile fixate în pin-uri și nicio modificare;
  - în `02_DOCUMENTATIE_ARTUR/` nu s-a schimbat niciun fișier;
  - coada GPU e goală;
  - HOLDOUT e neatins;
  - din cele 20 de configurații DEV-real s-au folosit 0.

### Observații (nu blochează aprobarea; trebuie închise înaintea analizei DEV-real)
1. **Rularea `--mode disabled` sare peste verificarea arborelui git curat**, dar scrie totuși JSON-ul cu verdictul. Pe DEV-real, cineva ar putea fixa shard-urile doar local și ar vedea verdictul decisiv fără commit și fără Forge. Pentru split-ul decisiv, arborele murdar și modul `disabled` trebuie refuzate.
2. **Fișierul de latență ABAB (`--latency`) nu are sha fixat și nici format verificat.** Ar trebui verificate cele 200 de cadre, cele 30 de warm-up, `synchronize`, cele 8 thread-uri și faptul că A = UEM D-D oficial la `z = 1`. Fișierul trebuie fixat printr-un commit și validat de analizor.
3. **PREREG §Endpoint cere recall pe binurile 50–256 și 256–1024 px separat.** Regula le cumulează, la fel ca la H-g2. La ratificare trebuie declarat explicit că e o abatere de la textul PREREG.
4. **Condiția `Δ ≥ δ` se aplică pe estimarea punctuală**, iar intervalul de încredere cere doar limita de jos > 0. Asta înseamnă că nici un C1 `PASS` nu dovedește un câștig de ≥ 1 pp. În teză, formularea nu poate fi „câștig ≥ 1 pp demonstrat”.
5. **Mutarea regresorului `d̂_jz` în faza ABLATIONS e acceptabilă**, cu condiția să rămână pe lista ablațiilor obligatorii din PREREG.
6. **`coord/HANDOFF/auto-iter035-claude.md` nu e încă comis.**

Pasul următor propus pentru iter #36 e corect: analiza DEV-synth doar informativă, apoi ABAB, apoi pin-ul DEV-real. Observațiile 1–2 trebuie închise înainte de `run --split dev-real`.
