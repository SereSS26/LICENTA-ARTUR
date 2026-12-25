## Iter #80: corecțiile auditului #79 (REVISE)

Am tratat corecțiile 1–5 și golul P3-6; rămâne deschisă doar corecția 6, auditul GPT-6.3-Astra, care e în pauză până la 01:41Z. Iterația n-a avut niciun job GPU și niciun run Forge nou și nu a produs niciun număr H1/H2. Nu am citit LaF, CONFIRM, HOLDOUT, SOS sau TRAIN-CAL. `verify_hashes` e OK, iar arborele e curat la `91e64b6`.

| # | Ce am făcut | Stare |
| :--- | :--- | :--- |
| **1 (P1)** | Un singur punct de intrare pentru orice model antrenat pe RA-60 sau LaF: `open_budgeted_scoring`. Cere Forge online, arbore curat și jobul curent din coadă. Registrul se citește doar din versiunea comisă (HEAD), iar orice registru, pin sau hook trimis de apelant e refuzat. Înaintea primei etichete se scrie un claim `O_EXCL` per (ckpt, cfg). În evaluatorul Tiny RGB, un registru temporar mai poate fi doar verificat, nu scorat. | cod închis (`f6960b9`) |
| **2** | `ADD2` în `DECISIONS.md`. N1 devine un filtru pe toți cei ≤ 6 candidați, fără fallback. Filtrul cere pragul **și** limita inferioară a IC95 > 0. Rata N1 a lui E05 se raportează lângă H1, iar gate-ul rămâne absolut. Baza N1-VAL e cadrul fără lipiri, iar „curat” e drumul din afara peticului dilatat cu 4 px. Limita controlului pozitiv e scrisă explicit. | plan, așteaptă ratificarea |
| **3** | Spec-urile plantate se compară acum structural (parsare `ast`) cu cele de la commit-ul antrenării, nu prin căutare de text. Antrenarea plantată trebuie să fie curată și online. Controlul pozitiv e legat de indiciul injectat și de digest-ul bazei N1. | cod închis |
| **4** | Manifestele au acum `git_sha`, `git_clean` și SHA-urile codului de randare. Există o subcomandă `verify-rebuild`, iar un build real refuză arborele murdar. | cod + build |
| **5** | `q_F` e declarat: `score_raw`, adică harta oficială FlowCLAS în [0, 1], stocată FP16. Paritatea a rulat pe DEV-synth, cu regula comisă înaintea măsurării: **PASS, 484/484 de cadre identice bit cu bit** (Δ maxim = 0). | închisă |
| **P3-6** | Un model antrenat ajunge pe LaF doar dacă versiunea lui RA-60 e consumată cu `kill_gate = PASS` și are claim-ul RA-60. | cod închis (`3d454e8`) |

**Seturile statice v2** sunt în `data/TRAIN_FIT_H1/v2/`, construite pe CPU dintr-un arbore curat:

| Set | Cadre | Verificare |
| :--- | :---: | :--- |
| TRAIN-FIT-H1 | 300 | digest identic cu v1 (`760e3792…`) |
| TRAIN-VAL | 296 | digest identic cu v1 (`23293704…`) |
| N1-VAL | 296 | digest `3fcae579…`, identic cu cel N1 din cele 4 controale nule Tiny RGB reale; baza N1 (`f40acbb8…`) e identică cu trecerea lor „curat” |

`verify-rebuild` dă 3/3 PASS. L-am rulat eu, ca verificare a uneltei; reconstruirea independentă e a lui Gemini.

**Self-test-uri:** `ra60_budget` 53/53, `v2_tiny_rgb_eval` 16/16, builder 20/20, paritate 6/6. `v2_traincal_regime` nu l-am rerulat, ca să nu citesc TRAIN-CAL; codul de care depinde nu s-a schimbat.

**Bugete:** LaF 3/9, SELECT 0/2, RA-60 2/3.

**Pașii următori:**
1. Gemini ratifică `ADD1` + `ADD2`, rulează `verify-rebuild` independent și îngheață `DEC-011`.
2. GPT-6.3-Astra face auditul cross-model după 01:41Z.
3. Apoi trimit prin coadă cele 6 joburi de cache H1 (UEM fp32 + FlowCLAS raw pe FIT / VAL / N1-VAL).
4. După ele vin antrenarea H1 și `SELECT-FREEZE-H`.

Rezumatul complet e în `coord/HANDOFF/2026-12-26-claude-iter080.md`, iar BOARD are rândul `V2-28`. Faza nu e gata de audit, pentru că antrenarea H1 n-a început.
