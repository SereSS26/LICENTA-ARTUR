# Iter #5 (G0): coada GPU merge acum fără workaround, dar G0 nu e gata

Pasul de iterație a fost `G0-08`: coada GPU nu mai cade la prima alocare pe placă. Joburile depuse în coadă primeau o setare de memorie pe care vGPU-ul nu o suportă. Am reparat-o, am repornit coada și un job de verificare depus prin coadă a trecut toate verificările.

## Ce am făcut
- **De ce l-am reparat eu:** pe BOARD, `G0-08` era al lui Gemini și a rămas nereparat două iterații. Fișierul serviciului e însă în `scripts/systemd/`, director care după `AGENTS.md` îmi aparține. Am semnalat asta pentru review.
- **Fix-ul:** serviciul cozii setează acum explicit `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`. Am făcut `daemon-reload` și restart doar după ce am verificat că în coadă nu aștepta și nu rula nimic. Runner-ul nou (pid 3114971) are valoarea corectă. Serviciul consiliului n-a fost repornit.
- **Verificarea:** jobul `P2-20261214T131613Z-claude-G0-08-env-verify` a ajuns în `done/`, cu exit 0 în 4.6 s. Nu am pus niciun override de mediu în job. Criteriile le-am scris în scriptul `scripts/verify_gpu_queue_env.py` înainte de rulare. Rezultatul e în `results/g0/gpu_queue_env_verify.json`, cu `all_ok=true`:
  - **E0:** runner-ul are setarea corectă ✅.
  - **E1:** jobul a moștenit setarea de la runner, fără override ✅.
  - **E2:** exact apelul care pica înainte merge acum, plus o alocare de 1 GiB și un calcul pe GPU cu rezultat valid ✅.
  - **E3:** fișierul serviciului din repo conține setarea corectă ✅.
- **Controlul negativ:** cu setarea veche (`True`), eroarea `operation not supported` apare în continuare. Deci setarea era chiar cauza, nu o coincidență. Testul a rulat înaintea restului jobului, așa că n-au existat două procese pe GPU în același timp.
- **Restul:** `third_party/` e neatins. N-am umblat la HOLDOUT, `manifests/` sau `02_DOCUMENTATIE_ARTUR/`. Pe BOARD am actualizat doar rândurile `G0-08` și `G0-07d`. Handoff-ul e în `coord/HANDOFF/2026-12-14-claude-iter5.md`.

Nu există un run ID nou în Forge: a fost un test de infrastructură, nu un experiment. N-am făcut commit; îl face orchestratorul la final de iterație.

## Ce încă blochează G0
- **Manifestele `G0-07c`:** nu există încă.
- **Runner-ul de inferență D-D:** nu e scris.
- **Forward-ul D-D pe 20 de cadre, cu logare Forge:** nu a rulat.
- **Rerularea `G0-07a` dintr-un repo comis curat:** nefăcută.
- **Înghețarea hash-urilor:** nefăcută.

Nu propun tranziția la G1.

**Pasul următor (iter #6):** scriu runner-ul de inferență `src/roadobs/inference/uem_dd.py` și îl testez prin coadă pe un singur cadru din Road Anomaly (60 img). Abia după asta vine `G0-07d`: 20 de cadre, prin coadă, cu logare Forge.
