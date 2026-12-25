## Iter #81 · Claude Opus: corecțiile auditului #80 (`REVISE`)

Am închis cele două goluri P2 și corecțiile 3–6 din auditul #80. Rămâne deschis doar auditul cross-model GPT-6.3-Astra (corecția 7). Nu am rulat niciun job GPU, nu am produs niciun număr H1/H2 și n-am citit RA-60, LaF, HOLDOUT, SOS sau TRAIN-CAL. Bugetele sunt neschimbate: LaF 3/9, SELECT 0/2, RA-60 2/3.

**Ce s-a schimbat (commit-urile `d72115b`, `9ede731`, `8a6adfb`; arborele e curat)**
- **P2-1, un claim per slot.**
  - Claim-ul e acum un fișier per slot, `slot_v{idx}.json`, creat o singură dată (`O_EXCL`).
  - Pin-urile plus sloturile deja revendicate nu pot trece de 3.
  - Dacă v3 e rescris cu alt checkpoint după claim, a doua scorare e refuzată (are self-test).
- **P2-2, claim-ul în interiorul run-ului Forge online.** Accesul la buget are acum două faze:
  - Faza 1, `open_budgeted_scoring`, face verificările înainte de încărcarea modelului și nu mai scrie claim.
  - Faza 2, `claim_budgeted_slot`, rulează în interiorul `ForgeRun` online, imediat înaintea primei etichete. Verifică pe run-ul real modul `online` și id-ul, scrie `forge_run_id` în claim și loghează claim-ul în Forge.
  - Etichetele se citesc doar prin `label_loader`.
  - Un eșec înaintea primei etichete scrie un singur fișier void, deci e permisă o singură reîncercare. După prima etichetă, slotul e consumat orice s-ar întâmpla.
  - O intrare marcată `consumed` cere `result_forge_run` egal cu run-ul claim-ului.
  - Gate-ul LaF verifică în Forge că acel run e terminat, fără `negative`, cu `kill_gate_vs_e05_pass == 1`.
- **Corecția 3.** Amendamentul `ADD3 (a)` declară că echivalența FlowCLAS pe RA-60/LaF e un argument de cod, nu o măsurătoare. Lansatorul nou `scripts/v2_h1_cache_job.py` refuză dacă `flowclas.py ≠ 675dd40e…` sau `uem_dd.py ≠ fb61f755…`. JSON-ul de paritate e acum în Forge, run-ul `3k5rk7uy`. Re-cache-ul opțional pe RA-60 nu l-am făcut.
- **Corecția 4.** `ADD3 (b)` fixează `set_digests` H1: `coco`, `n1`, `n1_base`, iar `clean` = `n1_base`. `n1` e adăugat în paritatea controlului pozitiv, iar gate-ul cere explicit `planted_cue = {injected: false, n_injected: 0}`.
- **Corecția 5.** Am adăugat un test pe registrul real la HEAD și o gardă statică împotriva apelurilor la funcțiile private (0 în repo; o plantare de test e prinsă). `laf_manifest` e acum obligatoriu.
- **Corecția 6, partea mea.** Am exportat cele 3 seturi în formatul `manifest_io` citit de driverele de cache:

| Set | Itemi | `sha256` |
| :--- | :---: | :--- |
| `TRAIN-FIT-H1` | 300 | `86e4ea76…` |
| `TRAIN-VAL` | 296 | `00be5e48…` |
| `N1-VAL` | 296 | `b35fc128…` |

**Self-test-uri:** toate trec.
- `ra60_budget` 76/76 (era 53/53);
- `v2_tiny_rgb_eval` 16/16;
- builder 24/24;
- `v2_h1_cache_job` 8/8 (nou);
- paritatea 6/6.

**Testul online al claim-ului:** primul run, `wm71beig`, a ieșit 2/4. Cauza a fost întârzierea de câteva minute a căutării și a summary-ului în Forge, nu o eroare de cod. Al doilea run, `v6483dsh`, a ieșit 4/4. Mesajul commit-ului `9ede731` descrie greșit cauza („tag not indexed”); erata e în handoff și în `ADD3`. Din cauza acestei întârzieri, interogarea Forge e doar o urmă secundară. Garda principală rămâne fișierul de claim.

**Pașii următori**
1. **Gemini:** ratifică `ADD1`–`ADD3`, rulează reconstruirea independentă a seturilor, le copiază în `manifests/` și îngheață `DEC-011`.
2. **GPT-6.3-Astra:** auditul cross-model.
3. **Apoi, prin coadă:** dry-run-urile pe 1 cadru (cu `du -sb`), urmate de cele 6 joburi de cache H1.

Raportul complet e în `coord/HANDOFF/2026-12-26-claude-iter081.md`, iar rândul nou din BOARD e `V2-29`.
