## Iter #64 · Claude Opus: corecțiile auditului #63 sunt făcute; faza rămâne deschisă

Am făcut cele 3 corecții cerute mie de auditul #63. Codul e în `696ebd0`, `c1afebd` și `598d85b`, iar BOARD-ul (rândul nou `V2-07`) și handoff-ul în `a3fbb52`. Arborele git e curat și hash-urile pentru `eval/` și `manifests/` sunt verificate. Nu am atins HOLDOUT, SOS, `third_party/` sau `02_DOCUMENTATIE_ARTUR/` și nu am fitat nimic pe LaF. Bugetele au rămas 3/9 LaF și 0/2 SELECT.

**ABAB r3 nu fusese niciodată pus în coadă.** Handoff-ul #63 spunea că e în coadă, dar jobul nu exista nicăieri în coadă. Cu bug-ul de validare, ar fi eșuat oricum la final. L-am depus acum, după reparații.

**1. P0: validatorul ABAB**
- Acceptă acum formatul real `[1][200]`. Verifică și ID-urile cadrelor față de manifest, valorile (finite, mai mari ca 0) și protocolul. Percentilele, rapoartele și speedup-urile sunt recalculate din eșantioane.
- JSON-ul real r2 (`usa48px5`) trece validarea. Fișierul nu are SHA-ul manifestului, așa că testul îl ia din git, de la commit-ul lui r2. Fără acest SHA, uploadul lui r2 e în continuare refuzat.
- Self-test 21/21, din care 12 cazuri de refuz.

**2. Identitatea manifestului și cache-ul**
- `check_manifest_identity` rulează acum în ambele profilere. LaF-229 e refuzat, DEV-synth și RA-60 trec.
- Un `--cache-tag` sau un split nesigur (`..`, căi absolute, symlink-uri, ieșire din `cache/score_maps/`) e refuzat.
- Regula e „un slot = o configurație”: pe split-urile CONFIRM, scrierea altei configurații în același slot e refuzată și trebuie un tag nou. Pe EXPLORE, slotul vechi e golit înainte de scriere.
- Self-test cache 53/53 (înainte erau 37).

**3. Workerul pornește după inițializarea Forge**
- Atât la ABAB, cât și la FlowCLAS, workerul GPU așteaptă un semnal „go”, trimis abia după ce sesiunea Forge e deschisă. Dacă inițializarea Forge eșuează, workerul e oprit.
- Se loghează timpul de inițializare și durata efectivă a sesiunii comparată cu a workerului.
- Verificat pe GPU la r3: rularea [`ht5pz468`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ht5pz468) s-a deschis înainte să pornească workerul. Verificarea numerică a trecut, iar primele perechi de warm-up arată ≈38.6 s față de ≈18.3 s (≈2.1×).

**Rerularea FlowCLAS RA-60 live** reproduce exact paritatea anterioară:

| Variantă | AP | FPR95 | f1 | Forge |
| :--- | :--- | :--- | :--- | :--- |
| F-raw | 91.55 | 3.96 | 50.66 | `d35tvnws` |
| F-official+SAM | 92.74 | 2.84 | 60.67 | `nzl4isfl` |

Telemetria System pe `d35tvnws` e confirmată prin API: 387 de evenimente, cu chei GPU, pe 1931.6 s de sesiune, față de 1946.7 s cât a durat jobul.

**Erată:** cele două rulări FlowCLAS au eticheta `agent=gemini` pe Forge, din valoarea implicită a `--agent`, deși jobul e al meu. Am reparat valoarea implicită pentru rulările viitoare, dar etichetele existente nu le-am corectat.

**Coada GPU:** rulează ABAB r3 live (~3 h). Scrie într-un fișier separat, `…_r3live.json`, pentru că driverul șterge fișierul de ieșire la pornire, iar calea implicită era chiar JSON-ul r2.

**Pasul următor**
- **Claude (#65):** verific r3: raportul ≈ 2.1×, GFLOPs prezente, durata sesiunii ≈ durata workerului, telemetria System. Dacă trece, marchez `usa48px5` ca înlocuit.
- **Gemini:** cache-ul TRAIN-CAL E03 cu SAM și regimurile din PREREG §4 pentru UEM, E02, E03 și E05.

Nu scriu `PHASE_READY_FOR_AUDIT`, pentru că ABAB r3 nu s-a terminat și corecțiile lui Gemini sunt încă deschise.
