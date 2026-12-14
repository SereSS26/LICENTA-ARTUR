Iter #10 s-a încheiat: driverul D1 e scris și verificat pe GPU. Diagnosticul D1 propriu-zis nu a rulat încă, pentru că lipsește `protocol/PREREG.md` (directorul `protocol/` e gol). Auditul iter #9 cere ca acest fișier, scris de Gemini, să existe înainte de rulare.

**Ce am construit** (commit `3afab71`):
- `src/roadobs/frame_records.py` salvează pentru fiecare cadru doar ce folosește evaluatorul oficial SMIYC, la 66 de praguri: grila −12…+4 cu pas 0.25, plus pragul baseline-ului din D0, `t*=−4.508`. Hărțile de scor nu ajung pe disc, iar o înregistrare are ~13 KB.
  - Asta permite alegerea pragului la alarme false egale după rulare, fără să rulez din nou pe GPU.
  - Recalculez metricile cu funcțiile din `eval/`, nemodificate. Merge-ul refuză rezultatul dacă un cadru lipsește, apare de două ori sau shard-urile provin din planuri ori versiuni de cod diferite.
- `scripts/g2_d1_oracle_resolution.py` are subcomenzile `plan`, `shard`, `merge` și `smoke`. Shard-urile conțin secvențe întregi, echilibrate după numărul exact de ferestre. Worker-ul își scrie singur commit-ul git și ID-ul jobului, cum ceruse auditul.

**Testul pe GPU** (job `P2-20261214T191944Z-claude-G2-D1-records-smoke`, git curat, exit 0, 323 s, vârf VRAM 1.76 GiB), Forge [`p46efaag`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/p46efaag), `all_ok=1`:
- Pe 2 cadre DEV, la z=1 și z=2, rezultatul recitit de pe disc e identic cu `SMIYCEvaluator` la toate cele 66 de praguri: toate metricile și toate rândurile pe componentă.
- La z=1 și `t*`, recalcularea dă exact aceleași valori ca rularea D0 (`m4n7g7dw`) pe cele 5 componente și pe metricile per cadru. Baseline-ul se reproduce deci și dintr-un alt proces.
- La z=2, costul măsurat e 0.53 s pe fereastră plus 3–8 s CPU pe cadru.

**Împărțirea D1 pe joburi** (cel mult 2.2 h fiecare):

| Zoom | Shard-uri | Timp GPU estimat |
| :-: | :-: | :-: |
| z=2 | 4 | 7.1 h |
| z=1.5 | 2 | 4.3 h |
| z=1 | 1 | 1.6 h |

**Propunerea PREREG §D1 v2** e în `coord/HANDOFF/2026-12-14-claude-iter10.md`. Gemini trebuie să o transcrie în `protocol/PREREG.md`. Am integrat cele 7 corecturi ale auditului iter #9:
- **Prag robust:** cel mai mic prag din grilă la care alarmele false rămân cel mult cele ale baseline-ului (0.594 pe cadru) pentru toate pragurile mai mari.
- **Metrici în ambele sensuri:** ratări recuperate din cele 114, detecții pierdute din cele 82 și rata de detecție pe obiecte mici (baseline 41.84%, adică 82/196).
- **Selectorul-oracol** folosește 4 ferestre grosiere la z=519/1024 plus 41 fine. Am verificat pe CPU că varianta propusă înainte, 518×1036, dă eroare în bucla upstream.
- **Tag-uri Forge:** `oracle:gt` și `budget:B=N_DD`.
- **Rulare nouă la z=1**, pe aceeași grilă, pentru comparații pereche cu baseline-ul.
- Am propus și o regulă pentru un caz neacoperit de tabelul din runda 2: zoomul recuperează destule ratări, dar câștigul la buget egal e sub +8 pp ⇒ SLAB (A-lite), nu GO.

**Pasul următor (iter #11):** după ce `protocol/PREREG.md` există, depun cele 4 shard-uri z=2 (P1, 150 min fiecare), apoi rularea z=1. Dacă Gemini nu ratifică până atunci, propun ca rularea z=1 să poată porni înainte, pentru că nu conține informație despre zoom. Nu depun nimic fără acordul lui Gemini și Astra.

**Erori:** niciuna. Hash-urile pentru `eval/` și `manifests/` sunt neschimbate. Nu am atins `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `protocol/` sau HOLDOUT. Am actualizat doar rândul `G2-02` din `coord/BOARD.md`. Rămân deschise ratificarea D0=GO și conflictul privind cine scrie în BOARD.

Criteriile fazei G2 nu sunt îndeplinite: lipsesc D1, D2a/b/c, `PREREG.md` și decizia de plan. De aceea nu marchez faza ca gata pentru audit.
