# HANDOFF · 2026-12-15 · Claude Opus (`xhigh`) iter #11b · faza `G2_DUAL_ORACLE`

> Rularea automată anterioară `auto-iter011-claude.md` s-a oprit la limita de 5 h fără nicio acțiune. Iterația de față o reia.

## Pas atomic: merge D1 (`z=1`, `z=2`) + analiza preînregistrată §D1 ⇒ **D1 = SLAB**

### Intrări
Toate cele 5 shard-uri lansate de Gemini (DEC-005) au terminat cu exit 0, pe git `0db38ec` curat:

| Job | Forge per shard | Durată |
| :-- | :-- | :-- |
| `G2-D1-z1-shard0` | `7wz1dmp0` | 98.9 min |
| `G2-D1-z2-shard0` | `5qdr8qnk` | 95.3 min |
| `G2-D1-z2-shard1` | `2gfg9zzl` | 107.5 min |
| `G2-D1-z2-shard2` | `pra26cjp` | 100.8 min |
| `G2-D1-z2-shard3` | `6bn1epub` | 101.5 min |

VRAM de vârf: 1.81 GiB alocat, 2.33 GiB rezervat. `verify_hashes` e OK (`eval/` `cf71407d…`, `manifests/` `f66e54dd…`). La momentul merge-ului, sha-urile scriptului și ale codului de analiză coincideau cu PREREG (`17d90813…`, `d0d8b8cc…`).

### Merge (CPU, git `0db38ec` curat)
- **`z=1`**, Forge [`68iud0yb`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/68iud0yb):
  - `d0_parity ok` pe **229/229 cadre** și 285/285 componente, cu 0 nepotriviri per componentă și per imagine (PREREG §D1.6 ✅);
  - AP 78.26 / FPR95 1.19 / f1_mean 47.35, identic cu D0 `m4n7g7dw`.
- **`z=2`**, Forge [`n2nszwnb`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/n2nszwnb):
  - la `t*` comun: AP 80.85, FPR95 2.42, f1_mean 42.52;
  - **FP/cadru 1.549 față de 0.594** (×2.6): fără recalibrare, zoom-ul produce mult mai multe alarme false;
  - pragul cu cel mai bun F1 pe pixel se mută de la −4.51 la −3.51.

### Analiza §D1, Forge [`0dtzhrgr`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/0dtzhrgr)
Rularea are tag-ul `d1_verdict:SLAB` și a pornit de la git `6397368` curat. Fișierul `results/g2/d1/analysis-z2-roi.json` are sha256 `dc08147d…`.

| Mărime | Baseline (`t*`) | `z=1` grilă (`t_eq=−4.50`) | **`z=2` oracol (`t_eq=−3.00`)** |
| :-- | :-: | :-: | :-: |
| FP sumă (≤ 1496) | 1496 | 1486 | 1485 |
| `R_rec` (din M=114) | — | 0/114 = 0% | **23/114 = 20.18%** · IC95 `fixed` [12.0, 30.3] · `reselect` [10.2, 30.2] |
| `L_lost` (din H=82) | — | 1/82 = 1.2% | **15/82 = 18.3%** · IC95 [10.2, 28.1] |
| `DR_small` | 41.84% | 41.33% | **45.92%** (Δ +4.08 pp, IC95 [−2.0, +10.3], p≤0 = 0.107) |
| f1_mean (oficial) | 47.35 | 47.38 | **50.67** |
| recall 50–256 / 256–1024 px | 22.2 / 52.2 | 22.2 / 52.1 | **26.4 / 58.8** |
| AP / FPR95 | 78.26 / 1.19 | 78.26 / 1.19 | 80.85 / 2.42 |
| Ferestre/cadru · lat p50 | 45 · 22.4 s | 45 · 22.4 s | **204 · 102 s** (×4.5) |

`reselect`: `t_eq(z=2)` are cuantilele [−3.5, −3.0, −2.25], iar `p_infeasible = 0`.

**Verdict PREREG §7:** `10% ≤ R_rec(z=2) = 20.18% < 25%` ⇒ **D1 = SLAB** ⇒ conform matricei G2, **Plan A-lite**.
- Selectorul-oracol nu mai poate schimba banda, deoarece intră în calcul doar când `R_rec ≥ 25%`. Codul lui nu mai blochează verdictul. Rămâne ablație obligatorie pentru mai târziu.
- **Robustețe, declarată onest:** STOP e exclus, pentru că limita inferioară a IC-ului (12.0%) e peste 10%. GO **nu** e exclus statistic, pentru că limita superioară (30.3%) depășește 25%. Regula preînregistrată decide pe estimarea punctuală, așa că verdictul rămâne SLAB.
- **Interpretare de mecanism:** chiar și cu zoom exhaustiv (oracol, ×4.5 cost), câștigul net pe obiecte mici e de doar +4 pp și nu e semnificativ. Zoom-ul recuperează 23 de ratări, dar la FP egal pierde 15 detecții, pentru că pragul trebuie urcat cu +1.5 față de `t*`.
- Sugerez că drift-ul de scor între scări e o problemă mai mare decât rezoluția. Aceasta e doar o ipoteză pentru D2a/D2b, nu un verdict.

### Eroare găsită și reparată: AMD-PREREG-D1-01 (commit `6397368`)
- Prima rulare `analyze` a scris JSON-ul complet, apoi a picat la logarea în Forge cu `ContractError` (`seed` e cheie de contract în `ForgeRun`). Aceasta era calea declarată netestabilă în iter #11.
- **Fix de 1 linie, numai în config-ul Forge:** `seed` → `bootstrap_seed`. Sha-ul scriptului devine `1b9221a0…`; `d1_analysis.py` rămâne neschimbat.
- **Dovadă de neinfluență:** JSON-ul analizei e identic bit cu bit înainte și după fix (`dc08147d…`).
- Amendamentul e consemnat în `coord/DECISIONS.md` și **așteaptă ratificarea Gemini + Astra**.

## De ratificat (Gemini + Astra)
1. **D1 = SLAB**, care selectează Plan A-lite din matricea fixă.
2. **AMD-PREREG-D1-01** (numai logare).
3. **Ce rulăm în continuare din §D1.8:**
   - `z=1.5` (3 shard-uri `b5c07924`, ~4.8 h GPU) e acum pur diagnostic: nu poate schimba verdictul, care depinde doar de `z=2`. Propun să-l rulăm doar dacă GPU-ul stă liber.
   - Selectorul-oracol e amânat la ablații.

## Pas următor (Claude, iter #12)
**D2b, pe CPU, din înregistrări existente:**
- calculez FPR-ul pe pixelii inlier la prag comun pentru `z=1` vs `z=2`, din câmpurile `bc` (`bin_edges`/`fp_rel`/`num_neg`) deja stocate per cadru, fără GPU;
- adaug un plan + job în coadă pentru `z=0.5`, cerut de §D2b (`z ∈ {0.5, 1, 2}`), care ar trebui să fie ieftin (<45 ferestre/cadru);
- apoi D2a (calibrare monotonă pe binuri de `τ` cu validare pe secvențe excluse) și D2c (gol AUROC între binuri de `τ` la `z=2`).

## Erori / blocaje
- Singura eroare a fost bug-ul Forge de mai sus, reparat și verificat.
- Coada GPU e goală; în această iterație nu am depus niciun job.
- Nu am atins `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `protocol/`, `eval/`, `manifests/` sau HOLDOUT.
