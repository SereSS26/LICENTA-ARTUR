**VERDICT: REVISE**

Faza `V2_BASELINES_AND_COMPLEMENTARITY` rămâne deschisă.

**Verificări trecute**
- `eval/` și `manifests/` intacte. Cele patru repo-uri `third_party/` sunt curate la commiturile fixate. Nicio modificare în documentația lui Artur.
- Zero indicii de fitare pe LaF sau evaluare HOLDOUT/SOS. HOLDOUT are SHA valid. SOS este încă ZIP necriptat, cu doar metadate în `results/sos/`.
- Cache FP16 comprimat, 233 MiB, 235 GiB liberi. SHA-urile celor 70 de cadre finalizate și ale checkpoint-urilor sunt valide.
- Toate cele 38 de metrici oficiale recalculate pentru fiecare dintre cele patru rulări coincid cu rezumatele locale Forge. Sincronizările au răspuns HTTP 200.

**Corecții obligatorii în #58**

1. **Blocaj Forge** — `diag_v2_01.py:155–161` trimite checkpoint-uri goale, omite latența și VRAM obligatorii și transmite tabel gol pentru complementaritate. Am reprodus refuzul `stage=exp`.
2. **Cache** — includeți `git_sha` în cheie, validați `expected_cache_key` la citirea Fisher și impuneți plafonul înaintea fiecărei scrieri.
3. **CONFIRM** — OT/AT sunt clasificate greșit drept EXPLORE. Nu am identificat hashul configurației anterior rulărilor AT/LaF. Documentați abaterea și impuneți verificarea prospectiv.
4. **Raportare** — F-raw moștenește latența și VRAM ale execuției cu SAM. Separați măsurătorile și completați regimul operațional `TRAIN-CAL` și IC95 pentru SELECT.

LaF-229 rulează, OT-30 și șapte joburi UEM așteaptă. Avansarea necesită paritatea BF16 validată, complementaritatea celor 92 de ratări, E05 real și gate-ul Coverage@K.