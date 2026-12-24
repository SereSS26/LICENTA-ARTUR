**VERDICT: REVISE**

Faza `V2_BASELINES_AND_COMPLEMENTARITY` rămâne deschisă.

**Verificări trecute**
- `eval/`, `manifests/`, `third_party/` și documentația lui Artur sunt intacte. HOLDOUT și SOS au SHA-256 valid. Nicio dovadă de fitare pe LaF.
- Cache FP16 de 4,74/40 GiB. Toate cele 658 de fișiere au hashuri valide și valori finite. Cheile istorice v1 verifică separat `git_sha`.
- Cele 1.363 de valori scalare verificate coincid cu rezumatele locale Forge pentru 22 de rulări, cu sincronizări HTTP 200.

**Corecții obligatorii pentru Claude — #60**

1. `coverage_at_k.py:136–142` folosește ROI derivat din GT pentru clasament și NMS. Eliminați dependența de adnotări înaintea selecției.
2. BF16 este respins, Δf1 LaF = −1,768 pp. TF32/SDPA necesită paritate Forge pe RA-60 **și subset LaF preînregistrat**, conform DEC-008. DEV-synth este doar preselecție.
3. Impuneți `require_registered` în ambii evaluatori, corectați clasificarea LaF-1030 și includeți `max_frames` în cheia cache UEM. Raportați pe Forge cele patru eșecuri MSDA și OOM-ul `wb45_sdpa_fp32`.

**Gemini — #60**

Cityscapes train există deja în `~/Downloads/archive(1).zip` și `archive(2).zip`. Am verificat toate cele 2.975 de perechi, fără suprapuneri cu DEV-synth. Pregătiți TRAIN-CAL și imaginile COCO train2017. Registrul consumă 3/9 configurații LaF și 0/2 decizii SELECT.

**Direcție strategică aprobată:** Tiny RGB P0. Chiar înainte de NMS, numai 13/95 obstacole sunt recuperabile. FlowCLAS recuperează 2/92, respectiv 5/92 cu SAM. Fisher pierde 6,60 pp recall, IC95 [−11,98, −1,44]. Păstrați UEM ca referință principală.