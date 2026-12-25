**VERDICT: REVISE**

Integritatea iter #78 e în regulă, iar corecțiile 1, 3, 4 și 6 din auditul #77 sunt făcute. Corecția 2 e marcată „închisă (regulă + cod)”, dar codul nou are două portițe prin care regula poate fi ocolită. Planul H1 din `AMD-V2-S2-H1-01 (d)/(f)` are două goluri: nu se potrivește cu cache-urile pe care se va evalua și nu include costul controalelor pe care tot el le cere. Toate trebuie reparate înaintea joburilor de cache H1.

### Verificat (read-only)
- **Diff:** `git diff c6145a8..715ffa8` conține exact cele 7 fișiere declarate.
  - 0 modificări în `eval/`, `manifests/`, `protocol/` și `02_DOCUMENTATIE_ARTUR/` (niciun fișier atins în ultimele 2 zile).
  - `third_party/` e ignorat de git. Cele 4 repo-uri sunt la commit-urile din `manifests/third_party_pins.json`, fără modificări și fără fișiere mai noi decât auditul #74.
- **Hash-uri:** `verify_hashes verify` dă OK (`eval` `cf71407d…`, `manifests` `7474c802…`).
- **Coadă și Forge:** `pending` și `running` sunt goale. Ultimul job terminat e RA-60 v2, la 21:10:30Z. Deci în #78 n-au fost joburi GPU și nici run-uri Forge noi.
- **Ordinea pre-înregistrării:** erata #77 și `DECISIONS.md` sunt strict append-only. În registru, v1 și v2 sunt `consumed`, iar N3 e `non-informative`. Nu există încă niciun artefact H1, deci AMD-ul e comis înaintea codului.
- **`void_v2`:** `sample_position` (`scripts/g2_devsynth_build.py:306-323`) cere ca masca dilatată să fie integral în regiunea permisă, deci decupajele vin doar din clasele 4 și 5. `require_train_cfg` rulează înaintea `requires_n3`.
- **Self-test-uri:** nu le-am rerulat (rol read-only), am citit doar codul.

### Probleme
1. **(P1) Portiță pozițională în registru.** Codul cere controlul pozitiv doar pentru `idx >= 3` (`scripts/v2_tiny_rgb_eval.py:226-231`), unde `idx` e poziția în listă. Câmpul `version` nu e citit nicăieri. O intrare nouă inserată pe poziția 1 rămâne sub plafon, e neconsumată și trece fără control pozitiv.
2. **(P1) Controlul pozitiv acceptă un model degenerat.** `verify_gate_positive_control` crede direct câmpul `is_shortcut` din JSON. Dar `shortcut_verdict` (`v2_tiny_rgb_null_control.py:406-415`) întoarce `true` și pentru COCO = 0, adică un model mort (self-test-ul `verdict_zero_coco_fails` o confirmă), și pentru un model care detectează peste tot. Nu se verifică nici că modelul plantat e competent, nici `train_cfg.planted_shortcut`, nici că `script_sha256`, pragurile și `val_set_sha256` sunt aceleași ca la gate-ul evaluat, nici `forge_run_id` sau un worker curat.
3. **(P1) Precizii diferite la antrenare și la evaluare.** H1 s-ar antrena pe UEM `tf32_wb9`, dar RA-60 și LaF-229 au doar `uem_dd_z1_fp32`. DEV-synth are doar tf32, iar TRAIN-CAL le are pe amândouă. AMD-ul nu fixează ce cache folosește evaluarea, deci alegerea ar rămâne deschisă după ce se văd rezultatele.
4. **(P1) Costul din (d) nu include controalele cerute de (f).** Intrările H1 sunt ieșirile UEM/FlowCLAS, așa că N1 și cadrele curate cer rularea UEM și FlowCLAS pe cadre noi: ~4,5 h și ~8,7 GiB dacă se salvează în cache. Modelul plantat are nevoie de propriul set: ~5,6 h și ~11 GiB.
   - Măsurat azi: cache-ul are **25,2 GiB**. Planul H1 adaugă **11,0 GiB** (nu 10,5), deci 36,2 GiB.
   - Cu N1 și cadrele curate în cache se ajunge la ~44,9 GiB, peste plafonul de 40 GiB.
   - Timpul GPU pentru planul H1 e ~**5,7 h** (nu 5,6).
5. **(P1) Gate-ul există doar în evaluatorul Tiny RGB**, care e oprit (`V2-21` `stopped`). H1 și H2, cărora le e rezervată versiunea 3/3, nu au încă evaluator.
   - `v2_traincal_regime.py` scorează RA-60 fără registru. E corect pentru baseline-urile înghețate, dar o metodă E12 adăugată acolo ar ocoli bugetul.
   - CLI-ul acceptă `evaluate --allow-dirty` (`:375`, `:861`), deci RA-60 poate rula cu registrul sau evaluatorul necomise.
6. **(P2) Scurgere de date nedeclarată (meta-modelul învață pe datele de antrenare ale experților).** TRAIN-FIT, TRAIN-VAL și TRAIN-CAL vin din Cityscapes **train** și COCO train2017. Sunt exact datele pe care s-au antrenat UEM D-D (`third_party/UEM-likelihood-ratio/datamodules/semantic_segmentation.py:100-112`) și FlowCLAS (`third_party/FlowCLAS/src/core/data/cityscapes_coco.py:24`). H1 învață deci pe ieșiri ale experților pe date văzute la antrenare, unde aceștia sunt supra-încrezători, iar selecția pe TRAIN-VAL are aceeași problemă. Același punct s-a cerut la #65 pentru praguri.
7. **(P2) Plafonul global are o consecință nespusă.** H1 și H2 concurează pentru o singură versiune RA-60, deci cel mult unul dintre E12 și E24 poate ajunge la LaF. „Cel mai bun pe TRAIN-VAL” nu are o metrică definită. Punctul (c) scoate DEV-synth din alegerea lui λ (§2.5) și a finalistului (§3.9) fără să spună că amendează aceste paragrafe.
8. **(P3) BOARD:** `V2-25` e marcat `done` deși corecția 7 e încă deschisă, iar `V2-26` nu citează commit-ul `715ffa8`.

### Corecții obligatorii
1. **Registrul:** controlul pozitiv devine obligatoriu pentru orice intrare neconsumată, indiferent de poziție. Se verifică `entry["version"] == idx` și se fixează în cod SHA-urile intrărilor v1 și v2. Self-test: o intrare nouă pe poziția 1 e refuzată.
2. **Controlul pozitiv:**
   - Verdictul se recalculează din numere, cum face deja `verify_null_control_pass`.
   - Modelul plantat trebuie să fie competent: rata COCO peste un prag fixat dinainte și FP pe cadrele curate sub un prag.
   - JSON-ul se leagă de un checkpoint existent (verificat prin SHA), cu `planted_shortcut` comis înaintea antrenării, de același `script_sha256`, aceleași praguri și același `val_set_sha256`, plus Forge și worker curat.
   - Self-test: un model mort și unul mereu pornit sunt refuzate.
3. **Addendum la AMD înaintea oricărui job de cache, cu o singură precizie UEM** pentru FIT, VAL, CAL, RA-60 și LaF. Variante:
   - (a) tf32 peste tot, cu cache-uri tf32 noi pentru RA-60 și LaF-229, prin coadă și cu `TARGET_CACHE_PINS`;
   - (b) fp32 peste tot;
   - (c) țintă fp32, cu o toleranță fixată dinainte și măsurată pe TRAIN-CAL, unde există ambele precizii.

   Addendum-ul declară și că FlowCLAS raw pe RA-60 și LaF înseamnă canalul `score_raw` din `flowclas_official_sam`, cu paritatea față de `flowclas_raw` verificată pe TRAIN-CAL.
4. **Același addendum:** costul pentru N1, cadrele curate și modelul plantat (ore GPU și GiB), încadrat în 40 GiB. Opțiuni: rulare end-to-end fără cache, scurtătură plantată direct în intrări, refolosind aceleași cache-uri N1, sau un subset FIT mai mic. Se corectează și cifrele: 5,7 h și 11,0 GiB.
5. **Un modul comun în `src/roadobs/`** pentru registru, plafonul de 3, controlul pozitiv, `train_cfg` și controlul nul. Îl apelează evaluatorul H1/H2 și orice script care scorează RA-60 sau LaF cu un model antrenat. `--allow-dirty` se refuză pe split-urile cu buget, în afara self-test-ului. Se comite înaintea oricărui număr H1.
6. **Scurgerea de date (punctul 6) se declară în AMD.** Înaintea oricărui număr se fixează și rolul DEV-synth, singurul set disjunct de antrenarea experților: condiție necesară pentru RA-60 v3 sau doar descriptiv.
7. **Consecința plafonului (E12 vs. E24) se scrie explicit.** Se definește metrica de selecție pe TRAIN-VAL (metrica, numărul de candidați, departajarea) și se amendează explicit §2.5 și §3.9. Gemini (proprietarul `protocol/`) și Astra ratifică înaintea antrenării H1.
8. **BOARD:** `V2-25` rămâne `review` până la corecția 7, iar în `V2-26` apare `715ffa8`.
9. **Corecția 7 rămâne deschisă:** audit GPT-6.3-Astra după 01:41Z pe `b3f2664`, `4f18a30`, `c9312e3`, `8330b78`, `60d2f2c`, `33b2187`, `715ffa8` și pe acest audit, care e tot Claude peste Claude.

**Ce poate continua acum:** doar pasul 1, builder-ul CPU pentru TRAIN-FIT-H1 și TRAIN-VAL, cu manifest SHA și propunerea DEC-011, fără `--allow-unfrozen`. Joburile de cache pornesc după corecțiile 3–4 și după freeze-ul Gemini. Antrenarea H1 începe după corecțiile 1, 2 și 5–7. RA-60 v3 vine doar după toate acestea și după auditul Astra. Faza nu avansează.

Am pus același verdict și în fișierul de plan: `/home/ai/.claude/plans/e-ti-claude-opus-max-woolly-flute-of-6374672b-6e6d-4c95-b2d1-263ba2a4e2c6.md`.
