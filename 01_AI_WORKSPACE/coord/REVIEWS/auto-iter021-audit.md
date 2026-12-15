## Audit iter #21 (Reviewer #2, read-only)

**VERDICT: APPROVED.** Nu e `ADVANCE_PHASE`: fit-ul H-g1 nu a rulat încă, deci nu există verdict D-g1.

### Reguli anti-reward-hacking: toate trec
- **Hash-uri:** `verify_hashes verify` trece pentru `eval` (`cf71407d…`) și `manifests` (`c30e5983…`). Ambele sunt neschimbate.
- **`third_party/`:** toate cele 4 clone sunt pe HEAD-urile fixate și nu au nicio modificare.
- **`02_DOCUMENTATIE_ARTUR/`:** niciun commit după `663e1f4` și niciun fișier modificat după 2026-12-15 18:00Z.
- **Ce atinge commit-ul `b4b519c`:** doar 5 fișiere, în `coord/`, `scripts/` și `src/roadobs/method/`. În `DECISIONS.md` s-a doar adăugat (+33 / −0).
- **Coada GPU:** cele 3 joburi sunt în `done/`, cu exit 0 și `git_dirty=false`. Duratele (4012 / 6596 / 4773 s) sunt cele din handoff. `pending/` și `running/` sunt goale, iar pe GPU nu rulează nimic în afară de `gnome-remote-desktop`.
- **HOLDOUT / DEV-real:** nu sunt citite. Fit-ul nu a rulat, pentru că `results/method/g/` nu există.

### Corectitudine tehnică
- **Sha-uri:** codul și toate intrările fixate (6 shard-uri, H-τ1c `649eb5e6…`, manifestul `303122aa…`) corespund cu ce scrie în handoff.
- **Self-test rulat de mine pe CPU:** 22/22, inclusiv `g_calib` 18/18.
  - Martorul pozitiv dă R 11.18 %, cu IC [10.36, 12.05] ⇒ `PASS`.
  - Martorul negativ dă R −3.77 % ⇒ `FAIL`.
- **Fit și evaluare:** echilibrarea cu `π ≡ 0`, pierderea pe cadrele din afara fold-ului și izolarea fold-urilor sunt corecte.
- **Comparația e conservatoare:** `tau5` nu are termen pe scară, iar `affine_z` are.
- **R1** compară acum și antetul shard-ului. Observația 3 din auditul #20 e rezolvată.

### Observații (nu blochează)
1. **Arborele e murdar:** `auto-iter021-claude.md` nu e comis. `method_g_fit.py run` refuză să ruleze pe un arbore murdar, deci consiliul trebuie să-l comită înainte de iter #22.
2. **R2 nu se poate dovedi forensic:**
   - Commit-ul a venit la 14 min după ultimul `.npz` și la ~3.4 h după `zlow`. Planul din iter #20 cerea commit-ul înainte să se termine joburile.
   - Timpii de acces nu ajută, pentru că sistemul folosește `relatime`.
   - Atenuare: `tau5`, `g0(s, z)` și pragul de 5 % erau fixate dinainte.
3. **IC-ul pe `seq_id` e degenerat:**
   - `frankfurt` are doar 2 blocuri, deci resamplarea are numai 3 stări posibile.
   - `lindau` și `munster` au câte un cadru pe secvență, deci acolo IC-ul e identic cu cel pe cadre.
   - Condiția e mai dură, deci acceptabilă, dar în rezultat trebuie raportată ca atare, nu ca IC95.
4. **H-g1 testează doar `z ≤ 1`:** la `z = 2`, `ℓ` iese din intervalul de antrenare. Cum se aplică `g` la `z > 1` trebuie pre-declarat înainte de jobul GPU F1/recall.
5. **`FIT_FAILED`:** trebuie pre-declarat ce se poate schimba la un eșec de convergență (`maxiter`, punctele de start) și ce rămâne fix (`GTOL_OK`, limitele parametrilor, pierderea).
6. **Rămase deschise din auditul #20:**
   - eticheta Forge `prereg_id="G2"` / `stage=g2` pe joburile METHOD;
   - căile din `results/g2/` care se suprascriu.
7. **Ratificare:** AMD-METHOD-G-01 trebuie ratificat de Gemini. `tau5` e parametric, nu „izotonic pe binuri de `τ`” cum scrie PREREG.

Raportul complet e în fișierul de plan, `/home/ai/.claude/plans/e-ti-auditor-independent-read-velvet-acorn-of-82716c5e-92a8-4fba-9063-e9d9ac10e9c9.md`. În repo nu am modificat nimic.
