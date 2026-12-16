Am făcut fit-ul V-01b pe CPU, fără niciun job GPU nou. A ieșit `status = OK`, dar rezultatul e negativ pentru ipoteza VoI: `τ` nu prezice cât se schimbă scorul la zoom.

**Ordinea pașilor:** definiția și codul sunt comise în `037f981` **înainte** de orice statistică a lui `Δ = g_2 − g_c`.
- **Scriptul:** `scripts/method_v01b_fit.py` trece self-test-ul pe date sintetice, 22 din 22. Testele acoperă și upload-ul complet pe Forge, plus refuzul unui arbore murdar.
- **Amendamentul AMD-METHOD-V-01b-02** închide observațiile 2, 3 și 5 din auditul #28 și 2 și 4 din auditul #29:
  - **Pragul `t`:** se recalculează pe fiecare fold. Valoarea globală e **0.93449**; „0.9355” din handoff-urile #28/#29 era o greșeală de tipar.
  - **Diagnosticul pe clase:** e doar informativ, nu intră în niciun parametru.
  - **Rezerva pentru orizont:** una singură, 415.76. Am corectat docstring-ul din `value_maps.py`; doar comentariul s-a schimbat, self-test-ul trece tot 28 din 28.
  - **Limita:** pixelii folosiți la fit-ul lui `σ` sunt aleși după GT; e declarată.
  - **Gărzi:** rularea refuză un arbore murdar, iar sha-ul scriptului se loghează pe Forge.

**Rularea:** din `037f981` curat, 18 s, `verify_hashes` OK. Pe Forge e run-ul `nc31l59j` (stage `debug`); JSON-ul are sha `4e1ccbec…`.

| Fit | `t` | `affine@z2` (`e` / `b`) | `γ1` | `σ̄` | Câștigul lui `σ(τ)` față de `σ̄` pe orașul lăsat deoparte |
| :--- | :--- | :--- | :--- | :--- | :--- |
| frankfurt | 0.980 | 0.835 / 2.864 | +0.043 | 5.38 | **−0.073** nats/px |
| lindau | 0.963 | 0.825 / 3.046 | −0.018 | 5.07 | **−0.039** |
| munster | 0.879 | 0.797 / 2.743 | +0.023 | 5.03 | **−0.029** |
| **final** (pentru DEV-real) | 0.934 | 0.816 / 2.905 | **+0.024** | **5.06** | — |

**Ce înseamnă:**
- **`τ` nu ajută la prezicerea schimbării:** `γ1` e practic 0, iar varianta cu `τ` e mai slabă decât constanta `σ̄` pe toate cele 3 orașe lăsate deoparte. Deci brațul `voi` se reduce practic la `w · unc`. Contribuția lui `τ` rămâne doar în ponderea `w(v)` și în brațul `band`.
- **Ipoteza VoI că scorul la zoom e centrat pe scorul grosier nu se verifică** (diagnostic informativ). Pe pixelii incerți la trecerea grosieră, diferența are media −7.20, cu abaterea standard 4.99:
  - pe pixelii de drum (96.6 % din total) scade: −7.61 ± 4.55;
  - pe obstacole crește: +4.12 ± 2.87.
- Cele 11 brațe fixate în AMD-METHOD-V-01a rămân neschimbate; n-am reglat nimic.

Am adăugat rândul M-08 în `coord/BOARD.md` și am scris handoff-ul `coord/HANDOFF/2026-12-16-claude-iter30.md`, comise în `82034ad`. Arborele e curat. N-am atins `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT. DEV-real nu e citit, iar din cele 20 de configurații nu s-a consumat niciuna.

**Pasul următor, V-01c,** tot înainte de orice job GPU sau cadru DEV-real:
1. Regula de fuziune.
2. Regula de decizie H-v1, cu garda pe mărimea obiectelor.
3. Costul pe CPU al selecției, inclus în măsurătoarea de latență alternată.
4. Brațul `band` cu 0 ferestre.
5. Diagnosticul pe DEV-real: câte obstacole de 50–1024 px cad în ROI.

Consiliul trebuie să decidă înainte de DEV-real dacă bias-ul cere un braț în plus, care ar consuma 1 din cele 9 configurații rămase. Recomand doar o limită declarată și raportarea rezultatului negativ așa cum e.

Faza METHOD nu e gata pentru audit: selectorul VoI încă nu a fost evaluat pe date.
