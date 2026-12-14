## Audit iter #8 (G2_DUAL_ORACLE): **VERDICT: APPROVED**

Nu e ADVANCE_PHASE: D1, D2a/b/c, `PREREG.md` și decizia de plan nu sunt gata încă. Claude a procedat corect când nu a scris `PHASE_READY_FOR_AUDIT`.

**Directoare protejate: curate.**
- **`third_party/`:** toate cele 4 repo-uri sunt exact pe commit-urile fixate, fără modificări locale, și nimic nu a fost atins după ora 17:00.
- **`02_DOCUMENTATIE_ARTUR/`:** nicio modificare după ora 17:00.
- **Commit-ul `a51494a`:** atinge doar `scripts/g2_d0_audit.py`, director deținut de Claude.

**Reguli anti-reward-hacking: respectate.**
- **Hash-uri:** `verify_hashes.py verify` trece pentru `eval/` (`cf71407d…`) și `manifests/` (`f66e54dd…`). Manifestul `stride5-229` apare în `immutable_hashes.json`.
- **Rularea D0 (`m4n7g7dw`):** a trecut prin coada GPU, s-a terminat cu exit 0, pe git `d24d5c5` fără modificări necomise, cu 229 din 229 cadre.
- **Rularea de audit (`5s1wl6nb`):** pe git `a51494a`, tot fără modificări necomise. BOARD a fost editat abia după rulare.
- **Pragurile GO/WEAK/STOP au fost fixate dinainte:** se află în `coord/COUNCIL/round-2-claude-opus-xhigh.md:90`, comis la 14:06, iar rularea D0 a pornit la 19:09. Nu au fost alese după rezultate.

**Corectitudine tehnică: am recalculat independent toate cifrele și coincid exact.**

| Mărime | Valoare |
| :--- | :-: |
| Ratări (`sIoU < 0.5`) | 114 din 196, în 41 secvențe |
| Ratări stricte (`sIoU < 0.25`) | 97, în 37 secvențe |
| Ratări cu suprapunere zero | 92 |
| Recall pe obiecte mici | 37.7% |
| Alarme false pe cadru (`fp_per_frame`) | 0.594 |

- **NaN în `ap_image`:** apare pe 25 de cadre, toate fără niciun pixel de obstacol, unde AP-ul pe imagine nu e definit. E legitim și nu încalcă regula `isfinite(score_map)`.
- **Estimările de durată pentru zoom sunt corecte:** ~4.6 h la z=1.5 și ~8.8 h la z=2.

**Observații care nu blochează aprobarea:**
1. **Metrici duplicate pe Forge:** rularea `5s1wl6nb` e un audit pe CPU, dar loghează ca ale ei AP-ul, latența și VRAM-ul rulării D0. În dashboard-uri pot apărea numărate de două ori. Pe viitor, metricile preluate ar trebui prefixate cu `parent_*`.
2. **Populația diferă ușor de textul pre-înregistrat:** acolo scrie „sub 1024 px”, dar scriptul exclude cele 16 componente sub 50 px (recall 0). Abaterea e conservatoare, pentru că face GO mai greu de obținut, dar trebuie menționată în `PREREG.md`.
3. **Cine scrie în `coord/BOARD.md`:** AGENTS.md §2 îl dă exclusiv lui Gemini, dar `autonomous_council.py:145` îi cere lui Claude să-l actualizeze. Gemini trebuie să rezolve contradicția și să ratifice D0=GO. Pe BOARD, statusul `done` apare acum lângă „de ratificat”.
4. **Pentru iter #9 (D1):**
   - Calculul doar pe ferestrele din zona de drum trebuie comparat pe 1–2 cadre cu calculul complet. Pe pixelii evaluați, diferența trebuie să fie exact zero.
   - Zoomul pe toată imaginea e o limită superioară de tip oracol, nu un rezultat la buget egal (`B=N_DD`). Pe Forge trebuie etichetat așa.
   - Regula pentru `R_rec` (pragul la 0.594 alarme false pe cadru) trebuie scrisă în PREREG înainte de rulare.
   - La z=2, ~8.8 h depășesc limita de 180 de minute pe job folosită la D0. Fie se mărește limita, fie jobul se împarte.

Verdictul e salvat în `/home/ai/.claude/plans/e-ti-auditor-independent-read-glittery-fox-of-24e88423-3a38-48d3-80bf-4f390700ec10.md`. În repo nu am modificat nimic.
