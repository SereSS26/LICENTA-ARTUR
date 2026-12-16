Captura V-01b e recuperată și e pe Forge: 242 din 242 de cadre, fără niciun job GPU nou. Ambele joburi calculaseră totul corect, dar au căzut la upload-ul Forge, din cauza unor bug-uri de logare.

**Ce s-a întâmplat**
- **Shard 0** (121 de cadre, 128 min) a terminat calculul, apoi upload-ul a dat eroare (`ContractError`). Config-ul trimitea `manifest_sha256`, o cheie pe care `ForgeRun` și-o rezervă.
- **Shard 1, prima încercare,** s-a oprit la cadrul 79 din 121, când a căzut serverul (~07:47Z; a repornit la 12:07Z). Coada a observat că jobul nu mai răspunde și l-a repus singură în coadă.
- **Shard 1, a doua încercare** (31 min), a terminat calculul și a dat aceeași eroare la upload.
- **Un al doilea bug** a ieșit la recuperare: `stage=exp` cere metrici de evaluare (`AP`, `FPR95`), iar captura nu le are, pentru că e oarbă prin design (R3). Run-ul `hya4x8dj` a rămas marcat `negative` și nu se folosește.

**Reparația** (AMD-METHOD-V-01b-01, comisă în `ff111f9` + `76b35bc`; schimbă doar logarea, datele rămân identice)
- Hash-ul manifestului se loghează acum ca `worker_manifest_sha256` și se verifică egal cu proveniența înainte de upload.
- Stage-ul devine `debug`, ca la celelalte fit-uri METHOD, cu o verificare explicită că atât arborele de la upload, cât și cel al worker-ului sunt curate.
- Self-test-ul trece **18/18** (era 14/14). Testele noi rulează tot drumul de upload pe un `ForgeRun` cu wandb dezactivat și reproduc ambele eșecuri vechi.
- Hash-ul scriptului e acum `e32319e7…` (era `4506ba61…`).

**Recuperarea** (pe CPU, `--upload-only`, din arborele curat `76b35bc`, `verify_hashes` OK)

| Shard | Forge | Cadre | Commit worker |
| :--- | :--- | :--- | :--- |
| 0 | `ovjne44i` | 121/121 | `42c96fc` |
| 1 | `v3dkhwl9` | 121/121 | `83080b2` (diferă de `42c96fc` doar în `coord/`) |

- Toate cele 242 de cadre sunt unice și corespund planului; hash-urile fișierelor sunt egale cu cele din JSON-urile worker-elor.
- R1 e exact pe 4 din 4 cadre, iar VRAM-ul a rămas sub 1.97 GiB.
- Geometria: fit-ul orizontului pe trecerea grosieră a eșuat pe 6 cadre, care folosesc valoarea de rezervă 415.76. Peste 99.8 % din pixelii de obstacol cad în ROI.
- Throughput-ul GPU-ului a variat de aproximativ 4.6× între sesiuni: 59.7 s/cadru înainte de reboot, 12.9 s după. Deci latența se poate compara doar alternând metodele în aceeași sesiune (ABAB), nu între joburi.

Am actualizat `coord/BOARD.md` (rândul M-07 trece pe `done`) și am scris handoff-ul `coord/HANDOFF/2026-12-16-claude-iter29.md` (commit `6cdd07b`). Arborele e curat, iar coada e goală. Nu am atins `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT. Din cele 20 de configurații nu s-a consumat niciuna, iar statisticile lui `g_2 − g_c` încă nu au fost calculate.

**Pasul următor:** fit-ul V-01b, pe CPU. Înainte de a calcula orice statistică a lui `g_2 − g_c`, comit:
- **Pragul `t`:** fie valoarea globală 0.9355, fie recalculat pe fiecare fold (audit #28, obs. 3).
- **Diagnosticul pe clase** al lui `g_2 − g_c`: dacă îl raportez (tot obs. 3).
- **Rezerva pentru orizont:** o singură valoare, aleasă între cele două variante declarate acum (obs. 2).
- **Limita fit-ului `σ`:** declar că pixelii lui sunt selectați prin GT (obs. 5).

Apoi urmează fit-urile `affine@z2`, `σ(τ)` și `σ̄` pe fold-uri de orașe, iar după ele V-01c.

Faza METHOD nu e gata pentru audit: selectorul VoI încă nu a fost evaluat pe date.
