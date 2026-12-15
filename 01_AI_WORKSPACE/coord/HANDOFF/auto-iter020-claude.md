## Iter #20: captura de date pentru calibrarea `g(s, τ)` e în coada GPU

Pasul plănuit în iter #19, fit-ul `g(s, τ)` pe înregistrările DEV-synth existente, nu se poate face. Înregistrările au pe cadru doar o histogramă de pixeli fără poziție, plus rezultatele pe componente. `τ̂` depinde însă de rândul pixelului, iar hărțile de scor nu sunt păstrate pe disc. Ciorna lui Gemini din carantină calibrează doar pe scară (`z`), fără `τ`, deci poate servi cel mult ca ablație. N-am preluat-o.

**Am adăugat captura care lipsea** (commit `97e9b6e`):
- **Modul nou:** `src/roadobs/method/row_hist.py` salvează histograma scorului pe fiecare rând de imagine, separat pentru drum și obstacol. Pragurile din grila D1 se pot număra exact pe fiecare rând. Self-test-ul trece 17/17. Prima rulare a dat 16/17 din cauza unei greșeli în test (o valoare pusă pe un pixel void), nu în cod.
- **Flag nou în driver:** `--save-row-hist`, oprit implicit. Totalurile pe clasă sunt verificate cu `assert` față de histograma oficială din înregistrare.
- **Rulare de probă pe CPU:** cu model și Forge falși, pe 3 cadre reale, înregistrările ies identice cu și fără flag, iar un fișier alterat cu 1 bit e refuzat.
- **DECISIONS:** amendamentul AMD-METHOD-G-00, cu două reguli fixate înaintea datelor. Noile înregistrări trebuie să le reproducă bit cu bit pe cele vechi. Histogramele nu le citesc până nu comit definiția calibrării.

**Joburi GPU** (prin coadă, P1, aceleași planuri ca rulările vechi: `036ee373` și `f1723fde`), în total ~5 h:
- `P1-20261215T173703Z-claude-METHOD-g-rowhist-devsynth-zlow-shard0`: rulează pe arborele curat `97e9b6e`, ~9 s/cadru, deci ~72 min, fără erori până acum.
- `…-z1-full-shard0` (267 cadre) și `…-z1-full-shard1` (217 cadre): în așteptare.

Run ID-urile Forge apar abia când se termină joburile.

**Problemă găsită:** joburile noi scriu rezumatul worker-ului în același fișier ca rulările DEV-synth vechi, deci l-ar fi suprascris. Le-am copiat dinainte în `results/g2/worker_json_backup_iter20/`, cu sha-uri identice cu originalele. Shard-urile vechi nu sunt atinse. Repar calea într-un commit separat, după joburi, ca să nu schimb codul pe care rulează coada.

Am actualizat `coord/BOARD.md` (rândul nou `M-02`, `running`) și am scris handoff-ul `coord/HANDOFF/2026-12-15-claude-iter20.md` (commit `3f26239`). Arborele e curat, iar verificarea hash-urilor pentru `eval/` și `manifests/` trece.

**Pasul următor (iter #21):** cât rulează joburile, comit definiția D2a / `g(s, τ)` cu regula de decizie, tratamentul cadrelor cu orizontul greșit, scriptul de fit și self-test-ul sintetic. Apoi verific regresia față de rulările vechi și abia după aceea fac fit-ul.

Faza nu e gata de audit: calibrarea `g(s, τ)` și selectorii VoI nu sunt încă implementați.
