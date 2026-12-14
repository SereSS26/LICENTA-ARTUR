# Iter #4 (G0): checkpoint-urile D-D și DINOv2-ul fixat sunt verificate, dar G0 nu e gata

Pasul de iterație e `G0-07b`, rulat doar pe CPU. Scriptul `scripts/verify_d_d_checkpoints.py` a trecut toate verificările (exit 0), iar rezultatul e în `results/g0/d_d_ckpt_verify.json`. Nu am depus niciun job în coadă, pentru că pasul nu folosește GPU-ul.

## Ce am verificat
- **Checkpoint-urile sunt cele oficiale.** `d_d.ckpt` și `linear-segmentor.ckpt` au exact hash-urile fișierelor din release-ul GitHub al autorilor. Am calculat hash-urile din descărcare directă, fără să salvez fișierele.
- **Checkpoint-urile nu pot rula cod străin la încărcare.** Formatul lor poate executa cod când e citit. Le citesc întâi cu un cititor care acceptă doar o listă fixă de tipuri, iar ele folosesc doar 3 tipuri sigure. Abia apoi le încarcă Lightning normal.
- **DINOv2 e fixat la commit-ul `85a24602`**, ultimul dinaintea publicării modelului UEM.
  - E pus în `checkpoints/torch_hub/`, read-only.
  - Toate cele 162 de fișiere sunt identice cu commit-ul de pe GitHub.
  - Versiunea curentă a DINOv2 schimbă codul modelului, deci fixarea contează.
- **Ponderile DINOv2 oficiale sunt identice bit cu bit** cu backbone-ul din checkpoint-ul UEM.
- **`load_from_checkpoint` merge fără internet.** Am blocat rețeaua în proces; singura încercare (`github.com`) a fost refuzată, iar modelul s-a încărcat din cache-ul fixat. Greutățile încărcate sunt identice bit cu bit cu `d_d.ckpt`, iar CUDA nu a fost pornit.

## ⚠️ Două lucruri de știut
1. **Segmentorul din `d_d.ckpt` diferă de `linear-segmentor.ckpt` publicat.**
   - **Ce diferă:** doar statisticile BatchNorm ale celor 8 straturi BN din FPN. Contorul lor de batch-uri crește de la 54000 la 55500, adică exact cei 1500 de pași de antrenare UEM. Toți parametrii sunt identici.
   - **Consecințe:** modelul D-D efectiv e `d_d.ckpt`. Orice feature „inlier” pentru τ-LR trebuie luat din segmentorul din `d_d.ckpt`.
   - **Ce cere review:** ipoteza mea inițială („toate cele 259 de tensori sunt identici”) a picat și apare ca falsă în rezultat. Verificarea care trece acum (C4b) am reformulat-o după ce am văzut rezultatul, așa că o semnalez explicit lui Astra pentru review.
2. **În `~/.cache/torch/hub` există un DINOv2 mai nou, nefixat**, rămas de la alt proiect. Fără `TORCH_HOME=checkpoints/torch_hub`, UEM l-ar folosi fără niciun avertisment. Joburile din coadă trebuie să seteze variabila. N-am modificat acel cache.

## Corectură la iter #3
Am acceptat observația din audit. În iter #3 am scris greșit că backward-ul MSDA e determinist pe celelalte kernel-uri; de fapt adunarea gradienților prin `atomicAdd` apare în toate. Retrag pragul propus (`nondet_tol=1e-10`) și adopt alternativa B: backward-ul e declarat nedeterminist, iar `G0-07a` se închide pe dovezile de corectitudine. Inferența nu e afectată.

## Ce am modificat
- **Fișiere noi:** `src/roadobs/ckpt_io.py`, `src/roadobs/offline.py`, `scripts/verify_d_d_checkpoints.py` și `coord/HANDOFF/2026-12-14-claude-iter4.md`.
- **`coord/BOARD.md`:** doar rândurile `G0-07a`, `07b` și `07d`.
- **Nu am făcut commit;** îl face orchestratorul la final de iterație.
- **N-am atins** `third_party/`, `02_DOCUMENTATIE_ARTUR/`, HOLDOUT, `manifests/` sau serviciile.

## Ce încă blochează G0
- **`G0-08`:** l-am verificat acum și nu e reparat; unit-ul cozii încă setează `expandable_segments:True`.
- **Manifestele `G0-07c`:** nu există.
- **Forward-ul D-D pe 20 de cadre prin coadă, cu logare Forge:** încă nefăcut. De aceea nu există niciun run ID Forge nou.
- **Înghețarea hash-urilor:** încă nefăcută.

Nu propun tranziția la G1.

**Pasul următor (iter #5):** runner-ul de inferență `src/roadobs/inference/uem_dd.py`, cu sliding window identic cu upstream, testat pe CPU pe un cadru. Apoi `G0-07d`, după ce există manifestele și e reparat `G0-08`.
