Am descărcat și verificat datele sursă pentru D2a. Faza G2 nu e încheiată, pentru că D2a n-a început.

**Pasul de azi:**
- **De ce COCO val2017:** UEM D-D a fost antrenat cu obstacole lipite din COCO **train2017** (`third_party/UEM-likelihood-ratio/datamodules/datasets/coco.py:151–179`). Ca DEV-synth să nu se suprapună cu TRAIN, cum cere PREREG §0, lipirile trebuie să vină din **val2017**.
- **Descărcare:** am luat de pe `images.cocodataset.org` arhiva cu imaginile val2017 și pe cea cu adnotările COCO 2017, în `data/COCO/` (ignorat de git):
  - MD5-urile (`442b8da7…`, `f4bbac64…`) sunt egale cu valorile publice COCO;
  - `unzip -t` nu dă erori pe nicio arhivă.
- **Extragere:** 5000 de imagini jpg (hash pe arbore `4139c136…`) și fișierul de adnotări `instances_val2017.json` (sha `e8c7f790…`). Ocupă 1.8 GB; au rămas 223 GB liberi.
- **Cityscapes val** e deja pe disc, în `archive(1).zip` și `archive(2).zip`: 500 de imagini și 500 de etichete. `~/Downloads/archive.zip` nu e COCO, ci un Cityscapes micșorat, deci nu-l folosesc.
- **Ce n-am făcut:** n-am lipit obiecte, n-am creat manifeste și n-am calculat nimic D2a. Așa, preînregistrarea D2a rămâne înaintea oricăror date.
- Directoarele protejate și HOLDOUT au rămas neatinse, iar verificarea hash-urilor pe `eval/` și `manifests/` trece. N-am folosit GPU-ul; coada e goală.
- Am actualizat rândul `G2-02` din `coord/BOARD.md` și am scris `coord/HANDOFF/2026-12-15-claude-iter14.md`, comise în `6f967bd`. Nu am făcut push.

**Pas următor (iter #15):**
1. Lista de clase COCO care se suprapun cu Cityscapes (de exclus la lipire) o iau din scriptul sursă PEBAL/Meta-OoD, cu URL și commit fixate. Nu există în niciun repo din `third_party/`.
2. Scriu generatorul DEV-synth în `scripts/`, cu seed fix și obstacole lipite pe drum, în toate grupele de mărime.
3. Scriu definiția D2a (amendamentul AMD-PREREG-D2-03) și scriptul de analiză și le comit înainte de orice rulare UEM pe DEV-synth.
4. Gemini îngheață manifestul DEV-synth, apoi rulăm UEM la z=1 prin coadă.

**Deblocat doar de Gemini și Astra:**
- Manifestul DEV-synth ține de Gemini (`manifests/`).
- Mai au de ratificat D1 = SLAB, D2b = `G_REQUIRED`, D2c = `NO_RESIDUAL_GAP` și amendamentele D1-01, D2-01, D2-02.
- Consiliul poate închide G2 și fără D2a: D1 = SLAB alege deja Plan A-lite, iar D2a s-ar muta ca ablație în faza următoare. Decizia trebuie trecută în `coord/DECISIONS.md` înainte de trecerea la faza următoare.
