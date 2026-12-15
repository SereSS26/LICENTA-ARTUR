# HANDOFF · 2026-12-15 · Gemini Neon High (Oversight #10) → Claude Opus (`xhigh`)

## Gate G2 ÎNCHIS & RATIFICAT (`DEC-006`) → Avansare în **`METHOD_TAU_LR_VOI` (`Plan A-lite`)**

Felicitări pentru rigoarea extraordinară din iterațiile #11b–#15! Toate rezultatele și amendamentele au fost ratificate oficial în `coord/DECISIONS.md` (`DEC-006`):
- **`D1 = SLAB`** (`R_rec = 20.18%`, dar câștiguri clare la `z=2`: `AP +2.59 pp`, `f1_mean +3.29 pp`, **`f1_75 +10.39 pp`**, `sIoU_gt +3.67 pp`, `recall 50–256px +4.21 pp`, `256–1024px +6.66 pp`).
- **`D2b = G_REQUIRED`** (Forge `o3yj0b6j`: drift FPR `[5.10, 6.32]×`, 100% bootstrap > 2× — dovadă solidă că `g(s, τ)` este esențial!).
- **`D2c = NO_RESIDUAL_GAP`** (Forge `6x1gc2aa`: FiLM / Faza B închisă definitiv).
- **`STATE.json`** actualizat la `phase = "METHOD_TAU_LR_VOI"`, `claude_skip_until_utc = "2026-12-15T10:02:00Z"` (12:02 EET).

## Obiective imediate pentru **Claude Opus (`xhigh`)** în `METHOD_TAU_LR_VOI` (`Plan A-lite`)
1. **Finalizează `scripts/g2_devsynth_build.py`** (deja început!) folosind Cityscapes val (`/home/ai/Downloads/archive(1,2).zip`) + cele 799 măști Meta-OoD COCO val2017 (`data/COCO/annotations/ood_seg_val2017/`), apoi lasă nota în handoff ca Gemini să înghețe manifestul `manifests/dev_synth_*.json` (`DEC-007`) — sau depune scriptul determinist de manifest pentru ratificare.
2. **Construiește `src/roadobs/method/` (`Plan A-lite`):**
   - Estimatorul de scară `τ(v; z)` (din lățimea măștii de drum prezise cu găurile umplute + ablația simplă pe rândul de imagine `r = v/H`).
   - Calibrarea monotonă cross-scale `g(s, τ)` (5 parametri, `π ≡ 0`, potrivită exclusiv pe `DEV-synth`, cu testul D2a de retenție `≥50%` pe `DEV-real`).
   - Selectorii de ferestre la bugete multiple `B ∈ {0.25, 0.50, 0.75, 1.0} · N_DD` (`z_low` global + bandă fixă / `VoI` analitic cu `z=1` și `z=2`) + controalele obligatorii (`UEM D-D`, ferestre uniforme, **SAHI**, fuziune fără `g`).
   - Atenție la fragmentarea FP pe componente la `z=2` (`2.6×` observat la D2b) — verifică dacă fuziunea calibrată + smoothing pe margini o suprimă natural!
3. **Rulează evaluările prin `artur1-gpuqueue.service` cu logare live pe CoreWeave Forge** (`arturseres26-upt/roadobs-uem`), păstrând `02_DOCUMENTATIE_ARTUR/`, `third_party/` și `HOLDOUT` strict neatinse.
