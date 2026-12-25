#!/usr/bin/env python3
"""24/7 Guarded Autonomous Tri-Agent Council Orchestrator.

Coordinates Claude Opus (xhigh) and GPT-6.3-Astra (xhigh) continuously inside
01_AI_WORKSPACE, paired with the single-GPU queue runner (gpu_queue_runner.py)
and Antigravity/Gemini Neon Extra High periodic oversight.

Automatic 3-Agent Token/Quota Failover:
- Primary Builder: Claude Opus (xhigh) | Primary Reviewer: GPT-6.3-Astra (xhigh).
- If GPT-6.3-Astra hits token/quota limits -> Claude Opus takes over Read-Only Audit.
- If Claude Opus hits token/quota/auth limits -> GPT-6.3-Astra (xhigh) automatically
  takes over the Builder role (--sandbox workspace-write) without stalling or tripping
  the circuit breaker.
- If BOTH CLI agents are simultaneously rate-limited -> daemon waits cleanly without
  burning iterations while Gemini Neon Extra High's hourly oversight continues work.

Safety & Quota Guarantees:
- Single instance enforced via fcntl.flock('coord/.council.lock').
- Never starts a new LLM cycle while GPU jobs are pending/running.
- Enforces cooldown between cycles and backoff on unexpected errors.
- Circuit-breaker pauses after 4 consecutive real failures (never on quota cooldowns).
- Strictly forbids touching 02_DOCUMENTATIE_ARTUR/, third_party/, HOLDOUT, or SOS.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path("/home/ai/Desktop/Artur1")
WS = ROOT / "01_AI_WORKSPACE"
COORD = WS / "coord"
QUEUE = WS / "queue"
STATE_PATH = COORD / "STATE.json"
LOG_PATH = COORD / "AUTONOMOUS_LOG.md"
LOCK_PATH = COORD / ".council.lock"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_log(entry: str) -> None:
    COORD.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        LOG_PATH.write_text("# AUTONOMOUS_LOG.md — Jurnal 24/7 al Consiliului de Agenți\n\n")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"### [{utc_now()}]\n{entry.strip()}\n\n")


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def gpu_queue_busy() -> tuple[bool, int, int]:
    pending = len(list((QUEUE / "pending").glob("*.yaml"))) if (QUEUE / "pending").exists() else 0
    running = len(list((QUEUE / "running").glob("*.yaml"))) if (QUEUE / "running").exists() else 0
    return (pending + running) > 0, pending, running


def safe_git_sync(message: str) -> str:
    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:{os.environ.get('PATH', '')}", "GIT_TERMINAL_PROMPT": "0"}
    # Only stage 01_AI_WORKSPACE and 03_PLANIFICARE_SI_SARCINI_ARTUR (never touch 02_DOCUMENTATIE_ARTUR)
    status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "01_AI_WORKSPACE"],
        capture_output=True, text=True, env=env,
    ).stdout.strip()
    if not status:
        return "no_changes"
    subprocess.run(["git", "-C", str(ROOT), "add", "01_AI_WORKSPACE"], env=env, check=False)
    res = subprocess.run(
        ["git", "-C", str(ROOT), "commit", "-m", message],
        capture_output=True, text=True, env=env,
    )
    if res.returncode != 0:
        return f"commit_skipped: {res.stderr.strip()[:120]}"
    push = subprocess.run(
        ["git", "-C", str(ROOT), "push", "origin", "main"],
        capture_output=True, text=True, env=env,
    )
    push_msg = "pushed" if push.returncode == 0 else "push_pending_auth"
    return f"committed ({push_msg})"


def phase_objective(phase: str) -> str:
    objectives = {
        "G0_ASSETS_AND_ENV": (
            "FAZA G0 (Mediu UEM + Date + Freeze): "
            "1) Instalează dependențele UEM lipsă în .venv (lightning, torchmetrics, easydict, albumentations, fvcore, yacs, matplotlib) "
            "și rezolvă compilarea/importul MSDeformAttn pentru H200-17C SM 9.0. "
            "2) Verifică checkpoint-urile din checkpoints/d_d/ (d_d.ckpt, linear-segmentor.ckpt) și datele din data/ (dezarhivează SMIYC, descarcă Road Anomaly clasic 60 img de la EPFL CVLab dacă lipsește). "
            "3) Construiește manifestele JSON SHA-256 în manifests/ (cu seq_id explicit) și testează un forward pass UEM D-D prin queue/pending/ (gpu_queue_runner.py) pe 20 de cadre cu logare în CoreWeave Forge (arturseres26-upt/roadobs-uem). "
            "Când toate condițiile G0 sunt verzi, propune tranziția la G1_REPRO_UEM în coord/HANDOFF/."
        ),
        "G1_REPRO_UEM": (
            "FAZA G1 (Reproducere UEM D-D pe Road Anomaly clasic): "
            "Rulează evaluarea completă UEM D-D în FP32 (batch 1) pe Road Anomaly clasic (60 imagini) prin coada GPU, "
            "loghează în CoreWeave Forge și verifică paritatea cu 90.94 AP / 8.03 FPR95 (±0.50 pp). "
            "Verifică paritatea harness-ului nostru în src/roadobs/inference/ vs repo oficial (max|Δscore| <= 1e-3), măsoară p50/p95 + VRAM (<=13.5 GiB). "
            "Dacă UEM eșuează iremediabil după investigație, comută la fallback RbA."
        ),
        "G2_DUAL_ORACLE": (
            "FAZA G2 (Dual-Oracle Diagnostic pe DEV): "
            "Rulează diagnosticele D0 (audit ratări <1024 px), D1 (Oracle-Resolution zoom z in {1.5, 2} la B=N_DD) "
            "și D2a/b/c (Oracle-Scale-Shift & drift FPR între scări) pe DEV. Loghează toate rezultatele în Forge și pregătește PREREG.md + decizia Plan A/A'/A-lite/C/D."
        ),
        "METHOD_TAU_LR_VOI": (
            "FAZA METODĂ (τ-LR + VoI peste UEM înghețat): "
            "Implementează și iterează curat o singură ipoteză per commit în src/roadobs/method/ (estimare τ din masca de drum cu găurile umplute, "
            "calibrare monotonă g(s,τ) cu π≡0, selector VoI analitic vs regresor utilitate marginală), comparat cu SAHI, ferestre uniforme și bandă fixă la buget B=N_DD."
        ),
        "ABLATIONS_AND_FLOWCLAS": (
            "FAZA ABLAȚII & VALIDARE 2026 (FlowCLAS): "
            "Rulează ablațiile complete pe DEV/SELECT, profilează ABAB p50/p95 + VRAM, verifică transferul plug-and-play peste FlowCLAS (WACV 2026), "
            "și pregătește pachetul de înghețare înainte de evaluarea HOLDOUT de către Artur."
        ),
        "FINAL_FREEZE": (
            "FAZA FINAL_FREEZE: Cod înghețat. Generează tabelele LaTeX și graficele în results/ direct din CoreWeave Forge (Weights & Biases) și așteaptă rularea HOLDOUT de către Artur."
        ),
        "V2_BASELINES_AND_COMPLEMENTARITY": (
            "FAZA V2-S1 (Plan V2 Multi-Articol SOTA · DEC-008 + protocol/PREREG_V2.md): "
            "1) Reproducere FlowCLAS (WACV 2026) F-raw și F-official (+SAM 2.1) folosind .venv-flowclas și checkpoints/flowclas/ (3.10 GiB deja pe disc). "
            "2) Cache FP16 comprimat pe disc (cache/score_maps/, DEC-008, cap 40 GiB, SHA-keyed, NICIODATĂ pe HOLDOUT/SOS) + mod GPU rapid UEM (BF16/batch ferestre cu test paritate |ΔAP|<=0.1pp). "
            "3) DIAG-V2-01: complementaritate UEM vs FlowCLAS (câte din cele 92 ratări UEM prinde FlowCLAS), baseline Fisher 0-parametri cu normalizare transductivă q_m(v), și Gate Coverage@K SAM 2.1 pe 50-256 px (până la 31 Dec). "
            "Guvernanță pe 3 niveluri (EXPLORE/CONFIRM/FINAL): lucrează în loturi de experimente rapide pe GPU, fără micro-amendamente per commit."
        ),
        "V2_FUSION_AND_META_SCORER": (
            "FAZA V2-S2/S3 (Plan V2 · PREREG_V2.md): "
            "Antrenează și evaluează pe GPU (strict pe TRAIN: Cityscapes train + COCO cu blending realist 50-256 px, ZERO fitare pe LaF!): "
            "1) Nivel 1: Pixel Gating CNN (<50k params) cu intrări transductive q_m(v), dezacord |q_U-q_F| și canale interne UEM (E06-E12). "
            "2) Nivel 2: Propuneri SAM 2.1 multi-sursă (K in {16,32,64}) + Tiny RGB Detector (dacă Gate Coverage@K a cerut promovarea în P0). "
            "3) Nivel 3 (H2): SAM 2.1 Mask-Utility Meta-Scorer MLP (p+, p0, p-) cu geometrie H-τ1c și corecție reziduală continuă (E13-E24), cu kill-gate strict față de Fisher (0 parametri)."
        ),
        "V2_ABLATIONS_AND_EFFICIENCY": (
            "FAZA V2-S4/S5 (Plan V2 · PREREG_V2.md): "
            "1) P1 condiționat: RbA Swin-L (time-box max 2 zile), varianta Efficient/distilare (E29-E32). "
            "2) Evaluarea celor 9 configurații CONFIRM pe LaF-229 + robustețe LaF-1030 + SELECT (OT-val/AT-val) + profilare ABAB end-to-end (fără cache). "
            "3) Înghețare completă cod/ponderi/praguri până pe 31 Ianuarie 2027."
        ),
        "V2_FINAL_FREEZE": (
            "FAZA V2_FINAL_FREEZE (1-14 Feb 2027): Cod și praguri înghețate. Pregătește evaluarea FINAL pereche pe HOLDOUT + SOS (decriptate de Artur) și exportă tabelele/graficele finale din Forge."
        ),
    }
    return objectives.get(phase, objectives["V2_BASELINES_AND_COMPLEMENTARITY"])


def run_claude_step(state: dict) -> tuple[bool, str]:
    skip_until = state.get("claude_skip_until_utc")
    if skip_until and utc_now() < skip_until:
        return False, f"CLAUDE_COOLDOWN: waiting until {skip_until}"

    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:/usr/local/cuda-13.2/bin:{os.environ.get('PATH', '')}"}
    phase = state["phase"]
    it = state["iteration"]
    out_file = COORD / "HANDOFF" / f"auto-iter{it:03d}-claude.md"
    prompt = (
        f"Ești Claude Opus Extra High în consiliul autonom 24/7 (iter #{it}, faza {phase}).\n"
        f"Citește AGENTS.md, coord/STATE.json, coord/BOARD.md, ultimele handoff-uri din coord/HANDOFF/ "
        f"și OBLIGATORIU ultimul review/directivă al Creierului Central (GPT-6.3-Astra Ultra din coord/REVIEWS/auto-iter*-gpt-astra.md sau fallback Claude Opus Max din auto-iter*-audit.md — rezolvă mai întâi toate corecțiile cerute!).\n"
        f"OBIECTIV CURENT: {phase_objective(phase)}\n\n"
        "REGULI STRICTE:\n"
        "- NU modifica NICIODATĂ 02_DOCUMENTATIE_ARTUR/ sau third_party/ și NU accesa HOLDOUT sau SOS.\n"
        "- Respectă DEC-008 și protocol/PREREG_V2.md: guvernanță pe 3 niveluri (EXPLORE pe TRAIN/DEV-synth fără micro-birocrație; CONFIRM pe LaF-229/SELECT max 9 configurații; ZERO fitare pe LaF!).\n"
        "- Pentru orice rulare GPU, depune jobul prin `scripts/gpu_queue_runner.py submit` (NU rula direct pe GPU în afara cozii!) și lasă arborele git curat înainte de submit.\n"
        "- Actualizează coord/BOARD.md cu progresul real și scrie un rezumat concis cu run IDs Forge / metrici / pasul următor.\n"
        "- Dacă toate criteriile fazei curente sunt îndeplinite și verificate, scrie tokenul `PHASE_READY_FOR_AUDIT` singur pe ULTIMA linie nevidă (altfel nu-l menționa deloc; doar ultima linie contează)."
    )
    cmd = [
        "claude", "-p",
        "--model", "opus",
        "--effort", "xhigh",
        "--permission-mode", "acceptEdits",
        "--allowedTools", "Read,Write,Edit,Glob,Grep,Bash",
        "--output-format", "text",
        prompt,
    ]
    try:
        res = subprocess.run(cmd, cwd=str(WS), env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return False, "Claude Opus timed out after 30 min."
    combined = (res.stderr or "") + (res.stdout or "")
    low = combined.lower()
    failed_or_short = res.returncode != 0 or len((res.stdout or "").strip()) < 400
    if failed_or_short and any(k in low for k in ("5-hour limit", "weekly limit", "usage limit", "rate limit", "hit your limit", "overloaded", "credit balance")):
        hrs = 12 if "weekly limit" in low else 2
        skip_dt = (datetime.now(timezone.utc) + timedelta(hours=hrs)).strftime("%Y-%m-%dT%H:%M:%SZ")
        state["claude_skip_until_utc"] = skip_dt
        save_state(state)
        # Do NOT write out_file (would dirty the git tree and block P1 GPU jobs!)
        return False, f"CLAUDE_COOLDOWN: paused until {skip_dt} ({combined.strip()[-180:]})"
    if failed_or_short and any(k in low for k in ("not logged in", "auth login", "token expired", "invalid api key", "authentication_error")):
        skip_dt = (datetime.now(timezone.utc) + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        state["claude_skip_until_utc"] = skip_dt
        save_state(state)
        return False, f"CLAUDE_COOLDOWN: auth required, paused until {skip_dt} ({combined.strip()[-180:]})"
    dst = write_agent_stdout(out_file, res.stdout or res.stderr)
    if res.returncode != 0:
        return False, f"Claude exit={res.returncode}: {combined[-400:]}"
    return True, f"Claude iter {it} OK -> {dst.name} ({len(res.stdout)} chars)"


def write_agent_stdout(handoff: Path, text: str) -> Path:
    """Audit #64 (P2): never overwrite a handoff the agent wrote itself (it carries queue job ids, worker SHAs and
    timeouts; iter #64's committed handoff was replaced by the shorter CLI stdout). If the agent wrote ``handoff``,
    the stdout goes to the sibling ``<stem>.stdout.md``; otherwise it becomes the handoff (previous behaviour)."""
    dst = handoff.with_name(handoff.stem + ".stdout.md") if handoff.exists() else handoff
    dst.write_text(text, encoding="utf-8")
    return dst


PHASE_READY_TOKEN = "PHASE_READY_FOR_AUDIT"
VERDICT_RE = re.compile(r"^\**VERDICT: (APPROVED|REVISE|ADVANCE_PHASE)\**$")


def phase_ready_signalled(text: str) -> bool:
    """Audit #66 (P1): the token counts only when the LAST non-empty line is exactly the token. Substring search
    counted negated/quoted mentions ("so I'm not writing `PHASE_READY_FOR_AUDIT`") as a positive signal."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(lines) and lines[-1] == PHASE_READY_TOKEN


def parse_verdict(text: str) -> str | None:
    """Audit #66 (P1): the verdict is the FIRST line that is entirely ``VERDICT: X`` (optionally bold), outside
    fenced code blocks; quoted (``> ...``), indented, inline or negated mentions never match."""
    in_fence = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = VERDICT_RE.match(line)
        if m:
            return m.group(1)
    return None


def handoff_paths(builder_handoff: str) -> list[Path]:
    """The agent-written handoff plus its CLI stdout sibling."""
    p = COORD / "HANDOFF" / builder_handoff
    return [q for q in (p, p.with_name(p.stem + ".stdout.md")) if q.exists()]


def handoff_phase_ready(builder_handoff: str) -> bool:
    """PHASE_READY_FOR_AUDIT on the last non-empty line of either file (each file judged on its own)."""
    return any(phase_ready_signalled(q.read_text(encoding="utf-8")) for q in handoff_paths(builder_handoff))


def _self_test() -> int:
    """Negated / quoted / inline / fenced mentions must never trigger a phase signal (audit #66 corr. 1)."""
    T = PHASE_READY_TOKEN
    ready_cases = {
        "exact_last_line": (f"rezumat\n\n{T}\n", True),
        "exact_last_line_trailing_ws": (f"rezumat\n{T}   \n\n  \n", True),
        "negated_en": (f"so I'm not writing `{T}`\n", False),
        "negated_ro_last": (f"x\nNu scriu {T}: (b) lipsește.\n", False),
        "backticked_last": (f"x\n`{T}`\n", False),
        "quoted_last": (f"x\n> {T}\n", False),
        "token_mid_then_text": (f"{T}\nmai e de lucru\n", False),
        "token_with_suffix": (f"x\n{T}_NOT\n", False),
        "empty": ("", False),
    }
    V = "VERDICT"
    verdict_cases = {
        "bold_first": (f"**{V}: REVISE**\n\ntext", "REVISE"),
        "plain_advance": (f"{V}: ADVANCE_PHASE\n", "ADVANCE_PHASE"),
        "first_match_wins": (f"**{V}: REVISE**\nlater: \n**{V}: ADVANCE_PHASE**\n", "REVISE"),
        "negated_inline": (f"Nu dau {V}: ADVANCE_PHASE încă.\n**{V}: REVISE**\n", "REVISE"),
        "inline_mention_only": (f"Răspunde cu {V}: APPROVED / REVISE / ADVANCE_PHASE.\n", None),
        "quoted_block": (f"> **{V}: ADVANCE_PHASE**\n**{V}: REVISE**\n", "REVISE"),
        "backticked": (f"`{V}: ADVANCE_PHASE`\n", None),
        "fenced_code": (f"```\n**{V}: ADVANCE_PHASE**\n```\n**{V}: APPROVED**\n", "APPROVED"),
        "indented": (f"    **{V}: ADVANCE_PHASE**\n", None),
        "with_suffix": (f"**{V}: ADVANCE_PHASE** (nu)\n", None),
        "unknown_verdict": (f"**{V}: MAYBE**\n", None),
    }
    ok = {f"ready/{k}": phase_ready_signalled(t) is exp for k, (t, exp) in ready_cases.items()}
    ok.update({f"verdict/{k}": parse_verdict(t) == exp for k, (t, exp) in verdict_cases.items()})
    # the iter #66 stdout that tripped the substring check, if still on disk
    p66 = COORD / "HANDOFF" / "auto-iter066-claude.md"
    if p66.exists():
        txt = p66.read_text(encoding="utf-8")
        ok["real/iter066_stdout_negated"] = (T in txt) and not phase_ready_signalled(txt)
    for name in ("auto-iter066-audit.md", "auto-iter065-audit.md"):
        rp = COORD / "REVIEWS" / name
        if rp.exists():
            ok[f"real/{name}_is_revise"] = parse_verdict(rp.read_text(encoding="utf-8")) == "REVISE"
    good = all(ok.values())
    print(json.dumps({"council_token_self_test": "PASS" if good else "FAIL", "n_checks": len(ok),
                      "failed": [k for k, v in ok.items() if not v]}, indent=2))
    return 0 if good else 1


def run_codex_builder_step(state: dict, reason: str) -> tuple[bool, str]:
    """Failover Builder using GPT-6.3-Astra (xhigh) whenever Claude Opus is out of tokens/cooldown."""
    skip_until = state.get("codex_skip_until_utc")
    if skip_until and utc_now() < skip_until:
        return False, f"CODEX_COOLDOWN: waiting until {skip_until}"

    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:/usr/local/cuda-13.2/bin:{os.environ.get('PATH', '')}"}
    phase = state["phase"]
    it = state["iteration"]
    out_file = COORD / "HANDOFF" / f"auto-iter{it:03d}-gpt-astra-builder.md"
    prompt = (
        f"Ești GPT-6.3-Astra (Failover Builder) în consiliul autonom 24/7 (iter #{it}, faza {phase}; motiv preluare: {reason}).\n"
        f"Citește AGENTS.md, coord/STATE.json, coord/BOARD.md și ultimele handoff-uri din coord/HANDOFF/.\n"
        f"OBIECTIV CURENT: {phase_objective(phase)}\n\n"
        "REGULI STRICTE:\n"
        "- NU modifica NICIODATĂ 02_DOCUMENTATIE_ARTUR/ sau third_party/ și NU accesa HOLDOUT sau SOS.\n"
        "- Respectă DEC-008 și protocol/PREREG_V2.md: guvernanță pe 3 niveluri (EXPLORE pe TRAIN/DEV-synth fără micro-birocrație; CONFIRM pe LaF-229/SELECT max 9 configurații; ZERO fitare pe LaF!).\n"
        "- Pentru orice rulare GPU, depune jobul prin `scripts/gpu_queue_runner.py submit` (NU rula direct pe GPU în afara cozii!) și lasă arborele git curat înainte de submit.\n"
        "- Actualizează coord/BOARD.md cu progresul real și scrie un rezumat concis cu run IDs Forge / metrici / pasul următor.\n"
        "- Dacă toate criteriile fazei curente sunt îndeplinite și verificate, scrie tokenul `PHASE_READY_FOR_AUDIT` singur pe ULTIMA linie nevidă (altfel nu-l menționa deloc; doar ultima linie contează)."
    )
    cmd = [
        "codex", "exec",
        "-m", "gpt-6.3-astra",
        "-c", 'model_reasoning_effort="xhigh"',
        "--sandbox", "workspace-write",
        "--skip-git-repo-check",
        "--ephemeral",
        "-o", str(out_file),
        prompt,
    ]
    try:
        res = subprocess.run(cmd, cwd=str(WS), env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return False, "GPT-6.3-Astra builder timed out after 30 min."
    combined = (res.stderr or "") + (res.stdout or "")
    low = combined.lower()
    failed_or_empty = res.returncode != 0 or not out_file.exists() or out_file.stat().st_size == 0
    if failed_or_empty and any(k in low for k in ("usage limit", "rate limit", "weekly limit", "insufficient_quota", "quota", "hit your limit")):
        if out_file.exists():
            out_file.unlink(missing_ok=True)
        skip_dt = (datetime.now(timezone.utc) + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
        state["codex_skip_until_utc"] = skip_dt
        save_state(state)
        return False, f"CODEX_COOLDOWN: paused until {skip_dt} ({combined.strip()[-180:]})"
    if res.returncode != 0 or not out_file.exists():
        if out_file.exists() and out_file.stat().st_size == 0:
            out_file.unlink(missing_ok=True)
        return False, f"GPT-6.3-Astra builder exit={res.returncode}: {combined[-400:]}"
    txt = out_file.read_text(encoding="utf-8")
    return True, f"GPT-6.3-Astra builder iter {it} OK -> {out_file.name} ({len(txt)} chars)"


def run_codex_audit(state: dict, builder_handoff: str | None = None) -> tuple[bool, str]:
    # Respect Codex quota cooldown if previously rate-limited
    skip_until = state.get("codex_skip_until_utc")
    if skip_until and utc_now() < skip_until:
        return run_claude_readonly_audit(state, reason=f"Codex quota cooldown until {skip_until}", builder_handoff=builder_handoff)

    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:{os.environ.get('PATH', '')}"}
    phase = state["phase"]
    it = state["iteration"]
    handoff_name = builder_handoff or f"auto-iter{it:03d}-claude.md"
    out_file = COORD / "REVIEWS" / f"auto-iter{it:03d}-gpt-astra.md"
    prompt = (
        f"Ești GPT-6.3-Astra Ultra — CREIERUL CENTRAL și VALIDATORUL ȘEF al proiectului în consiliul autonom 24/7 (iter #{it}, faza {phase}).\n"
        f"Validezi riguros tot ce au lucrat Claude Opus Extra High și Gemini Neon Extra High: inspectează ultimele commit-uri git, "
        f"coord/BOARD.md, coord/HANDOFF/{handoff_name} (+ stdout-ul CLI în `.stdout.md` alăturat, dacă există), handoff-urile recente Gemini și rezultatele din results/v2/, queue/done sau queue/failed.\n"
        "Verifică conform DEC-008 și protocol/PREREG_V2.md (guvernanță pe 3 niveluri, fără micro-birocrație pe EXPLORE):\n"
        "1) Respectarea regulilor anti-reward-hacking: eval/ și manifests/ înghețate, zero fitare pe LaF, izolarea HOLDOUT & SOS, zero modificări în third_party/ și 02_DOCUMENTATIE_ARTUR/.\n"
        "2) Corectitudinea tehnică a codului, a cache-ului FP16 (cheie SHA, <40 GiB) și a cifrelor logate în CoreWeave Forge.\n"
        "3) Direcția strategică SOTA: aprobă sau impune corecții obligatorii clare pentru Claude Opus și Gemini Neon în iterația următoare, și decide dacă faza curentă poate avansa.\n"
        "NU modifica codul metodei și NU atinge 02_DOCUMENTATIE_ARTUR/. Răspunde concis în română; verdictul e PRIMA linie de forma `**VERDICT: APPROVED|REVISE|ADVANCE_PHASE**` (singură pe linie)."
    )
    res = None
    effort_used = "ultra"
    for effort, t_sec in (("ultra", 2400), ("xhigh", 1200)):
        effort_used = effort
        cmd = [
            "codex", "exec",
            "-m", "gpt-6.3-astra",
            "-c", f'model_reasoning_effort="{effort}"',
            "--sandbox", "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "-o", str(out_file),
            prompt,
        ]
        try:
            res = subprocess.run(cmd, cwd=str(WS), env=env, capture_output=True, text=True, timeout=t_sec)
            break
        except subprocess.TimeoutExpired:
            if effort == "xhigh":
                return False, "GPT-6.3-Astra Ultra/xhigh timed out."
    assert res is not None
    err_txt = (res.stderr or "") + (res.stdout or "")
    low_err = err_txt.lower()
    failed_or_empty = res.returncode != 0 or not out_file.exists() or out_file.stat().st_size == 0
    if failed_or_empty and any(k in low_err for k in ("usage limit", "rate limit", "weekly limit", "insufficient_quota", "quota", "hit your limit")):
        if out_file.exists():
            out_file.unlink(missing_ok=True)
        skip_dt = (datetime.now(timezone.utc) + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
        state["codex_skip_until_utc"] = skip_dt
        save_state(state)
        return run_claude_readonly_audit(state, reason=f"Codex hit usage limit (paused until {skip_dt})", builder_handoff=handoff_name)
    if failed_or_empty:
        return False, f"Codex ({effort_used}) exit={res.returncode}: {err_txt[-400:]}"
    txt = out_file.read_text(encoding="utf-8")
    return True, f"GPT-6.3-Astra ({effort_used}) Central Brain validation iter {it} OK -> {out_file.name} ({len(txt)} chars)"


def run_claude_readonly_audit(state: dict, reason: str, builder_handoff: str | None = None) -> tuple[bool, str]:
    skip_until = state.get("claude_skip_until_utc")
    if skip_until and utc_now() < skip_until:
        return False, f"AUDIT_COOLDOWN: Claude in cooldown until {skip_until}"
    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:{os.environ.get('PATH', '')}"}
    phase = state["phase"]
    it = state["iteration"]
    handoff_name = builder_handoff or f"auto-iter{it:03d}-claude.md"
    out_file = COORD / "REVIEWS" / f"auto-iter{it:03d}-audit.md"
    prompt = (
        f"Ești Claude Opus Max (Fallback Creier Central & Validator Independent Read-Only, sesiune separată) în consiliul autonom (iter #{it}, faza {phase}; motiv preluare: {reason}).\n"
        f"Citește coord/BOARD.md, coord/HANDOFF/{handoff_name} (+ stdout-ul CLI în `.stdout.md` alăturat, dacă există) și handoff-urile recente, verifică strict regulile anti-reward-hacking, "
        "lipsa modificărilor în third_party/ și 02_DOCUMENTATIE_ARTUR/, corectitudinea tehnică/Forge și dă corecțiile obligatorii pentru pasul următor. "
        "Răspunde concis în română; verdictul e PRIMA linie de forma `**VERDICT: APPROVED|REVISE|ADVANCE_PHASE**` (singură pe linie)."
    )
    cmd = [
        "claude", "-p",
        "--model", "opus",
        "--effort", "max",
        "--permission-mode", "plan",
        "--allowedTools", "Read,Glob,Grep",
        "--output-format", "text",
        prompt,
    ]
    try:
        res = subprocess.run(cmd, cwd=str(WS), env=env, capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired:
        return False, "Claude Opus Max fallback validator timed out."
    combined_a = (res.stderr or "") + (res.stdout or "")
    failed_or_short_a = res.returncode != 0 or len((res.stdout or "").strip()) < 400
    if failed_or_short_a and any(k in combined_a.lower() for k in ("5-hour limit", "weekly limit", "usage limit", "rate limit", "hit your limit")):
        return False, f"AUDIT_COOLDOWN: {combined_a.strip()[-200:]}"
    out_file.write_text(res.stdout or res.stderr, encoding="utf-8")
    if res.returncode != 0:
        return False, f"Claude Opus Max validator exit={res.returncode}"
    return True, f"Claude Opus Max fallback validator ({reason}) OK -> {out_file.name} ({len(res.stdout)} chars)"


def run_once(force_no_wait: bool = False) -> int:
    state = load_state()
    if state["consecutive_failures"] >= state["max_consecutive_failures"]:
        append_log(f"CIRCUIT-BREAKER ACTIVE ({state['consecutive_failures']} failures). Paused until Gemini/Artur resets STATE.json.")
        return 2

    busy, n_pend, n_run = gpu_queue_busy()
    if busy and not force_no_wait:
        print(f"[{utc_now()}] GPU queue busy (pending={n_pend}, running={n_run}); waiting 30s.")
        return 3

    state["iteration"] += 1
    state["last_cycle_utc"] = utc_now()
    save_state(state)

    builder_agent = "claude"
    builder_handoff = f"auto-iter{state['iteration']:03d}-claude.md"
    ok_b, msg_b = run_claude_step(state)
    append_log(f"**Claude Opus (`xhigh`)** — {msg_b}")
    if not ok_b:
        if msg_b.startswith("CLAUDE_COOLDOWN:"):
            # Automatic failover: hand over Builder role to GPT-6.3-Astra (xhigh) immediately!
            builder_agent = "gpt-6.3-astra"
            builder_handoff = f"auto-iter{state['iteration']:03d}-gpt-astra-builder.md"
            ok_b, msg_b = run_codex_builder_step(state, reason=msg_b)
            append_log(f"**GPT-6.3-Astra (`xhigh` · Failover Builder)** — {msg_b}")
            if not ok_b:
                if msg_b.startswith("CODEX_COOLDOWN:"):
                    # Both CLI agents temporarily out of tokens: wait cleanly without tripping circuit-breaker
                    # (Gemini Neon Extra High hourly oversight continues driving GPU work independently).
                    state["iteration"] = max(0, state["iteration"] - 1)
                    state["last_agent"] = "both-cli-cooldown"
                    save_state(state)
                    return 4
                state["consecutive_failures"] += 1
                state["last_agent"] = "gpt-astra-builder-failed"
                save_state(state)
                return 1
        else:
            state["consecutive_failures"] += 1
            state["last_agent"] = "claude-failed"
            save_state(state)
            return 1

    # Run independent Reviewer #2 audit (cross-model when Claude built; if GPT-6.3-Astra took over as failover
    # builder while Claude is out of tokens, only run a second read-only pass on PHASE_READY_FOR_AUDIT to conserve quota).
    ok_g = False
    if builder_agent == "claude":
        ok_g, msg_g = run_codex_audit(state, builder_handoff=builder_handoff)
        append_log(f"**GPT-6.3-Astra (`xhigh` · Audit)** — {msg_g}")
    else:
        if handoff_phase_ready(builder_handoff):
            ok_g, msg_g = run_codex_audit(state, builder_handoff=builder_handoff)
            append_log(f"**GPT-6.3-Astra (`xhigh` · Phase Audit)** — {msg_g}")
        else:
            append_log("**Audit:** skip duplicate same-model audit while Claude is on quota cooldown (conserving GPT-6.3-Astra tokens).")

    # Check if audit approved advancing phase
    for fname in (f"auto-iter{state['iteration']:03d}-gpt-astra.md", f"auto-iter{state['iteration']:03d}-audit.md"):
        review_path = COORD / "REVIEWS" / fname
        if ok_g and review_path.exists():
            review_text = review_path.read_text(encoding="utf-8")
            if parse_verdict(review_text) == "ADVANCE_PHASE":
                order = state["phase_order"]
                idx = order.index(state["phase"])
                if idx + 1 < len(order):
                    old_p = state["phase"]
                    state["phase"] = order[idx + 1]
                    append_log(f"**PHASE TRANSITION APPROVED BY COUNCIL:** `{old_p}` → `{state['phase']}`")
            break

    git_msg = safe_git_sync(f"auto(council/{state['phase']}/{builder_agent}): iter {state['iteration']:03d}")
    append_log(f"**Git Sync:** {git_msg}")

    state["consecutive_failures"] = 0
    state["last_agent"] = f"{builder_agent}-complete"
    save_state(state)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="24/7 Guarded Autonomous Tri-Agent Council")
    ap.add_argument("--once", action="store_true", help="Run a single council cycle and exit")
    ap.add_argument("--self-test", action="store_true", help="Token/verdict parser self-test (no side effects)")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()

    COORD.mkdir(parents=True, exist_ok=True)
    lock_f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another autonomous_council.py instance is already running.", file=sys.stderr)
        return 3

    append_log(f"Autonomous Council daemon started (pid={os.getpid()}, once={args.once}).")
    if args.once:
        return run_once()

    while True:
        state = load_state()
        if state["phase"] in ("FINAL_FREEZE", "V2_FINAL_FREEZE"):
            append_log(f"Reached {state['phase']} — sleeping 1h awaiting Artur's HOLDOUT/SOS execution.")
            time.sleep(3600)
            continue
        rc = run_once()
        state = load_state()
        if rc == 3:
            time.sleep(30)
        elif rc == 4:
            time.sleep(900)
        elif rc == 2:
            time.sleep(1800)
        elif rc != 0:
            time.sleep(int(state.get("backoff_seconds", 900)))
        else:
            time.sleep(int(state.get("cooldown_seconds", 120)))


if __name__ == "__main__":
    raise SystemExit(main())
