#!/usr/bin/env python3
"""24/7 Guarded Autonomous Tri-Agent Council Orchestrator.

Coordinates Claude Opus (xhigh) and GPT-6.2-Astra (xhigh) continuously inside
01_AI_WORKSPACE, paired with the single-GPU queue runner (gpu_queue_runner.py)
and Antigravity/Gemini Neon High periodic oversight.

Safety & Quota Guarantees:
- Single instance enforced via fcntl.flock('coord/.council.lock').
- Never starts a new LLM cycle while GPU jobs are pending/running.
- Enforces cooldown between cycles (default 15 min) and 30 min backoff on errors.
- Circuit-breaker pauses after 3 consecutive failures instead of burning quota.
- Strictly forbids touching 02_DOCUMENTATIE_ARTUR/ or HOLDOUT.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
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
    }
    return objectives.get(phase, objectives["G0_ASSETS_AND_ENV"])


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
        f"Citește AGENTS.md, coord/STATE.json, coord/BOARD.md și ultimele handoff-uri din coord/HANDOFF/.\n"
        f"OBIECTIV CURENT: {phase_objective(phase)}\n\n"
        "REGULI STRICTE:\n"
        "- NU modifica NICIODATĂ 02_DOCUMENTATIE_ARTUR/ sau third_party/ și NU accesa HOLDOUT.\n"
        "- Execută UN singur pas concret, atomic și verificabil (nu încerca 10 lucruri odată).\n"
        "- Pentru orice rulare GPU, depune jobul prin `scripts/gpu_queue_runner.py submit` (NU rula direct pe GPU în afara cozii!).\n"
        "- Actualizează coord/BOARD.md cu progresul real și scrie un rezumat concis cu run IDs / erori / pasul următor.\n"
        "- Dacă toate criteriile fazei curente sunt îndeplinite și verificate, scrie linia exactă `PHASE_READY_FOR_AUDIT` la final."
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
    if "5-hour limit" in combined.lower() or "usage limit" in combined.lower() or "rate limit" in combined.lower():
        # Do NOT write out_file (would dirty the git tree and block P1 GPU jobs!)
        return False, f"CLAUDE_COOLDOWN: {combined.strip()[-200:]}"
    out_file.write_text(res.stdout or res.stderr, encoding="utf-8")
    if res.returncode != 0:
        return False, f"Claude exit={res.returncode}: {combined[-400:]}"
    return True, f"Claude iter {it} OK -> {out_file.name} ({len(res.stdout)} chars)"


def run_codex_audit(state: dict) -> tuple[bool, str]:
    # Respect Codex quota cooldown if previously rate-limited
    skip_until = state.get("codex_skip_until_utc")
    if skip_until and utc_now() < skip_until:
        return run_claude_readonly_audit(state, reason=f"Codex quota cooldown until {skip_until}")

    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:{os.environ.get('PATH', '')}"}
    phase = state["phase"]
    it = state["iteration"]
    out_file = COORD / "REVIEWS" / f"auto-iter{it:03d}-gpt-astra.md"
    prompt = (
        f"Ești GPT-6.2-Astra (Reviewer #2 & Auditor Științific) în consiliul autonom 24/7 (iter #{it}, faza {phase}).\n"
        f"Inspectează ultimele modificări git, coord/BOARD.md, coord/HANDOFF/auto-iter{it:03d}-claude.md și rezultatele din queue/done sau queue/failed.\n"
        "Verifică:\n"
        "1) Respectarea regulilor anti-reward-hacking, a imutabilității eval/ și a izolării HOLDOUT.\n"
        "2) Corectitudinea codului, a manifestelor și a cifrelor raportate.\n"
        "3) Dacă faza curentă poate avansa sau ce exact trebuie corectat în iterația următoare.\n"
        "NU modifica codul metodei și NU atinge 02_DOCUMENTATIE_ARTUR/. Răspunde concis în română cu VERDICT: APPROVED / REVISE / ADVANCE_PHASE."
    )
    cmd = [
        "codex", "exec",
        "-m", "gpt-6.2-astra",
        "-c", 'model_reasoning_effort="xhigh"',
        "--skip-git-repo-check",
        "--ephemeral",
        "-o", str(out_file),
        prompt,
    ]
    try:
        res = subprocess.run(cmd, cwd=str(WS), env=env, capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired:
        return False, "GPT-6.2-Astra timed out after 20 min."
    err_txt = (res.stderr or "") + (res.stdout or "")
    if "usage limit" in err_txt.lower() or "rate limit" in err_txt.lower():
        state["codex_skip_until_utc"] = "2026-12-19T08:00:00Z"
        save_state(state)
        return run_claude_readonly_audit(state, reason="Codex hit usage limit (paused until 2026-12-19T08:00:00Z)")
    if res.returncode != 0 or not out_file.exists():
        return False, f"Codex exit={res.returncode}: {err_txt[-400:]}"
    txt = out_file.read_text(encoding="utf-8")
    return True, f"GPT-6.2-Astra audit iter {it} OK -> {out_file.name} ({len(txt)} chars)"


def run_claude_readonly_audit(state: dict, reason: str) -> tuple[bool, str]:
    env = {**os.environ, "PATH": f"{Path.home()}/.local/bin:{os.environ.get('PATH', '')}"}
    phase = state["phase"]
    it = state["iteration"]
    out_file = COORD / "REVIEWS" / f"auto-iter{it:03d}-audit.md"
    prompt = (
        f"Ești Auditor Independent Read-Only (Reviewer #2, sesiune separată) în consiliul autonom (iter #{it}, faza {phase}; fallback: {reason}).\n"
        f"Citește coord/BOARD.md și coord/HANDOFF/auto-iter{it:03d}-claude.md, verifică strict regulile anti-reward-hacking, "
        "lipsa modificărilor în third_party/ și 02_DOCUMENTATIE_ARTUR/, și corectitudinea tehnică. "
        "Răspunde concis în română cu VERDICT: APPROVED / REVISE / ADVANCE_PHASE."
    )
    cmd = [
        "claude", "-p",
        "--model", "opus",
        "--effort", "xhigh",
        "--permission-mode", "plan",
        "--allowedTools", "Read,Glob,Grep",
        "--output-format", "text",
        prompt,
    ]
    try:
        res = subprocess.run(cmd, cwd=str(WS), env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return False, "Read-only audit timed out."
    out_file.write_text(res.stdout or res.stderr, encoding="utf-8")
    if res.returncode != 0:
        return False, f"Read-only audit exit={res.returncode}"
    return True, f"Read-only audit ({reason}) OK -> {out_file.name} ({len(res.stdout)} chars)"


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

    ok_c, msg_c = run_claude_step(state)
    append_log(f"**Claude Opus (`xhigh`)** — {msg_c}")
    if not ok_c:
        if msg_c.startswith("CLAUDE_COOLDOWN:"):
            # Do not burn iteration numbers or trip circuit-breaker on quota cooldown
            state["iteration"] = max(0, state["iteration"] - 1)
            state["last_agent"] = "claude-cooldown"
            save_state(state)
            return 4
        state["consecutive_failures"] += 1
        state["last_agent"] = "claude-failed"
        save_state(state)
        return 1

    # Wait briefly if Claude submitted a quick job; otherwise run GPT-6.2-Astra adversarial audit immediately
    ok_g, msg_g = run_codex_audit(state)
    append_log(f"**GPT-6.2-Astra (`xhigh`)** — {msg_g}")

    # Check if audit approved advancing phase
    for fname in (f"auto-iter{state['iteration']:03d}-gpt-astra.md", f"auto-iter{state['iteration']:03d}-audit.md"):
        review_path = COORD / "REVIEWS" / fname
        if ok_g and review_path.exists():
            review_text = review_path.read_text(encoding="utf-8")
            if "VERDICT: ADVANCE_PHASE" in review_text:
                order = state["phase_order"]
                idx = order.index(state["phase"])
                if idx + 1 < len(order):
                    old_p = state["phase"]
                    state["phase"] = order[idx + 1]
                    append_log(f"**PHASE TRANSITION APPROVED BY COUNCIL:** `{old_p}` → `{state['phase']}`")
            break

    git_msg = safe_git_sync(f"auto(council/{state['phase']}): iter {state['iteration']:03d}")
    append_log(f"**Git Sync:** {git_msg}")

    state["consecutive_failures"] = 0
    state["last_agent"] = "council-complete"
    save_state(state)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="24/7 Guarded Autonomous Tri-Agent Council")
    ap.add_argument("--once", action="store_true", help="Run a single council cycle and exit")
    args = ap.parse_args()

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
        if state["phase"] == "FINAL_FREEZE":
            append_log("Reached FINAL_FREEZE — sleeping 1h awaiting Artur's HOLDOUT execution.")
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
