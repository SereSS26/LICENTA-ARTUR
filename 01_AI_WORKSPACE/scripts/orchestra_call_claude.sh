#!/usr/bin/env bash
# Orchestra helper: invoke Claude Opus Extra High cleanly inside 01_AI_WORKSPACE
# Usage: ./scripts/orchestra_call_claude.sh <task_name> <prompt_file> [read_only|edit]
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
WS="/home/ai/Desktop/Artur1/01_AI_WORKSPACE"
TASK_NAME="${1:?Usage: $0 <task_name> <prompt_file> [read_only|edit]}"
PROMPT_FILE="${2:?Usage: $0 <task_name> <prompt_file> [read_only|edit]}"
MODE="${3:-edit}"

OUT_DIR="$WS/coord/HANDOFF"
mkdir -p "$OUT_DIR"
STAMP="$(date +%Y-%m-%d_%H%M)"
OUT_FILE="$OUT_DIR/${STAMP}-claude-${TASK_NAME}.md"

cd "$WS"
if [ "$MODE" = "read_only" ]; then
  claude -p --model opus --effort xhigh \
    --permission-mode plan \
    --allowedTools "Read,Glob,Grep" \
    --output-format text \
    "Citește AGENTS.md și execută instrucțiunile din stdin în mod read-only (audit/review). Răspunde concis în română." \
    < "$PROMPT_FILE" > "$OUT_FILE"
else
  claude -p --model opus --effort xhigh \
    --permission-mode acceptEdits \
    --allowedTools "Read,Write,Edit,Glob,Grep" \
    --output-format text \
    "Citește AGENTS.md și execută instrucțiunile din stdin. NU modifica third_party/, 02_DOCUMENTATIE_ARTUR/ sau 03_PLANIFICARE_SI_SARCINI_ARTUR/. Răspunde concis în română." \
    < "$PROMPT_FILE" > "$OUT_FILE"
fi

echo "Saved Claude Opus (xhigh) output -> $OUT_FILE"
