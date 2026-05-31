#!/usr/bin/env bash
# Run agent6. With no args → interactive mode (type queries). With args → one-shot.
#   ./agent.sh                       # interactive: then just type your query
#   ./agent.sh "your query here"     # one-shot
set -e
cd "$(dirname "$0")"
exec uv run python -m agent6.agent6 "$@"
