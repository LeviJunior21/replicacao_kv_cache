#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export CACHE_CONFIGS="full fastgen"
exec bash scripts/reproduce_fastgen.sh
