#!/usr/bin/env bash
# Download all model files into models/ (pinned URLs, SHA-256 checked). They're gitignored.
# Details per model: models/README.md
set -euo pipefail
cd "$(dirname "$0")/.."
exec .seeker/bin/python -m models.download "$@"
