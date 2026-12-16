#!/bin/bash
# Prüft vor einem Commit, ob lokale Pfade oder Fremdprojekt-Begriffe im Repo stehen.
# Aufruf: tools/check_leaks.sh [--staged]   (ohne Argument: ganzer Arbeitsbaum ohne ignorierte Dateien)
# Exit 1, wenn etwas gefunden wurde.
cd "$(git rev-parse --show-toplevel)" || exit 2
PATTERN='/home/(omniverse|fabian|andreas|saeed)[a-z0-9_-]*/|/tmp/claude|omniverse-2|[Kk]orb|AGCO|[Aa]gco|Fendt|Böhringer|Boehringer'
if [ "$1" = "--staged" ]; then FILES=$(git diff --cached --name-only --diff-filter=ACMR)
else FILES=$(git ls-files --cached --others --exclude-standard); fi
HITS=$(echo "$FILES" | grep -v '^tools/check_leaks.sh$' | grep -v -E '\.(mp4|png|jpg|usd|usda|usdc|npz|svg)$' \
  | while read -r f; do [ -f "$f" ] && grep -IHnE "$PATTERN" "$f"; done)
if [ -n "$HITS" ]; then echo "$HITS"; echo "check_leaks: $(echo "$HITS" | wc -l) Treffer"; exit 1; fi
echo "check_leaks: sauber"
