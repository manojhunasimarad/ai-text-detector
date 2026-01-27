#!/bin/bash

# -------------------------------
# Script: render_puml.sh
# Purpose: Convert all PUML files to PNG
# -------------------------------

PUML_DIR="report/puml"
OUT_DIR="report/figures"

echo "🔧 Rendering PUML diagrams..."
mkdir -p "$OUT_DIR"

for file in "$PUML_DIR"/*.puml; do
    if [ -f "$file" ]; then
        echo "➡ Rendering: $(basename "$file")"
        plantuml -tpng "$file" -o "../figures"
    fi
done

echo "✅ All PUML diagrams rendered to $OUT_DIR"
