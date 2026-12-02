#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Vérification de l'environnement Python ($PYTHON_BIN)..."
"$PYTHON_BIN" - <<'PY'
import importlib
import sys

print(f"Python : {sys.version.split()[0]} ({sys.executable})")
missing = []
for mod in ("torch", "torchvision", "PIL", "tkinter", "transformers", "timm", "einops", "ram", "PyInstaller"):
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{mod} ({exc})")

if missing:
    print("Modules manquants :", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)

import torch
import app_env
dev, label = app_env.resolve_device(torch, "auto")
print(f"PyTorch {torch.__version__} — matériel détecté : {dev} ({label})")
PY

echo "==> Compilation PyInstaller (--onefile)..."
"$PYTHON_BIN" -m PyInstaller --clean --noconfirm "$ROOT_DIR/PhAutoTagger.spec"

for json_tpl in tags_fr.json black_list.json; do
    if [[ -f "$ROOT_DIR/$json_tpl" && ! -f "$ROOT_DIR/dist/$json_tpl" ]]; then
        cp "$ROOT_DIR/$json_tpl" "$ROOT_DIR/dist/$json_tpl"
    fi
done

echo
echo "Compilation terminée : $ROOT_DIR/dist/PhAutoTagger"
echo "Les JSON modifiables sont dans $ROOT_DIR/dist/ et le dossier models/ peut rester à la racine."
