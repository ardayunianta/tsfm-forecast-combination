#!/bin/zsh
# LightGBM's macOS wheel needs libomp (normally from Homebrew). Point it at the copy PyTorch already ships in this
# venv, so both libraries share one OpenMP runtime. Only the venv's lib_lightgbm.dylib is changed; run once after
# installing or upgrading lightgbm.
set -e
cd "$(dirname "$0")/.."
LIB=.venv/lib/python3.13/site-packages/lightgbm/lib/lib_lightgbm.dylib
RPATH="@loader_path/../../torch/lib"
if ! otool -l "$LIB" | grep -q "$RPATH"; then
  install_name_tool -add_rpath "$RPATH" "$LIB"
  codesign --force --sign - "$LIB"
fi
.venv/bin/python -c "import torch, lightgbm; print('lightgbm', lightgbm.__version__, 'loads')"
