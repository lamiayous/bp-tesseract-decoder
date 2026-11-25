#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="https://github.com/quantumgizmos/ldpc.git"
COMMIT="d3429964cd4ffe1abfc041c6ec8b8425cb174f40"
PATCH="$ROOT/third_party/ldpc/bp-modifications.patch"
PYTHON="${PYTHON:-python}"

WORKDIR="$(mktemp -d)"
trap 'rm -rf -- "$WORKDIR"' EXIT

git clone "$UPSTREAM" "$WORKDIR/ldpc"
git -C "$WORKDIR/ldpc" checkout --detach "$COMMIT"
git -C "$WORKDIR/ldpc" apply --check "$PATCH"
git -C "$WORKDIR/ldpc" apply "$PATCH"

# The patched package has the same version as upstream LDPC.
# Force installation so that an existing unmodified copy is replaced.
"$PYTHON" -m pip install --force-reinstall "$WORKDIR/ldpc"

"$PYTHON" - <<'PY'
import numpy as np
from ldpc.bp_decoder import BpDecoder

H = np.array([[1, 1], [1, 1]], dtype=np.uint8)
s = np.array([1, 0], dtype=np.uint8)

# Deliberately inconsistent syndrome forces all 50 iterations.
# This is a backend smoke test, not a physical decoding example.
bp = BpDecoder(
    pcm=H, error_rate=0.05, max_iter=50,
    bp_method="product_sum", schedule="serial",
    input_vector_type="syndrome", bp_stopping_rule="max",
)
import os
import tempfile
from pathlib import Path
# The original research snapshot writes a debugging CSV.
# Keep that file out of the project directory during this test.
cwd = Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
    try:
        os.chdir(tmp)
        bp.decode(s)
    finally:
        os.chdir(cwd)
assert bp.bp_stopping_rule == "max", bp.bp_stopping_rule
assert bp.acf_history.shape == (10, 2), bp.acf_history.shape
print("Modified LDPC verified: stopping rule and LLR history available.")
PY
