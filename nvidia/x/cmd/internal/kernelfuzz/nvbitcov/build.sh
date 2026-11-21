#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Build libnvbit_bb_cov.so against an external NVBit installation located via
# NVBIT_PATH (or --nvbit-path). Never vendors, copies, disassembles, or patches
# libnvbit.a.
#
# Without NVBIT_PATH (or without nvcc), this script prints SKIP and exits 0 so
# CI and all.bash never fail on hosts without NVBit. Pass --strict to exit
# non-zero instead (used by env-gated native tests).
#
# Usage:
#   ./build.sh [--nvbit-path DIR] [--out-dir DIR] [--arch sm_121a] [--nvcc PATH] [--cxx PATH] [--strict]

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TOOL_SRC="$SCRIPT_DIR/tool/nvbit_bb_cov.cu"

NVBIT_PATH="${NVBIT_PATH:-}"
OUT_DIR="${OUT_DIR:-}"
ARCH="${ARCH:-sm_121a}"
NVCC="${NVCC:-}"
CXX="${CXX:-c++}"
STRICT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nvbit-path)
            NVBIT_PATH="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --arch)
            ARCH="$2"
            shift 2
            ;;
        --nvcc)
            NVCC="$2"
            shift 2
            ;;
        --cxx)
            CXX="$2"
            shift 2
            ;;
        --strict)
            STRICT=1
            shift
            ;;
        -h|--help)
            sed -n '2,13p' "$0"
            exit 0
            ;;
        *)
            echo "build.sh: unknown option $1" >&2
            exit 2
            ;;
    esac
done

skip_or_fail() {
    local msg="$1"
    if [[ "$STRICT" -eq 1 ]]; then
        echo "FAIL: $msg" >&2
        exit 1
    fi
    echo "SKIP: $msg"
    exit 0
}

if [[ -z "$NVBIT_PATH" ]]; then
    skip_or_fail "NVBIT_PATH not set; skipping libnvbit_bb_cov.so build"
fi

CORE_DIR=""
if [[ -f "$NVBIT_PATH/core/libnvbit.a" && -f "$NVBIT_PATH/core/nvbit.h" && -f "$NVBIT_PATH/core/nvbit_tool.h" ]]; then
    CORE_DIR="$NVBIT_PATH/core"
elif [[ -f "$NVBIT_PATH/libnvbit.a" && -f "$NVBIT_PATH/nvbit.h" && -f "$NVBIT_PATH/nvbit_tool.h" ]]; then
    CORE_DIR="$NVBIT_PATH"
else
    skip_or_fail "NVBIT_PATH=$NVBIT_PATH missing libnvbit.a, nvbit.h, or nvbit_tool.h"
fi

if [[ -z "$NVCC" ]]; then
    if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
        NVCC="$CUDA_HOME/bin/nvcc"
    elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
        NVCC="/usr/local/cuda/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        NVCC=$(command -v nvcc)
    else
        skip_or_fail "nvcc not found in PATH"
    fi
fi
if [[ ! -x "$NVCC" ]]; then
    skip_or_fail "nvcc not executable: $NVCC"
fi

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvbitcov-build.XXXXXX")
fi
mkdir -p "$OUT_DIR"

CUDA_ROOT=$(cd "$(dirname "$NVCC")/.." && pwd)
CUDA_LIB_FLAGS=()
if [[ -d "$CUDA_ROOT/lib64" ]]; then
    CUDA_LIB_FLAGS+=("-L$CUDA_ROOT/lib64")
elif [[ -d "$CUDA_ROOT/lib" ]]; then
    CUDA_LIB_FLAGS+=("-L$CUDA_ROOT/lib")
fi

# Pass 1: Injected device probe compiled with NVBit tool-patch ABI.
"$NVCC" -ccbin="$CXX" -D_FORCE_INLINES -std=c++17 -O3 \
    -DNVBITCOV_INJECT_TU \
    -I"$CORE_DIR" \
    -Xptxas -astoolspatch --keep-device-functions \
    -arch="$ARCH" \
    -Xcompiler -Wall -Xcompiler -fPIC \
    -c "$TOOL_SRC" \
    -o "$OUT_DIR/nvbit_bb_cov_inject.o"

# Pass 2: Host NVBit callbacks and CFG instrumentation.
"$NVCC" -ccbin="$CXX" -D_FORCE_INLINES -std=c++17 -O3 \
    -dc -c \
    -I"$CORE_DIR" \
    -Xptxas -cloning=no \
    -arch="$ARCH" \
    -Xcompiler -Wall -Xcompiler -fPIC \
    "$TOOL_SRC" \
    -o "$OUT_DIR/nvbit_bb_cov.o"

# Pass 3: Link shared library against external libnvbit.a in place.
"$NVCC" -ccbin="$CXX" -arch="$ARCH" -O3 \
    "$OUT_DIR/nvbit_bb_cov.o" "$OUT_DIR/nvbit_bb_cov_inject.o" \
    -L"$CORE_DIR" -lnvbit \
    "${CUDA_LIB_FLAGS[@]}" -lcuda -lcudart_static \
    -shared \
    -o "$OUT_DIR/libnvbit_bb_cov.so"

echo "built $OUT_DIR/libnvbit_bb_cov.so (arch=$ARCH nvbit_core=$CORE_DIR)"
