#!/usr/bin/env bash
# Build a Route C libFuzzer + ASan + UBSan + L2 binary into OUT_DIR (outside the git worktree).
#
# Usage:
#   ./build.sh [OUT_DIR] [TARGET] [KERNEL_FIXED] [OUT_BIN]
#
# Arguments / environment overrides:
#   OUT_DIR       Build output directory (default: mktemp -d under ${TMPDIR:-/tmp})
#   KF_TARGET     k3 | k1 | KF_TARGET_K3 | KF_TARGET_K1 (default: k3)
#   KERNEL_FIXED  0 | 1 (default: 0)
#   OUT_BIN       Output executable path (default: $OUT_DIR/fuzz-kernel)
#   GOWORK        Optional Go workspace file (left unset unless supplied by caller)
#   CLANGXX       LLVM clang++ with libFuzzer runtime (default: $(brew --prefix llvm)/bin/clang++)

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
HOSTEMU_DIR=$(cd "$SCRIPT_DIR/../../../../nn/hostemu" && pwd)

OUT_DIR="${1:-${OUT_DIR:-}}"
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/kernelfuzz-route-c.XXXXXX")
fi
RAW_TARGET="${2:-${KF_TARGET:-k3}}"
KERNEL_FIXED="${3:-${KERNEL_FIXED:-0}}"
OUT_BIN="${4:-${OUT_BIN:-$OUT_DIR/fuzz-kernel}}"

case "$RAW_TARGET" in
    k3|K3|KF_TARGET_K3)
        KF_TARGET_MACRO="KF_TARGET_K3"
        ;;
    k1|K1|KF_TARGET_K1)
        KF_TARGET_MACRO="KF_TARGET_K1"
        ;;
    *)
        echo "build.sh: unknown target '$RAW_TARGET' (expected k3 or k1)" >&2
        exit 2
        ;;
esac

case "$KERNEL_FIXED" in
    0|1) ;;
    *)
        echo "build.sh: KERNEL_FIXED must be 0 or 1 (got '$KERNEL_FIXED')" >&2
        exit 2
        ;;
esac

if [[ -z "${CLANGXX:-}" ]]; then
    if command -v brew >/dev/null 2>&1; then
        BREW_LLVM=$(brew --prefix llvm 2>/dev/null || true)
        if [[ -n "$BREW_LLVM" && -x "$BREW_LLVM/bin/clang++" ]]; then
            CLANGXX="$BREW_LLVM/bin/clang++"
        fi
    fi
fi
if [[ -z "${CLANGXX:-}" ]]; then
    for candidate in "$HOME/.local/homebrew/opt/llvm/bin/clang++" "/opt/homebrew/opt/llvm/bin/clang++"; do
        if [[ -x "$candidate" ]]; then
            CLANGXX="$candidate"
            break
        fi
    done
fi
if [[ -z "${CLANGXX:-}" || ! -x "$CLANGXX" ]]; then
    echo "build.sh: LLVM clang++ with libFuzzer runtime not found (Apple Xcode clang lacks libclang_rt.fuzzer_osx.a); set CLANGXX" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

# Step 1: Go c-archive with libFuzzer inline 8-bit counters and comparison hooks.
# GOWORK is inherited from the caller's environment if set, and left unset otherwise.
(
    cd "$SCRIPT_DIR"
    CGO_ENABLED=1 go build \
        -tags=libfuzzer \
        -gcflags=all=-d=libfuzzer \
        -buildmode=c-archive \
        -o "$OUT_DIR/harness.a" .
)

# Step 2: C++ kernel + detsched L2 extra module with ASan + UBSan + fuzzer-no-link.
"$CLANGXX" -std=c++20 -O1 -g \
    -fsanitize=fuzzer-no-link,address,undefined \
    -fno-sanitize-recover=undefined \
    -fno-omit-frame-pointer \
    -I"$HOSTEMU_DIR" \
    -I"$SCRIPT_DIR" \
    -DKF_TARGET="$KF_TARGET_MACRO" \
    -DKERNEL_FIXED="$KERNEL_FIXED" \
    -c "$SCRIPT_DIR/target.cc" \
    -o "$OUT_DIR/target.o"

# Step 3: Link libFuzzer + ASan + UBSan runtime with target.o and harness.a.
"$CLANGXX" -std=c++20 -O1 -g \
    -fsanitize=fuzzer,address,undefined \
    "$OUT_DIR/target.o" "$OUT_DIR/harness.a" \
    -o "$OUT_BIN"

echo "built $OUT_BIN (target=$KF_TARGET_MACRO fixed=$KERNEL_FIXED)"
