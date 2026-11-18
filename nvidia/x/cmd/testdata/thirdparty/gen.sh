#!/bin/sh
# Regenerates the third-party Triton (MIT) and CuTeDSL (BSD-3-Clause) sm_121a
# cubin fixtures (.cubin.hex) and nvdisasm -hex listings (.sass) offline on CPU
# without touching a GPU (CUDA_VISIBLE_DEVICES="").
#
# Usage (where python3 with triton + nvidia-cutlass-dsl and CUDA 13.4+ nvdisasm
# are installed):
#
#   PYTHON=/path/to/python3 NVDISASM=/usr/local/cuda-13.5/bin/nvdisasm ./gen.sh

set -eu
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
NVDISASM="${NVDISASM:-nvdisasm}"

CUDA_VISIBLE_DEVICES="" TRITON_DISABLE_LINE_INFO=1 "$PYTHON" - "$NVDISASM" << 'EOF'
import glob
import importlib.metadata as meta
import operator
import os
import shutil
import subprocess
import sys
import tempfile

nvdisasm = sys.argv[1]
work = tempfile.mkdtemp(prefix="thirdparty-gen-")

try:
    os.environ["CUTE_DSL_ARCH"] = "sm_121a"
    os.environ["CUTE_DSL_KEEP"] = "cubin"

    import triton
    from triton.backends.compiler import GPUTarget
    from triton_add import add_kernel

    for stem, block_size, div, expect_vec128 in [
        ("triton_add_vec4", 512, 16, True),
        ("triton_add_scalar", 128, 4, False),
    ]:
        src = triton.compiler.ASTSource(
            fn=add_kernel,
            signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
            constexprs={"BLOCK_SIZE": block_size},
            attrs={
                (0,): [["tt.divisibility", div]],
                (1,): [["tt.divisibility", div]],
                (2,): [["tt.divisibility", div]],
                (3,): [["tt.divisibility", 4]],
            },
        )
        ck = triton.compile(src, target=GPUTarget("cuda", 121, 32), options={"num_warps": 4, "debug": False})
        raw = ck.asm["cubin"]
        cubin_tmp = os.path.join(work, f"{stem}.cubin")
        with open(cubin_tmp, "wb") as f:
            f.write(raw)
        sass = subprocess.check_output([nvdisasm, "-hex", cubin_tmp], text=True)
        for forbidden in (b"/home/", b"/Users/", b"/Volumes/"):
            assert forbidden not in raw, f"{stem}.cubin contains host path {forbidden!r}"
            assert forbidden.decode() not in sass, f"{stem}.sass contains host path {forbidden!r}"
        assert ("LDG.E.128" in sass and "STG.E.128" in sass) == expect_vec128, (
            f"{stem}: unexpected 128-bit load/store population"
        )
        with open(f"{stem}.cubin.hex", "w") as f:
            f.write(raw.hex() + "\n")
        with open(f"{stem}.sass", "w") as f:
            f.write(sass)

    for stem, align_bytes, expect_vec128 in [
        ("cutedsl_add_vec4", 16, True),
        ("cutedsl_add_scalar", 4, False),
    ]:
        dump_dir = os.path.join(work, stem)
        os.makedirs(dump_dir, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["CUTE_DSL_ARCH"] = "sm_121a"
        env["CUTE_DSL_KEEP"] = "cubin"
        env["CUTE_DSL_NO_CACHE"] = "1"
        env["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"
        env["CUTE_DSL_DUMP_DIR"] = dump_dir
        compile_one = (
            "import operator, cuda.bindings.driver as cuda, cutlass, cutlass.cute as cute\n"
            "from cutlass.cute.runtime import make_fake_compact_tensor\n"
            "from cutedsl_add import elementwise_apply\n"
            f"a = make_fake_compact_tensor(cutlass.Float32, (64, 256), stride_order=(1, 0), assumed_align={align_bytes})\n"
            f"b = make_fake_compact_tensor(cutlass.Float32, (64, 256), stride_order=(1, 0), assumed_align={align_bytes})\n"
            f"c = make_fake_compact_tensor(cutlass.Float32, (64, 256), stride_order=(1, 0), assumed_align={align_bytes})\n"
            f"cute.compile(elementwise_apply, operator.add, [a, b], c, cuda.CUstream(0), {align_bytes})\n"
        )
        subprocess.run([sys.executable, "-c", compile_one], env=env, check=True)
        cubins = sorted(glob.glob(os.path.join(dump_dir, "**", "*.cubin"), recursive=True))
        assert len(cubins) == 1, f"{stem}: expected 1 cubin, got {cubins}"
        with open(cubins[0], "rb") as f:
            raw = f.read()
        sass = subprocess.check_output([nvdisasm, "-hex", cubins[0]], text=True)
        for forbidden in (b"/home/", b"/Users/", b"/Volumes/"):
            assert forbidden not in raw, f"{stem}.cubin contains host path {forbidden!r}"
            assert forbidden.decode() not in sass, f"{stem}.sass contains host path {forbidden!r}"
        assert ("LDG.E.128" in sass and "STG.E.128" in sass) == expect_vec128, (
            f"{stem}: unexpected 128-bit load/store population"
        )
        with open(f"{stem}.cubin.hex", "w") as f:
            f.write(raw.hex() + "\n")
        with open(f"{stem}.sass", "w") as f:
            f.write(sass)

    nvdisasm_ver = subprocess.check_output([nvdisasm, "--version"], text=True).strip().splitlines()[-2]
    with open("VERSIONS", "w") as f:
        f.write(f"triton: {meta.version('triton')}\n")
        f.write(f"nvidia-cutlass-dsl: {meta.version('nvidia-cutlass-dsl')}\n")
        f.write(f"nvdisasm: {nvdisasm_ver}\n")
        f.write("cutlass-examples-commit: dc45f97 (BSD-3-Clause)\n")
        f.write("triton-tutorial-source: v3.7.1 python/tutorials/01-vector-add.py (MIT)\n")
finally:
    shutil.rmtree(work, ignore_errors=True)
EOF
