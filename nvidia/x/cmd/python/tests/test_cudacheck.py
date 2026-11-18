from __future__ import annotations

import ast
import contextlib
import io
from pathlib import Path
import shutil
import tempfile
import unittest

import cudacheck
from cudacheck import CudaCheckError, inspect_contract, sass_equiv, vet_cubin
from cudacheck.cli import main as cli_main

HERE = Path(__file__).resolve().parent
PKG_DIR = HERE.parent / "cudacheck"
CMD_DIR = HERE.parent.parent
THIRDPARTY_DIR = CMD_DIR / "testdata" / "thirdparty"
SASS_TESTDATA = CMD_DIR.parent / "isa" / "sass" / "testdata"


class CudaCheckSubprocessTests(unittest.TestCase):
    def test_no_ffi_imports_in_package(self) -> None:
        forbidden = {"ctypes", "cffi", "_ctypes"}
        for py_file in PKG_DIR.glob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, forbidden, f"{py_file} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden, f"{py_file} imports from {node.module}")
            for ext in (".so", ".dylib", "CDLL", "dlopen"):
                self.assertNotIn(ext, src, f"{py_file} references {ext}")

    def test_vet_cubin_triton_clean_and_misaligned(self) -> None:
        triton_vec = THIRDPARTY_DIR / "triton_add_vec4.cubin.hex"
        triton_scalar = THIRDPARTY_DIR / "triton_add_scalar.cubin.hex"

        clean = vet_cubin(
            triton_vec,
            params=[8, 8, 8, 4, 8, 8],
            offsets=[0, 0, 0],
            block=128,
        )
        self.assertTrue(clean.ok)
        self.assertEqual(clean.exit_code, 0)
        self.assertEqual(clean.sm, 121)
        self.assertEqual(clean.target, "sm_121a")
        self.assertTrue(clean.encodings_verified)
        self.assertEqual(len(clean.kernels), 1)
        self.assertEqual(clean.kernels[0]["registers"], 22)
        self.assertEqual(clean.kernels[0]["param_bytes"], 48)
        self.assertEqual(clean.diagnostics, [])

        misaligned = vet_cubin(triton_vec, offsets=[4, 0, 0])
        self.assertFalse(misaligned.ok)
        self.assertEqual(misaligned.exit_code, 1)
        self.assertTrue(
            any("LDG.E.128 at add_kernel+0x120" in d for d in misaligned.diagnostics),
            misaligned.diagnostics,
        )

        keyed = vet_cubin(triton_vec, offsets={2: 4})
        self.assertFalse(keyed.ok)
        self.assertEqual(keyed.exit_code, 1)
        self.assertTrue(
            any("param 2 offset 4B is not 16-byte aligned: STG.E.128" in d for d in keyed.diagnostics),
            keyed.diagnostics,
        )

        scalar_ok = vet_cubin(triton_scalar, offsets=[4, 0, 0])
        self.assertTrue(scalar_ok.ok)
        self.assertEqual(scalar_ok.exit_code, 0)

        missing_scratch = vet_cubin(triton_vec, params=[8, 8, 8, 4])
        self.assertFalse(missing_scratch.ok)
        self.assertEqual(missing_scratch.exit_code, 1)
        self.assertTrue(
            any("host passes 4 params, cubin .nv.info has 6" in d for d in missing_scratch.diagnostics),
            missing_scratch.diagnostics,
        )

    def test_vet_cubin_accepts_in_memory_bytes(self) -> None:
        hex_text = (THIRDPARTY_DIR / "triton_add_vec4.cubin.hex").read_text(encoding="utf-8")
        raw_cubin = bytes.fromhex("".join(hex_text.split()))
        sass_bytes = (THIRDPARTY_DIR / "triton_add_vec4.sass").read_bytes()

        res = vet_cubin(raw_cubin, sass=sass_bytes, offsets=[4, 0, 0])
        self.assertFalse(res.ok)
        self.assertEqual(res.exit_code, 1)
        self.assertTrue(any("LDG.E.128 at add_kernel+0x120" in d for d in res.diagnostics))

        hex_res = vet_cubin(hex_text.encode("utf-8"), sass=sass_bytes)
        self.assertTrue(hex_res.ok)
        hex_con = inspect_contract(hex_text.encode("utf-8"), sass=sass_bytes, max_bytes=len(raw_cubin))
        self.assertTrue(hex_con.complete)

    def test_inspect_contract_complete_and_unbounded_wait(self) -> None:
        triton_vec = THIRDPARTY_DIR / "triton_add_vec4.cubin.hex"
        con = inspect_contract(triton_vec, require="all")
        self.assertTrue(con.complete)
        self.assertEqual(con.exit_code, 0)
        self.assertTrue(con.encodings_verified)
        self.assertEqual(con.target, "sm_121a")
        params = con.kernels[0]["params"]
        self.assertEqual([p["required_align"] for p in params], [16, 16, 16])

        mutant_cubin = SASS_TESTDATA / "waits" / "bounded.mutant.sm_121a.cubin.hex"
        mutant_sass = SASS_TESTDATA / "waits" / "bounded.mutant.sm_121a.sass"
        inc = inspect_contract(
            mutant_cubin,
            sass=mutant_sass,
            symbol="bounded",
            require=["waits"],
        )
        self.assertFalse(inc.complete)
        self.assertEqual(inc.exit_code, 1)
        self.assertIn("required clause unavailable", inc.stderr)

    def test_sass_equiv_equal_different_and_unknown(self) -> None:
        rt_sass = SASS_TESTDATA / "roundtrip" / "sm121a-roundtrip.sass"
        text = rt_sass.read_text(encoding="utf-8")

        eq = sass_equiv(rt_sass, rt_sass)
        self.assertEqual(eq.exit_code, 0)
        self.assertEqual(eq.verdict, "equal")
        self.assertTrue(all(fn["verdict"] == "equal" for fn in eq.functions))

        with tempfile.TemporaryDirectory() as tmp:
            diff_path = Path(tmp) / "diff.sass"
            diff_path.write_text(text.replace("FADD R9, R2, R5", "FMUL R9, R2, R5", 1), encoding="utf-8")
            diff_res = sass_equiv(rt_sass, diff_path)
            self.assertEqual(diff_res.exit_code, 1)
            self.assertEqual(diff_res.verdict, "different")

            unk_path = Path(tmp) / "unk.sass"
            unk_path.write_text(
                text.replace("IMAD.WIDE.U32 R2, R7, 0x4, R2", "IMAD.WIDE.U32 R2, R7, 0x8, R2", 1),
                encoding="utf-8",
            )
            unk_res = sass_equiv(rt_sass, unk_path)
            self.assertEqual(unk_res.exit_code, 3)
            self.assertEqual(unk_res.verdict, "unknown")

            # Also verify .cubin + .sass sidecar equivalence under -tags release
            # (where embedded ISA tables are held back and sidecar encodings are verified).
            cubin_path = Path(tmp) / "triton_add_vec4.cubin"
            hex_text = (THIRDPARTY_DIR / "triton_add_vec4.cubin.hex").read_text(encoding="utf-8")
            raw_cubin = bytes.fromhex("".join(hex_text.split()))
            sass_bytes = (THIRDPARTY_DIR / "triton_add_vec4.sass").read_bytes()
            cubin_path.write_bytes(raw_cubin)
            shutil.copyfile(THIRDPARTY_DIR / "triton_add_vec4.sass", Path(tmp) / "triton_add_vec4.sass")
            cubin_eq = sass_equiv(cubin_path, cubin_path)
            self.assertEqual(cubin_eq.exit_code, 0)
            self.assertEqual(cubin_eq.verdict, "equal")

            # Verify in-memory .sass bytes and in-memory .cubin + sidecar bytes.
            sass_bytes_eq = sass_equiv(text.encode("utf-8"), text.encode("utf-8"))
            self.assertEqual(sass_bytes_eq.exit_code, 0)
            self.assertEqual(sass_bytes_eq.verdict, "equal")

            diff_sass_bytes = text.replace("FADD R9, R2, R5", "FMUL R9, R2, R5", 1).encode("utf-8")
            sass_bytes_diff = sass_equiv(text.encode("utf-8"), diff_sass_bytes)
            self.assertEqual(sass_bytes_diff.exit_code, 1)
            self.assertEqual(sass_bytes_diff.verdict, "different")

            mem_cubin_eq = sass_equiv(
                raw_cubin,
                raw_cubin,
                before_sass=sass_bytes,
                after_sass=sass_bytes,
            )
            self.assertEqual(mem_cubin_eq.exit_code, 0)
            self.assertEqual(mem_cubin_eq.verdict, "equal")

            # Non-.cubin (.bin) and uppercase (.CUBIN) file paths with explicit sidecars must also pair cleanly.
            bin_cubin_path = Path(tmp) / "kernel.bin"
            bin_cubin_path.write_bytes(raw_cubin)
            upper_cubin_path = Path(tmp) / "KERNEL.CUBIN"
            upper_cubin_path.write_bytes(raw_cubin)
            for alt_path in (bin_cubin_path, upper_cubin_path):
                alt_eq = sass_equiv(alt_path, alt_path, before_sass=sass_bytes, after_sass=sass_bytes)
                self.assertEqual(alt_eq.exit_code, 0)
                self.assertEqual(alt_eq.verdict, "equal")

            # Corrupting a .text byte in raw_cubin while keeping before_sass unchanged must fail verification.
            corrupt_cubin = bytearray(raw_cubin)
            idx = corrupt_cubin.find(b"\x18\x79")
            corrupt_cubin[idx if idx >= 0 else len(corrupt_cubin) // 2] ^= 0x01
            with self.assertRaises(CudaCheckError):
                sass_equiv(
                    bytes(corrupt_cubin),
                    raw_cubin,
                    before_sass=sass_bytes,
                    after_sass=sass_bytes,
                )

    def test_corrupt_cubin_and_missing_binary_raise_error(self) -> None:
        with self.assertRaises(CudaCheckError) as ctx:
            vet_cubin(b"not-an-elf-cubin")
        self.assertEqual(ctx.exception.exit_code, 2)

        with self.assertRaises(CudaCheckError):
            vet_cubin(
                THIRDPARTY_DIR / "triton_add_vec4.cubin.hex",
                cudavet_bin="/nonexistent/cudavet",
            )

        triton_vec_path = THIRDPARTY_DIR / "triton_add_vec4.cubin.hex"
        for bad_kwargs in (
            {"params": []},
            {"params": "   "},
            {"offsets": []},
            {"offsets": {}},
            {"block": True},
            {"regs": True},
        ):
            with self.assertRaises(ValueError, msg=f"accepted {bad_kwargs!r}"):
                vet_cubin(triton_vec_path, **bad_kwargs)

        triton_vec = str(triton_vec_path)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli_main(["vet", "--offsets", "0,0,0", triton_vec]), 0)
            self.assertEqual(cli_main(["vet", "--offsets", "4,0,0", triton_vec]), 1)
            self.assertEqual(cli_main(["vet", "--regs", "16", triton_vec]), 1)
            self.assertEqual(cli_main(["vet", "--params", "", triton_vec]), 2)
            # Missing input files in equiv must return tool/input error exit 2, never 1 ("different").
            self.assertEqual(cli_main(["equiv", "/nonexistent/a.sass", "/nonexistent/b.sass"]), 2)


if __name__ == "__main__":
    unittest.main()
