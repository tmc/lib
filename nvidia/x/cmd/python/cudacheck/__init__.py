"""Thin subprocess wrapper around the static cudavet and cudabin CLI tools.

Interop is strictly subprocess + JSON stdout + exit codes; no ctypes, cffi, or
in-process FFI is used.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence, Union

__all__ = [
    "ContractResult",
    "CudaCheckError",
    "EquivResult",
    "VetResult",
    "inspect_contract",
    "sass_equiv",
    "vet_cubin",
]

PathOrBytes = Union[str, os.PathLike[str], bytes]


class CudaCheckError(RuntimeError):
    """Raised when cudavet or cudabin cannot be executed or exits with an input/usage error."""

    def __init__(self, message: str, *, exit_code: int | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stderr = stderr


@dataclass(frozen=True)
class VetResult:
    """Parsed JSON output and exit status from `cudavet cubin -json`."""

    ok: bool
    exit_code: int
    file: str
    cubin_sha256: str
    sm: int
    target: str
    encodings_verified: bool
    kernels: list[dict[str, Any]]
    raw: dict[str, Any]

    @property
    def diagnostics(self) -> list[str]:
        out: list[str] = []
        for kernel in self.kernels:
            out.extend(kernel.get("diagnostics") or ())
        return out


@dataclass(frozen=True)
class ContractResult:
    """Parsed JSON output and exit status from `cudabin inspect contract`."""

    complete: bool
    exit_code: int
    cubin_sha256: str
    target: str
    encodings_verified: bool
    kernels: list[dict[str, Any]]
    raw: dict[str, Any]
    stderr: str = ""


@dataclass(frozen=True)
class EquivResult:
    """Parsed JSON-lines output and exit status from `cudabin sassequiv -json`."""

    exit_code: int
    verdict: str
    functions: list[dict[str, Any]]


def _resolve_binary(name: str, explicit: str | os.PathLike[str] | None, env_var: str) -> str:
    cand = os.fspath(explicit) if explicit is not None else os.environ.get(env_var, "")
    if cand:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise CudaCheckError(f"{name} binary is not an executable file: {cand}")
    found = shutil.which(name)
    if not found:
        raise CudaCheckError(f"{name} binary not found on PATH or via {env_var}")
    return found


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got bool {value!r}")
    return int(value)


def _format_params(params: Sequence[int] | str) -> str:
    if isinstance(params, str):
        if not params.strip():
            raise ValueError("params must be non-empty")
        return params
    vals = [str(_as_int(v, "param size")) for v in params]
    if not vals:
        raise ValueError("params must be non-empty")
    return ",".join(vals)


def _format_offsets(offsets: Sequence[int] | Mapping[int, int] | str) -> str:
    if isinstance(offsets, str):
        if not offsets.strip():
            raise ValueError("offsets must be non-empty")
        return offsets
    if isinstance(offsets, Mapping):
        if not offsets:
            raise ValueError("offsets must be non-empty")
        return ",".join(f"{_as_int(k, 'param ordinal')}={_as_int(v, 'offset')}" for k, v in offsets.items())
    vals = [str(_as_int(v, "offset")) for v in offsets]
    if not vals:
        raise ValueError("offsets must be non-empty")
    return ",".join(vals)


def _format_block(block: int | Sequence[int] | str) -> str:
    if isinstance(block, bool):
        raise ValueError(f"block must not be bool, got {block!r}")
    if isinstance(block, str):
        if not block.strip():
            raise ValueError("block must be non-empty")
        return block
    if isinstance(block, int):
        return str(block)
    vals = [str(_as_int(v, "block dim")) for v in block]
    if not vals or len(vals) > 3:
        raise ValueError(f"block must have 1..3 dimensions, got {block!r}")
    return ",".join(vals)


def _infer_cubin_suffix(data: bytes, fallback: str = ".cubin") -> str:
    if data.startswith((b"\x7fELF", b"\x50\xed\x55\xba")):
        return ".cubin"
    stripped = b"".join(data.split())
    if len(stripped) >= 8 and len(stripped) % 2 == 0 and stripped[:8].lower() in (b"7f454c46", b"50ed55ba"):
        return ".cubin.hex"
    return fallback


def _infer_equiv_suffix(data: bytes) -> str:
    return _infer_cubin_suffix(data, fallback=".sass")


def _materialize_input(
    stack_dir: str,
    stem: str,
    value: PathOrBytes,
    default_suffix: str,
    *,
    force_copy: bool = False,
) -> str:
    if isinstance(value, bytes):
        suf = _infer_cubin_suffix(value, fallback=default_suffix) if default_suffix == ".cubin" else default_suffix
        out = Path(stack_dir) / f"{stem}{suf}"
        out.write_bytes(value)
        return str(out)
    src = os.fspath(value)
    if force_copy:
        src_path = Path(src)
        low = src.lower()
        if low.endswith(".cubin.hex"):
            suffix = ".cubin.hex"
        elif low.endswith(".cubin"):
            suffix = ".cubin"
        elif src_path.is_file():
            suffix = _infer_cubin_suffix(src_path.read_bytes(), fallback=default_suffix)
        else:
            suffix = default_suffix
        out = Path(stack_dir) / f"{stem}{suffix}"
        shutil.copyfile(src_path, out)
        return str(out)
    return src


def _run_cli(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise CudaCheckError(f"failed to execute {argv[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CudaCheckError(f"{argv[0]} timed out after {timeout}s") from exc


def vet_cubin(
    cubin: PathOrBytes,
    *,
    params: Sequence[int] | str | None = None,
    offsets: Sequence[int] | Mapping[int, int] | str | None = None,
    param_bytes: int | None = None,
    block: int | Sequence[int] | str | None = None,
    smem: int | None = None,
    regs: int | None = None,
    kernel: str | None = None,
    arch: str | None = None,
    sass: PathOrBytes | None = None,
    cudavet_bin: str | os.PathLike[str] | None = None,
    timeout: float = 30.0,
) -> VetResult:
    """Run `cudavet cubin -json` on a `.cubin`, `.cubin.hex`, `.fatbin`, or raw bytes."""
    exe = _resolve_binary("cudavet", cudavet_bin, "CUDAVET_BIN")
    with tempfile.TemporaryDirectory(prefix="cudacheck-") as tmp:
        cubin_path = _materialize_input(tmp, "input", cubin, ".cubin")
        argv = [exe, "cubin", "-json"]
        if arch:
            argv.extend(["-arch", arch])
        if kernel:
            argv.extend(["-kernel", kernel])
        if sass is not None:
            sass_path = _materialize_input(tmp, "input", sass, ".sass")
            argv.extend(["-sass", sass_path])
        if params is not None:
            argv.extend(["-params", _format_params(params)])
        if offsets is not None:
            argv.extend(["-offsets", _format_offsets(offsets)])
        if param_bytes is not None:
            argv.extend(["-param-bytes", str(_as_int(param_bytes, "param_bytes"))])
        if smem is not None:
            argv.extend(["-smem", str(_as_int(smem, "smem"))])
        if regs is not None:
            argv.extend(["-regs", str(_as_int(regs, "regs"))])
        if block is not None:
            argv.extend(["-block", _format_block(block)])
        argv.append(cubin_path)

        proc = _run_cli(argv, timeout=timeout)

    if proc.returncode not in (0, 1):
        raise CudaCheckError(
            f"cudavet cubin failed (exit {proc.returncode}): {proc.stderr.strip()}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CudaCheckError(
            f"cudavet cubin emitted invalid JSON: {exc}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        ) from exc

    ok = bool(payload.get("ok", False))
    if (proc.returncode == 0) != ok:
        raise CudaCheckError(
            f"cudavet exit {proc.returncode} disagrees with ok={ok}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        )
    return VetResult(
        ok=ok,
        exit_code=proc.returncode,
        file=str(payload.get("file", "")),
        cubin_sha256=str(payload.get("cubin_sha256", "")),
        sm=int(payload.get("sm", 0)),
        target=str(payload.get("target", "")),
        encodings_verified=bool(payload.get("encodings_verified", False)),
        kernels=list(payload.get("kernels") or []),
        raw=payload,
    )


def inspect_contract(
    cubin: PathOrBytes,
    *,
    require: Sequence[str] | str | None = "all",
    symbol: str | None = None,
    arch: str | None = None,
    sass: PathOrBytes | None = None,
    max_bytes: int | None = None,
    cudabin_bin: str | os.PathLike[str] | None = None,
    timeout: float = 30.0,
) -> ContractResult:
    """Run `cudabin inspect contract` on a cubin or fatbin and parse its JSON report."""
    exe = _resolve_binary("cudabin", cudabin_bin, "CUDABIN_BIN")
    with tempfile.TemporaryDirectory(prefix="cudacheck-") as tmp:
        cubin_path = _materialize_input(tmp, "input", cubin, ".cubin")
        argv = [exe, "inspect", "contract"]
        if arch:
            argv.extend(["-arch", arch])
        if symbol:
            argv.extend(["-symbol", symbol])
        if require:
            req_str = require if isinstance(require, str) else ",".join(require)
            argv.extend(["-require", req_str])
        if sass is not None:
            sass_path = _materialize_input(tmp, "input", sass, ".sass")
            argv.extend(["-sass", sass_path])
        if max_bytes is not None:
            argv.extend(["-max-bytes", str(_as_int(max_bytes, "max_bytes"))])
        argv.append(cubin_path)

        proc = _run_cli(argv, timeout=timeout)

    if proc.returncode not in (0, 1):
        raise CudaCheckError(
            f"cudabin inspect contract failed (exit {proc.returncode}): {proc.stderr.strip()}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CudaCheckError(
            f"cudabin inspect contract emitted invalid JSON: {exc}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        ) from exc

    return ContractResult(
        complete=bool(payload.get("complete", False)) and proc.returncode == 0,
        exit_code=proc.returncode,
        cubin_sha256=str(payload.get("cubin_sha256", "")),
        target=str(payload.get("target", "")),
        encodings_verified=bool(payload.get("encodings_verified", False)),
        kernels=list(payload.get("kernels") or []),
        raw=payload,
        stderr=proc.stderr,
    )


def sass_equiv(
    before: PathOrBytes,
    after: PathOrBytes,
    *,
    before_sass: PathOrBytes | None = None,
    after_sass: PathOrBytes | None = None,
    cudabin_bin: str | os.PathLike[str] | None = None,
    timeout: float = 60.0,
) -> EquivResult:
    """Run `cudabin sassequiv -json` on two `.sass` or `.cubin` inputs."""
    exe = _resolve_binary("cudabin", cudabin_bin, "CUDABIN_BIN")
    with tempfile.TemporaryDirectory(prefix="cudacheck-") as tmp:
        b_suf = _infer_equiv_suffix(before) if isinstance(before, bytes) else ".cubin"
        a_suf = _infer_equiv_suffix(after) if isinstance(after, bytes) else ".cubin"
        before_path = _materialize_input(tmp, "before", before, b_suf, force_copy=before_sass is not None)
        after_path = _materialize_input(tmp, "after", after, a_suf, force_copy=after_sass is not None)
        if before_sass is not None:
            side_b = Path(tmp) / "before.sass"
            if isinstance(before_sass, bytes):
                side_b.write_bytes(before_sass)
            else:
                shutil.copyfile(os.fspath(before_sass), side_b)
        if after_sass is not None:
            side_a = Path(tmp) / "after.sass"
            if isinstance(after_sass, bytes):
                side_a.write_bytes(after_sass)
            else:
                shutil.copyfile(os.fspath(after_sass), side_a)
        argv = [exe, "sassequiv", "-json", before_path, after_path]
        proc = _run_cli(argv, timeout=timeout)

    if proc.returncode not in (0, 1, 3):
        raise CudaCheckError(
            f"cudabin sassequiv failed (exit {proc.returncode}): {proc.stderr.strip()}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        # Exit 1 with stderr and empty stdout signals an unreadable/refused input file.
        raise CudaCheckError(
            f"cudabin sassequiv failed (exit {proc.returncode}): {proc.stderr.strip()}",
            exit_code=proc.returncode,
            stderr=proc.stderr,
        )
    functions: list[dict[str, Any]] = []
    for ln in lines:
        try:
            functions.append(json.loads(ln))
        except json.JSONDecodeError as exc:
            raise CudaCheckError(
                f"cudabin sassequiv emitted invalid JSON line {ln!r}: {exc}",
                exit_code=proc.returncode,
                stderr=proc.stderr,
            ) from exc

    verdict_by_code = {0: "equal", 1: "different", 3: "unknown"}
    return EquivResult(
        exit_code=proc.returncode,
        verdict=verdict_by_code[proc.returncode],
        functions=functions,
    )
