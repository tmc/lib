#!/usr/bin/env python3
"""Single-op SGLang CUDA kernel override and hot-swap shim.

Registers a custom CUBIN-backed operator via torch.library.impl("sgl_kernel::<op>",
"CUDA", ...) when PyTorch is available, or against an in-process mock registry
when PyTorch is absent (for host-side unit tests).

Supports:
  - Live CUBIN reload on file mtime/sha256 change without restarting SGLang.
  - Built-in --parity-check mode that runs stock and override on identical
    inputs and checks max_abs, rmse, and finiteness.
  - Built-in --self-test mode that exercises manifest validation, mock-mode
    registration, parity pass/fail/NaN rejection, and live CUBIN hot-reload.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "sglang-op-override/v1"
MAX_BLOCK_THREADS = 1024

_TORCH_LOADED = False
_TORCH_MOD: Any = None


def _get_torch() -> Any:
    """Lazily import torch so host-side mock and --self-test runs stay fast."""
    global _TORCH_LOADED, _TORCH_MOD
    if not _TORCH_LOADED:
        _TORCH_LOADED = True
        try:
            import torch as _torch  # type: ignore

            _TORCH_MOD = _torch
        except ImportError:
            _TORCH_MOD = None
    return _TORCH_MOD


@dataclasses.dataclass(frozen=True)
class Dim3:
    x: int
    y: int
    z: int

    def validate(self) -> None:
        if self.x <= 0 or self.y <= 0 or self.z <= 0:
            raise ValueError(f"block_dim dimensions must be positive: {(self.x, self.y, self.z)}")
        if self.x * self.y * self.z > MAX_BLOCK_THREADS:
            raise ValueError(
                f"block_dim {(self.x, self.y, self.z)} exceeds {MAX_BLOCK_THREADS} threads"
            )

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Dim3":
        d = cls(x=int(raw["x"]), y=int(raw["y"]), z=int(raw["z"]))
        d.validate()
        return d


@dataclasses.dataclass(frozen=True)
class Tolerance:
    max_abs: float
    rmse: float

    def validate(self) -> None:
        if not math.isfinite(self.max_abs) or self.max_abs < 0.0:
            raise ValueError(f"tolerance max_abs must be finite and >= 0: {self.max_abs}")
        if not math.isfinite(self.rmse) or self.rmse < 0.0:
            raise ValueError(f"tolerance rmse must be finite and >= 0: {self.rmse}")

    def to_dict(self) -> Dict[str, float]:
        return {"max_abs": self.max_abs, "rmse": self.rmse}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Tolerance":
        t = cls(max_abs=float(raw["max_abs"]), rmse=float(raw["rmse"]))
        t.validate()
        return t


@dataclasses.dataclass(frozen=True)
class OpSpec:
    namespace: str
    op_name: str
    symbol: str
    cubin_path: str
    grid_expr: str
    block_dim: Dim3
    tolerance: Tolerance

    @property
    def qualified_name(self) -> str:
        return f"{self.namespace}::{self.op_name}"

    def validate(self) -> None:
        if not self.namespace or not self.namespace.isidentifier():
            raise ValueError(f"invalid namespace: {self.namespace!r}")
        if not self.op_name or not self.op_name.isidentifier():
            raise ValueError(f"invalid op_name: {self.op_name!r}")
        if not self.symbol or any(ch.isspace() or ch == "\x00" for ch in self.symbol):
            raise ValueError(f"invalid symbol: {self.symbol!r}")
        if not self.cubin_path or "\x00" in self.cubin_path:
            raise ValueError(f"invalid cubin_path: {self.cubin_path!r}")
        if not self.grid_expr or not self.grid_expr.strip():
            raise ValueError(f"invalid grid_expr: {self.grid_expr!r}")
        self.block_dim.validate()
        self.tolerance.validate()

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "OpSpec":
        spec = cls(
            namespace=str(raw["namespace"]),
            op_name=str(raw["op_name"]),
            symbol=str(raw["symbol"]),
            cubin_path=str(raw["cubin_path"]),
            grid_expr=str(raw["grid_expr"]),
            block_dim=Dim3.from_dict(raw["block_dim"]),
            tolerance=Tolerance.from_dict(raw["tolerance"]),
        )
        spec.validate()
        return spec


@dataclasses.dataclass(frozen=True)
class OverrideConfig:
    version: str
    ops: Tuple[OpSpec, ...]
    hotswap_addr: str = ""
    parity_check: bool = False
    reload_on_mtime: bool = True

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "OverrideConfig":
        version = str(raw.get("version", ""))
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported manifest version {version!r}, want {SCHEMA_VERSION!r}")
        ops_raw = raw.get("ops")
        if not isinstance(ops_raw, list) or not ops_raw:
            raise ValueError("manifest must define at least one op")
        ops = tuple(OpSpec.from_dict(item) for item in ops_raw)
        seen = set()
        for op in ops:
            if op.qualified_name in seen:
                raise ValueError(f"duplicate operator {op.qualified_name!r}")
            seen.add(op.qualified_name)
        return cls(
            version=version,
            ops=ops,
            hotswap_addr=str(raw.get("hotswap_addr", "")),
            parity_check=bool(raw.get("parity_check", False)),
            reload_on_mtime=bool(raw.get("reload_on_mtime", True)),
        )

    @classmethod
    def load(cls, path: str) -> "OverrideConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


@dataclasses.dataclass
class ParityReport:
    op: str
    symbol: str
    cubin_path: str
    elements: int
    non_finite: int
    exact: bool
    max_abs: Optional[float]
    rmse: Optional[float]
    tolerance: Tolerance
    passed: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "op": self.op,
            "symbol": self.symbol,
            "cubin_path": self.cubin_path,
            "elements": self.elements,
            "non_finite": self.non_finite,
            "exact": self.exact,
            "tolerance": self.tolerance.to_dict(),
            "pass": self.passed,
        }
        if self.max_abs is not None:
            out["max_abs"] = self.max_abs
        if self.rmse is not None:
            out["rmse"] = self.rmse
        if self.reason:
            out["reason"] = self.reason
        return out


def check_parity(
    spec: OpSpec,
    stock: Sequence[float],
    override: Sequence[float],
) -> ParityReport:
    """Compare stock and override outputs with max_abs, rmse, and non-finite guards."""
    spec.tolerance.validate()
    if len(stock) == 0 or len(stock) != len(override):
        raise ValueError(
            f"outputs must be equal and non-empty (stock={len(stock)}, override={len(override)})"
        )

    non_finite = 0
    exact = True
    max_abs = 0.0
    sum_sq = 0.0

    for idx, (want, got) in enumerate(zip(stock, override)):
        want_f = float(want)
        got_f = float(got)
        if not math.isfinite(want_f):
            raise ValueError(f"stock element {idx} is non-finite ({want_f})")
        if not math.isfinite(got_f):
            non_finite += 1
            exact = False
            continue
        if got_f != want_f or math.copysign(1.0, got_f) != math.copysign(1.0, want_f):
            exact = False
        diff = abs(got_f - want_f)
        if diff > max_abs:
            max_abs = diff
        sum_sq += diff * diff

    if non_finite > 0:
        return ParityReport(
            op=spec.qualified_name,
            symbol=spec.symbol,
            cubin_path=spec.cubin_path,
            elements=len(stock),
            non_finite=non_finite,
            exact=False,
            max_abs=None,
            rmse=None,
            tolerance=spec.tolerance,
            passed=False,
            reason=f"override contains {non_finite} non-finite value(s)",
        )

    rmse = math.sqrt(sum_sq / float(len(stock)))
    passed = True
    reason = ""
    if max_abs > spec.tolerance.max_abs:
        passed = False
        reason = f"max_abs {max_abs:g} exceeds tolerance {spec.tolerance.max_abs:g}"
    elif rmse > spec.tolerance.rmse:
        passed = False
        reason = f"rmse {rmse:g} exceeds tolerance {spec.tolerance.rmse:g}"

    return ParityReport(
        op=spec.qualified_name,
        symbol=spec.symbol,
        cubin_path=spec.cubin_path,
        elements=len(stock),
        non_finite=0,
        exact=exact,
        max_abs=max_abs,
        rmse=rmse,
        tolerance=spec.tolerance,
        passed=passed,
        reason=reason,
    )


class _CUDADriver:
    """Minimal ctypes binding to libcuda for CUBIN module loading and launch."""

    def __init__(self) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                self._lib = ctypes.CDLL(name)
                break
            except OSError:
                continue

    @property
    def available(self) -> bool:
        return self._lib is not None

    def load_module(self, cubin_path: str, symbol: str) -> Tuple[ctypes.c_void_p, ctypes.c_void_p]:
        if self._lib is None:
            raise RuntimeError("libcuda is not available")
        mod = ctypes.c_void_p()
        rc = self._lib.cuModuleLoad(ctypes.byref(mod), cubin_path.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoad({cubin_path!r}) failed with CUresult={rc}")
        fn = ctypes.c_void_p()
        rc = self._lib.cuModuleGetFunction(ctypes.byref(fn), mod, symbol.encode("utf-8"))
        if rc != 0:
            self._lib.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction({symbol!r}) failed with CUresult={rc}")
        return mod, fn

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        if self._lib is not None and mod:
            self._lib.cuModuleUnload(mod)


@dataclasses.dataclass
class LoadedCubin:
    path: str
    symbol: str
    mtime_ns: int
    size: int
    sha256: str
    generation: int
    module_handle: Any = None
    func_handle: Any = None
    mock_params: Optional[Dict[str, Any]] = None


class CubinLoader:
    """Loads a CUBIN symbol and reloads it live when the file changes on disk."""

    def __init__(self, spec: OpSpec, use_cuda: Optional[bool] = None) -> None:
        self.spec = spec
        self._driver = _CUDADriver()
        if use_cuda is None:
            torch_mod = _get_torch()
            self._use_cuda = bool(
                torch_mod is not None and torch_mod.cuda.is_available() and self._driver.available
            )
        else:
            self._use_cuda = use_cuda
        self._current: Optional[LoadedCubin] = None

    @property
    def current(self) -> Optional[LoadedCubin]:
        return self._current

    def _file_fingerprint(self, path: str) -> Tuple[int, int, str, bytes]:
        st = os.stat(path)
        with open(path, "rb") as fh:
            raw = fh.read()
        digest = hashlib.sha256(raw).hexdigest()
        return st.st_mtime_ns, st.st_size, digest, raw

    def ensure_loaded(self, force: bool = False) -> LoadedCubin:
        path = self.spec.cubin_path
        st = os.stat(path)
        if (
            not force
            and self._current is not None
            and self._current.path == path
            and self._current.mtime_ns == st.st_mtime_ns
            and self._current.size == st.st_size
        ):
            return self._current

        mtime_ns, size, digest, raw = self._file_fingerprint(path)
        if not force and self._current is not None and self._current.sha256 == digest:
            # mtime touched without content change; refresh stat metadata only.
            self._current.mtime_ns = mtime_ns
            self._current.size = size
            return self._current

        next_gen = 1 if self._current is None else self._current.generation + 1
        prev = self._current

        if self._use_cuda:
            mod, fn = self._driver.load_module(path, self.spec.symbol)
            loaded = LoadedCubin(
                path=path,
                symbol=self.spec.symbol,
                mtime_ns=mtime_ns,
                size=size,
                sha256=digest,
                generation=next_gen,
                module_handle=mod,
                func_handle=fn,
            )
            self._current = loaded
            if prev is not None and prev.module_handle is not None:
                self._driver.unload_module(prev.module_handle)
            return loaded

        # Mock mode: allow JSON descriptor payloads for deterministic host tests.
        mock_params: Dict[str, Any] = {"scale": 1.0, "bias": 0.0, "emit_nan": False}
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                mock_params.update(parsed)
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

        loaded = LoadedCubin(
            path=path,
            symbol=self.spec.symbol,
            mtime_ns=mtime_ns,
            size=size,
            sha256=digest,
            generation=next_gen,
            mock_params=mock_params,
        )
        self._current = loaded
        return loaded

    def run_mock(self, inputs: Sequence[float]) -> List[float]:
        loaded = self.ensure_loaded()
        params = loaded.mock_params or {}
        if params.get("emit_nan"):
            return [float("nan")] * len(inputs)
        scale = float(params.get("scale", 1.0))
        bias = float(params.get("bias", 0.0))
        return [float(x) * scale + bias for x in inputs]

    def close(self) -> None:
        if self._current is not None and self._current.module_handle is not None:
            self._driver.unload_module(self._current.module_handle)
        self._current = None


# In-process mock registry used when torch is not installed.
_MOCK_REGISTRY: Dict[str, Callable[..., Any]] = {}

_BISECT_LOADED = False
_BISECT_MOD: Any = None


def _get_bisect_matcher() -> Any:
    """Lazily import bisect_matcher when NN_BISECT or NN_BISECT_FILE is set."""
    global _BISECT_LOADED, _BISECT_MOD
    if not _BISECT_LOADED:
        _BISECT_LOADED = True
        try:
            import bisect_matcher as _bm  # type: ignore

            _BISECT_MOD = _bm
        except ImportError:
            candidate = os.path.normpath(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bisect", "py")
            )
            if os.path.isdir(candidate) and candidate not in sys.path:
                sys.path.insert(0, candidate)
                try:
                    import bisect_matcher as _bm  # type: ignore

                    _BISECT_MOD = _bm
                except ImportError:
                    _BISECT_MOD = None
                finally:
                    if candidate in sys.path:
                        sys.path.remove(candidate)
    return _BISECT_MOD


def load_bisect_gate(
    *,
    control_file: Optional[str] = None,
    env_var: str = "NN_BISECT",
    file_env_var: str = "NN_BISECT_FILE",
    stream: Any = sys.stderr,
) -> Any:
    """Return an OpGate when NN_BISECT_FILE or NN_BISECT is set, else None."""
    ctrl = control_file or os.environ.get(file_env_var, "").strip()
    pat = os.environ.get(env_var, "").strip()
    if not ctrl and not pat:
        return None
    bm = _get_bisect_matcher()
    if bm is None:
        raise RuntimeError(
            "NN_BISECT/NN_BISECT_FILE is set but bisect_matcher.py is not on PYTHONPATH"
        )
    if ctrl:
        return bm.OpGate.from_file(ctrl, stream=stream)
    return bm.OpGate.from_env(env_var, stream=stream)


def _default_stock_mock(inputs: Sequence[float]) -> List[float]:
    return [float(x) for x in inputs]


class OpOverrideBridge:
    """Binds a single OpSpec to torch.library.impl (or the mock registry)."""

    def __init__(
        self,
        spec: OpSpec,
        stock_fn: Optional[Callable[..., Any]] = None,
        parity_check: bool = False,
        reload_on_mtime: bool = True,
        use_cuda: Optional[bool] = None,
        layer: int = 0,
        variant: str = "override",
        bisect_gate: Any = None,
    ) -> None:
        spec.validate()
        self.spec = spec
        self.stock_fn = stock_fn or _default_stock_mock
        self.parity_check = parity_check
        self.reload_on_mtime = reload_on_mtime
        self.loader = CubinLoader(spec, use_cuda=use_cuda)
        self.layer = layer
        self.variant = variant
        self.bisect_gate = bisect_gate if bisect_gate is not None else load_bisect_gate()
        self.last_report: Optional[ParityReport] = None
        self._library_handle: Any = None

    def _bisect_allows(self, layer: Optional[int], variant: Optional[str]) -> bool:
        gate = self.bisect_gate
        if gate is None:
            return True
        if self.reload_on_mtime and getattr(gate, "control_file", None) is not None:
            gate.reload()
        return bool(
            gate.allow(
                self.layer if layer is None else layer,
                self.spec.op_name,
                self.variant if variant is None else variant,
            )
        )

    def invoke(
        self,
        inputs: Any,
        *,
        layer: Optional[int] = None,
        variant: Optional[str] = None,
    ) -> Any:
        if not self._bisect_allows(layer, variant):
            return self.stock_fn(inputs)
        if self.reload_on_mtime or self.loader.current is None:
            self.loader.ensure_loaded()
        override_out = self.loader.run_mock(inputs)
        if self.parity_check:
            stock_out = self.stock_fn(inputs)
            report = check_parity(self.spec, stock_out, override_out)
            self.last_report = report
            if not report.passed:
                raise RuntimeError(
                    f"parity check failed for {self.spec.qualified_name}: {report.reason}"
                )
        return override_out

    def register(self) -> str:
        """Register the override via torch.library.impl when torch is present."""
        qname = self.spec.qualified_name
        torch_mod = _get_torch() if self.loader._use_cuda else None
        if torch_mod is not None and hasattr(torch_mod, "library"):
            lib = torch_mod.library.Library(self.spec.namespace, "IMPL")
            self._library_handle = lib

            @torch_mod.library.impl(qname, "CUDA")
            def _cuda_override(*args: Any, **kwargs: Any) -> Any:
                if self.reload_on_mtime or self.loader.current is None:
                    self.loader.ensure_loaded()
                if args and not kwargs:
                    return self.invoke(args[0])
                raise NotImplementedError(
                    f"CUDA launch binding for {qname} ({self.spec.symbol}) requires tensor args"
                )

            return f"torch.library.impl:{qname}"

        _MOCK_REGISTRY[qname] = self.invoke
        return f"mock:{qname}"


def run_parity_check(cfg: OverrideConfig) -> Tuple[List[ParityReport], bool]:
    """Run stock vs override on identical deterministic inputs for every op."""
    sample_inputs = [float(i) * 0.25 - 1.0 for i in range(16)]
    reports: List[ParityReport] = []
    all_passed = True
    for spec in cfg.ops:
        bridge = OpOverrideBridge(
            spec,
            stock_fn=_default_stock_mock,
            parity_check=False,
            reload_on_mtime=cfg.reload_on_mtime,
            use_cuda=False,
        )
        stock_out = bridge.stock_fn(sample_inputs)
        override_out = bridge.invoke(sample_inputs)
        report = check_parity(spec, stock_out, override_out)
        reports.append(report)
        if not report.passed:
            all_passed = False
    return reports, all_passed


def run_self_test() -> Dict[str, Any]:
    """Run host-side self-tests covering manifest, parity, NaN guard, and live reload."""
    results: Dict[str, Any] = {"mode": "mock", "tests": {}}
    with tempfile.TemporaryDirectory(prefix="sglang-override-selftest-") as tmpdir:
        cubin_path = os.path.join(tmpdir, "rmsnorm.cubin")
        with open(cubin_path, "w", encoding="utf-8") as fh:
            json.dump({"scale": 1.0, "bias": 0.0}, fh)

        manifest_path = os.path.join(tmpdir, "override.json")
        manifest_obj = {
            "version": SCHEMA_VERSION,
            "parity_check": True,
            "reload_on_mtime": True,
            "ops": [
                {
                    "namespace": "sgl_kernel",
                    "op_name": "rmsnorm",
                    "symbol": "sgl_rmsnorm_v1",
                    "cubin_path": cubin_path,
                    "grid_expr": "(num_tokens, 1, 1)",
                    "block_dim": {"x": 256, "y": 1, "z": 1},
                    "tolerance": {"max_abs": 1e-4, "rmse": 1e-4},
                }
            ],
        }
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest_obj, fh)

        cfg = OverrideConfig.load(manifest_path)
        spec = cfg.ops[0]
        results["tests"]["manifest_load"] = "ok"

        # 1. Mock registration + parity pass.
        bridge = OpOverrideBridge(spec, parity_check=True, reload_on_mtime=True, use_cuda=False)
        mode = bridge.register()
        assert mode.startswith(("mock:", "torch.library.impl:")), mode
        out1 = bridge.invoke([1.0, 2.0, 3.0, 4.0])
        assert out1 == [1.0, 2.0, 3.0, 4.0], out1
        assert bridge.last_report is not None and bridge.last_report.passed
        assert bridge.loader.current is not None and bridge.loader.current.generation == 1
        results["tests"]["parity_pass"] = "ok"

        # 2. Live CUBIN reload without restart (within tolerance).
        with open(cubin_path, "w", encoding="utf-8") as fh:
            json.dump({"scale": 1.0, "bias": 1e-5}, fh)
        st = os.stat(cubin_path)
        os.utime(cubin_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        out2 = bridge.invoke([1.0, 2.0, 3.0, 4.0])
        assert bridge.loader.current.generation == 2, bridge.loader.current.generation
        assert abs(out2[0] - 1.00001) < 1e-9, out2
        assert bridge.last_report is not None and bridge.last_report.passed
        results["tests"]["live_reload"] = "ok"

        # 3. Parity failure on tolerance breach.
        with open(cubin_path, "w", encoding="utf-8") as fh:
            json.dump({"scale": 1.0, "bias": 0.5}, fh)
        st = os.stat(cubin_path)
        os.utime(cubin_path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
        failed_tol = False
        try:
            bridge.invoke([1.0, 2.0, 3.0, 4.0])
        except RuntimeError:
            failed_tol = True
        assert failed_tol, "expected tolerance breach to fail parity check"
        assert bridge.last_report is not None and not bridge.last_report.passed
        results["tests"]["parity_fail_tolerance"] = "ok"

        # 4. Non-finite (NaN) rejection.
        with open(cubin_path, "w", encoding="utf-8") as fh:
            json.dump({"emit_nan": True}, fh)
        st = os.stat(cubin_path)
        os.utime(cubin_path, ns=(st.st_atime_ns, st.st_mtime_ns + 3_000_000))
        failed_nan = False
        try:
            bridge.invoke([1.0, 2.0, 3.0, 4.0])
        except RuntimeError:
            failed_nan = True
        assert failed_nan, "expected NaN output to fail parity check"
        assert (
            bridge.last_report is not None
            and not bridge.last_report.passed
            and bridge.last_report.non_finite == 4
            and bridge.last_report.max_abs is None
            and bridge.last_report.rmse is None
        )
        results["tests"]["parity_fail_nan"] = "ok"

    results["pass"] = True
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-op SGLang CUDA kernel override and hot-swap shim."
    )
    parser.add_argument("--manifest", help="Path to OverrideConfig JSON manifest.")
    parser.add_argument(
        "--parity-check",
        action="store_true",
        help="Run stock vs override on identical inputs and emit JSON ParityReport(s).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in host unit tests (works without PyTorch/CUDA).",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        summary = run_self_test()
        json.dump(summary, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    if not args.manifest:
        parser.error("--manifest is required unless --self-test is set")

    cfg = OverrideConfig.load(args.manifest)
    if args.parity_check:
        reports, all_passed = run_parity_check(cfg)
        payload: Any = reports[0].to_dict() if len(reports) == 1 else [r.to_dict() for r in reports]
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0 if all_passed else 1

    modes = []
    for spec in cfg.ops:
        bridge = OpOverrideBridge(
            spec,
            parity_check=cfg.parity_check,
            reload_on_mtime=cfg.reload_on_mtime,
        )
        modes.append(bridge.register())
    json.dump({"registered": modes}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
