"""Unit and end-to-end tests for SGLang PL20 exact4 bisect overlay wiring."""

from __future__ import annotations

import io
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bisect_matcher as bm  # noqa: E402
import sglang_exact4_overlay as ov  # noqa: E402

_MARKER_RE = re.compile(r"\[bisect-match 0x([0-9a-f]{16})\](?: (.*))?")


class MockExact4Server:
    """Long-lived mock SGLang PL20 server exercising all 4 exact4 op families.

    A single server instance serves every bisect trial via NN_BISECT_FILE
    without restarting. A greedy token flip occurs iff ALL planted
    (layer, op, variant) sites execute their fast path.
    """

    def __init__(
        self,
        control_file: Path,
        planted: set[tuple[int, str, str]],
        *,
        num_layers: int = 32,
        variant: str = ov.DEFAULT_VARIANT,
    ) -> None:
        self.overlay = ov.Exact4BisectOverlay(control_file=control_file)
        self.planted = set(planted)
        self.num_layers = num_layers
        self.variant = variant
        self.requests = 0
        self.pid = os.getpid()

    def run_greedy_check(self) -> tuple[bool, str]:
        """Run one deterministic greedy check across all layers and exact4 ops."""
        self.requests += 1
        self.overlay.begin_request()
        buf = io.StringIO()
        enabled: set[tuple[int, str, str]] = set()
        with self.overlay.capture_stream(buf):
            for layer in range(self.num_layers):
                for op in ov.EXACT4_OPS:
                    used_fast = self.overlay.dispatch(
                        layer,
                        op,
                        lambda: True,
                        lambda: False,
                        variant=self.variant,
                    )
                    if used_fast:
                        enabled.add((layer, op, self.variant))
        flipped = bool(self.planted) and self.planted.issubset(enabled)
        return (not flipped), buf.getvalue()


def _parse_markers(output: str) -> set[int]:
    hashes: set[int] = set()
    for line in output.splitlines():
        m = _MARKER_RE.search(line)
        if m:
            hashes.add(int(m.group(1), 16))
    return hashes


def _bisect_via_control_file(
    server: MockExact4Server,
    control_file: Path,
    *,
    maxset: int = 2,
) -> list[str]:
    """Drive cmd/bisect's bit-prefix search over NN_BISECT_FILE without restart.

    Supports both single-site (maxset=1) and interacting-pair (maxset=2)
    isolation, returning verbose description lines for the minimal failing set.
    """

    def trial(pattern: str) -> tuple[bool, str]:
        ov.write_pattern_atomic(control_file, pattern)
        return server.run_greedy_check()

    ok_y, _ = trial("y")
    ok_n, _ = trial("n")
    if ok_y or not ok_n:
        raise AssertionError(f"expected y=fail, n=pass; got y={ok_y}, n={ok_n}")

    def find_one(fixed_hex: list[str]) -> Optional[int]:
        # Fixed sites are always enabled; binary-search suffix bits for one more site.
        def make_pat(suffix: str) -> str:
            parts = [f"x{h}" for h in fixed_hex]
            if suffix:
                parts.append(suffix)
            return "+".join(parts)

        suffix = ""
        for _ in range(64):
            # Test with bit 0 vs bit 1 prepended to suffix.
            ok0, out0 = trial(make_pat("0" + suffix))
            if not ok0:
                suffix = "0" + suffix
                hashes = _parse_markers(out0) - {int(h, 16) for h in fixed_hex}
                if len(hashes) == 1:
                    h = next(iter(hashes))
                    ok_exact, _ = trial(make_pat(f"x{h:016x}"))
                    if not ok_exact:
                        return h
                continue
            ok1, out1 = trial(make_pat("1" + suffix))
            if not ok1:
                suffix = "1" + suffix
                hashes = _parse_markers(out1) - {int(h, 16) for h in fixed_hex}
                if len(hashes) == 1:
                    h = next(iter(hashes))
                    ok_exact, _ = trial(make_pat(f"x{h:016x}"))
                    if not ok_exact:
                        return h
                continue
            # Neither half fails alone: need an interacting site from the other half.
            return None
        return None

    # Try single-site isolation first.
    single = find_one([])
    if single is not None:
        _, out = trial(f"vx{single:016x}")
        return [line.strip() for line in out.splitlines() if line.strip()]

    if maxset < 2:
        raise AssertionError("failure requires >1 interacting site")

    # Find first member of an interacting pair by narrowing a prefix while keeping
    # the complement enabled, then finding the second member with the first fixed.
    suffix = ""
    first_hash: Optional[int] = None
    for _ in range(64):
        # Keep everything outside the narrowed half enabled: y - (0+suffix) vs y - (1+suffix).
        # If disabling (0+suffix) fixes the failure, a required site has suffix (0+suffix).
        ok_drop0, _ = trial(f"y-0{suffix}")
        if ok_drop0:
            suffix = "0" + suffix
        else:
            ok_drop1, _ = trial(f"y-1{suffix}")
            if not ok_drop1:
                raise AssertionError("failed to narrow interacting pair")
            suffix = "1" + suffix
        # Check how many sites match `suffix`.
        _, out_s = trial(suffix)
        cands = _parse_markers(out_s)
        if len(cands) == 1:
            first_hash = next(iter(cands))
            break

    if first_hash is None:
        raise AssertionError("could not isolate first interacting site")

    second_hash = find_one([f"{first_hash:016x}"])
    if second_hash is None:
        raise AssertionError("could not isolate second interacting site")

    pat = f"vx{first_hash:016x}+x{second_hash:016x}"
    ok_pair, out_pair = trial(pat)
    if ok_pair:
        raise AssertionError(f"isolated pair unexpectedly passed: {pat}")
    return [line.strip() for line in out_pair.splitlines() if line.strip()]


class TestExact4BisectOverlay(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (ov.ENV_BISECT, ov.ENV_BISECT_FILE, ov.ENV_BISECT_LOG)
        }
        for k in self._saved_env:
            os.environ.pop(k, None)
        ov.reset_default_overlay()

    def tearDown(self) -> None:
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        ov.reset_default_overlay()

    def test_zero_overhead_bypass_when_unset(self) -> None:
        overlay = ov.get_default_overlay()
        self.assertFalse(overlay.active)

        fast_calls = 0
        stock_calls = 0

        def fast_fn(x: int) -> int:
            nonlocal fast_calls
            fast_calls += 1
            return x + 1

        def stock_fn(x: int) -> int:
            nonlocal stock_calls
            stock_calls += 1
            return x - 1

        # wrap() returns fast_fn directly with zero wrapper indirection.
        wrapped = overlay.wrap(0, "rmsnorm", fast_fn, stock_fn)
        self.assertIs(wrapped, fast_fn)

        for op in ov.EXACT4_OPS:
            self.assertTrue(overlay.allow(12, op))
            self.assertEqual(overlay.dispatch(12, op, fast_fn, stock_fn, 10), 11)
        self.assertEqual(fast_calls, len(ov.EXACT4_OPS))
        self.assertEqual(stock_calls, 0)
        self.assertFalse(overlay.begin_request())

    def test_cuda_graph_safety_and_tp_rank_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = Path(td) / "bisect.pat"
            ov.write_pattern_atomic(ctrl, "v+0")

            # Simulate 4 TP ranks reading the same NN_BISECT_FILE across 8 decode steps.
            rank_overlays = [ov.Exact4BisectOverlay(control_file=ctrl) for _ in range(4)]
            baseline: dict[tuple[int, str], tuple[bool, str]] = {}

            for step in range(8):
                for rank, overlay in enumerate(rank_overlays):
                    for layer in range(16):
                        for op in ov.EXACT4_OPS:
                            buf = io.StringIO()
                            allowed = overlay.allow(layer, op, stream=buf)
                            got = (allowed, buf.getvalue())
                            key = (layer, op)
                            if key not in baseline:
                                baseline[key] = got
                            else:
                                self.assertEqual(
                                    got,
                                    baseline[key],
                                    f"divergence at step={step} rank={rank} layer={layer} op={op}",
                                )

    def test_all_four_op_helpers_and_log_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = Path(td) / "bisect.pat"
            log_file = Path(td) / "bisect.log"
            ov.write_pattern_atomic(ctrl, "vy")

            os.environ[ov.ENV_BISECT_FILE] = str(ctrl)
            os.environ[ov.ENV_BISECT_LOG] = str(log_file)
            overlay = ov.get_default_overlay()
            self.assertTrue(overlay.active)

            self.assertTrue(overlay.allow_rmsnorm(1))
            self.assertTrue(overlay.allow_topk(2))
            self.assertTrue(overlay.allow_moe_swiglu(3))
            self.assertTrue(overlay.allow_fa4_decode(4))

            log_text = log_file.read_text(encoding="utf-8")
            for layer, op in (
                (1, "rmsnorm"),
                (2, "topk"),
                (3, "moe_swiglu"),
                (4, "fa4_decode"),
            ):
                self.assertIn(f"nn.layer layer={layer} op={op} variant=exact4", log_text)

            # Switch to disable-all without restarting.
            ov.write_pattern_atomic(ctrl, "n")
            self.assertTrue(overlay.begin_request())
            self.assertFalse(overlay.allow_rmsnorm(1))
            self.assertFalse(overlay.allow_topk(2))
            self.assertFalse(overlay.allow_moe_swiglu(3))
            self.assertFalse(overlay.allow_fa4_decode(4))

    def test_atomic_replacement_and_missing_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = Path(td) / "control"
            with self.assertRaises(FileNotFoundError):
                ov.Exact4BisectOverlay(control_file=ctrl)
            ov.write_pattern_atomic(ctrl, "y")
            overlay = ov.Exact4BisectOverlay(control_file=ctrl)
            self.assertTrue(overlay.allow_rmsnorm(1))
            old = ctrl.stat()
            ov.write_pattern_atomic(ctrl, "n")
            os.utime(ctrl, ns=(old.st_atime_ns, old.st_mtime_ns))
            self.assertNotEqual(ctrl.stat().st_ino, old.st_ino)
            self.assertTrue(overlay.begin_request())
            self.assertFalse(overlay.allow_rmsnorm(1))
            ctrl.unlink()
            with self.assertRaises(FileNotFoundError):
                overlay.begin_request()

    def test_single_layer_flip_isolated_for_all_four_exact4_ops(self) -> None:
        planted_cases = [
            (3, "rmsnorm", "exact4"),
            (11, "topk", "exact4"),
            (19, "moe_swiglu", "exact4"),
            (27, "fa4_decode", "exact4"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for layer, op, variant in planted_cases:
                with self.subTest(layer=layer, op=op):
                    ctrl = Path(td) / f"ctrl_{op}.pat"
                    ov.write_pattern_atomic(ctrl, "y")
                    server = MockExact4Server(ctrl, {(layer, op, variant)})
                    start_pid = server.pid

                    lines = _bisect_via_control_file(server, ctrl, maxset=1)
                    self.assertEqual(len(lines), 1, lines)
                    want = f"nn.layer layer={layer} op={op} variant={variant}"
                    self.assertIn(want, lines[0])
                    self.assertEqual(server.pid, start_pid)
                    self.assertGreaterEqual(server.requests, 5)

    def test_two_layer_interacting_flip_isolated_without_restart(self) -> None:
        planted_pairs = [
            {(7, "rmsnorm", "exact4"), (19, "fa4_decode", "exact4")},
            {(3, "topk", "exact4"), (28, "moe_swiglu", "exact4")},
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, pair in enumerate(planted_pairs):
                with self.subTest(pair=sorted(pair)):
                    ctrl = Path(td) / f"ctrl_pair_{idx}.pat"
                    ov.write_pattern_atomic(ctrl, "y")
                    server = MockExact4Server(ctrl, pair)
                    start_pid = server.pid

                    lines = _bisect_via_control_file(server, ctrl, maxset=2)
                    joined = "\n".join(lines)
                    self.assertEqual(len(lines), 2, lines)
                    for layer, op, variant in pair:
                        want = f"nn.layer layer={layer} op={op} variant={variant}"
                        self.assertIn(want, joined)
                    self.assertEqual(server.pid, start_pid)
                    self.assertGreaterEqual(server.requests, 10)

    def test_sglang_override_bridge_bisect_integration(self) -> None:
        # Verify nvidia/x/host/sglangbridge/sglang_override.py respects NN_BISECT_FILE.
        bridge_dir = Path(__file__).resolve().parents[2] / "sglangbridge"
        sys.path.insert(0, str(bridge_dir))
        try:
            import sglang_override as so  # type: ignore
        finally:
            sys.path.pop(0)

        with tempfile.TemporaryDirectory() as td:
            cubin_path = Path(td) / "rmsnorm.cubin"
            cubin_path.write_text('{"scale": 2.0, "bias": 0.0}', encoding="utf-8")
            ctrl = Path(td) / "nn_bisect.pat"
            ov.write_pattern_atomic(ctrl, "vy")

            spec = so.OpSpec(
                namespace="sgl_kernel",
                op_name="rmsnorm",
                symbol="sgl_rmsnorm_v1",
                cubin_path=str(cubin_path),
                grid_expr="(num_tokens, 1, 1)",
                block_dim=so.Dim3(256, 1, 1),
                tolerance=so.Tolerance(1e-4, 1e-4),
            )
            buf = io.StringIO()
            gate = bm.OpGate.from_file(ctrl, stream=buf)
            bridge = so.OpOverrideBridge(
                spec,
                parity_check=False,
                reload_on_mtime=True,
                use_cuda=False,
                layer=5,
                variant="exact4",
                bisect_gate=gate,
            )

            # Allowed -> runs override (scale=2.0).
            self.assertEqual(bridge.invoke([1.0, 2.0]), [2.0, 4.0])
            self.assertIn("nn.layer layer=5 op=rmsnorm variant=exact4", buf.getvalue())

            # Switch pattern to 'n' without restart -> falls back to stock (identity).
            ov.write_pattern_atomic(ctrl, "n")
            self.assertEqual(bridge.invoke([1.0, 2.0]), [2.0, 4.0])
            bridge.begin_request()
            self.assertEqual(bridge.invoke([1.0, 2.0]), [1.0, 2.0])
            with self.assertRaisesRegex(ValueError, "host-mock"):
                so.OpOverrideBridge(spec, use_cuda=True)


if __name__ == "__main__":
    unittest.main()
