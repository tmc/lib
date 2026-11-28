"""Unit tests and mock no-restart control-file server/probe for bisect_matcher."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import socket
import socketserver
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bisect_matcher as bm  # noqa: E402


class TestBisectMatcher(unittest.TestCase):
    def test_hash64_types_and_determinism(self) -> None:
        h1 = bm.hash64("nn.layer", 17, "attn", "fast_fp8")
        h2 = bm.hash64("nn.layer", 17, "attn", "fast_fp8")
        self.assertEqual(h1, h2)
        self.assertEqual(
            bm.hash64("nn.layer", [17], ("attn", b"fast_fp8")),
            h1,
        )
        self.assertNotEqual(h1, bm.hash64("nn.layer", 18, "attn", "fast_fp8"))
        with self.assertRaises(TypeError):
            bm.hash64(True)
        with self.assertRaises(TypeError):
            bm.hash64(1.5)

    def test_patterns_and_flags(self) -> None:
        h = bm.hash64("nn.layer", 3, "qkv", "fast_fp8")
        self.assertTrue(bm.Matcher("").should_enable(h))
        self.assertFalse(bm.Matcher("").should_print(h))

        m_y = bm.Matcher("y")
        self.assertTrue(m_y.should_enable(h))
        self.assertTrue(m_y.should_print(h))
        self.assertTrue(m_y.marker_only())

        m_n = bm.Matcher("n")
        self.assertFalse(m_n.should_enable(h))
        self.assertTrue(m_n.should_print(h))

        m_qn = bm.Matcher("qn")
        self.assertFalse(m_qn.should_enable(h))
        self.assertFalse(m_qn.should_print(h))

        m_v = bm.Matcher("v!y")
        self.assertFalse(m_v.should_enable(h))
        self.assertTrue(m_v.should_print(h))
        self.assertFalse(m_v.marker_only())

        m_hex = bm.Matcher(f"x{h:016x}")
        self.assertTrue(m_hex.should_enable(h))
        self.assertFalse(m_hex.should_enable(h ^ 1))

        m_sub = bm.Matcher(f"-{h & 1}")
        self.assertFalse(m_sub.should_enable(h))
        self.assertTrue(m_sub.should_enable(h ^ 1))

    def test_invalid_patterns(self) -> None:
        for bad in ("q", "v", "!", "0+1-01+001", "y0", "2", "z", "x" + "f" * 17, "+"):
            with self.subTest(pattern=bad):
                with self.assertRaises(ValueError):
                    bm.Matcher(bad)

    def test_from_env_and_from_file(self) -> None:
        var = "NN_BISECT_UNITTEST_VAR"
        old = os.environ.pop(var, None)
        try:
            self.assertIsNone(bm.from_env(var))
            os.environ[var] = "vy"
            m = bm.from_env(var)
            self.assertIsNotNone(m)
            assert m is not None
            self.assertFalse(m.marker_only())
        finally:
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "control.txt"
            self.assertIsNone(bm.from_file(p))
            p.write_text("  \n", encoding="utf-8")
            self.assertIsNone(bm.from_file(p))
            p.write_text("vn\n", encoding="utf-8")
            m = bm.from_file(p)
            self.assertIsNotNone(m)
            assert m is not None
            self.assertFalse(m.should_enable(0))
            self.assertFalse(m.marker_only())

    def test_gate_and_op_gate_no_restart(self) -> None:
        called = 0

        def desc() -> str:
            nonlocal called
            called += 1
            return "should-not-run"

        buf = io.StringIO()
        self.assertTrue(bm.gate(None, buf, desc, "nn.layer", 0, "attn", "fast"))
        self.assertEqual(called, 0)
        self.assertEqual(buf.getvalue(), "")

        self.assertTrue(bm.gate(bm.Matcher("y"), buf, desc, "nn.layer", 0, "attn", "fast"))
        self.assertEqual(called, 0)
        self.assertIn("[bisect-match 0x", buf.getvalue())

        with tempfile.TemporaryDirectory() as td:
            ctrl = Path(td) / "nn_bisect.pat"
            ctrl.write_text("vy\n", encoding="utf-8")
            og = bm.OpGate.from_file(ctrl)
            out1 = io.StringIO()
            # Same (layer, op, variant) called twice produces identical decision/marker (no visit count).
            self.assertTrue(og.allow(17, "attn", "fast_fp8", stream=out1))
            out2 = io.StringIO()
            self.assertTrue(og.allow(17, "attn", "fast_fp8", stream=out2))
            self.assertEqual(out1.getvalue(), out2.getvalue())
            self.assertIn("nn.layer layer=17 op=attn variant=fast_fp8", out1.getvalue())

            # Switch pattern in-place without recreating OpGate or restarting server.
            ctrl.write_text("n\n", encoding="utf-8")
            og.reload()
            out3 = io.StringIO()
            self.assertFalse(og.allow(17, "attn", "fast_fp8", stream=out3))


def _dump_hashes() -> int:
    req = json.loads(sys.stdin.read())
    patterns: list[str] = req["patterns"]
    matchers = {pat: bm.Matcher(pat) for pat in patterns}
    rows = []
    for keys in req["cases"]:
        h = bm.hash64(*keys)
        matches = {}
        for pat, m in matchers.items():
            matches[pat] = {
                "enable": m.should_enable(h),
                "print": m.should_print(h),
                "marker_only": m.marker_only(),
            }
        rows.append(
            {
                "hash_hex": f"{h:016x}",
                "marker": bm.marker(h),
                "matches": matches,
            }
        )
    sys.stdout.write(json.dumps({"rows": rows}))
    return 0


def _parse_planted(spec: str) -> list[tuple[int, str, str]]:
    sites = []
    for part in spec.split(","):
        layer_s, op, variant = part.strip().split(":")
        sites.append((int(layer_s), op, variant))
    return sites


def _serve_control_file(control_path: str, ready_path: str, planted_spec: str) -> int:
    planted = _parse_planted(planted_spec)
    op_gate = bm.OpGate.from_file(control_path)
    lock = threading.Lock()
    state = {"requests": 0, "pid": os.getpid()}
    ops = ("rmsnorm", "qkv", "attn", "mlp")

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline().decode("utf-8").strip()
            if line == "STATUS":
                with lock:
                    resp = dict(state)
                self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                return
            if line == "QUIT":
                with lock:
                    resp = dict(state)
                self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            with lock:
                state["requests"] += 1
                req_num = state["requests"]
                op_gate.reload()
                buf = io.StringIO()
                enabled: set[tuple[int, str, str]] = set()
                for layer in range(32):
                    for op in ops:
                        variant = "fast_fp8"
                        if op_gate.allow(layer, op, variant, stream=buf):
                            enabled.add((layer, op, variant))
                # Deterministic 512-token greedy check: flips token 40 iff ALL planted sites are enabled.
                flipped = all(site in enabled for site in planted)
                resp = {
                    "ok": not flipped,
                    "match_lines": buf.getvalue(),
                    "pid": state["pid"],
                    "requests": req_num,
                }
            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True

    with Server(("127.0.0.1", 0), Handler) as srv:
        host, port = srv.server_address
        ready_tmp = f"{ready_path}.tmp"
        Path(ready_tmp).write_text(f"{host}:{port}\n", encoding="utf-8")
        os.replace(ready_tmp, ready_path)
        srv.serve_forever()
    return 0


def _probe_control_file() -> int:
    pattern = os.environ.get("NN_BISECT", "")
    control_path = os.environ["NN_BISECT_FILE"]
    server_addr = os.environ["NN_BISECT_SERVER"]

    tmp_path = f"{control_path}.{os.getpid()}.tmp"
    Path(tmp_path).write_text(pattern + "\n", encoding="utf-8")
    os.replace(tmp_path, control_path)

    host, port_s = server_addr.rsplit(":", 1)
    with socket.create_connection((host, int(port_s)), timeout=10) as sock:
        sock.sendall(b"RUN\n")
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    resp = json.loads(data.decode("utf-8"))
    if resp["match_lines"]:
        sys.stderr.write(resp["match_lines"])
        sys.stderr.flush()
    return 0 if resp["ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dump-hashes", action="store_true")
    parser.add_argument("--serve-control-file")
    parser.add_argument("--ready-file")
    parser.add_argument("--planted")
    parser.add_argument("--probe-control-file", action="store_true")
    args, rest = parser.parse_known_args()
    if args.dump_hashes:
        return _dump_hashes()
    if args.serve_control_file:
        return _serve_control_file(args.serve_control_file, args.ready_file, args.planted)
    if args.probe_control_file:
        return _probe_control_file()
    unittest.main(argv=[sys.argv[0]] + rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
