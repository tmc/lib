"""Stdlib-only Python matcher compatible with Go's internal/bisect and cmd/bisect.

Implements bit-exact FNV-1a 64-bit hashing, Go's y/n/v/q/!/+/-/x pattern syntax,
[bisect-match 0x...] wire markers, no-restart control-file reloads, and OpGate
keyed strictly on ("nn.layer", layer, op, variant) for CUDA-graph safety and
tensor-parallel rank symmetry.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Optional, TextIO

OFFSET64 = 14695981039346656037
PRIME64 = 1099511628211
MASK64 = (1 << 64) - 1


def _fnv_bytes(h: int, data: bytes) -> int:
    for b in data:
        h = ((h ^ b) * PRIME64) & MASK64
    return h


def _fnv_uint64(h: int, x: int) -> int:
    u = x & MASK64
    for _ in range(8):
        h = ((h ^ (u & 0xFF)) * PRIME64) & MASK64
        u >>= 8
    return h


def _hash_item(h: int, v: Any) -> int:
    if isinstance(v, bool):
        raise TypeError("bisect hash64: bool is not a supported key type")
    if isinstance(v, str):
        return _fnv_bytes(h, v.encode("utf-8"))
    if isinstance(v, (bytes, bytearray)):
        return _fnv_bytes(h, bytes(v))
    if isinstance(v, int):
        return _fnv_uint64(h, v)
    if isinstance(v, (list, tuple)):
        for item in v:
            h = _hash_item(h, item)
        return h
    raise TypeError(f"bisect hash64: unsupported key type {type(v).__name__}")


def hash64(*keys: Any) -> int:
    """Compute the 64-bit FNV-1a hash matching Go's bisect.Hash."""
    h = OFFSET64
    for k in keys:
        h = _hash_item(h, k)
    return h


def marker(h: int) -> str:
    """Return the hex match marker matching Go's bisect.Marker."""
    return f"[bisect-match 0x{h & MASK64:016x}]"


class Matcher:
    """Compiled form of a cmd/bisect PATTERN string."""

    def __init__(self, pattern: str) -> None:
        self.verbose = False
        self.quiet = False
        self.enable = True
        self._nil = False
        self._conds: list[tuple[int, int, bool]] = []
        if pattern == "":
            self._nil = True
            return
        p = pattern
        if p.startswith("q"):
            self.quiet = True
            p = p[1:]
            if not p:
                raise ValueError(f"invalid pattern syntax: {pattern}")
        while p.startswith("v"):
            self.verbose = True
            self.quiet = False
            p = p[1:]
            if not p:
                raise ValueError(f"invalid pattern syntax: {pattern}")
        while p.startswith("!"):
            self.enable = not self.enable
            p = p[1:]
            if not p:
                raise ValueError(f"invalid pattern syntax: {pattern}")
        if p == "n":
            self.enable = not self.enable
            p = "y"

        result = True
        bits = 0
        start = 0
        wid = 1
        for i in range(len(p) + 1):
            c = p[i] if i < len(p) else "-"
            if i == start and wid == 1 and c == "x":
                start = i + 1
                wid = 4
                continue
            if c in "01":
                bits = ((bits << wid) | (ord(c) - 48)) & MASK64
            elif c in "23456789":
                if wid != 4:
                    raise ValueError(f"invalid pattern syntax: {pattern}")
                bits = ((bits << 4) | (ord(c) - 48)) & MASK64
            elif c in "abcdefABCDEF":
                if wid != 4:
                    raise ValueError(f"invalid pattern syntax: {pattern}")
                bits = ((bits << 4) | int(c, 16)) & MASK64
            elif c == "y":
                if i + 1 < len(p) and p[i + 1] in "01":
                    raise ValueError(f"invalid pattern syntax: {pattern}")
                bits = 0
            elif c in "+-":
                if c == "+" and not result:
                    raise ValueError(f"invalid pattern syntax (+ after -): {pattern}")
                if i > 0:
                    n = (i - start) * wid
                    if n > 64:
                        raise ValueError(f"pattern bits too long: {pattern}")
                    if n <= 0:
                        raise ValueError(f"invalid pattern syntax: {pattern}")
                    if p[start] == "y":
                        n = 0
                    mask = ((1 << n) - 1) & MASK64
                    self._conds.append((mask, bits, result))
                elif c == "-":
                    self._conds.append((0, 0, True))
                bits = 0
                result = c == "+"
                start = i + 1
                wid = 1
            else:
                raise ValueError(f"invalid pattern syntax: {pattern}")

    def marker_only(self) -> bool:
        return not self.verbose

    def _match_result(self, h: int) -> bool:
        u = h & MASK64
        for mask, bits, res in reversed(self._conds):
            if (u & mask) == bits:
                return res
        return False

    def should_enable(self, h: int) -> bool:
        if self._nil:
            return True
        return self._match_result(h) == self.enable

    def should_print(self, h: int) -> bool:
        if self._nil or self.quiet:
            return False
        return self._match_result(h)

    @classmethod
    def from_env(cls, env_var: str) -> Optional[Matcher]:
        pat = os.environ.get(env_var, "")
        return None if not pat else cls(pat)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> Optional[Matcher]:
        if not path:
            return None
        try:
            pat = Path(path).read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        return None if not pat else cls(pat)


def from_env(env_var: str) -> Optional[Matcher]:
    return Matcher.from_env(env_var)


def from_file(path: str | os.PathLike[str]) -> Optional[Matcher]:
    return Matcher.from_file(path)


def gate(
    matcher: Optional[Matcher],
    stream: Optional[TextIO],
    desc_fn: Optional[Callable[[], str]],
    *keys: Any,
) -> bool:
    """Evaluate a bisect site, emitting a match line when requested."""
    if matcher is None:
        return True
    h = hash64(*keys)
    if matcher.should_print(h) and stream is not None:
        if matcher.marker_only() or desc_fn is None:
            stream.write(f"{marker(h)}\n")
        else:
            stream.write(f"{marker(h)} {desc_fn()}\n")
        stream.flush()
    return matcher.should_enable(h)


class OpGate:
    """CUDA-graph-safe, TP-symmetric gate keyed strictly on ("nn.layer", layer, op, variant)."""

    def __init__(
        self,
        matcher: Optional[Matcher] = None,
        stream: Optional[TextIO] = sys.stderr,
        control_file: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self.matcher = matcher
        self.stream = stream
        self.control_file = control_file
        self._lock = threading.Lock()
        self._file_sig: Optional[tuple[int, int, int, int, int]] = None

    @classmethod
    def from_env(cls, env_var: str, stream: Optional[TextIO] = sys.stderr) -> OpGate:
        return cls(matcher=from_env(env_var), stream=stream)

    @classmethod
    def from_file(
        cls, path: str | os.PathLike[str], stream: Optional[TextIO] = sys.stderr
    ) -> OpGate:
        gate = cls(stream=stream, control_file=path)
        gate.reload()
        return gate

    @staticmethod
    def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)

    def reload_if_changed(self, *, force: bool = False) -> bool:
        """Read and identify the same control file opened at this boundary."""
        if self.control_file is None:
            return False
        with self._lock:
            fd = os.open(self.control_file, os.O_RDONLY)
            with os.fdopen(fd, encoding="utf-8") as fh:
                sig = self._stat_sig(os.fstat(fh.fileno()))
                if not force and sig == self._file_sig:
                    return False
                pattern = fh.read().strip()
                if sig != self._stat_sig(os.fstat(fh.fileno())):
                    raise ValueError(f"bisect control file changed while reading: {self.control_file}")
                if not pattern:
                    raise ValueError(f"empty bisect control file: {self.control_file}")
                self.matcher = Matcher(pattern)
                self._file_sig = sig
                return True

    def reload(self) -> Optional[Matcher]:
        """Reload pattern from control_file without restarting the process."""
        self.reload_if_changed(force=True)
        with self._lock:
            return self.matcher

    def allow(
        self,
        layer: int,
        op: str,
        variant: str,
        *,
        stream: Optional[TextIO] = None,
    ) -> bool:
        with self._lock:
            matcher = self.matcher
            out = self.stream if stream is None else stream
        if matcher is None and self.control_file is not None:
            raise RuntimeError(f"unloaded bisect control file: {self.control_file}")
        return gate(
            matcher,
            out,
            lambda: f"nn.layer layer={layer} op={op} variant={variant}",
            "nn.layer",
            layer,
            op,
            variant,
        )
