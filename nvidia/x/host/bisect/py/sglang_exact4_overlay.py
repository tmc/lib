"""Drop-in bisect adapter for SGLang PL20 exact4 overlay sites.

Wires bisect_matcher.OpGate into the four exact4 op families
(rmsnorm, topk, moe_swiglu, fa4_decode) with:
  - Strict ("nn.layer", layer, op, variant) keying: no visit count, no decode
    step, and no TP rank, keeping CUDA graph capture/replay stable and every
    TP rank symmetric.
  - No-restart pattern switching via NN_BISECT_FILE (or static NN_BISECT).
  - Zero-overhead bypass when neither NN_BISECT_FILE nor NN_BISECT is set.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Iterator, Optional, TextIO, TypeVar

try:
    import bisect_matcher as bm
except ImportError:  # pragma: no cover - fallback when imported as a package
    from . import bisect_matcher as bm  # type: ignore[no-redef]

EXACT4_OPS: tuple[str, ...] = ("rmsnorm", "topk", "moe_swiglu", "fa4_decode")
DEFAULT_VARIANT = "exact4"

ENV_BISECT = "NN_BISECT"
ENV_BISECT_FILE = "NN_BISECT_FILE"
ENV_BISECT_LOG = "NN_BISECT_LOG"

T = TypeVar("T")


def write_pattern_atomic(path: str | os.PathLike[str], pattern: str) -> None:
    """Atomically write a cmd/bisect PATTERN to a control file.

    Uses a sibling temp file + os.replace so concurrent TP ranks never observe
    a truncated pattern during no-restart bisection trials.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(pattern.strip() + "\n", encoding="utf-8")
    os.replace(tmp, dst)


class Exact4BisectOverlay:
    """CUDA-graph-safe, TP-symmetric bisect gate for SGLang exact4 ops."""

    def __init__(
        self,
        *,
        control_file: Optional[str | os.PathLike[str]] = None,
        pattern: Optional[str] = None,
        stream: Optional[TextIO] = None,
        log_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._control_file: Optional[Path] = Path(control_file) if control_file else None
        self._log_path: Optional[Path] = Path(log_path) if log_path else None
        self._stream: Optional[TextIO] = stream
        self._file_sig: Optional[tuple[int, int]] = None
        self._active = False
        self._gate: Optional[bm.OpGate] = None

        out = self._resolve_stream()
        if self._control_file is not None:
            self._active = True
            self._gate = bm.OpGate.from_file(self._control_file, stream=out)
            self._file_sig = self._stat_sig()
        elif pattern:
            self._active = True
            self._gate = bm.OpGate(matcher=bm.Matcher(pattern), stream=out)

    @classmethod
    def from_env(
        cls,
        *,
        env_var: str = ENV_BISECT,
        file_env_var: str = ENV_BISECT_FILE,
        log_env_var: str = ENV_BISECT_LOG,
        stream: Optional[TextIO] = None,
    ) -> Exact4BisectOverlay:
        """Build an overlay from NN_BISECT_FILE (preferred) or NN_BISECT.

        Returns an inactive zero-overhead overlay when neither env var is set.
        """
        ctrl = os.environ.get(file_env_var, "").strip()
        pat = os.environ.get(env_var, "").strip()
        log_path = os.environ.get(log_env_var, "").strip() or None
        if ctrl:
            return cls(control_file=ctrl, stream=stream, log_path=log_path)
        if pat:
            return cls(pattern=pat, stream=stream, log_path=log_path)
        return cls(stream=stream, log_path=log_path)

    @property
    def active(self) -> bool:
        """Report whether bisection is configured."""
        return self._active

    @property
    def control_file(self) -> Optional[Path]:
        return self._control_file

    def _resolve_stream(self) -> TextIO:
        if self._stream is not None:
            return self._stream
        return sys.stderr

    def _stat_sig(self) -> Optional[tuple[int, int]]:
        if self._control_file is None:
            return None
        try:
            st = self._control_file.stat()
            return (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            return None

    def reload(self, *, force: bool = False) -> bool:
        """Reload NN_BISECT_FILE if changed on disk without restarting the server.

        Returns True when the matcher was reloaded.
        """
        if not self._active or self._control_file is None or self._gate is None:
            return False
        with self._lock:
            sig = self._stat_sig()
            if not force and sig == self._file_sig:
                return False
            self._gate.reload()
            self._file_sig = sig
            return True

    def begin_request(self) -> bool:
        """Hook called once per request/batch boundary outside CUDA graph replay."""
        if not self._active:
            return False
        return self.reload()

    @contextmanager
    def capture_stream(self, stream: TextIO) -> Iterator[TextIO]:
        """Temporarily redirect [bisect-match 0x...] output to stream."""
        with self._lock:
            prev_stream = self._stream
            self._stream = stream
            if self._gate is not None:
                self._gate.stream = stream
        try:
            yield stream
        finally:
            with self._lock:
                self._stream = prev_stream
                if self._gate is not None:
                    self._gate.stream = self._resolve_stream()

    def allow(
        self,
        layer: int,
        op: str,
        variant: str = DEFAULT_VARIANT,
        *,
        stream: Optional[TextIO] = None,
    ) -> bool:
        """Return True to run the fast/overlay kernel, False to fall back to stock.

        When bisection is unset, returns True immediately with zero hashing or I/O.
        """
        if not self._active or self._gate is None:
            return True
        if stream is not None:
            return self._gate.allow(layer, op, variant, stream=stream)
        if self._log_path is not None and self._stream is None:
            with self._lock:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as fh:
                    return self._gate.allow(layer, op, variant, stream=fh)
        return self._gate.allow(layer, op, variant)

    def allow_rmsnorm(
        self, layer: int, variant: str = DEFAULT_VARIANT, *, stream: Optional[TextIO] = None
    ) -> bool:
        return self.allow(layer, "rmsnorm", variant, stream=stream)

    def allow_topk(
        self, layer: int, variant: str = DEFAULT_VARIANT, *, stream: Optional[TextIO] = None
    ) -> bool:
        return self.allow(layer, "topk", variant, stream=stream)

    def allow_moe_swiglu(
        self, layer: int, variant: str = DEFAULT_VARIANT, *, stream: Optional[TextIO] = None
    ) -> bool:
        return self.allow(layer, "moe_swiglu", variant, stream=stream)

    def allow_fa4_decode(
        self, layer: int, variant: str = DEFAULT_VARIANT, *, stream: Optional[TextIO] = None
    ) -> bool:
        return self.allow(layer, "fa4_decode", variant, stream=stream)

    def dispatch(
        self,
        layer: int,
        op: str,
        fast_fn: Callable[..., T],
        stock_fn: Callable[..., T],
        *args: Any,
        variant: str = DEFAULT_VARIANT,
        stream: Optional[TextIO] = None,
        **kwargs: Any,
    ) -> T:
        """Dispatch to fast_fn when allowed, else stock_fn."""
        if not self._active:
            return fast_fn(*args, **kwargs)
        if self.allow(layer, op, variant, stream=stream):
            return fast_fn(*args, **kwargs)
        return stock_fn(*args, **kwargs)

    def wrap(
        self,
        layer: int,
        op: str,
        fast_fn: Callable[..., T],
        stock_fn: Callable[..., T],
        *,
        variant: str = DEFAULT_VARIANT,
    ) -> Callable[..., T]:
        """Return fast_fn directly when inactive, or a gated wrapper when active."""
        if not self._active:
            return fast_fn

        def _gated(*args: Any, **kwargs: Any) -> T:
            if self.allow(layer, op, variant):
                return fast_fn(*args, **kwargs)
            return stock_fn(*args, **kwargs)

        return _gated


_default_lock = threading.Lock()
_default_overlay: Optional[Exact4BisectOverlay] = None


def get_default_overlay() -> Exact4BisectOverlay:
    """Return the process-wide Exact4BisectOverlay initialized from env vars."""
    global _default_overlay
    if _default_overlay is None:
        with _default_lock:
            if _default_overlay is None:
                _default_overlay = Exact4BisectOverlay.from_env()
    return _default_overlay


def reset_default_overlay() -> None:
    """Reset the cached process-wide overlay (for tests or reconfiguration)."""
    global _default_overlay
    with _default_lock:
        _default_overlay = None
