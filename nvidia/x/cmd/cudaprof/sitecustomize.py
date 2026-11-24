"""Zero-overhead Python startup hook for cudaprof SGLang instrumentation.

Installed into the capture transport's python/ directory when
``cudaprof capture --stacks`` runs. It registers a lightweight
``sys.meta_path`` finder that does nothing unless an SGLang manager module
is imported. Non-SGLang Python scripts incur no extra imports and no
observable side effects.
"""

import os
import sys

_TARGET_MODULES = frozenset(
    (
        "sglang.srt.managers.scheduler",
        "sglang.srt.managers.tp_worker",
        "sglang.srt.managers.tp_worker_overlap_thread",
        "sglang.srt.managers.tokenizer_manager",
        "sglang.srt.managers.detokenizer_manager",
    )
)

_GRAPH_TARGET_MODULES = frozenset(
    (
        "torch.cuda",
        "torch.cuda.graphs",
    )
)

_SPEC_MODULE_PREFIXES = ("sglang.srt.speculative.",)


class _PostImportLoader:
    """Wraps a PEP 451 loader to instrument an SGLang or torch.cuda module after exec."""

    def __init__(self, loader, fullname):
        self._loader = loader
        self._fullname = fullname

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        if create is not None:
            return create(spec)
        return None

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            import cudaprofsglang

            if self._fullname in _GRAPH_TARGET_MODULES:
                cudaprofsglang.install_graph_capture_hooks()
            else:
                cudaprofsglang.instrument_module(self._fullname, module)
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _SGLangImportHook:
    """meta_path finder that activates only on SGLang manager/spec (or torch.cuda graph) imports."""

    _cudaprof_sglang_hook = True

    def __init__(self, targets, prefixes=()):
        self._targets = targets
        self._prefixes = prefixes
        self._active = set()

    def _matches(self, fullname):
        if fullname in self._targets:
            return True
        for prefix in self._prefixes:
            if fullname.startswith(prefix):
                return True
        return False

    def find_spec(self, fullname, path, target=None):
        if not self._matches(fullname) or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                        spec.loader = _PostImportLoader(spec.loader, fullname)
                    return spec
        finally:
            self._active.discard(fullname)
        return None


def _install_hook():
    stacks_enabled = os.environ.get("CUDAPROF_PYTHON_STACKS") == "1"
    annotate_graphs = os.environ.get("CUDAPROF_ANNOTATE_GRAPHS") == "1"
    sglang_allowed = os.environ.get("CUDAPROF_SGLANG_HOOK", "1") != "0"
    spec_env = os.environ.get("CUDAPROF_PYTHON_SPEC_HOOK", "auto").strip().lower()
    spec_disabled = spec_env in ("0", "off", "false", "no")
    spec_forced = spec_env in ("1", "on", "true", "yes")

    targets = set()
    prefixes = []
    if stacks_enabled and sglang_allowed:
        targets.update(_TARGET_MODULES)
        if not spec_disabled:
            prefixes.extend(_SPEC_MODULE_PREFIXES)
    if annotate_graphs:
        targets.update(_GRAPH_TARGET_MODULES)
        if sglang_allowed:
            targets.update(_TARGET_MODULES)
            if not spec_disabled:
                prefixes.extend(_SPEC_MODULE_PREFIXES)
    if spec_forced and sglang_allowed:
        prefixes.extend(_SPEC_MODULE_PREFIXES)
    if not targets and not prefixes:
        return
    for finder in sys.meta_path:
        if getattr(finder, "_cudaprof_sglang_hook", False):
            return
    sys.meta_path.insert(0, _SGLangImportHook(frozenset(targets), tuple(dict.fromkeys(prefixes))))


def _chain_sitecustomize():
    this_dir = os.path.realpath(os.path.dirname(__file__))
    for entry in list(sys.path):
        if not entry:
            continue
        try:
            if os.path.realpath(entry) == this_dir:
                continue
            candidate = os.path.join(entry, "sitecustomize.py")
            if os.path.isfile(candidate):
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "_cudaprof_chained_sitecustomize", candidate
                )
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                break
        except Exception:
            continue


try:
    _install_hook()
except Exception:
    pass

try:
    _chain_sitecustomize()
except Exception:
    pass
