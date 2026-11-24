"""Zero-fork SGLang NVTX / cudaprof marker instrumentation.

Loaded lazily by sitecustomize.py only when an SGLang manager module is
imported. Wraps Scheduler.run_batch, TpModelWorker.forward_batch_generation,
TokenizerManager tokenization methods, and ZMQ IPC recv/send boundaries with
structured NVTX ranges. Every wrapper degrades gracefully if SGLang methods,
signatures, or batch attributes differ across versions.
"""

import atexit
import contextlib
import functools
import gc
import inspect
import json
import os
import sys
import threading
import time

_log_lock = threading.Lock()
_marker_sink = None
_gc_lock = threading.Lock()
_gc_stack = []
_gc_atexit_registered = False
_torch_sync_lock = threading.Lock()
_graph_capture_lock = threading.Lock()
_graph_capture_active_count = 0
_graph_module_handles = []
_graph_capture_local = threading.local()
_graph_wrapped_targets = []
_spec_hook_lock = threading.Lock()
_spec_wrapped_targets = []

_SPEC_TARGET_MARKERS = (
    ("SpecTpSync", "sglang:spec.SpecTpSync"),
    ("verify_tree_greedy", "sglang:spec.verify_tree_greedy"),
    ("tree_speculative_sampling", "sglang:spec.tree_speculative_sampling"),
    ("tree_speculative_sampling_target_only", "sglang:spec.tree_speculative_sampling"),
)
_SPEC_CLASS_METHODS = ("forward", "sync", "__call__")


def set_marker_sink(sink):
    """Register an optional callback sink(op, name) for marker push/pop events."""
    global _marker_sink
    _marker_sink = sink


def _write_marker_log(op, name):
    path = os.environ.get("CUDAPROF_SGLANG_MARKER_LOG")
    if not path:
        return
    try:
        record = {
            "op": op,
            "name": name,
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "ts_ns": time.monotonic_ns(),
        }
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n"
        with _log_lock:
            with open(path, "a", encoding="utf-8") as out:
                out.write(line)
    except Exception:
        pass


def _push_marker(name):
    try:
        torch = sys.modules.get("torch")
        if torch is not None:
            cuda = getattr(torch, "cuda", None)
            nvtx = getattr(cuda, "nvtx", None)
            push = getattr(nvtx, "range_push", None)
            if callable(push):
                push(name)
    except Exception:
        pass
    if _marker_sink is not None:
        try:
            _marker_sink("push", name)
        except Exception:
            pass
    _write_marker_log("push", name)


def _pop_marker(name):
    try:
        torch = sys.modules.get("torch")
        if torch is not None:
            cuda = getattr(torch, "cuda", None)
            nvtx = getattr(cuda, "nvtx", None)
            pop = getattr(nvtx, "range_pop", None)
            if callable(pop):
                pop()
    except Exception:
        pass
    if _marker_sink is not None:
        try:
            _marker_sink("pop", name)
        except Exception:
            pass
    _write_marker_log("pop", name)


@contextlib.contextmanager
def _range(name):
    _push_marker(name)
    try:
        yield
    finally:
        _pop_marker(name)


def _int_value(val):
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    return None


def _len_or_shape0(obj):
    if obj is None:
        return None
    shape = getattr(obj, "shape", None)
    if shape is not None:
        try:
            if len(shape) > 0:
                return int(shape[0])
        except Exception:
            pass
    try:
        return len(obj)
    except Exception:
        return None


def _extract_forward_mode(batch):
    fm = getattr(batch, "forward_mode", None)
    if fm is None:
        return "unknown"
    name = getattr(fm, "name", None)
    if isinstance(name, str) and name:
        return name.lower()
    is_decode = getattr(fm, "is_decode", None)
    if callable(is_decode):
        try:
            if is_decode():
                return "decode"
        except Exception:
            pass
    is_extend = getattr(fm, "is_extend", None)
    if callable(is_extend):
        try:
            if is_extend():
                return "extend"
        except Exception:
            pass
    if isinstance(fm, str) and fm:
        text = fm.lower()
        if "." in text:
            text = text.rsplit(".", 1)[-1]
        return text
    text = str(fm).lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text or "unknown"


def _extract_batch_size(batch):
    bs_attr = getattr(batch, "batch_size", None)
    if callable(bs_attr):
        try:
            v = _int_value(bs_attr())
            if v is not None:
                return v
        except Exception:
            pass
    else:
        v = _int_value(bs_attr)
        if v is not None:
            return v
    v = _int_value(getattr(batch, "bs", None))
    if v is not None:
        return v
    reqs = getattr(batch, "reqs", None)
    if reqs is not None:
        n = _len_or_shape0(reqs)
        if n is not None:
            return n
    seq_lens = getattr(batch, "seq_lens", None)
    if seq_lens is not None:
        n = _len_or_shape0(seq_lens)
        if n is not None:
            return n
    return 0


def _extract_num_tokens(batch, mode, bs):
    v = _int_value(getattr(batch, "num_tokens", None))
    if v is not None:
        return v
    ext = _int_value(getattr(batch, "extend_num_tokens", None))
    if ext is not None and (mode in ("extend", "mixed", "split_prefill") or ext > 0):
        return ext
    input_ids = getattr(batch, "input_ids", None)
    if input_ids is not None:
        n = _len_or_shape0(input_ids)
        if n is not None:
            return n
    if mode == "decode" and bs > 0:
        return bs
    return 0


def _extract_cuda_graph(self_obj, batch, mode, bs):
    for attr in ("cuda_graph", "can_run_cuda_graph", "is_cuda_graph", "use_cuda_graph"):
        val = getattr(batch, attr, None)
        if isinstance(val, bool):
            return "true" if val else "false"
    model_runner = getattr(self_obj, "model_runner", None)
    if model_runner is None:
        tp_worker = getattr(self_obj, "tp_worker", None)
        if tp_worker is not None:
            model_runner = getattr(tp_worker, "model_runner", None)
    if model_runner is not None:
        val = getattr(model_runner, "use_cuda_graph", None)
        if isinstance(val, bool):
            return "true" if val else "false"
        graph_runner = getattr(model_runner, "graph_runner", None) or getattr(
            model_runner, "cuda_graph_runner", None
        )
        if graph_runner is not None:
            if mode == "decode" and bs > 0:
                capture_bs = getattr(graph_runner, "capture_bs", None)
                if capture_bs is not None:
                    try:
                        if bs in capture_bs:
                            return "true"
                        max_bs = max(capture_bs)
                        return "true" if bs <= max_bs else "false"
                    except Exception:
                        pass
                max_bs = _int_value(getattr(graph_runner, "max_bs", None))
                if max_bs is not None:
                    return "true" if bs <= max_bs else "false"
            elif mode == "extend":
                return "false"
    for holder in (self_obj, model_runner):
        if holder is None:
            continue
        server_args = getattr(holder, "server_args", None)
        if server_args is not None:
            disabled = getattr(server_args, "disable_cuda_graph", None)
            if disabled is True:
                return "false"
    return "unknown"


def format_batch_marker(prefix, self_obj, args, kwargs):
    """Build a structured marker string for a batch execution call."""
    try:
        batch = None
        if args:
            batch = args[0]
        elif "batch" in kwargs:
            batch = kwargs["batch"]
        elif "model_worker_batch" in kwargs:
            batch = kwargs["model_worker_batch"]
        if batch is None:
            return "%s mode=unknown bs=0 num_tokens=0 cuda_graph=unknown" % prefix
        mode = _extract_forward_mode(batch)
        bs = _extract_batch_size(batch)
        num_tokens = _extract_num_tokens(batch, mode, bs)
        cuda_graph = _extract_cuda_graph(self_obj, batch, mode, bs)
        return "%s mode=%s bs=%d num_tokens=%d cuda_graph=%s" % (
            prefix,
            mode,
            bs,
            num_tokens,
            cuda_graph,
        )
    except Exception:
        return "%s mode=unknown bs=0 num_tokens=0 cuda_graph=unknown" % prefix


def _wrap_callable(orig, label_fn):
    if orig is None or not callable(orig):
        return None
    if getattr(orig, "_cudaprof_sglang_wrapped", False):
        return None
    if inspect.isasyncgenfunction(orig):
        return None

    if inspect.iscoroutinefunction(orig):

        @functools.wraps(orig)
        async def async_wrapper(self, *args, **kwargs):
            label = label_fn(self, args, kwargs)
            with _range(label):
                return await orig(self, *args, **kwargs)

        async_wrapper._cudaprof_sglang_wrapped = True
        return async_wrapper

    @functools.wraps(orig)
    def sync_wrapper(self, *args, **kwargs):
        label = label_fn(self, args, kwargs)
        with _range(label):
            return orig(self, *args, **kwargs)

    sync_wrapper._cudaprof_sglang_wrapped = True
    return sync_wrapper


def _wrap_class_method(cls, method_name, label_fn):
    if cls is None or not isinstance(cls, type):
        return
    orig = cls.__dict__.get(method_name)
    if orig is None:
        return
    wrapped = _wrap_callable(orig, label_fn)
    if wrapped is None:
        return
    try:
        setattr(cls, method_name, wrapped)
    except (AttributeError, TypeError):
        pass


def _gc_callback(phase, info):
    try:
        if phase == "start":
            gen = info.get("generation", 0) if isinstance(info, dict) else 0
            name = "python:gc.collect.gen%s" % gen
            _push_marker(name)
            with _gc_lock:
                _gc_stack.append(name)
        elif phase == "stop":
            name = None
            with _gc_lock:
                if _gc_stack:
                    name = _gc_stack.pop()
            if name is not None:
                _pop_marker(name)
    except Exception:
        pass


def install_gc_hooks():
    """Register low-overhead gc.callbacks NVTX ranges (python:gc.collect.gen<N>)."""
    global _gc_atexit_registered
    if os.environ.get("CUDAPROF_PYTHON_GC_HOOK", "1") == "0":
        return False
    try:
        with _gc_lock:
            if _gc_callback not in gc.callbacks:
                gc.callbacks.append(_gc_callback)
            if not _gc_atexit_registered:
                atexit.register(uninstall_runtime_hooks)
                _gc_atexit_registered = True
        return True
    except Exception:
        return False


def uninstall_gc_hooks():
    """Deregister gc.callbacks NVTX hook cleanly."""
    try:
        with _gc_lock:
            while _gc_callback in gc.callbacks:
                gc.callbacks.remove(_gc_callback)
            _gc_stack.clear()
    except Exception:
        pass


def install_torch_sync_hook():
    """Optionally wrap torch.cuda.synchronize with python:cuda.synchronize when loaded."""
    if os.environ.get("CUDAPROF_PYTHON_SYNC_HOOK", "1") == "0":
        return False
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            return False
        cuda = getattr(torch, "cuda", None)
        if cuda is None:
            return False
        with _torch_sync_lock:
            orig = getattr(cuda, "synchronize", None)
            if orig is None or not callable(orig):
                return False
            if getattr(orig, "_cudaprof_sglang_wrapped", False):
                return True

            @functools.wraps(orig)
            def sync_wrapper(*args, _orig=orig, **kwargs):
                with _range("python:cuda.synchronize"):
                    return _orig(*args, **kwargs)

            sync_wrapper._cudaprof_sglang_wrapped = True
            sync_wrapper._cudaprof_orig = orig
            setattr(cuda, "synchronize", sync_wrapper)
        return True
    except Exception:
        return False


def uninstall_torch_sync_hook():
    """Restore torch.cuda.synchronize if wrapped by cudaprofsglang."""
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            return
        cuda = getattr(torch, "cuda", None)
        if cuda is None:
            return
        with _torch_sync_lock:
            cur = getattr(cuda, "synchronize", None)
            orig = getattr(cur, "_cudaprof_orig", None)
            if orig is not None:
                setattr(cuda, "synchronize", orig)
    except Exception:
        pass


def _annotate_graphs_enabled():
    val = os.environ.get("CUDAPROF_ANNOTATE_GRAPHS", "auto").strip().lower()
    return val not in ("0", "off", "false", "no")


def _get_graph_state():
    state = getattr(_graph_capture_local, "state", None)
    if state is None:
        state = {
            "depth": 0,
            "name_map": {},
            "visits": {},
            "nvtx_stack": [],
            "ctx_depths": [],
        }
        _graph_capture_local.state = state
    return state


def _populate_module_name_map(name_map, mod):
    named_modules = getattr(mod, "named_modules", None)
    if not callable(named_modules):
        return
    try:
        for qname, submod in named_modules():
            key = id(submod)
            if key not in name_map:
                name_map[key] = qname if qname else type(submod).__name__
    except Exception:
        pass


def _graph_module_pre_hook(mod, _args):
    try:
        state = _get_graph_state()
        if state["depth"] <= 0:
            return
        name_map = state["name_map"]
        key = id(mod)
        base = name_map.get(key)
        if base is None:
            _populate_module_name_map(name_map, mod)
            base = name_map.get(key)
            if not base:
                base = type(mod).__name__
                name_map[key] = base
        visits = state["visits"]
        count = visits.get(base, 0) + 1
        visits[base] = count
        label = base if count == 1 else "%s#%d" % (base, count)
        state["nvtx_stack"].append(label)
        _push_marker(label)
    except Exception:
        pass


def _graph_module_post_hook(_mod, _args, _output):
    try:
        state = _get_graph_state()
        if state["depth"] <= 0:
            return
        stack = state["nvtx_stack"]
        if stack:
            label = stack.pop()
            _pop_marker(label)
    except Exception:
        pass


def _install_global_module_hooks():
    torch = sys.modules.get("torch")
    if torch is None:
        return []
    nn = getattr(torch, "nn", None)
    modules = getattr(nn, "modules", None) if nn is not None else None
    mod_pkg = getattr(modules, "module", None) if modules is not None else None
    if mod_pkg is None:
        mod_pkg = sys.modules.get("torch.nn.modules.module")
    if mod_pkg is None:
        return []
    reg_pre = getattr(mod_pkg, "register_module_forward_pre_hook", None)
    reg_post = getattr(mod_pkg, "register_module_forward_hook", None)
    if not callable(reg_pre) or not callable(reg_post):
        return []
    handles = []
    try:
        h_pre = reg_pre(_graph_module_pre_hook)
        if h_pre is not None:
            handles.append(h_pre)
        h_post = reg_post(_graph_module_post_hook)
        if h_post is not None:
            handles.append(h_post)
    except Exception:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass
        return []
    return handles


def _remove_global_module_hooks_locked():
    global _graph_module_handles
    for h in _graph_module_handles:
        try:
            h.remove()
        except Exception:
            pass
    _graph_module_handles = []


def _enter_graph_capture():
    global _graph_capture_active_count, _graph_module_handles
    state = _get_graph_state()
    if state["depth"] == 0:
        state["name_map"].clear()
        state["visits"].clear()
        state["nvtx_stack"].clear()
        with _graph_capture_lock:
            _graph_capture_active_count += 1
            if _graph_capture_active_count == 1:
                _graph_module_handles = _install_global_module_hooks()
    state["depth"] += 1


def _exit_graph_capture():
    global _graph_capture_active_count
    state = _get_graph_state()
    if state["depth"] <= 0:
        return
    state["depth"] -= 1
    if state["depth"] == 0:
        stack = state["nvtx_stack"]
        while stack:
            _pop_marker(stack.pop())
        state["name_map"].clear()
        state["visits"].clear()
        with _graph_capture_lock:
            if _graph_capture_active_count > 0:
                _graph_capture_active_count -= 1
            if _graph_capture_active_count == 0:
                _remove_global_module_hooks_locked()


def _unwind_graph_capture_to(target_depth):
    state = _get_graph_state()
    while state["depth"] > target_depth:
        _exit_graph_capture()


def _wrap_cuda_graph_class(cls):
    if cls is None or not isinstance(cls, type):
        return False
    wrapped_any = False
    orig_begin = getattr(cls, "capture_begin", None)
    orig_end = getattr(cls, "capture_end", None)
    if callable(orig_begin) and not getattr(orig_begin, "_cudaprof_graph_wrapped", False):
        @functools.wraps(orig_begin)
        def capture_begin_wrapper(self, *args, _orig=orig_begin, **kwargs):
            res = _orig(self, *args, **kwargs)
            _enter_graph_capture()
            return res

        capture_begin_wrapper._cudaprof_graph_wrapped = True
        capture_begin_wrapper._cudaprof_orig = orig_begin
        try:
            setattr(cls, "capture_begin", capture_begin_wrapper)
            _graph_wrapped_targets.append((cls, "capture_begin", orig_begin))
            wrapped_any = True
        except (AttributeError, TypeError):
            pass

    if callable(orig_end) and not getattr(orig_end, "_cudaprof_graph_wrapped", False):
        @functools.wraps(orig_end)
        def capture_end_wrapper(self, *args, _orig=orig_end, **kwargs):
            try:
                return _orig(self, *args, **kwargs)
            finally:
                _exit_graph_capture()

        capture_end_wrapper._cudaprof_graph_wrapped = True
        capture_end_wrapper._cudaprof_orig = orig_end
        try:
            setattr(cls, "capture_end", capture_end_wrapper)
            _graph_wrapped_targets.append((cls, "capture_end", orig_end))
            wrapped_any = True
        except (AttributeError, TypeError):
            pass

    return wrapped_any


def _wrap_cuda_graph_context(cls):
    if cls is None or not isinstance(cls, type):
        return False
    orig_enter = getattr(cls, "__enter__", None)
    orig_exit = getattr(cls, "__exit__", None)
    if not callable(orig_enter) or not callable(orig_exit):
        return False
    if getattr(orig_enter, "_cudaprof_graph_wrapped", False):
        return True

    @functools.wraps(orig_enter)
    def enter_wrapper(self, *args, _orig=orig_enter, **kwargs):
        state = _get_graph_state()
        depth_before = state["depth"]
        res = _orig(self, *args, **kwargs)
        if state["depth"] == depth_before:
            _enter_graph_capture()
        state["ctx_depths"].append(depth_before)
        return res

    @functools.wraps(orig_exit)
    def exit_wrapper(self, *args, _orig=orig_exit, **kwargs):
        state = _get_graph_state()
        target_depth = state["ctx_depths"].pop() if state["ctx_depths"] else 0
        try:
            return _orig(self, *args, **kwargs)
        finally:
            _unwind_graph_capture_to(target_depth)

    enter_wrapper._cudaprof_graph_wrapped = True
    enter_wrapper._cudaprof_orig = orig_enter
    exit_wrapper._cudaprof_graph_wrapped = True
    exit_wrapper._cudaprof_orig = orig_exit
    try:
        setattr(cls, "__enter__", enter_wrapper)
        _graph_wrapped_targets.append((cls, "__enter__", orig_enter))
        setattr(cls, "__exit__", exit_wrapper)
        _graph_wrapped_targets.append((cls, "__exit__", orig_exit))
        return True
    except (AttributeError, TypeError):
        return False


def install_graph_capture_hooks():
    """Install capture-only PyTorch module NVTX hooks around CUDA graph capture.

    Global module forward pre/post hooks are registered only between
    CUDAGraph.capture_begin and CUDAGraph.capture_end (and torch.cuda.graph
    context entry/exit) and removed immediately on capture end or exception,
    leaving eager execution and graph replay with zero Python hook overhead.
    """
    global _gc_atexit_registered
    if not _annotate_graphs_enabled():
        return False
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            return False
        cuda = getattr(torch, "cuda", None)
        if cuda is None:
            return False
        graphs_mod = getattr(cuda, "graphs", None) or sys.modules.get("torch.cuda.graphs")
        wrapped = False
        with _graph_capture_lock:
            seen_graph_classes = set()
            for owner in (cuda, graphs_mod):
                if owner is None:
                    continue
                cg_cls = getattr(owner, "CUDAGraph", None)
                if cg_cls is not None and id(cg_cls) not in seen_graph_classes:
                    seen_graph_classes.add(id(cg_cls))
                    if _wrap_cuda_graph_class(cg_cls):
                        wrapped = True
                ctx_cls = getattr(owner, "graph", None)
                if ctx_cls is not None and id(ctx_cls) not in seen_graph_classes:
                    seen_graph_classes.add(id(ctx_cls))
                    if _wrap_cuda_graph_context(ctx_cls):
                        wrapped = True
        if wrapped:
            with _gc_lock:
                if not _gc_atexit_registered:
                    atexit.register(uninstall_runtime_hooks)
                    _gc_atexit_registered = True
        return wrapped
    except Exception:
        return False


def uninstall_graph_capture_hooks():
    """Remove any active graph capture module hooks and restore CUDAGraph wrappers."""
    global _graph_capture_active_count
    try:
        _unwind_graph_capture_to(0)
        with _graph_capture_lock:
            _graph_capture_active_count = 0
            _remove_global_module_hooks_locked()
            for cls, attr, orig in reversed(_graph_wrapped_targets):
                try:
                    setattr(cls, attr, orig)
                except (AttributeError, TypeError):
                    pass
            _graph_wrapped_targets.clear()
    except Exception:
        pass


def _spec_hooks_enabled():
    val = os.environ.get("CUDAPROF_PYTHON_SPEC_HOOK", "auto").strip().lower()
    return val not in ("0", "off", "false", "no")


def _wrap_spec_callable(owner, attr_name, label, *, class_dict_only=False):
    """Wrap a speculative-decoding phase marker without reading per-step scalars."""
    if owner is None:
        return False
    if class_dict_only:
        if not isinstance(owner, type):
            return False
        orig = owner.__dict__.get(attr_name)
    else:
        orig = getattr(owner, attr_name, None)
    if orig is None or not callable(orig) or isinstance(orig, type):
        return False
    if getattr(orig, "_cudaprof_spec_wrapped", False):
        return True
    if inspect.isasyncgenfunction(orig):
        return False

    if inspect.iscoroutinefunction(orig):

        @functools.wraps(orig)
        async def async_spec_wrapper(*args, _orig=orig, _label=label, **kwargs):
            with _range(_label):
                return await _orig(*args, **kwargs)

        wrapper = async_spec_wrapper
    else:

        @functools.wraps(orig)
        def sync_spec_wrapper(*args, _orig=orig, _label=label, **kwargs):
            with _range(_label):
                return _orig(*args, **kwargs)

        wrapper = sync_spec_wrapper

    wrapper._cudaprof_spec_wrapped = True
    wrapper._cudaprof_orig = orig
    try:
        setattr(owner, attr_name, wrapper)
        _spec_wrapped_targets.append((owner, attr_name, orig))
        return True
    except (AttributeError, TypeError):
        return False


def _instrument_speculative(module):
    """Wrap minimal pre-range-safe speculative phase markers on a loaded module.

    Hooks only SpecTpSync, verify_tree_greedy, and tree_speculative_sampling
    (including tree_speculative_sampling_target_only) with static phase labels.
    Never reads per-step scalars or tensors (scalars come from /metrics deltas).
    """
    global _gc_atexit_registered
    if module is None or not _spec_hooks_enabled():
        return False
    wrapped = False
    mod_name = getattr(module, "__name__", None)
    try:
        with _spec_hook_lock:
            for attr_name, label in _SPEC_TARGET_MARKERS:
                obj = getattr(module, attr_name, None)
                if obj is None:
                    continue
                if isinstance(obj, type):
                    for method_name in _SPEC_CLASS_METHODS:
                        if _wrap_spec_callable(obj, method_name, label, class_dict_only=True):
                            wrapped = True
                elif callable(obj):
                    if _wrap_spec_callable(module, attr_name, label):
                        wrapped = True

            for _, obj in list(vars(module).items()):
                if not isinstance(obj, type):
                    continue
                if mod_name and getattr(obj, "__module__", None) != mod_name:
                    continue
                for attr_name, label in _SPEC_TARGET_MARKERS:
                    if _wrap_spec_callable(obj, attr_name, label, class_dict_only=True):
                        wrapped = True
        if wrapped:
            with _gc_lock:
                if not _gc_atexit_registered:
                    atexit.register(uninstall_runtime_hooks)
                    _gc_atexit_registered = True
        return wrapped
    except Exception:
        return False


def install_spec_hooks():
    """Install minimal pre-range-safe spec phase hooks on already-loaded SGLang spec modules."""
    if not _spec_hooks_enabled():
        return False
    wrapped = False
    try:
        for name, mod in list(sys.modules.items()):
            if name.startswith("sglang.srt.speculative.") and mod is not None:
                if _instrument_speculative(mod):
                    wrapped = True
    except Exception:
        return False
    return wrapped


def uninstall_spec_hooks():
    """Restore any speculative-decoding phase markers wrapped by cudaprofsglang."""
    try:
        with _spec_hook_lock:
            for owner, attr_name, orig in reversed(_spec_wrapped_targets):
                try:
                    setattr(owner, attr_name, orig)
                except (AttributeError, TypeError):
                    pass
            _spec_wrapped_targets.clear()
    except Exception:
        pass


def install_runtime_hooks():
    """Install lightweight Python runtime NVTX hooks (GC, sync, graph capture, and spec phases)."""
    install_gc_hooks()
    install_torch_sync_hook()
    install_graph_capture_hooks()
    install_spec_hooks()


def uninstall_runtime_hooks():
    """Cleanly deregister Python runtime NVTX hooks."""
    uninstall_gc_hooks()
    uninstall_torch_sync_hook()
    uninstall_graph_capture_hooks()
    uninstall_spec_hooks()


def _wrap_socket_methods(sock, direction):
    if sock is None:
        return
    if direction == "send":
        specs = (
            ("send_pyobj", "nvtx:ipc dir=send"),
            ("send_multipart", "nvtx:ipc dir=send"),
            ("send", "nvtx:ipc dir=send"),
        )
    else:
        specs = (
            ("recv_pyobj", "nvtx:ipc dir=recv"),
            ("recv_multipart", "nvtx:ipc dir=recv"),
            ("recv", "nvtx:ipc dir=recv"),
            ("poll", "nvtx:ipc dir=poll"),
        )
    for name, label in specs:
        try:
            orig = getattr(sock, name, None)
            if orig is None or not callable(orig):
                continue
            if getattr(orig, "_cudaprof_sglang_wrapped", False):
                continue
            if inspect.iscoroutinefunction(orig):

                @functools.wraps(orig)
                async def async_sock_wrapper(*args, _orig=orig, _label=label, **kwargs):
                    with _range(_label):
                        return await _orig(*args, **kwargs)

                async_sock_wrapper._cudaprof_sglang_wrapped = True
                setattr(sock, name, async_sock_wrapper)
            else:

                @functools.wraps(orig)
                def sock_wrapper(*args, _orig=orig, _label=label, **kwargs):
                    with _range(_label):
                        return _orig(*args, **kwargs)

                sock_wrapper._cudaprof_sglang_wrapped = True
                setattr(sock, name, sock_wrapper)
        except (AttributeError, TypeError):
            # Read-only Cython/extension sockets cannot be patched in place.
            continue


def _wrap_init_sockets(cls, socket_specs):
    if cls is None or not isinstance(cls, type):
        return
    orig_init = cls.__dict__.get("__init__")
    if orig_init is None or not callable(orig_init):
        return
    if getattr(orig_init, "_cudaprof_sglang_init_wrapped", False):
        return

    @functools.wraps(orig_init)
    def init_wrapper(self, *args, **kwargs):
        result = orig_init(self, *args, **kwargs)
        try:
            for attr, direction in socket_specs:
                _wrap_socket_methods(getattr(self, attr, None), direction)
        except Exception:
            pass
        return result

    init_wrapper._cudaprof_sglang_init_wrapped = True
    try:
        setattr(cls, "__init__", init_wrapper)
    except (AttributeError, TypeError):
        pass


def _instrument_scheduler(module):
    cls = getattr(module, "Scheduler", None)
    _wrap_class_method(
        cls,
        "run_batch",
        lambda self_obj, args, kwargs: format_batch_marker(
            "sglang:scheduler.run_batch", self_obj, args, kwargs
        ),
    )
    _wrap_class_method(
        cls,
        "get_next_batch_to_run",
        lambda *_: "sglang:scheduler.get_next_batch_to_run",
    )
    _wrap_class_method(
        cls,
        "process_batch_result",
        lambda *_: "sglang:scheduler.process_batch_result",
    )
    _wrap_class_method(cls, "recv_requests", lambda *_: "nvtx:ipc dir=recv")
    _wrap_init_sockets(
        cls,
        (
            ("recv_from_tokenizer", "recv"),
            ("send_to_detokenizer", "send"),
            ("recv_from_rpc", "recv"),
            ("send_to_rpc", "send"),
        ),
    )


def _instrument_tp_worker(module):
    for class_name in ("TpModelWorker", "TpModelWorkerClient"):
        cls = getattr(module, class_name, None)
        _wrap_class_method(
            cls,
            "forward_batch_generation",
            lambda self_obj, args, kwargs: format_batch_marker(
                "sglang:tp_worker.forward_batch_generation", self_obj, args, kwargs
            ),
        )


def _instrument_tokenizer_manager(module):
    cls = getattr(module, "TokenizerManager", None)
    for name in ("_tokenize_one_request", "tokenize_request", "_tokenize_texts", "tokenize"):
        _wrap_class_method(cls, name, lambda *_: "nvtx:tokenize")
    for name in ("_send_one_request", "send_request"):
        _wrap_class_method(cls, name, lambda *_: "nvtx:ipc dir=send")
    for name in ("_recv_one_result", "recv_from_detokenizer_once"):
        _wrap_class_method(cls, name, lambda *_: "nvtx:ipc dir=recv")
    _wrap_init_sockets(
        cls,
        (
            ("send_to_scheduler", "send"),
            ("recv_from_detokenizer", "recv"),
        ),
    )


def _instrument_detokenizer_manager(module):
    cls = getattr(module, "DetokenizerManager", None)
    _wrap_init_sockets(
        cls,
        (
            ("recv_from_scheduler", "recv"),
            ("send_to_tokenizer", "send"),
        ),
    )


_INSTRUMENTORS = {
    "sglang.srt.managers.scheduler": _instrument_scheduler,
    "sglang.srt.managers.tp_worker": _instrument_tp_worker,
    "sglang.srt.managers.tp_worker_overlap_thread": _instrument_tp_worker,
    "sglang.srt.managers.tokenizer_manager": _instrument_tokenizer_manager,
    "sglang.srt.managers.detokenizer_manager": _instrument_detokenizer_manager,
}


def instrument_module(fullname, module):
    """Instrument a loaded SGLang manager or speculative module if recognized."""
    if module is None:
        return
    if isinstance(fullname, str) and fullname.startswith("sglang.srt.speculative."):
        try:
            install_runtime_hooks()
        except Exception:
            pass
        try:
            _instrument_speculative(module)
        except Exception:
            pass
        return
    fn = _INSTRUMENTORS.get(fullname)
    if fn is None:
        return
    try:
        install_runtime_hooks()
    except Exception:
        pass
    try:
        fn(module)
    except Exception:
        pass
