package main

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type sglangMarkerEvent struct {
	Op   string `json:"op"`
	Name string `json:"name"`
	PID  int    `json:"pid"`
	TID  int    `json:"tid"`
	TsNS int64  `json:"ts_ns"`
}

func requirePython3(t *testing.T) string {
	t.Helper()
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is unavailable")
	}
	return python
}

func prepareSGLangHookEnv(t *testing.T, extraPythonPath ...string) (string, []string) {
	t.Helper()
	dir := t.TempDir()
	if err := prepareStackTransport(dir); err != nil {
		t.Fatalf("prepareStackTransport: %v", err)
	}
	paths := append([]string{filepath.Join(dir, "python")}, extraPythonPath...)
	env := append([]string(nil), os.Environ()...)
	env = setCaptureEnv(env, "PYTHONDONTWRITEBYTECODE", "1")
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_STACKS", "1")
	env = setCaptureEnv(env, "CUDAPROF_STACK_DIR", filepath.Join(dir, "stacks"))
	env = setCaptureEnv(env, "PYTHONPATH", strings.Join(paths, string(os.PathListSeparator)))
	return dir, env
}

func runPythonScript(t *testing.T, python string, env []string, script string) string {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, "-c", script)
	cmd.WaitDelay = 2 * time.Second
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python3 failed: %v\n%s", err, out)
	}
	return string(out)
}

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(content), 0600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestSGLangPythonHookPreparedFiles(t *testing.T) {
	dir := t.TempDir()
	if err := prepareStackTransport(dir); err != nil {
		t.Fatalf("prepareStackTransport: %v", err)
	}
	for _, name := range []string{"cudaprofstacks.py", "sitecustomize.py", "cudaprofsglang.py"} {
		path := filepath.Join(dir, "python", name)
		info, err := os.Stat(path)
		if err != nil {
			t.Fatalf("missing %s: %v", name, err)
		}
		if info.Size() == 0 {
			t.Fatalf("%s is empty", name)
		}
		if mode := info.Mode().Perm(); mode != 0600 {
			t.Fatalf("%s mode = %#o, want 0600", name, mode)
		}
	}
}

func TestSGLangPythonHookZeroSideEffects(t *testing.T) {
	python := requirePython3(t)
	inheritedDir := t.TempDir()
	chainedFlag := filepath.Join(t.TempDir(), "chained.txt")
	writeTestFile(t, filepath.Join(inheritedDir, "sitecustomize.py"), `
import os
with open(os.environ["TEST_CHAINED_FLAG"], "w", encoding="utf-8") as f:
    f.write("chained-ok\n")
`)

	_, env := prepareSGLangHookEnv(t, inheritedDir)
	markerLog := filepath.Join(t.TempDir(), "markers.jsonl")
	env = setCaptureEnv(env, "CUDAPROF_SGLANG_MARKER_LOG", markerLog)
	env = setCaptureEnv(env, "TEST_CHAINED_FLAG", chainedFlag)

	out := runPythonScript(t, python, env, `
import json, sys

for forbidden in ("cudaprofsglang", "cudaprofstacks", "sglang", "torch"):
    assert forbidden not in sys.modules, f"{forbidden} unexpectedly imported"

hooks = [f for f in sys.meta_path if getattr(f, "_cudaprof_sglang_hook", False)]
assert len(hooks) == 1, f"expected 1 hook, got {len(hooks)}"
print("zero-side-effects-ok")
`)
	if !strings.Contains(out, "zero-side-effects-ok") {
		t.Fatalf("unexpected output: %q", out)
	}
	if _, err := os.Stat(markerLog); !os.IsNotExist(err) {
		t.Fatalf("marker log should not be created when sglang is not imported, err=%v", err)
	}
	data, err := os.ReadFile(chainedFlag)
	if err != nil || strings.TrimSpace(string(data)) != "chained-ok" {
		t.Fatalf("downstream sitecustomize.py was not chained: data=%q err=%v", string(data), err)
	}
}

func TestSGLangPythonHookDisabledWhenUnset(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()
	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "scheduler.py"), `
class Scheduler:
    def run_batch(self, batch):
        return "raw"
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_STACKS", "0")
	markerLog := filepath.Join(t.TempDir(), "markers.jsonl")
	env = setCaptureEnv(env, "CUDAPROF_SGLANG_MARKER_LOG", markerLog)

	out := runPythonScript(t, python, env, `
import sys
from sglang.srt.managers.scheduler import Scheduler

assert "cudaprofsglang" not in sys.modules
assert Scheduler().run_batch(None) == "raw"
print("disabled-ok")
`)
	if !strings.Contains(out, "disabled-ok") {
		t.Fatalf("unexpected output: %q", out)
	}
	if _, err := os.Stat(markerLog); !os.IsNotExist(err) {
		t.Fatalf("marker log should not be created when disabled, err=%v", err)
	}
}

func TestSGLangPythonHookMarkers(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()

	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")

	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "scheduler.py"), `
class _Sock:
    def recv_pyobj(self):
        return {"req": 1}
    def send_pyobj(self, obj):
        return obj

class Scheduler:
    def __init__(self):
        self.recv_from_tokenizer = _Sock()
        self.send_to_detokenizer = _Sock()

    def recv_requests(self):
        return [self.recv_from_tokenizer.recv_pyobj()]

    def run_batch(self, batch):
        self.send_to_detokenizer.send_pyobj({"done": True})
        return ("sched", batch.forward_mode.name)
`)

	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tp_worker.py"), `
class TpModelWorker:
    def __init__(self, graph_runner=None):
        self.model_runner = type("Runner", (), {"graph_runner": graph_runner})()

    def forward_batch_generation(self, model_worker_batch, launch_done=None, skip_sample=False):
        return ("tp", model_worker_batch.forward_mode.name, skip_sample)
`)

	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tokenizer_manager.py"), `
class _Sock:
    def send_pyobj(self, obj):
        return obj
    def recv_pyobj(self):
        return {"tok": 42}

class TokenizerManager:
    def __init__(self):
        self.send_to_scheduler = _Sock()
        self.recv_from_detokenizer = _Sock()

    async def _tokenize_one_request(self, obj):
        return [1, 2, 3]

    def _send_one_request(self, obj, tokenized):
        return self.send_to_scheduler.send_pyobj((obj, tokenized))
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	markerLog := filepath.Join(t.TempDir(), "markers.jsonl")
	env = setCaptureEnv(env, "CUDAPROF_SGLANG_MARKER_LOG", markerLog)

	out := runPythonScript(t, python, env, `
import asyncio, enum, json, sys, types

nvtx_events = []
nvtx_mod = types.ModuleType("torch.cuda.nvtx")
nvtx_mod.range_push = lambda name: nvtx_events.append(("push", name))
nvtx_mod.range_pop = lambda: nvtx_events.append(("pop", ""))
cuda_mod = types.ModuleType("torch.cuda")
cuda_mod.nvtx = nvtx_mod
torch_mod = types.ModuleType("torch")
torch_mod.cuda = cuda_mod
sys.modules["torch"] = torch_mod
sys.modules["torch.cuda"] = cuda_mod
sys.modules["torch.cuda.nvtx"] = nvtx_mod

class ForwardMode(enum.Enum):
    EXTEND = 1
    DECODE = 2

class FakeTensor:
    def __init__(self, n):
        self.shape = (n,)

class FakeBatch:
    def __init__(self, mode, bs, num_tokens=None, extend_num_tokens=None, input_ids=None, can_run_cuda_graph=None):
        self.forward_mode = mode
        self._bs = bs
        if num_tokens is not None:
            self.num_tokens = num_tokens
        self.extend_num_tokens = extend_num_tokens
        self.input_ids = input_ids
        if can_run_cuda_graph is not None:
            self.can_run_cuda_graph = can_run_cuda_graph
    def batch_size(self):
        return self._bs

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.tokenizer_manager import TokenizerManager

sched = Scheduler()
assert sched.recv_requests() == [{"req": 1}]
extend_batch = FakeBatch(ForwardMode.EXTEND, bs=4, extend_num_tokens=512, can_run_cuda_graph=False)
decode_batch = FakeBatch(ForwardMode.DECODE, bs=16, input_ids=FakeTensor(16), can_run_cuda_graph=True)
assert sched.run_batch(extend_batch) == ("sched", "EXTEND")
assert sched.run_batch(decode_batch) == ("sched", "DECODE")

graph_runner = types.SimpleNamespace(capture_bs=[1, 2, 4, 8, 16])
worker = TpModelWorker(graph_runner=graph_runner)
tp_extend = FakeBatch(ForwardMode.EXTEND, bs=4, extend_num_tokens=256)
tp_decode = FakeBatch(ForwardMode.DECODE, bs=8, input_ids=FakeTensor(8))
assert worker.forward_batch_generation(tp_extend, skip_sample=True) == ("tp", "EXTEND", True)
assert worker.forward_batch_generation(tp_decode) == ("tp", "DECODE", False)

tm = TokenizerManager()
toks = asyncio.run(tm._tokenize_one_request("hello"))
assert toks == [1, 2, 3]
tm._send_one_request("hello", toks)
assert tm.recv_from_detokenizer.recv_pyobj() == {"tok": 42}

print(json.dumps(nvtx_events))
`)

	var nvtxEvents [][]string
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &nvtxEvents); err != nil {
		t.Fatalf("decode nvtx events: %v\nraw: %s", err, out)
	}

	var pushed []string
	depth := 0
	for _, ev := range nvtxEvents {
		switch ev[0] {
		case "push":
			depth++
			pushed = append(pushed, ev[1])
		case "pop":
			depth--
			if depth < 0 {
				t.Fatalf("unbalanced NVTX pop in %v", nvtxEvents)
			}
		}
	}
	if depth != 0 {
		t.Fatalf("unclosed NVTX ranges: depth=%d events=%v", depth, nvtxEvents)
	}

	wantPushed := []string{
		"nvtx:ipc dir=recv",
		"nvtx:ipc dir=recv",
		"sglang:scheduler.run_batch mode=extend bs=4 num_tokens=512 cuda_graph=false",
		"nvtx:ipc dir=send",
		"sglang:scheduler.run_batch mode=decode bs=16 num_tokens=16 cuda_graph=true",
		"nvtx:ipc dir=send",
		"sglang:tp_worker.forward_batch_generation mode=extend bs=4 num_tokens=256 cuda_graph=false",
		"sglang:tp_worker.forward_batch_generation mode=decode bs=8 num_tokens=8 cuda_graph=true",
		"nvtx:tokenize",
		"nvtx:ipc dir=send",
		"nvtx:ipc dir=send",
		"nvtx:ipc dir=recv",
	}
	if len(pushed) != len(wantPushed) {
		t.Fatalf("pushed markers = %d (%v), want %d (%v)", len(pushed), pushed, len(wantPushed), wantPushed)
	}
	for i := range wantPushed {
		if pushed[i] != wantPushed[i] {
			t.Errorf("marker[%d] = %q, want %q", i, pushed[i], wantPushed[i])
		}
	}

	rawLog, err := os.ReadFile(markerLog)
	if err != nil {
		t.Fatalf("read marker log: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(rawLog)), "\n")
	if len(lines) != len(nvtxEvents) {
		t.Fatalf("marker log lines = %d, want %d", len(lines), len(nvtxEvents))
	}
	var logPushed []string
	for _, line := range lines {
		var ev sglangMarkerEvent
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatalf("decode log line %q: %v", line, err)
		}
		if ev.PID <= 0 || ev.TsNS <= 0 {
			t.Fatalf("invalid metadata in log event: %+v", ev)
		}
		if ev.Op == "push" {
			logPushed = append(logPushed, ev.Name)
		}
	}
	if strings.Join(logPushed, "\n") != strings.Join(wantPushed, "\n") {
		t.Fatalf("log pushed = %v, want %v", logPushed, wantPushed)
	}
}

func TestSGLangPythonHookGracefulFallback(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()

	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")

	// Minimal/drifted SGLang classes: missing optional methods, custom signatures,
	// read-only __slots__ sockets, and exception propagation.
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "scheduler.py"), `
class Scheduler:
    def run_batch(self, batch, extra, *, flag=False):
        if flag:
            raise ValueError("boom")
        return ("ok", extra)
`)
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tp_worker.py"), `
class TpModelWorker:
    def forward_batch_generation(self):
        return "no-args-ok"
`)
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tokenizer_manager.py"), `
class ReadOnlySock:
    __slots__ = ()
    def send_pyobj(self, obj):
        return ("sent", obj)

class TokenizerManager:
    def __init__(self):
        self.send_to_scheduler = ReadOnlySock()
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	markerLog := filepath.Join(t.TempDir(), "markers.jsonl")
	env = setCaptureEnv(env, "CUDAPROF_SGLANG_MARKER_LOG", markerLog)

	out := runPythonScript(t, python, env, `
import sys
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.tokenizer_manager import TokenizerManager

assert "torch" not in sys.modules

s = Scheduler()
assert s.run_batch(object(), 99) == ("ok", 99)
try:
    s.run_batch(object(), 1, flag=True)
    raise AssertionError("expected ValueError")
except ValueError as err:
    assert str(err) == "boom"

w = TpModelWorker()
assert w.forward_batch_generation() == "no-args-ok"

tm = TokenizerManager()
assert tm.send_to_scheduler.send_pyobj("x") == ("sent", "x")
print("fallback-ok")
`)
	if !strings.Contains(out, "fallback-ok") {
		t.Fatalf("unexpected output: %q", out)
	}

	rawLog, err := os.ReadFile(markerLog)
	if err != nil {
		t.Fatalf("read marker log: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(rawLog)), "\n")
	depth := 0
	var pushed []string
	for _, line := range lines {
		var ev sglangMarkerEvent
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatalf("decode log line: %v", err)
		}
		if ev.Op == "push" {
			depth++
			pushed = append(pushed, ev.Name)
		} else if ev.Op == "pop" {
			depth--
		}
	}
	if depth != 0 {
		t.Fatalf("unbalanced push/pop after exception: depth=%d", depth)
	}
	want := []string{
		"sglang:scheduler.run_batch mode=unknown bs=0 num_tokens=0 cuda_graph=unknown",
		"sglang:scheduler.run_batch mode=unknown bs=0 num_tokens=0 cuda_graph=unknown",
		"sglang:tp_worker.forward_batch_generation mode=unknown bs=0 num_tokens=0 cuda_graph=unknown",
	}
	if strings.Join(pushed, "\n") != strings.Join(want, "\n") {
		t.Fatalf("fallback markers = %v, want %v", pushed, want)
	}
}

func TestSGLangPythonHookGCAndSyncAndIPC(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()

	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "scheduler.py"), `
class _Sock:
    def poll(self, timeout=0):
        return 1
    def recv_pyobj(self):
        return {"req": 1}

class Scheduler:
    def __init__(self):
        self.recv_from_tokenizer = _Sock()

    def get_next_batch_to_run(self):
        return "batch"

    def process_batch_result(self, batch, result):
        return (batch, result)
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	out := runPythonScript(t, python, env, `
import gc, json, sys, types

nvtx_events = []
sync_calls = []

nvtx_mod = types.ModuleType("torch.cuda.nvtx")
nvtx_mod.range_push = lambda name: nvtx_events.append(("push", name))
nvtx_mod.range_pop = lambda: nvtx_events.append(("pop", ""))
cuda_mod = types.ModuleType("torch.cuda")
cuda_mod.nvtx = nvtx_mod
def orig_sync(device=None):
    sync_calls.append(device)
    return "synced"
cuda_mod.synchronize = orig_sync
torch_mod = types.ModuleType("torch")
torch_mod.cuda = cuda_mod
sys.modules["torch"] = torch_mod
sys.modules["torch.cuda"] = cuda_mod
sys.modules["torch.cuda.nvtx"] = nvtx_mod

from sglang.srt.managers.scheduler import Scheduler
import cudaprofsglang

sched = Scheduler()
assert sched.recv_from_tokenizer.poll(10) == 1
assert sched.get_next_batch_to_run() == "batch"
assert sched.process_batch_result("b", "r") == ("b", "r")
assert torch_mod.cuda.synchronize(0) == "synced"
gc.collect(0)
gc.collect(2)

before_uninstall = list(nvtx_events)
cudaprofsglang.uninstall_runtime_hooks()
assert cudaprofsglang._gc_callback not in gc.callbacks
assert torch_mod.cuda.synchronize is orig_sync

# After teardown, neither gc.collect nor torch.cuda.synchronize emits markers.
nvtx_events.clear()
gc.collect(0)
assert torch_mod.cuda.synchronize(1) == "synced"
assert nvtx_events == [], f"unexpected markers after uninstall: {nvtx_events}"
assert sync_calls == [0, 1]

print(json.dumps(before_uninstall))
`)

	var events [][]string
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &events); err != nil {
		t.Fatalf("decode events: %v\nraw: %s", err, out)
	}
	depth := 0
	var pushed []string
	for _, ev := range events {
		switch ev[0] {
		case "push":
			depth++
			pushed = append(pushed, ev[1])
		case "pop":
			depth--
			if depth < 0 {
				t.Fatalf("unbalanced pop in %v", events)
			}
		}
	}
	if depth != 0 {
		t.Fatalf("unbalanced push/pop depth=%d events=%v", depth, events)
	}
	want := []string{
		"nvtx:ipc dir=poll",
		"sglang:scheduler.get_next_batch_to_run",
		"sglang:scheduler.process_batch_result",
		"python:cuda.synchronize",
		"python:gc.collect.gen0",
		"python:gc.collect.gen2",
	}
	if strings.Join(pushed, "\n") != strings.Join(want, "\n") {
		t.Fatalf("pushed = %v, want %v", pushed, want)
	}
}
