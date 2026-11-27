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
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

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
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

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

func TestCaptureAnnotateGraphsFlagAndEnv(t *testing.T) {
	if !strings.Contains(captureHelp(), "--annotate-graphs") {
		t.Fatalf("capture help does not document --annotate-graphs")
	}

	tests := []struct {
		name        string
		args        []string
		wantMode    string
		wantActive  bool
		wantEnv     string
		wantMarkers string
		wantPyPath  bool
	}{
		{
			name:        "default_sglang_command",
			args:        []string{"--", "python3", "-m", "sglang.launch_server"},
			wantMode:    "off",
			wantEnv:     "0",
			wantMarkers: "0",
		},
		{
			name:       "default_non_sglang_command",
			args:       []string{"--", "python3", "train.py"},
			wantMode:   "off",
			wantActive: false,
			wantEnv:    "0",
			wantPyPath: false,
		},
		{
			name:       "on_non_sglang_command",
			args:       []string{"--annotate-graphs=on", "--", "python3", "train.py"},
			wantMode:   "on",
			wantActive: true,
			wantEnv:    "1",
			wantPyPath: true,
		},
		{
			name:       "opt_in_sglang_command",
			args:       []string{"--annotate-graphs", "--", "python3", "-m", "sglang.launch_server"},
			wantMode:   "on",
			wantActive: true,
			wantEnv:    "1",
			wantPyPath: true,
		},
		{
			name:        "explicit_markers_without_annotations",
			args:        []string{"--markers=true", "--", "python3", "-m", "sglang.launch_server"},
			wantMode:    "off",
			wantEnv:     "0",
			wantMarkers: "1",
		},
		{
			name:        "off_sglang_command",
			wantMarkers: "0",
			args:        []string{"--annotate-graphs=off", "--", "python3", "-m", "sglang.launch_server"},
			wantMode:    "off",
			wantActive:  false,
			wantEnv:     "0",
			wantPyPath:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts, err := parseCaptureArgs(tc.args)
			if err != nil {
				t.Fatalf("parseCaptureArgs(%v): %v", tc.args, err)
			}
			ag := resolveAnnotateGraphs(opts)
			if ag.Mode != tc.wantMode || ag.Active != tc.wantActive {
				t.Fatalf("resolveAnnotateGraphs = %+v, want mode=%q active=%v", ag, tc.wantMode, tc.wantActive)
			}
			dir := t.TempDir()
			opts.Env = []string{"PATH=/usr/bin"}
			env := captureEnvironment(opts, "sess", dir)
			if got := lookupEnv(env, "CUDAPROF_ANNOTATE_GRAPHS"); got != tc.wantEnv {
				t.Fatalf("CUDAPROF_ANNOTATE_GRAPHS = %q, want %q", got, tc.wantEnv)
			}
			if got := lookupEnv(env, "CUDAPROF_MARKERS"); got != tc.wantMarkers {
				t.Fatalf("CUDAPROF_MARKERS = %q, want %q", got, tc.wantMarkers)
			}
			pyPath := lookupEnv(env, "PYTHONPATH")
			hasPyPath := strings.Contains(pyPath, filepath.Join(dir, "python"))
			if hasPyPath != tc.wantPyPath {
				t.Fatalf("PYTHONPATH=%q has transport python dir=%v, want %v", pyPath, hasPyPath, tc.wantPyPath)
			}
		})
	}

	if _, err := parseCaptureArgs([]string{"--annotate-graphs=invalid", "--", "true"}); err == nil {
		t.Fatal("expected error for invalid --annotate-graphs mode")
	}

	// Verify capture-status.json serialization includes annotate_graphs.
	status := compactCaptureStatus(captureResult{
		AnnotateGraphs: &captureAnnotateGraphs{Mode: "auto", Active: true},
	})
	raw, err := json.Marshal(status)
	if err != nil {
		t.Fatalf("marshal captureStatus: %v", err)
	}
	var decoded struct {
		AnnotateGraphs *captureAnnotateGraphs `json:"annotate_graphs"`
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal captureStatus: %v", err)
	}
	if decoded.AnnotateGraphs == nil || decoded.AnnotateGraphs.Mode != "auto" || !decoded.AnnotateGraphs.Active {
		t.Fatalf("capture-status.json annotate_graphs = %+v, want mode=auto active=true", decoded.AnnotateGraphs)
	}

	// Verify sglang subcommand accepts -annotate-graphs=auto|on|off.
	for _, mode := range []string{"auto", "on", "off"} {
		cfg, help, err := parseSGLangFlags([]string{"-annotate-graphs=" + mode})
		if err != nil || help {
			t.Fatalf("parseSGLangFlags(%s): err=%v help=%v", mode, err, help)
		}
		if cfg.AnnotateGraphs != mode {
			t.Fatalf("sglang AnnotateGraphs = %q, want %q", cfg.AnnotateGraphs, mode)
		}
	}
	if _, _, err := parseSGLangFlags([]string{"-annotate-graphs=bogus"}); err == nil {
		t.Fatal("expected error for invalid sglang -annotate-graphs mode")
	}
}

const fakeTorchGraphHarness = `
import sys, types

nvtx_events = []
global_pre_hooks = []
global_post_hooks = []

class _Handle:
    def __init__(self, lst, fn):
        self._lst = lst
        self._fn = fn
    def remove(self):
        try:
            self._lst.remove(self._fn)
        except ValueError:
            pass

nvtx_mod = types.ModuleType("torch.cuda.nvtx")
nvtx_mod.range_push = lambda name: nvtx_events.append(("push", name))
nvtx_mod.range_pop = lambda: nvtx_events.append(("pop", ""))

class CUDAGraph:
    def __init__(self):
        self.capturing = False
    def capture_begin(self, pool=None, capture_error_mode="global"):
        self.capturing = True
    def capture_end(self):
        self.capturing = False

class graph:
    def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode="global"):
        self.cuda_graph = cuda_graph
    def __enter__(self):
        self.cuda_graph.capture_begin()
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cuda_graph.capture_end()
        return False

graphs_mod = types.ModuleType("torch.cuda.graphs")
graphs_mod.CUDAGraph = CUDAGraph
graphs_mod.graph = graph

cuda_mod = types.ModuleType("torch.cuda")
cuda_mod.nvtx = nvtx_mod
cuda_mod.graphs = graphs_mod
cuda_mod.CUDAGraph = CUDAGraph
cuda_mod.graph = graph

mod_pkg = types.ModuleType("torch.nn.modules.module")
def register_module_forward_pre_hook(fn):
    global_pre_hooks.append(fn)
    return _Handle(global_pre_hooks, fn)
def register_module_forward_hook(fn):
    global_post_hooks.append(fn)
    return _Handle(global_post_hooks, fn)
mod_pkg.register_module_forward_pre_hook = register_module_forward_pre_hook
mod_pkg.register_module_forward_hook = register_module_forward_hook

modules_pkg = types.ModuleType("torch.nn.modules")
modules_pkg.module = mod_pkg
nn_pkg = types.ModuleType("torch.nn")
nn_pkg.modules = modules_pkg

torch_mod = types.ModuleType("torch")
torch_mod.cuda = cuda_mod
torch_mod.nn = nn_pkg

sys.modules["torch"] = torch_mod
sys.modules["torch.cuda"] = cuda_mod
sys.modules["torch.cuda.nvtx"] = nvtx_mod
sys.modules["torch.cuda.graphs"] = graphs_mod
sys.modules["torch.nn"] = nn_pkg
sys.modules["torch.nn.modules"] = modules_pkg
sys.modules["torch.nn.modules.module"] = mod_pkg

class FakeModule:
    def __init__(self):
        self._children = {}
    def add_module(self, name, child):
        self._children[name] = child
        setattr(self, name, child)
        return child
    def named_modules(self, prefix=""):
        yield prefix, self
        for name, child in self._children.items():
            sub = f"{prefix}.{name}" if prefix else name
            yield from child.named_modules(sub)
    def __call__(self, *args, **kwargs):
        for h in list(global_pre_hooks):
            h(self, args)
        out = self.forward(*args, **kwargs)
        for h in list(global_post_hooks):
            h(self, args, out)
        return out
    def forward(self, x):
        return x
`

func TestSGLangGraphAnnotationCaptureOnlyAndVisitIndices(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()
	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tp_worker.py"), `
class TpModelWorker:
    def forward_batch_generation(self, batch):
        return batch
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	env = setCaptureEnv(env, "CUDAPROF_ANNOTATE_GRAPHS", "1")
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

	script := fakeTorchGraphHarness + `
import json
from sglang.srt.managers.tp_worker import TpModelWorker
import cudaprofsglang

class SelfAttn(FakeModule):
    def forward(self, x):
        return x + 1

class DecoderLayer(FakeModule):
    def __init__(self, fail_on_call=0):
        super().__init__()
        self.add_module("self_attn", SelfAttn())
        self._fail_on_call = fail_on_call
        self._calls = 0
    def forward(self, x):
        self._calls += 1
        if self._fail_on_call and self._calls == self._fail_on_call:
            raise RuntimeError("capture failed mid-layer")
        return self.self_attn(x)

class LayerList(FakeModule):
    def __init__(self, layer):
        super().__init__()
        self.add_module("7", layer)
    def forward(self, x):
        # Visit the same layer module 3 times inside a single capture.
        x = getattr(self, "7")(x)
        x = getattr(self, "7")(x)
        x = getattr(self, "7")(x)
        return x

class Transformer(FakeModule):
    def __init__(self, layer):
        super().__init__()
        self.add_module("layers", LayerList(layer))
    def forward(self, x):
        return self.layers(x)

class FakeModel(FakeModule):
    def __init__(self, layer):
        super().__init__()
        self.add_module("model", Transformer(layer))
    def forward(self, x):
        return self.model(x)

class StandaloneFallback:
    def __call__(self, x):
        for h in list(global_pre_hooks):
            h(self, (x,))
        out = x * 2
        for h in list(global_post_hooks):
            h(self, (x,), out)
        return out

model = FakeModel(DecoderLayer())
standalone = StandaloneFallback()

# 1. Eager forward BEFORE capture_begin: zero module NVTX ranges, zero global hooks.
assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
assert model(0) == 3
assert nvtx_events == [], f"eager pre-capture emitted events: {nvtx_events}"

# 2. First graph capture via capture_begin / capture_end.
g1 = CUDAGraph()
g1.capture_begin()
assert len(global_pre_hooks) == 1 and len(global_post_hooks) == 1
assert model(0) == 3
assert standalone(5) == 10
g1.capture_end()
assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
cap1_events = list(nvtx_events)
nvtx_events.clear()

# 3. Eager forward AFTER capture_end: zero module NVTX ranges.
assert model(0) == 3
assert nvtx_events == [], f"eager post-capture emitted events: {nvtx_events}"

# 4. Second graph capture resets visit counters fresh (via torch.cuda.graph context manager).
g2 = CUDAGraph()
with graph(g2):
    assert len(global_pre_hooks) == 1 and len(global_post_hooks) == 1
    assert model(0) == 3
assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
cap2_events = list(nvtx_events)
nvtx_events.clear()

# 5. Exception inside torch.cuda.graph unwinds hooks AND pops unclosed NVTX ranges.
failing_model = FakeModel(DecoderLayer(fail_on_call=2))
g3 = CUDAGraph()
raised = False
try:
    with graph(g3):
        failing_model(0)
except RuntimeError as err:
    raised = "capture failed mid-layer" in str(err)
assert raised, "expected RuntimeError to propagate"
assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
exc_events = list(nvtx_events)
nvtx_events.clear()

# Eager forward after exception still emits zero ranges.
assert model(0) == 3
assert nvtx_events == [], f"eager post-exception emitted events: {nvtx_events}"

# 6. uninstall_runtime_hooks restores CUDAGraph cleanly.
cudaprofsglang.uninstall_runtime_hooks()
g4 = CUDAGraph()
g4.capture_begin()
assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
assert model(0) == 3
g4.capture_end()
assert nvtx_events == [], f"post-uninstall capture emitted events: {nvtx_events}"

print(json.dumps({
    "cap1": cap1_events,
    "cap2": cap2_events,
    "exc": exc_events,
}))
`

	out := runPythonScript(t, python, env, script)
	var got struct {
		Cap1 [][]string `json:"cap1"`
		Cap2 [][]string `json:"cap2"`
		Exc  [][]string `json:"exc"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &got); err != nil {
		t.Fatalf("decode output: %v\nraw: %s", err, out)
	}

	checkBalanced := func(label string, evs [][]string) []string {
		t.Helper()
		depth := 0
		var pushed []string
		for _, ev := range evs {
			switch ev[0] {
			case "push":
				depth++
				pushed = append(pushed, ev[1])
			case "pop":
				depth--
				if depth < 0 {
					t.Fatalf("%s: unbalanced pop in %v", label, evs)
				}
			}
		}
		if depth != 0 {
			t.Fatalf("%s: unclosed NVTX ranges depth=%d events=%v", label, depth, evs)
		}
		return pushed
	}

	cap1Pushed := checkBalanced("cap1", got.Cap1)
	wantCap1 := []string{
		"FakeModel",
		"model",
		"model.layers",
		"model.layers.7",
		"model.layers.7.self_attn",
		"model.layers.7#2",
		"model.layers.7.self_attn#2",
		"model.layers.7#3",
		"model.layers.7.self_attn#3",
		"StandaloneFallback",
	}
	if strings.Join(cap1Pushed, "\n") != strings.Join(wantCap1, "\n") {
		t.Fatalf("cap1 pushed =\n%v\nwant\n%v", cap1Pushed, wantCap1)
	}

	cap2Pushed := checkBalanced("cap2", got.Cap2)
	wantCap2 := wantCap1[:len(wantCap1)-1] // same model without standalone, counters reset!
	if strings.Join(cap2Pushed, "\n") != strings.Join(wantCap2, "\n") {
		t.Fatalf("cap2 pushed =\n%v\nwant\n%v", cap2Pushed, wantCap2)
	}

	excPushed := checkBalanced("exc", got.Exc)
	wantExc := []string{
		"FakeModel",
		"model",
		"model.layers",
		"model.layers.7",
		"model.layers.7.self_attn",
		"model.layers.7#2",
	}
	if strings.Join(excPushed, "\n") != strings.Join(wantExc, "\n") {
		t.Fatalf("exc pushed =\n%v\nwant\n%v", excPushed, wantExc)
	}
}

func TestSGLangGraphAnnotationDisabledWhenOff(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()
	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tp_worker.py"), `
class TpModelWorker:
    def forward_batch_generation(self, batch):
        return batch
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	env = setCaptureEnv(env, "CUDAPROF_ANNOTATE_GRAPHS", "0")
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

	script := fakeTorchGraphHarness + `
from sglang.srt.managers.tp_worker import TpModelWorker

m = FakeModule()
g = CUDAGraph()
g.capture_begin()
assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
m(1)
g.capture_end()
assert nvtx_events == [], f"expected no NVTX events when disabled, got {nvtx_events}"
print("off-ok")
`
	out := runPythonScript(t, python, env, script)
	if !strings.Contains(out, "off-ok") {
		t.Fatalf("unexpected output: %q", out)
	}
}

func TestSGLangGraphAnnotationOverhead58Captures(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()
	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "managers", "tp_worker.py"), `
class TpModelWorker:
    def forward_batch_generation(self, batch):
        return batch
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	env = setCaptureEnv(env, "CUDAPROF_ANNOTATE_GRAPHS", "1")
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

	script := fakeTorchGraphHarness + `
import json, time

class Leaf(FakeModule):
    def forward(self, x):
        return x + 1

class Block(FakeModule):
    def __init__(self):
        super().__init__()
        self.add_module("attn", Leaf())
        self.add_module("mlp", Leaf())
    def forward(self, x):
        return self.mlp(self.attn(x))

class Model40(FakeModule):
    def __init__(self):
        super().__init__()
        self.blocks = []
        # 1 root + 13 blocks * (1 block + 2 leaves) = 40 module visits per capture.
        for i in range(13):
            b = Block()
            self.add_module(f"layers.{i}", b)
            self.blocks.append(b)
    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x

model = Model40()
captures = 58

# Baseline: unannotated 58 graph captures.
t0 = time.perf_counter_ns()
for _ in range(captures):
    g = CUDAGraph()
    g.capture_begin()
    model(0)
    g.capture_end()
baseline_ns = time.perf_counter_ns() - t0
assert len(nvtx_events) == 0

# Now import SGLang to activate capture-only graph annotation hooks.
from sglang.srt.managers.tp_worker import TpModelWorker

t1 = time.perf_counter_ns()
for _ in range(captures):
    g = CUDAGraph()
    g.capture_begin()
    model(0)
    g.capture_end()
annotated_ns = time.perf_counter_ns() - t1

assert len(global_pre_hooks) == 0 and len(global_post_hooks) == 0
pushes = sum(1 for op, _ in nvtx_events if op == "push")
pops = sum(1 for op, _ in nvtx_events if op == "pop")
assert pushes == captures * 40, f"pushes={pushes}, want {captures * 40}"
assert pops == pushes, f"pops={pops} != pushes={pushes}"

print(json.dumps({
    "captures": captures,
    "visits_per_capture": 40,
    "total_pushes": pushes,
    "baseline_ms": baseline_ns / 1e6,
    "annotated_ms": annotated_ns / 1e6,
    "overhead_ms": (annotated_ns - baseline_ns) / 1e6,
    "overhead_us_per_capture": (annotated_ns - baseline_ns) / 1e3 / captures,
}))
`
	out := runPythonScript(t, python, env, script)
	var metrics struct {
		Captures             int     `json:"captures"`
		VisitsPerCapture     int     `json:"visits_per_capture"`
		TotalPushes          int     `json:"total_pushes"`
		BaselineMS           float64 `json:"baseline_ms"`
		AnnotatedMS          float64 `json:"annotated_ms"`
		OverheadMS           float64 `json:"overhead_ms"`
		OverheadUSPerCapture float64 `json:"overhead_us_per_capture"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &metrics); err != nil {
		t.Fatalf("decode overhead metrics: %v\nraw: %s", err, out)
	}
	t.Logf("capture-only graph annotation overhead (%d captures x %d visits = %d NVTX ranges): baseline=%.3fms annotated=%.3fms overhead=%.3fms (%.1fus/capture)",
		metrics.Captures, metrics.VisitsPerCapture, metrics.TotalPushes,
		metrics.BaselineMS, metrics.AnnotatedMS, metrics.OverheadMS, metrics.OverheadUSPerCapture)
}

func TestSGLangSpecPhaseHooksPreRangeSafeAndNoScalarReads(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()

	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "speculative", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "speculative", "eagle_utils.py"), `
def verify_tree_greedy(draft_tokens, target_logits, *, fail=False):
    if fail:
        raise ValueError("verify failed")
    return ("verified", draft_tokens, target_logits)

def tree_speculative_sampling(draft_tokens, probs):
    return ("sampled", draft_tokens, probs)

def tree_speculative_sampling_target_only(draft_tokens, probs):
    return ("sampled_target_only", draft_tokens, probs)
`)
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "speculative", "eagle_worker.py"), `
class SpecTpSync:
    def sync(self, payload):
        return ("synced", payload)
    def __call__(self, payload):
        return ("called", payload)

class EAGLEWorker:
    def SpecTpSync(self, payload):
        return ("worker_synced", payload)
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

	out := runPythonScript(t, python, env, `
import json, sys, types

class PoisonScalar:
    """Fails the test if a hook inspects any attribute, length, or scalar value."""
    def __getattr__(self, name):
        raise AssertionError(f"hook must not read attribute {name!r}")
    def __len__(self):
        raise AssertionError("hook must not call len() on step tensors/scalars")
    def item(self):
        raise AssertionError("hook must not call .item() on step tensors")

poison = PoisonScalar()

# 1. Import spec modules BEFORE torch is imported (pre-range startup).
from sglang.srt.speculative import eagle_utils, eagle_worker

assert "torch" not in sys.modules, "spec hooks must not eagerly import torch"
assert eagle_utils.verify_tree_greedy(poison, poison) == ("verified", poison, poison)
assert eagle_utils.tree_speculative_sampling(poison, poison) == ("sampled", poison, poison)
assert eagle_worker.SpecTpSync().sync(poison) == ("synced", poison)
assert eagle_worker.EAGLEWorker().SpecTpSync(poison) == ("worker_synced", poison)

# 2. Simulate pre-range NVTX throwing errors: hooks degrade quietly and survive.
nvtx_events = []
nvtx_mod = types.ModuleType("torch.cuda.nvtx")
def failing_push(_name):
    raise RuntimeError("pre-range nvtx unavailable")
nvtx_mod.range_push = failing_push
nvtx_mod.range_pop = lambda: (_ for _ in ()).throw(RuntimeError("pre-range nvtx unavailable"))
cuda_mod = types.ModuleType("torch.cuda")
cuda_mod.nvtx = nvtx_mod
torch_mod = types.ModuleType("torch")
torch_mod.cuda = cuda_mod
sys.modules["torch"] = torch_mod
sys.modules["torch.cuda"] = cuda_mod
sys.modules["torch.cuda.nvtx"] = nvtx_mod

assert eagle_utils.verify_tree_greedy(poison, poison) == ("verified", poison, poison)

# 3. Active capture range: NVTX becomes active and pre-installed hooks emit phase markers.
nvtx_mod.range_push = lambda name: nvtx_events.append(("push", name))
nvtx_mod.range_pop = lambda: nvtx_events.append(("pop", ""))

syncer = eagle_worker.SpecTpSync()
worker = eagle_worker.EAGLEWorker()
assert syncer.sync(poison) == ("synced", poison)
assert syncer(poison) == ("called", poison)
assert worker.SpecTpSync(poison) == ("worker_synced", poison)
assert eagle_utils.verify_tree_greedy(poison, poison) == ("verified", poison, poison)
assert eagle_utils.tree_speculative_sampling(poison, poison) == ("sampled", poison, poison)
assert eagle_utils.tree_speculative_sampling_target_only(poison, poison) == ("sampled_target_only", poison, poison)

# Exception inside hooked function still balances push/pop.
try:
    eagle_utils.verify_tree_greedy(poison, poison, fail=True)
    raise AssertionError("expected ValueError")
except ValueError as err:
    assert str(err) == "verify failed"

active_events = list(nvtx_events)

# 4. Uninstall restores original callables cleanly.
import cudaprofsglang
cudaprofsglang.uninstall_runtime_hooks()
nvtx_events.clear()
assert syncer.sync(poison) == ("synced", poison)
assert eagle_utils.verify_tree_greedy(poison, poison) == ("verified", poison, poison)
assert eagle_utils.tree_speculative_sampling(poison, poison) == ("sampled", poison, poison)
assert nvtx_events == [], f"unexpected events after uninstall: {nvtx_events}"

print(json.dumps(active_events))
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
		"sglang:spec.SpecTpSync",
		"sglang:spec.SpecTpSync",
		"sglang:spec.SpecTpSync",
		"sglang:spec.verify_tree_greedy",
		"sglang:spec.tree_speculative_sampling",
		"sglang:spec.tree_speculative_sampling",
		"sglang:spec.verify_tree_greedy",
	}
	if strings.Join(pushed, "\n") != strings.Join(want, "\n") {
		t.Fatalf("pushed spec markers =\n%v\nwant\n%v", pushed, want)
	}
}

func TestSGLangSpecPhaseHooksDisabledWhenOff(t *testing.T) {
	python := requirePython3(t)
	mockDir := t.TempDir()

	writeTestFile(t, filepath.Join(mockDir, "sglang", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "speculative", "__init__.py"), "")
	writeTestFile(t, filepath.Join(mockDir, "sglang", "srt", "speculative", "eagle_utils.py"), `
def verify_tree_greedy(x):
    return x
def tree_speculative_sampling(x):
    return x
`)

	_, env := prepareSGLangHookEnv(t, mockDir)
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_SPEC_HOOK", "0")
	env = setCaptureEnv(env, "CUDAPROF_PYTHON_GC_HOOK", "0")

	out := runPythonScript(t, python, env, `
import sys, types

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

from sglang.srt.speculative import eagle_utils
assert eagle_utils.verify_tree_greedy(1) == 1
assert eagle_utils.tree_speculative_sampling(2) == 2
assert nvtx_events == [], f"expected no events when spec hooks off, got {nvtx_events}"
print("spec-off-ok")
`)
	if !strings.Contains(out, "spec-off-ok") {
		t.Fatalf("unexpected output: %q", out)
	}
}
