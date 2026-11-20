//go:build unix

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// TestMain lets the test binary stand in for SGLang's Python: with
// FAKE_SGLANG set, "-c ..." prints a version and "-m
// sglang.launch_server ... --port N" serves fakeSGLang on N after
// starting a child process in its group, whose PID it writes to the file
// FAKE_SGLANG names.
func TestMain(m *testing.M) {
	if pidFile := os.Getenv("FAKE_SGLANG"); pidFile != "" {
		fakePython(pidFile, os.Args[1:])
		return
	}
	os.Exit(m.Run())
}

func fakePython(pidFile string, args []string) {
	if len(args) > 0 && args[0] == "-c" {
		fmt.Println("0.5.18")
		return
	}
	i := slices.Index(args, "--port")
	if i < 0 || i+1 >= len(args) {
		os.Exit(2)
	}
	child := exec.Command("sleep", "300")
	if err := child.Start(); err != nil {
		os.Exit(3)
	}
	os.WriteFile(pidFile, []byte(strconv.Itoa(child.Process.Pid)), 0o644)
	os.WriteFile(pidFile+".args", []byte(strings.Join(args, "\n")), 0o644)
	f := &fakeSGLang{itl: time.Millisecond}
	http.ListenAndServe("127.0.0.1:"+args[i+1], http.HandlerFunc(f.ServeHTTP))
}

func freePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

var testPoints = []WorkloadPoint{
	{Concurrency: 1, Source: "test point 0", Warmup: prompts(1, 4), Measured: prompts(2, 4)},
	{Concurrency: 4, Measured: prompts(6, 4)},
}

func writeWorkload(t *testing.T, dir string, points []WorkloadPoint) string {
	t.Helper()
	w := Workload{Name: "test", Points: points}
	b, err := json.Marshal(w)
	if err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(dir, "workload.json")
	if err := os.WriteFile(name, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return name
}

// TestRunStartsAndStops runs the adapter against the fake Python and
// checks that the whole process group, launcher and child, is gone once
// the run returns.
func TestRunStartsAndStops(t *testing.T) {
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "child.pid")
	t.Setenv("FAKE_SGLANG", pidFile)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	model := filepath.Join(dir, "hub", "models--Org--Model-8B", "snapshots", "abc123")
	out := filepath.Join(dir, "out")
	cfg := config{
		python: exe, model: model, workload: writeWorkload(t, dir, testPoints), out: out,
		port: freePort(t), ready: time.Minute,
		flags: []string{"--quantization", "fp8", "--download-dir", dir, "--log-dir=" + dir,
			"--chat-template=templates/chat.jinja", "--tokenizer-path", "models/x"},
	}
	rec, err := run(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatal(err)
	}
	pid, _ := strconv.Atoi(string(b))
	if syscall.Kill(pid, 0) == nil {
		t.Errorf("server's child %d still running after run returned", pid)
		syscall.Kill(pid, syscall.SIGKILL)
	}
	args, _ := os.ReadFile(pidFile + ".args")
	if want := "-m\nsglang.launch_server\n--model-path\n" + model + "\n--host\n127.0.0.1\n--port\n"; !strings.HasPrefix(string(args), want) {
		t.Errorf("launch args %q, want prefix %q", args, want)
	}
	if rec.SGLangVersion != "0.5.18" || rec.Model != "Org/Model-8B" || rec.Revision != "abc123" || len(rec.Points) != 2 {
		t.Errorf("record %+v", rec)
	}
	wantFlags := []string{"--quantization", "fp8", "--download-dir", hashString(dir), "--log-dir=" + hashString(dir),
		"--chat-template=" + hashString("templates/chat.jinja"), "--tokenizer-path", hashString("models/x")}
	if !slices.Equal(rec.Flags, wantFlags) {
		t.Errorf("flags %q, want %q", rec.Flags, wantFlags)
	}
	checkPrivate(t, out, dir)
	var buf bytes.Buffer
	if err := summarizeFile(&buf, filepath.Join(out, recordName)); err != nil || !strings.Contains(buf.String(), "Org/Model-8B@abc123") {
		t.Errorf("summarize = %q, %v", buf.String(), err)
	}
}

// checkPrivate fails if a record the adapter wrote in out holds a path,
// the test's directory, the host, the user, an address or an environment
// value, anywhere in its JSON strings.
func checkPrivate(t *testing.T, out, dir string) {
	t.Helper()
	bad := []string{dir, "127.0.0.1", "localhost", "PATH="}
	if h, err := os.UserHomeDir(); err == nil {
		bad = append(bad, h)
	}
	if h, err := os.Hostname(); err == nil && h != "" {
		bad = append(bad, h)
	}
	if u := os.Getenv("USER"); len(u) > 2 {
		bad = append(bad, u)
	}
	// The record's model is a repository ID, org/name, which is allowed
	// to contain a slash; every other string must not.
	var rec Record
	if b, err := os.ReadFile(filepath.Join(out, recordName)); err != nil || json.Unmarshal(b, &rec) != nil {
		t.Fatalf("read %s: %v", recordName, err)
	}
	for _, name := range []string{recordName, llmbench.PointsFile} {
		b, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		var v any
		if err := json.Unmarshal(b, &v); err != nil {
			t.Fatal(err)
		}
		for _, s := range jsonStrings(v) {
			if s == rec.Model {
				continue
			}
			if isPath(s) {
				t.Errorf("%s holds the path %q", name, s)
			}
			for _, x := range bad {
				if strings.Contains(s, x) {
					t.Errorf("%s holds %q in %q", name, x, s)
				}
			}
		}
	}
}

// jsonStrings returns every string, key or value, in a decoded JSON value.
func jsonStrings(v any) []string {
	switch v := v.(type) {
	case string:
		return []string{v}
	case []any:
		var out []string
		for _, x := range v {
			out = append(out, jsonStrings(x)...)
		}
		return out
	case map[string]any:
		var out []string
		for k, x := range v {
			out = append(out, k)
			out = append(out, jsonStrings(x)...)
		}
		return out
	}
	return nil
}

func TestRedact(t *testing.T) {
	tests := []struct{ in, want string }{
		{"--quantization", "--quantization"},
		{"fp8", "fp8"},
		{"/data/models", hashString("/data/models")},
		{"~/models", hashString("~/models")},
		{"--log-dir=/var/log/x", "--log-dir=" + hashString("/var/log/x")},
		{"--chat-template=./t.jinja", "--chat-template=" + hashString("./t.jinja")},
		{"--context-length=2048", "--context-length=2048"},
		{"models/x", hashString("models/x")},
		{"a/b.json", hashString("a/b.json")},
		{"--chat-template=templates/chat.jinja", "--chat-template=" + hashString("templates/chat.jinja")},
		{"Meta-Llama-3-8B-Instruct", "Meta-Llama-3-8B-Instruct"},
	}
	for _, tt := range tests {
		if got := redact([]string{tt.in}); got[0] != tt.want {
			t.Errorf("redact(%q) = %q, want %q", tt.in, got[0], tt.want)
		}
	}
}

func TestRunRefusesReservedFlags(t *testing.T) {
	for _, f := range []string{"--port", "--host=0.0.0.0", "--model-path"} {
		if _, err := launchArgs("m", 1, []string{f}); err == nil {
			t.Errorf("launchArgs with %s = nil error", f)
		}
	}
}

func TestRunURL(t *testing.T) {
	dir := t.TempDir()
	// The fake holds responses until 4 requests are in flight, so the
	// c=4 point reaches 4 however the scheduler runs; it comes first, with
	// no warmup, because the barrier opens only once.
	srv := (&fakeSGLang{perChunk: 2, barrier: 4}).serve(t)
	points := []WorkloadPoint{
		{Concurrency: 4, Source: "test point 0", Measured: prompts(6, 4)},
		{Concurrency: 1, Warmup: prompts(1, 4), Measured: prompts(2, 4)},
	}
	cfg := config{url: srv.URL, workload: writeWorkload(t, dir, points), out: dir, modelID: "Org/M", revision: "r1", topLogprobs: -1}
	rec, err := run(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if rec.Points[0].Effective != 4 || rec.Points[1].Effective != 1 || rec.Points[0].Source != "test point 0" {
		t.Errorf("record points %+v", rec.Points)
	}
	f, err := os.Open(filepath.Join(dir, llmbench.PointsFile))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ps, err := llmbench.ReadPoints(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(ps) != 2 || ps[0].Effective != 4 || ps[0].Requests[0].Logprobs != nil || len(ps[0].Requests) != 6 {
		t.Errorf("points %+v", ps)
	}
	checkPrivate(t, dir, dir)
}

func TestModelIdentity(t *testing.T) {
	tests := []struct {
		model, id, rev  string
		wantID, wantRev string
	}{
		{"/h/u/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/5334600", "", "", "NousResearch/Meta-Llama-3-8B-Instruct", "5334600"},
		{"/h/u/.cache/huggingface/hub/models--a--b/snapshots/r/", "x/y", "", "x/y", "r"},
		{"/data/llama", "", "", "", ""},
		{"/data/llama", "meta/llama", "v1", "meta/llama", "v1"},
	}
	for _, tt := range tests {
		id, rev := modelIdentity(tt.model, tt.id, tt.rev)
		if id != tt.wantID || rev != tt.wantRev {
			t.Errorf("modelIdentity(%q, %q, %q) = %q, %q; want %q, %q", tt.model, tt.id, tt.rev, id, rev, tt.wantID, tt.wantRev)
		}
	}
}

func TestReadWorkload(t *testing.T) {
	tests := []struct {
		name, json, err string
	}{
		{"ok", `{"name":"w","points":[{"concurrency":1,"warmup":[],"measured":[{"input_ids":[1],"max_new_tokens":2}]}]}`, ""},
		{"no points", `{"name":"w","points":[]}`, "no points"},
		{"zero concurrency", `{"points":[{"concurrency":0,"measured":[{"input_ids":[1],"max_new_tokens":2}]}]}`, "concurrency 0"},
		{"empty prompt", `{"points":[{"concurrency":1,"measured":[{"input_ids":[],"max_new_tokens":2}]}]}`, "0 input IDs"},
		{"unknown field", `{"points":[],"prompts":[]}`, "unknown field"},
	}
	for _, tt := range tests {
		_, err := ReadWorkload(strings.NewReader(tt.json))
		if tt.err == "" && err != nil || tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
			t.Errorf("%s: ReadWorkload = %v, want %q", tt.name, err, tt.err)
		}
	}
}
