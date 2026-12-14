package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func readCampaignReport(t *testing.T, o *campaignOptions) campaignReport {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(o.dir, "campaign.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r campaignReport
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

// TestCampaignPreflightRefuses plants each fault the preflight exists to
// catch and checks that the campaign refuses before its first launch.
func TestCampaignPreflightRefuses(t *testing.T) {
	tests := []struct {
		name  string
		plant func(t *testing.T, o *campaignOptions)
		want  string
	}{
		{"agent hash", func(t *testing.T, o *campaignOptions) {
			if err := os.WriteFile(o.agent, []byte("rebuilt"), 0700); err != nil {
				t.Fatal(err)
			}
		}, "agent: " + "/"},
		{"no manifest entry", func(t *testing.T, o *campaignOptions) {
			o.harness = testHarness(t, o.agent, o.self)
		}, "target_binary: manifest has no sha256"},
		{"no manifest", func(t *testing.T, o *campaignOptions) {
			o.harness.manifest = filepath.Join(t.TempDir(), "absent.json")
		}, "read manifest"},
		{"agent revision", func(t *testing.T, o *campaignOptions) {
			o.harness.agentRevision = func(string) (string, error) { return "deadbeef1", nil }
		}, `agent revision "deadbeef1" is not the manifest's source revision`},
		{"dirty agent", func(t *testing.T, o *campaignOptions) {
			o.harness.agentRevision = func(string) (string, error) { return testRevision[:9] + "-dirty", nil }
		}, "-dirty"},
		{"unnamed agent", func(t *testing.T, o *campaignOptions) {
			o.harness.agentRevision = func(string) (string, error) { return "", nil }
		}, `agent revision ""`},
		{"undefined symbol", func(t *testing.T, o *campaignOptions) {
			// Preflight resolves symlinks. The host's true may resolve to
			// a multicall binary, so give the target its own executable.
			target := filepath.Join(t.TempDir(), "target")
			if err := os.WriteFile(target, []byte("#!/bin/sh\nexit 0\n"), 0700); err != nil {
				t.Fatal(err)
			}
			target, err := filepath.EvalSymlinks(target)
			if err != nil {
				t.Fatal(err)
			}
			o.commands[1][0] = target
			o.harness = testHarness(t, o.agent, o.self, o.commands[0][0], target)
			o.manifest = o.harness.manifest
			calls := 0
			t.Cleanup(func() {
				if calls != 1 {
					t.Errorf("ldd checks for target = %d, want 1", calls)
				}
			})
			o.harness.ldd = func(path string, _ []string) ([]string, bool, error) {
				if path == target {
					calls++
					return []string{"undefined symbol: cuGraphNodeGetToolsId\t(" + path + ")"}, false, nil
				}
				return nil, false, nil
			}
		}, "undefined symbol: cuGraphNodeGetToolsId"},
		{"inherited switch", func(t *testing.T, o *campaignOptions) {
			t.Setenv("CUDAPROF_GRAPH_LIFECYCLE", "1")
		}, `CUDAPROF_GRAPH_LIFECYCLE="1"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := testCampaignOptions(t)
			tt.plant(t, o)
			launches := 0
			o.run = func(context.Context, campaignJob) error { launches++; return nil }
			err := runCampaign(o, io.Discard, io.Discard)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want refusal naming %q", err, tt.want)
			}
			if launches != 0 {
				t.Fatalf("%d launches after a refused preflight", launches)
			}
			r := readCampaignReport(t, o)
			if r.Refused == "" || r.Verdict != nil || len(r.Blocks) != 0 {
				t.Fatalf("receipt refused %q, verdict %+v, %d blocks", r.Refused, r.Verdict, len(r.Blocks))
			}
		})
	}
}

// TestCampaignBinarySwap replaces the agent during a run: the check after
// that run and the postflight both catch it, and the verdict is FAIL.
func TestCampaignBinarySwap(t *testing.T) {
	for _, at := range []int{3, 6 * 8} {
		o := testCampaignOptions(t)
		run, n := o.run, 0
		o.run = func(ctx context.Context, j campaignJob) error {
			if n++; n == at {
				if err := os.WriteFile(o.agent, []byte("swapped"), 0700); err != nil {
					t.Fatal(err)
				}
			}
			return run(ctx, j)
		}
		err := runCampaign(o, io.Discard, io.Discard)
		r := readCampaignReport(t, o)
		if err == nil || r.Verdict == nil || r.Verdict.Verdict != diag.Fail {
			t.Fatalf("swap at run %d: err %v, verdict %+v, want FAIL", at, err, r.Verdict)
		}
		if r.Postflight == nil || len(r.Postflight.Changed) != 1 || !strings.HasPrefix(r.Postflight.Changed[0], "agent: ") {
			t.Fatalf("swap at run %d: postflight %+v, want the agent changed", at, r.Postflight)
		}
		swapped := r.Blocks[(at-1)/8].Runs[(at-1)%8]
		if swapped.Outcome != diag.Failed || !strings.Contains(swapped.Failure, "binary: agent") {
			t.Fatalf("swap at run %d: that run %+v, want failed on the binary", at, swapped)
		}
	}
}

// TestCampaignUnmeasured: five blocks is a complete campaign whose
// summaries are UNMEASURED and carry no number; six is measured.
func TestCampaignUnmeasured(t *testing.T) {
	o := testCampaignOptions(t)
	o.blocks = 5
	var stderr bytes.Buffer
	err := runCampaign(o, io.Discard, &stderr)
	if err == nil || !strings.Contains(err.Error(), "UNMEASURED") {
		t.Fatalf("err = %v, want UNMEASURED", err)
	}
	r := readCampaignReport(t, o)
	if r.Verdict == nil || r.Verdict.Verdict != diag.Complete {
		t.Fatalf("verdict %+v, want COMPLETE", r.Verdict)
	}
	for name, s := range map[string]*diag.Statistic{"effect": r.Effect, "base overhead": ptr(r.Overhead["base"]), "target overhead": ptr(r.Overhead["target"])} {
		if s == nil || s.Status != diag.StatusUnmeasured || s.N != 5 || s.Median != nil {
			t.Errorf("%s %+v, want UNMEASURED at n=5 with no number", name, s)
		}
	}
	if r.Interval != nil {
		t.Errorf("interval %+v from 5 blocks", r.Interval)
	}
	out := stderr.String()
	if !strings.Contains(out, "device-window effect: UNMEASURED (n=5, need 6)\n") || strings.Contains(out, "%") || !strings.HasSuffix(out, "VERDICT COMPLETE\n") {
		t.Errorf("summary prints a number for an unmeasured metric or lacks the verdict:\n%s", out)
	}
}

func ptr[T any](v T) *T { return &v }

// TestCampaignCaptureRevision: a capture whose capability record names
// another agent revision fails its run.
func TestCampaignCaptureRevision(t *testing.T) {
	o := testCampaignOptions(t)
	o.checkCapture = func(string, string) error {
		return captureHarnessCheck(statusCapture(t, map[string]any{"capability": map[string]any{"agent_revision": "deadbeef1"}}), testRevision)
	}
	if err := runCampaign(o, io.Discard, io.Discard); err == nil {
		t.Fatal("campaign accepted captures from another agent revision")
	}
	r := readCampaignReport(t, o)
	if r.Verdict == nil || r.Verdict.Verdict != diag.Fail || !strings.Contains(strings.Join(r.Verdict.Reasons, "\n"), "agent revision") {
		t.Fatalf("verdict %+v, want FAIL on the agent revision", r.Verdict)
	}
}

func statusCapture(t *testing.T, status map[string]any) *cudaprof.Capture {
	t.Helper()
	data, err := json.Marshal(map[string]any{"status": status})
	if err != nil {
		t.Fatal(err)
	}
	return &cudaprof.Capture{Files: map[string][]byte{"capture-status.json": data}}
}

func TestCaptureHarnessCheck(t *testing.T) {
	tests := []struct {
		name   string
		status map[string]any
		want   diag.EvidenceOutcome
	}{
		{"abbreviated revision", map[string]any{"capability": map[string]any{"agent_revision": testRevision[:9]}}, diag.Passed},
		{"full revision", map[string]any{"capability": map[string]any{"agent_revision": testRevision}}, diag.Passed},
		{"other revision", map[string]any{"capability": map[string]any{"agent_revision": "deadbeef1"}}, diag.Failed},
		{"no revision", map[string]any{"capability": map[string]any{}}, diag.Failed},
		{"short revision", map[string]any{"capability": map[string]any{"agent_revision": "5c33"}}, diag.Failed},
		{"knob mismatch", map[string]any{"capability": map[string]any{"agent_revision": testRevision[:9]}, "native_knob_mismatch": []string{`CUDAPROF_BUFFER_POOL: exported "32", agent reports buffer_count 16`}}, diag.Failed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := runOutcome(captureHarnessCheck(statusCapture(t, tt.status), testRevision)); got != tt.want {
				t.Errorf("outcome %s, want %s", got, tt.want)
			}
		})
	}
	bad := &cudaprof.Capture{Files: map[string][]byte{"capture-status.json": []byte("{")}}
	if got := runOutcome(captureHarnessCheck(bad, testRevision)); got != diag.Errored {
		t.Errorf("unreadable status: outcome %s, want errored", got)
	}
}

// TestRunABMissingRun: a target capture that fails leaves the control
// missing, and the verdict INCOMPLETE.
func TestRunABMissingRun(t *testing.T) {
	dir := t.TempDir()
	var seen []string
	opts := testABOptions(t, "-o", dir, "-base", "spin 1000 2522 50", "-target", "spin 900 2522 50", "-control")
	capture := fakeABCapture(t, &seen)
	opts.capture = func(flags []string, out, log string, command []string) error {
		if filepath.Base(out) == "target.pprof" {
			return errors.New("exit status 1")
		}
		return capture(flags, out, log, command)
	}
	var stdout bytes.Buffer
	if err := runAB(opts, &stdout, io.Discard); err == nil {
		t.Fatal("ab succeeded with a failed capture")
	}
	out := stdout.String()
	for _, want := range []string{
		"arm base: expected 1 got 1 (failed 0, errored 0, missing 0)",
		"arm target: expected 1 got 0 (failed 0, errored 1, missing 0)",
		"arm control: expected 1 got 0 (failed 0, errored 0, missing 1)",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if !strings.HasSuffix(out, "VERDICT INCOMPLETE\n") {
		t.Errorf("output does not end with VERDICT INCOMPLETE:\n%s", out)
	}
}

// TestRunABPreflightRefuses: ab refuses before its first capture.
func TestRunABPreflightRefuses(t *testing.T) {
	var seen []string
	opts := testABOptions(t, "-o", t.TempDir(), "-base", "spin 1000 2522 50", "-target", "spin 900 2522 50")
	opts.capture = fakeABCapture(t, &seen)
	opts.harness.agentRevision = func(string) (string, error) { return "deadbeef1", nil }
	err := runAB(opts, io.Discard, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "agent revision") || seen != nil {
		t.Fatalf("err = %v, captured %v; want a refusal before any capture", err, seen)
	}
}

// TestRunABCaptureRevision: a capture from another agent revision fails.
func TestRunABCaptureRevision(t *testing.T) {
	var seen []string
	opts := testABOptions(t, "-o", t.TempDir(), "-base", "spin 1000 2522 50", "-target", "spin 900 2522 50")
	opts.capture = fakeABCapture(t, &seen)
	opts.checkCapture = captureHarnessCheck
	var stdout bytes.Buffer
	err := runAB(opts, &stdout, io.Discard)
	if err == nil || !strings.HasSuffix(stdout.String(), "VERDICT FAIL\n") {
		t.Fatalf("err = %v, output:\n%s\nwant VERDICT FAIL", err, stdout.String())
	}
}

// TestReadAgentRevision builds the agent as a shared library with and
// without a revision and reads the exported symbol back.
func TestReadAgentRevision(t *testing.T) {
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	if _, err := exec.LookPath(cc); err != nil {
		t.Skipf("no C toolchain: %v", err)
	}
	src := filepath.Join("..", "..", "..", "internal", "cudainject", "native")
	for _, rev := range []string{testRevision[:9], ""} {
		out := filepath.Join(t.TempDir(), "cupti_agent.so")
		args := []string{"-std=c11", "-O2", "-fPIC", "-shared", "-I", filepath.Join(src, "testcupti"), "-I", src}
		if rev != "" {
			args = append(args, `-DCUDAPROF_AGENT_REVISION="`+rev+`"`)
		}
		if runtime.GOOS == "darwin" {
			args = append(args, "-undefined", "dynamic_lookup")
		}
		args = append(args, filepath.Join(src, "cupti_agent.c"), filepath.Join(src, "testcupti", "stubcupti.c"), "-o", out, "-lpthread")
		ctx := testdeadline.Context(t)
		if b, err := testdeadline.Command(ctx, cc, args...).CombinedOutput(); err != nil {
			t.Fatalf("build agent: %v\n%s", testdeadline.Err(ctx, err), b)
		}
		got, err := readAgentRevision(out)
		if err != nil || got != rev {
			t.Errorf("readAgentRevision = %q, %v; want %q", got, err, rev)
		}
	}
	notAgent := filepath.Join(t.TempDir(), "x")
	if err := os.WriteFile(notAgent, []byte("not an object"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := readAgentRevision(notAgent); err == nil {
		t.Error("read a revision from a file that is not an object")
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := readAgentRevision(self); err == nil || !strings.Contains(err.Error(), "no cudaprof_agent_revision") {
		t.Errorf("object without the symbol: err = %v", err)
	}
}

func TestLddProblems(t *testing.T) {
	out := []byte(`	linux-vdso.so.1 (0x0000ea1fd478d000)
	libcuda.so.1 => /lib/aarch64-linux-gnu/libcuda.so.1 (0x0000ea1fce9b0000)
	libcupti.so.13 => not found
undefined symbol: cuGraphNodeGetToolsId	(bin/graphargs-host134.ticket1)
undefined symbol: cuGraphGetId	(bin/graphargs-host134.ticket1)
`)
	got := lddProblems(out)
	want := []string{"libcupti.so.13 => not found", "undefined symbol: cuGraphNodeGetToolsId\t(bin/graphargs-host134.ticket1)", "undefined symbol: cuGraphGetId\t(bin/graphargs-host134.ticket1)"}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("lddProblems = %q, want %q", got, want)
	}
}

// TestLddUndefined runs the real ldd -r on a library that calls a function
// nothing defines, the failure that killed a GB10 ticket at load.
func TestLddUndefined(t *testing.T) {
	if runtime.GOOS != "linux" {
		if _, _, err := lddUndefined("/bin/sh", nil); !errors.Is(err, errLddUnavailable) {
			t.Fatalf("ldd on %s: %v, want unavailable", runtime.GOOS, err)
		}
		t.Skip("ldd -r runs on Linux only")
	}
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "u.c")
	if err := os.WriteFile(src, []byte("extern void cudaprof_no_such_symbol(void);\nvoid f(void) { cudaprof_no_such_symbol(); }\n"), 0600); err != nil {
		t.Fatal(err)
	}
	lib := filepath.Join(dir, "libu.so")
	ctx := testdeadline.Context(t)
	if b, err := testdeadline.Command(ctx, cc, "-shared", "-fPIC", src, "-o", lib).CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", testdeadline.Err(ctx, err), b)
	}
	undefined, static, err := lddUndefined(lib, os.Environ())
	if err != nil || static || len(undefined) != 1 || !strings.Contains(undefined[0], "cudaprof_no_such_symbol") {
		t.Errorf("ldd -r %s = %q, %v, %v; want cudaprof_no_such_symbol undefined", lib, undefined, static, err)
	}
	sh, err := exec.LookPath("sh")
	if err != nil {
		t.Fatal(err)
	}
	if undefined, _, err := lddUndefined(sh, os.Environ()); err != nil || len(undefined) != 0 {
		t.Errorf("ldd -r %s = %q, %v; want nothing undefined", sh, undefined, err)
	}
}

// TestManifestCommand writes a manifest and preflights against it.
func TestManifestCommand(t *testing.T) {
	dir := t.TempDir()
	agent := filepath.Join(dir, "agent.so")
	if err := os.WriteFile(agent, []byte("agent"), 0600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runManifestCommand([]string{"-revision", testRevision, agent}, &out); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(path, out.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	h := harness{manifest: path, ldd: func(string, []string) ([]string, bool, error) { return nil, true, nil }, agentRevision: func(string) (string, error) { return testRevision[:7], nil }}
	p, err := h.preflight([]harnessRole{{"agent", agent}}, nil)
	if err != nil || p.Revision != testRevision || len(p.Files) != 1 || p.Files[0].Linkage != "static" {
		t.Fatalf("preflight %+v, %v", p, err)
	}
	for _, args := range [][]string{{agent}, {"-revision", "main", agent}, {"-revision", testRevision}} {
		if err := runManifestCommand(args, io.Discard); err == nil {
			t.Errorf("manifest %q accepted", args)
		}
	}
}
