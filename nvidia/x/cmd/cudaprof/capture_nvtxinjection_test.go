package main

import (
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// fakeAgent builds a shared library at dir/name from C source src, the
// stand-in for an injection library: exportsSymbol reads its symbols the
// way it reads the agent's.
func fakeAgent(t *testing.T, dir, name, src string) string {
	t.Helper()
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	if _, err := exec.LookPath(cc); err != nil {
		t.Skipf("no C toolchain: %v", err)
	}
	c := filepath.Join(dir, name+".c")
	if err := os.WriteFile(c, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, name)
	ctx := testdeadline.Context(t)
	if b, err := testdeadline.Command(ctx, cc, "-shared", "-fPIC", c, "-o", out).CombinedOutput(); err != nil {
		t.Fatalf("build %s: %v: %s", name, testdeadline.Err(ctx, err), b)
	}
	return out
}

const (
	nvtxAgentSource   = "int InitializeInjectionNvtx2(void *p) { return p != 0; }\n"
	noNVTXAgentSource = "int InitializeInjection(void) { return 1; }\n"
)

// cuptiLayout is a host whose CUPTI is not where the toolkit search looked:
// the agent's libcupti is a pip wheel's, on LD_LIBRARY_PATH, while
// CUDA_HOME holds another one, and the caller's environment names that
// other one in NVTX_INJECTION64_PATH. It returns the environment and the
// decoy's path.
func cuptiLayout(t *testing.T, root string) ([]string, string) {
	t.Helper()
	wheel := filepath.Join(root, "site-packages", "nvidia", "cu13", "lib")
	toolkit := filepath.Join(root, "cuda", "extras", "CUPTI", "lib64")
	for _, dir := range []string{wheel, toolkit} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "libcupti.so.13"), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	decoy := filepath.Join(toolkit, "libcupti.so.13")
	t.Setenv("CUDA_HOME", filepath.Join(root, "cuda"))
	return []string{"PATH=" + os.Getenv("PATH"), "LD_LIBRARY_PATH=" + wheel, "CUDA_HOME=" + filepath.Join(root, "cuda"), "NVTX_INJECTION64_PATH=" + decoy}, decoy
}

// TestCaptureArmsNVTXInjectionAtTheAgent covers the gap that made a whole
// campaign collect no NVTX range while the capability record said
// nvtx_markers: the launcher pointed NVTX_INJECTION64_PATH at a CUPTI it
// found under the toolkit, and set nothing when the target's CUPTI came
// from a pip wheel. NVTX injection names the agent, which hands NVTX to
// whichever libcupti it loaded, so no CUPTI layout can make it miss; an
// inherited path naming another library is pinned over and recorded.
func TestCaptureArmsNVTXInjectionAtTheAgent(t *testing.T) {
	root := t.TempDir()
	agent := fakeAgent(t, root, "agent.so", nvtxAgentSource)
	env, decoy := cuptiLayout(t, root)
	for _, mode := range []string{injectModePreload, injectModeCUDA} {
		t.Run(mode, func(t *testing.T) {
			o := captureOptions{Env: append([]string(nil), env...), Inject: agent, InjectMode: mode}
			got, nvtx := captureLaunchEnvironment(o, "s", "d")
			if v := lookupEnv(got, nvtxInjectionEnv); v != agent {
				t.Errorf("NVTX_INJECTION64_PATH = %q, want the agent %q", v, agent)
			}
			want := nvtxInjection{State: nvtxArmed, Path: agent, Inherited: decoy, Source: "launcher"}
			if nvtx == nil || *nvtx != want {
				t.Errorf("nvtx = %#v, want %#v", nvtx, want)
			}
			if strings.Count(strings.Join(got, "\n"), nvtxInjectionEnv+"=") != 1 {
				t.Errorf("environment holds NVTX_INJECTION64_PATH more than once: %q", got)
			}
		})
	}
}

// TestCaptureReportsNVTXInjectionUnavailable: an agent NVTX cannot call
// leaves the variable unset, inherited value included, and says so. A
// launcher that exported it anyway would have NVTX load the agent, find no
// entry point and stay a no-op, exactly the silent failure it exists to
// prevent.
func TestCaptureReportsNVTXInjectionUnavailable(t *testing.T) {
	root := t.TempDir()
	old := fakeAgent(t, root, "old-agent.so", noNVTXAgentSource)
	notELF := filepath.Join(root, "agent.txt")
	if err := os.WriteFile(notELF, []byte("not a library"), 0o644); err != nil {
		t.Fatal(err)
	}
	env, _ := cuptiLayout(t, root)
	tests := []struct {
		name, agent, reason string
	}{
		{"no entry point", old, "does not export InitializeInjectionNvtx2"},
		{"not a library", notELF, "not an ELF or Mach-O file"},
		{"absent", filepath.Join(root, "absent.so"), "not an ELF or Mach-O file"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, nvtx := captureLaunchEnvironment(captureOptions{Env: append([]string(nil), env...), Inject: tt.agent}, "s", "d")
			if v, ok := lookupEnvOK(got, nvtxInjectionEnv); ok {
				t.Errorf("NVTX_INJECTION64_PATH = %q exported for an agent NVTX cannot call", v)
			}
			if nvtx == nil || nvtx.State != nvtxUnavailable || !strings.Contains(nvtx.Reason, tt.reason) {
				t.Fatalf("nvtx = %#v, want unavailable because %q", nvtx, tt.reason)
			}
			if s := nvtx.String(); !strings.HasPrefix(s, "nvtx: unavailable: ") {
				t.Errorf("String() = %q", s)
			}
		})
	}
}

// TestCaptureWithoutAgentLeavesNVTXAlone: an uninstrumented run has no
// agent to collect ranges and no NVTX account; the caller's variable is
// the caller's.
func TestCaptureWithoutAgentLeavesNVTXAlone(t *testing.T) {
	env := []string{"NVTX_INJECTION64_PATH=/chosen/libnvtx.so"}
	got, nvtx := captureLaunchEnvironment(captureOptions{Env: env, NoInject: true}, "s", "d")
	if v := lookupEnv(got, nvtxInjectionEnv); v != "/chosen/libnvtx.so" || nvtx != nil {
		t.Errorf("NVTX_INJECTION64_PATH = %q, nvtx %#v; want the caller's value and no account", v, nvtx)
	}
}

// TestRecordArmsNVTXInjection: record and stream arm NVTX injection as
// capture does, and their receipt says what they did.
func TestRecordArmsNVTXInjection(t *testing.T) {
	root := t.TempDir()
	agent := fakeAgent(t, root, "agent.so", nvtxAgentSource)
	old := fakeAgent(t, root, "old-agent.so", noNVTXAgentSource)
	env, decoy := cuptiLayout(t, root)
	for _, kind := range []string{"record", "stream"} {
		o := rawOptions{kind: kind, injectMode: injectModePreload, modules: "off", windowMS: 1000}
		l, err := o.launch(env, "/out", agent)
		if err != nil {
			t.Fatal(err)
		}
		if v := lookupEnv(l.env, nvtxInjectionEnv); v != agent || l.nvtx.State != nvtxArmed || l.nvtx.Inherited != decoy {
			t.Errorf("%s: NVTX_INJECTION64_PATH = %q, nvtx %#v; want the agent, armed, inherited %q", kind, v, l.nvtx, decoy)
		}
		l, err = o.launch(env, "/out", old)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := lookupEnvOK(l.env, nvtxInjectionEnv); ok || l.nvtx.State != nvtxUnavailable {
			t.Errorf("%s: agent without the entry point: nvtx %#v, variable exported %v", kind, l.nvtx, ok)
		}
	}
}

// TestCheckNVTXInjection covers the agent's account replacing the
// launcher's: only the agent sees the variable the target actually
// started with, and a capture must never say armed where it cannot
// collect.
func TestCheckNVTXInjection(t *testing.T) {
	armed := &nvtxInjection{State: nvtxArmed, Path: "/a/agent.so", Source: "launcher"}
	unavailable := &nvtxInjection{State: nvtxUnavailable, Source: "launcher", Reason: "no entry point"}
	tests := []struct {
		name       string
		launcher   *nvtxInjection
		capability string
		state      string
		source     string
		reason     string
	}{
		{"agent agrees", armed, `{"nvtx_markers":true,"nvtx_injection":"armed"}`, nvtxArmed, "agent", ""},
		{"target unset it", armed, `{"nvtx_markers":true,"nvtx_injection":"unset","library":"/w/libcupti.so.13"}`, nvtxUnavailable, "agent", `nvtx_injection "unset"`},
		{"target pointed it elsewhere", armed, `{"nvtx_markers":true,"nvtx_injection":"other","library":"/w/libcupti.so.13"}`, nvtxUnavailable, "agent", "/w/libcupti.so.13"},
		{"marker activity off", armed, `{"nvtx_markers":false,"nvtx_injection":"armed"}`, nvtxUnavailable, "agent", "nvtx_markers false"},
		{"target armed it itself", unavailable, `{"nvtx_markers":true,"nvtx_injection":"armed"}`, nvtxArmed, "agent", ""},
		{"older agent", armed, `{"nvtx_markers":true}`, nvtxArmed, "launcher", ""},
		{"older agent, unavailable", unavailable, `{"nvtx_markers":true}`, nvtxUnavailable, "launcher", "no entry point"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := checkNVTXInjection(tt.launcher, json.RawMessage(tt.capability))
			if got.State != tt.state || got.Source != tt.source || !strings.Contains(got.Reason, tt.reason) || (tt.reason == "" && got.Reason != "") {
				t.Errorf("got %#v, want state %s source %s reason %q", got, tt.state, tt.source, tt.reason)
			}
		})
	}
	if checkNVTXInjection(nil, json.RawMessage(`{"nvtx_injection":"armed"}`)) != nil {
		t.Error("no launcher account (no agent injected) became one")
	}
}

// TestCaptureStatusCarriesTheAgentsNVTXAccount runs the real agent, linked
// against the stub CUPTI, under capture. The capture status must carry the
// agent's own nvtx_injection, not only what the launcher exported.
func TestCaptureStatusCarriesTheAgentsNVTXAccount(t *testing.T) {
	target := stubAgentTarget(t)
	// The agent is linked into the target, so the driver's injection
	// variable names it without loading anything twice.
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{target, "sustained", "1", "1", "8", "0"},
		Env:          []string{"PATH=" + os.Getenv("PATH"), "NVTX_INJECTION64_PATH=/elsewhere/libcupti.so.13"},
		Inject:       target,
		InjectMode:   injectModeCUDA,
		Markers:      "1",
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := nvtxInjection{State: nvtxArmed, Path: target, Inherited: "/elsewhere/libcupti.so.13", Source: "agent"}
	if result.NVTX == nil || *result.NVTX != want {
		t.Errorf("nvtx_injection = %#v, want %#v (capture error %q)", result.NVTX, want, result.CaptureError)
	}
}

// TestCampaignStopNamesUnarmedNVTX: a campaign that stops because no kernel
// carries NVTX metadata names each arm whose NVTX injection could not be
// armed, the usual cause, and no armed one.
func TestCampaignStopNamesUnarmedNVTX(t *testing.T) {
	got := unarmedNVTX(map[string]*nvtxInjection{
		"base":   {State: nvtxArmed, Path: "/a.so"},
		"target": {State: nvtxUnavailable, Reason: "/old.so does not export InitializeInjectionNvtx2"},
	})
	if want := "; target nvtx: unavailable: /old.so does not export InitializeInjectionNvtx2"; got != want {
		t.Errorf("unarmedNVTX = %q, want %q", got, want)
	}
	if got := unarmedNVTX(nil); got != "" {
		t.Errorf("unarmedNVTX(nil) = %q, want empty", got)
	}
}
