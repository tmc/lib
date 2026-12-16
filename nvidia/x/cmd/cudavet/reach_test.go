package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func writeCubinTestCapture(t *testing.T, dir, name string, samples []*profile.Sample) string {
	t.Helper()
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     samples,
	}
	var buf bytes.Buffer
	err := cudaprof.Write(&buf, &cudaprof.Capture{
		Profile:         p,
		CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"},
		Files:           map[string][]byte{"fixture.txt": []byte("fixture")},
	})
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, name)
	if err := os.WriteFile(out, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return out
}

func cubinFileSHA256(t *testing.T, path string) ([]byte, string) {
	t.Helper()
	raw, err := readCubinBytes(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	return raw, hex.EncodeToString(sum[:])
}

func TestCubinVetReachabilityAndLaunchFacts(t *testing.T) {
	dir := t.TempDir()
	rawPlant, plantSHA := cubinFileSHA256(t, plantHex)

	// 1. Propagate DynSmemMin and Block from pprof into smembounds, barrier, and headroom.
	pprofClean := writeCubinTestCapture(t, dir, "clean.pprof", []*profile.Sample{
		{
			Value: []int64{1},
			Label: map[string][]string{
				"subtype":       {"kernel"},
				"name":          {"smem_ok"},
				"module_sha256": {plantSHA},
				"block":         {"256,1,1"},
				"smem":          {"0"},
			},
		},
		{
			Value: []int64{1},
			Label: map[string][]string{
				"subtype":       {"kernel"},
				"name":          {"bar_in_if"},
				"module_sha256": {plantSHA},
				"block":         {"64,1,1"},
				"smem":          {"0"},
			},
		},
	})

	// Without -active-only: linked-only defective kernels in plant.sm_121a still fail (exit 1),
	// while active kernels (smem_ok, bar_in_if) have 0 findings thanks to propagated block & smem.
	var stdout, stderr bytes.Buffer
	code := runCubinVet([]string{"-json", "-checks", "smembounds,barrier", "-active-from", pprofClean, plantHex}, &stdout, &stderr)
	if code != 1 {
		t.Fatalf("without -active-only: exit %d, want 1\nstdout:\n%s\nstderr:\n%s", code, stdout.String(), stderr.String())
	}
	var fullRep CubinVetReport
	if err := json.Unmarshal(stdout.Bytes(), &fullRep); err != nil {
		t.Fatal(err)
	}
	if fullRep.ReachSummary == nil || fullRep.ReachSummary.ActiveKernels != 2 || fullRep.ReachSummary.LinkedOnlyKernels == 0 {
		t.Fatalf("unexpected reach summary: %+v", fullRep.ReachSummary)
	}
	if fullRep.ReachSummary.ActiveFindings != 0 || fullRep.ReachSummary.LinkedOnlyFindings == 0 {
		t.Fatalf("expected 0 active findings and >0 linked-only findings, got %+v", fullRep.ReachSummary)
	}

	// With -active-only: skips linked-only defective kernels and exits 0 cleanly!
	stdout.Reset()
	stderr.Reset()
	code = runCubinVet([]string{"-json", "-checks", "smembounds,barrier", "-active-from", pprofClean, "-active-only", plantHex}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("with -active-only: exit %d, want 0\nstdout:\n%s\nstderr:\n%s", code, stdout.String(), stderr.String())
	}
	var activeRep CubinVetReport
	if err := json.Unmarshal(stdout.Bytes(), &activeRep); err != nil {
		t.Fatal(err)
	}
	if !activeRep.OK || len(activeRep.Kernels) != 2 || len(activeRep.Findings) != 0 {
		t.Fatalf("active-only report: ok=%v kernels=%d findings=%v", activeRep.OK, len(activeRep.Kernels), activeRep.Findings)
	}
	if activeRep.ReachSummary == nil || activeRep.ReachSummary.ActiveKernels != 2 || activeRep.ReachSummary.LinkedOnlyKernels == 0 {
		t.Fatalf("active-only summary: %+v", activeRep.ReachSummary)
	}

	// Text mode prints ACTIVE and LINKED-ONLY counts cleanly.
	stdout.Reset()
	stderr.Reset()
	code = runCubinVet([]string{"-checks", "smembounds,barrier", "-active-from", pprofClean, "-active-only", plantHex}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("text mode exit %d, want 0; stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "2 ACTIVE") || !strings.Contains(stdout.String(), "LINKED-ONLY") {
		t.Fatalf("text output missing ACTIVE / LINKED-ONLY summary:\n%s", stdout.String())
	}

	// 2. Explicit CLI flags (-block, -dyn-smem) override reachability launch facts.
	stdout.Reset()
	stderr.Reset()
	code = runCubinVet([]string{"-json", "-checks", "barrier", "-block", "256", "-active-from", pprofClean, "-active-only", plantHex}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stdout.String(), "bar_in_if") {
		t.Fatalf("explicit -block 256 did not override pprof block=64: code=%d stdout=%s", code, stdout.String())
	}

	// 3. Multi-launch DynSmemMax triggers headroom error even when DynSmemMin is 0.
	pprofHeadroom := writeCubinTestCapture(t, dir, "headroom.pprof", []*profile.Sample{
		{
			Value: []int64{1},
			Label: map[string][]string{
				"subtype":       {"kernel"},
				"name":          {"smem_ok"},
				"module_sha256": {plantSHA},
				"block":         {"128,1,1"},
				"smem":          {"0"},
			},
		},
		{
			Value: []int64{1},
			Label: map[string][]string{
				"subtype":       {"kernel"},
				"name":          {"smem_ok"},
				"module_sha256": {plantSHA},
				"block":         {"128,1,1"},
				"smem":          {"102400"},
			},
		},
	})
	stdout.Reset()
	stderr.Reset()
	code = runCubinVet([]string{"-json", "-checks", "headroom,smembounds", "-active-from", pprofHeadroom, "-active-only", plantHex}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stdout.String(), `"check": "headroom"`) {
		t.Fatalf("multi-launch DynSmemMax failed to trigger headroom: code=%d stdout=%s", code, stdout.String())
	}

	// 4. Prove -active-only skips SASS decoding of LINKED-ONLY kernels:
	// corrupt .text.bar_count (which is LINKED-ONLY under a source callgraph
	// launching smem_ok) without a sidecar .sass, and verify -active-only skips
	// bar_count before SASS decode.
	ef, err := elfinspect.OpenCubin(bytes.NewReader(rawPlant))
	if err != nil {
		t.Fatal(err)
	}
	sec := ef.Section(".text.bar_count")
	if sec == nil {
		t.Fatal("missing .text.bar_count")
	}
	mutated := bytes.Clone(rawPlant)
	for i := range 16 {
		mutated[sec.Offset+uint64(i)] = 0xff
	}
	mutCubin := filepath.Join(dir, "corrupt_linked_only.cubin")
	if err := os.WriteFile(mutCubin, mutated, 0o600); err != nil {
		t.Fatal(err)
	}
	cuCallgraph := filepath.Join(dir, "launch_smem_ok.cu")
	if err := os.WriteFile(cuCallgraph, []byte("void decode(float *p) { smem_ok<<<1, 256, 0>>>(p); }\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	code = runCubinVet([]string{"-json", "-checks", "smembounds,barrier", "-callgraph", cuCallgraph, "-entry", "decode", "-active-only", mutCubin}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("corrupted linked-only kernel was not skipped before SASS decode: code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}
	var skipRep CubinVetReport
	if err := json.Unmarshal(stdout.Bytes(), &skipRep); err != nil {
		t.Fatal(err)
	}
	for _, f := range skipRep.Findings {
		if f.Kernel == "bar_count" {
			t.Fatalf("unexpected finding on skipped linked-only kernel bar_count: %+v", f)
		}
	}

	// 5. Callgraph JSON + -entry filtering on asyncbuf.sm121a.cubin.hex.
	_, asyncSHA := cubinFileSHA256(t, asyncbufHex)
	cg := &cudacallgraph.Graph{
		Kernels: []*cudacallgraph.Kernel{
			{ID: "cubin:" + asyncSHA + ":double_buffer", Name: "double_buffer", Entry: true},
			{ID: "cubin:" + asyncSHA + ":double_buffer_same", Name: "double_buffer_same", Entry: true},
		},
		Launches: []*cudacallgraph.LaunchSite{
			{ID: "L_dec", Caller: "decode", KernelID: "cubin:" + asyncSHA + ":double_buffer", KernelName: "double_buffer"},
			{ID: "L_pre", Caller: "prefill", KernelID: "cubin:" + asyncSHA + ":double_buffer_same", KernelName: "double_buffer_same"},
		},
	}
	var cgBuf bytes.Buffer
	if err := cg.WriteJSON(&cgBuf); err != nil {
		t.Fatal(err)
	}
	cgPath := filepath.Join(dir, "async_cg.json")
	if err := os.WriteFile(cgPath, cgBuf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-checks", "asyncwait", "-callgraph", cgPath, "-entry", "decode", "-active-only", asyncbufHex}, &stdout, &stderr); code != 0 {
		t.Fatalf("-entry decode -active-only: exit %d, want 0\nstdout=%s\nstderr=%s", code, stdout.String(), stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := runCubinVet([]string{"-json", "-checks", "asyncwait", "-callgraph", cgPath, "-entry", "prefill", "-active-only", asyncbufHex}, &stdout, &stderr); code != 1 {
		t.Fatalf("-entry prefill -active-only: exit %d, want 1\nstdout=%s\nstderr=%s", code, stdout.String(), stderr.String())
	}
}
