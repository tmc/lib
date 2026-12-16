package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func writeReachTestPprof(t *testing.T, dir, name, activeKernel, modSHA string) string {
	t.Helper()
	labels := map[string][]string{
		"subtype": {"kernel"},
		"name":    {activeKernel},
		"block":   {"256,1,1"},
		"smem":    {"0"},
	}
	if modSHA != "" {
		labels["module_sha256"] = []string{modSHA}
	}
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     []*profile.Sample{{Value: []int64{1}, Label: labels}},
	}
	var buf bytes.Buffer
	if err := cudaprof.Write(&buf, &cudaprof.Capture{
		Profile:         p,
		CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"},
		Files:           map[string][]byte{"fixture.txt": []byte("fixture")},
	}); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, name)
	if err := os.WriteFile(out, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestSASSDeterminismReachability(t *testing.T) {
	dir := t.TempDir()
	twoKernelSASS := filepath.Join(dir, "two.sass")
	listing := `.target sm_121a
.section .text.active_clean
.text.active_clean:
/*0000*/ S2R R2, SR_CTAID.X ;
/*0010*/ FFMA R10, R8, R8, R10 ;
/*0020*/ EXIT ;

.section .text.linked_fp_atomic
.text.linked_fp_atomic:
/*0000*/ ATOMG.E.ADD.F32 RZ, [R2.64], R4 ;
/*0010*/ EXIT ;
`
	if err := os.WriteFile(twoKernelSASS, []byte(listing), 0o600); err != nil {
		t.Fatal(err)
	}
	pprofPath := writeReachTestPprof(t, dir, "capture.pprof", "active_clean", "1111111111111111111111111111111111111111111111111111111111111111")

	// 1. Text output without -active-only shows Active: 0, Linked-only: 1 and both kernels.
	var out bytes.Buffer
	if err := runSASSDeterminismCommand([]string{"-active-from", pprofPath, twoKernelSASS}, &out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"Active: 0, Linked-only: 1",
		"Reachability: ACTIVE",
		"Reachability: LINKED-ONLY",
	} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("text output missing %q:\n%s", want, out.String())
		}
	}

	// 2. JSON output with -active-only filters out LINKED-ONLY reports while preserving ReachSummary.
	out.Reset()
	if err := runSASSDeterminismCommand([]string{"-json", "-active-from", pprofPath, "-active-only", twoKernelSASS}, &out); err != nil {
		t.Fatal(err)
	}
	var rep sassDeterminismJSON
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	if rep.ReachSummary == nil || rep.ReachSummary.ActiveKernels != 1 || rep.ReachSummary.LinkedOnlyKernels != 1 ||
		rep.ReachSummary.ActiveFindings != 0 || rep.ReachSummary.LinkedOnlyFindings != 1 {
		t.Fatalf("unexpected reach summary: %+v", rep.ReachSummary)
	}
	if len(rep.Reports) != 1 || rep.Reports[0].Function != "active_clean" || !rep.Reports[0].Pass ||
		rep.Reports[0].Reachability == nil || rep.Reports[0].Reachability.Status != "active" {
		t.Fatalf("unexpected filtered reports: %+v", rep.Reports)
	}
}
