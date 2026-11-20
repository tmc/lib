package main

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// effectsCapture is a capture of one module, the sm_90 effects fixture,
// that launched each named kernel once. A name prefixed "?" is launched
// with no module label and a symbol no module defines.
func effectsCapture(t *testing.T, kernels ...string) *cudaprof.Capture {
	t.Helper()
	text, err := os.ReadFile("../../isa/sass/testdata/effects-sm90.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile("../../isa/sass/testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudaprof.Capture{
		Profile:         cudaprof.BuildActivityProfile("", 0, nil, nil),
		Files:           map[string][]byte{"m7.cubin": cubin, "m7.sass": listing},
		CodeUnavailable: map[string]string{"source": "test", "ptx": "test", "cubin": "test", "sass": "test"},
		Modules:         []cudaprof.Module{{ID: "m7", DriverID: 7, Code: cudaprof.CodeFiles{CUBIN: "m7.cubin", SASS: "m7.sass"}}},
	}
	for _, k := range kernels {
		label := map[string][]string{"subtype": {"kernel"}, "name": {k}, "module_id": {"7"}}
		if name, ok := strings.CutPrefix(k, "?"); ok {
			label = map[string][]string{"subtype": {"kernel"}, "name": {name}}
		}
		cap.Profile.Sample = append(cap.Profile.Sample, &profile.Sample{Value: []int64{1000, 0, 0, 1}, Label: label})
	}
	return cap
}

func TestCaptureEffects(t *testing.T) {
	lib := regexp.MustCompile(defaultLibrary)
	cap := effectsCapture(t, "fill", "fill", "_Z5scalePfPKff", "?unknown_kernel", "?cublasLt_splitKreduce_kernel")
	r, err := captureEffects(cap, lib)
	if err != nil {
		t.Fatal(err)
	}
	if r.Ours != 3 || r.Covered != 2 || r.Library != 1 {
		t.Fatalf("ours %d covered %d library %d, want 3, 2, 1", r.Ours, r.Covered, r.Library)
	}
	// cuBLASLt's generated GEMMs, seen in Llama-3.2-1B bf16 serving.
	for name, want := range map[string]bool{
		"nvjet_sm121_tss_mma_128x64x64_4_32x64x64_tmaAB_alignCD4_bx_TNNN": true,
		"cublasLt_splitKreduce_kernel":                                    true,
		"ServeArgmax":                                                     false,
		"BatchLinearGEMV":                                                 false,
	} {
		if lib.MatchString(name) != want {
			t.Errorf("library pattern matches %s: %v, want %v", name, !want, want)
		}
	}
	rows := make(map[string]effectsRow)
	for _, k := range r.Kernels {
		rows[k.Kernel] = k
	}
	fill := rows["fill"]
	if fill.Launches != 2 || fill.Target != "sm_90" || !fill.Covered || len(fill.SHA256) != 64 {
		t.Errorf("fill = %+v", fill)
	}
	if len(fill.Params) != 1 || fill.Params[0].Ordinal != 0 || fill.Params[0].Access != "w" || fill.Params[0].Align != 4 {
		t.Errorf("fill params = %+v, want parameter 0 written, 4-byte aligned", fill.Params)
	}
	if u := rows["unknown_kernel"]; u.Covered || u.Clauses["target"] == "" {
		t.Errorf("unknown_kernel = %+v, want not covered for want of a module", u)
	}
	if l := rows["cublasLt_splitKreduce_kernel"]; !l.Library || l.Covered {
		t.Errorf("library kernel = %+v", l)
	}
	if r.ByClause["async"] != 2 || r.ByClause["target"] != 2 {
		t.Errorf("by clause = %v", r.ByClause)
	}
	// A library kernel is never covered, however complete its contract.
	r, err = captureEffects(effectsCapture(t, "fill", "_Z5scalePfPKff"), regexp.MustCompile(`^fill$`))
	if err != nil {
		t.Fatal(err)
	}
	if r.Ours != 1 || r.Covered != 1 || r.Library != 1 || r.Kernels[1].Kernel != "fill" || r.Kernels[1].Covered {
		t.Errorf("with fill a library kernel: ours %d covered %d library %d, rows %+v", r.Ours, r.Covered, r.Library, r.Kernels)
	}
	if _, err := captureEffects(effectsCapture(t), lib); err == nil {
		t.Error("a capture with no launches has coverage")
	}
}

func TestEffectsCommand(t *testing.T) {
	dir := t.TempDir()
	if err := cudaprof.WriteDir(dir, effectsCapture(t, "fill", "?unknown_kernel")); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		args    []string
		wantErr string
	}{
		{[]string{dir}, ""},
		{[]string{"-min", "0.5", dir}, ""},
		{[]string{"-min", "0.51", dir}, "contracts derived for 1 of 2 launched kernels, below 0.51"},
	} {
		var out bytes.Buffer
		err := runEffectsCommand(tt.args, &out)
		if tt.wantErr == "" && err != nil || tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)) {
			t.Errorf("effects %v: err = %v, want %q", tt.args, err, tt.wantErr)
		}
		text := out.String()
		for _, want := range []string{
			"contracts derived for 1 of 2 launched kernels (50%)",
			"unknown_kernel target: launch names no captured module",
		} {
			if !strings.Contains(text, want) {
				t.Errorf("effects %v: output lacks %q:\n%s", tt.args, want, text)
			}
		}
	}
}

func TestEffectsAndCertifyToolkitFree(t *testing.T) {
	fakeRoot := t.TempDir()
	fakeBin := filepath.Join(fakeRoot, "bin")
	if err := os.MkdirAll(fakeBin, 0o755); err != nil {
		t.Fatal(err)
	}
	sentinel := filepath.Join(fakeRoot, "nvdisasm_invoked")
	if err := os.WriteFile(filepath.Join(fakeBin, "nvdisasm"), []byte("#!/bin/sh\necho invoked > '"+sentinel+"'\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", fakeBin)
	t.Setenv("CUDA_HOME", fakeRoot)
	t.Setenv("CUDA_PATH", "")
	t.Setenv("CUDA_ROOT", "")

	// Load raw cubin with NO .sass listing in the capture.
	text, err := os.ReadFile("../../isa/sass/testdata/align/align.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cudasass.DecodeCUBIN(cubin); errors.Is(err, cudasass.ErrNoISATables) {
		if cmdwork.ISATablesTracked(t) {
			t.Fatalf("ISA tables are tracked in this checkout but not linked: %v", err)
		}
		t.Skipf("skipping toolkit-free native CUBIN decode check: %v", err)
	}
	cap := &cudaprof.Capture{
		Profile:         cudaprof.BuildActivityProfile("", 0, nil, nil),
		Files:           map[string][]byte{"m1.cubin": cubin},
		CodeUnavailable: map[string]string{"sass": "omitted for toolkit-free test"},
		Modules:         []cudaprof.Module{{ID: "m1", DriverID: 1, Code: cudaprof.CodeFiles{CUBIN: "m1.cubin"}}},
	}
	for _, k := range []string{"scale4", "scale1", "scale4guarded"} {
		cap.Profile.Sample = append(cap.Profile.Sample, &profile.Sample{
			Value: []int64{1000, 0, 0, 1},
			Label: map[string][]string{"subtype": {"kernel"}, "name": {k}, "module_id": {"1"}},
		})
	}

	r, err := captureEffects(cap, regexp.MustCompile(defaultLibrary))
	if err != nil {
		t.Fatalf("captureEffects toolkit-free: %v", err)
	}
	if r.Ours != 3 || r.Covered != 3 {
		t.Fatalf("toolkit-free effects: ours=%d covered=%d, want 3, 3 (rows=%+v)", r.Ours, r.Covered, r.Kernels)
	}

	ks, _, err := captureKernels(cap)
	if err != nil {
		t.Fatalf("captureKernels toolkit-free: %v", err)
	}
	if len(ks) != 3 {
		t.Fatalf("toolkit-free certify kernels=%d, want 3", len(ks))
	}
	for _, k := range ks {
		if err := k.Check(); err != nil {
			t.Errorf("kernel %s failed Check(): %v", k.Name, err)
		}
	}

	wm := cubinWaitModule("align.cubin", cubin, nil)
	censusWaits(wm, regexp.MustCompile(defaultLibrary))
	if err := gateWaits([]*waitModule{wm}); err != nil {
		t.Fatalf("toolkit-free waits failed: %v", err)
	}
	if _, err := os.Stat(sentinel); err == nil {
		t.Fatal("cudaprof unexpectedly invoked nvdisasm subprocess")
	}
}
