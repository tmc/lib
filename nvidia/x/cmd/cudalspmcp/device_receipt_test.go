package main

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func TestSelectCompileDependencies(t *testing.T) {
	root := t.TempDir()
	kernel := deviceSource{Path: "kernel.cu", Digest: "kernel"}
	header := deviceSource{Path: "include/helper file.h", Digest: "header"}
	inputs := []deviceSource{kernel, header, {Path: "unused.h", Digest: "unused"}}
	tests := []struct {
		name, dep string
		want      []deviceSource
	}{
		{"record include and primary source", "cudalsp-artifact : kernel.cu \\\n include/helper\\ file.h\n", []deviceSource{header, kernel}},
		{"reject missing primary source", "cudalsp-artifact: include/helper\\ file.h\n", nil},
		{"reject outside workspace", "cudalsp-artifact: kernel.cu ../outside.h\n", nil},
		{"reject false dependency target", "another: kernel.cu\n", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := selectCompileDependencies([]byte(tt.dep), root, "", kernel.Path, inputs)
			if (err != nil) != (tt.want == nil) || !slices.Equal(got, tt.want) {
				t.Fatalf("selectCompileDependencies = %v, %v, want %v", got, err, tt.want)
			}
		})
	}
}

func TestFixtureDeviceLaunch(t *testing.T) {
	fixture := &FixtureConfig{
		Entry: "add", Grid: [3]int{2, 1, 1}, Block: [3]int{64, 1, 1}, SharedMem: 128,
		Inputs: []FixtureInput{{Name: "x"}}, Outputs: []FixtureOutput{{Name: "y"}},
		Args: []string{"y", "x"},
	}
	got, err := fixtureDeviceLaunch(fixture, "add")
	if err != nil || got.Grid.Dims != [3]uint32{2, 1, 1} || got.Block != [3]uint32{64, 1, 1} || got.SharedMemBytes != 128 {
		t.Fatalf("fixtureDeviceLaunch = %+v, %v", got, err)
	}
	if len(got.Args) != 2 || got.Args[0].Name != "y" || got.Args[1].Name != "x" {
		t.Fatalf("launch args = %+v", got.Args)
	}

	fixture.Args = []string{"x+1", "y"}
	if _, err := fixtureDeviceLaunch(fixture, "add"); err == nil {
		t.Fatal("accepted an unbound pointer offset")
	}
	fixture.Args, fixture.Launch = nil, "opaque_launch()"
	if _, err := fixtureDeviceLaunch(fixture, "add"); err == nil {
		t.Fatal("accepted opaque launch C++")
	}
}

func TestFixtureDeviceGridBounds(t *testing.T) {
	tests := []struct {
		name      string
		grid      [3]int64
		wantValid bool
	}{
		{"maximum grid", [3]int64{1<<31 - 1, 65535, 65535}, true},
		{"x exceeds maximum", [3]int64{1 << 31, 1, 1}, false},
		{"y exceeds maximum", [3]int64{1, 65536, 1}, false},
		{"z exceeds maximum", [3]int64{1, 1, 65536}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fixture := &FixtureConfig{Entry: "add"}
			for i, dim := range tt.grid {
				if int64(int(dim)) != dim {
					t.Skip("grid dimension cannot be represented by fixture int")
				}
				fixture.Grid[i] = int(dim)
			}
			launch, err := fixtureDeviceLaunch(fixture, fixture.Entry)
			if !tt.wantValid {
				if err == nil || err.Error() != "fixture grid exceeds the CUDA launch bounds" {
					t.Fatalf("fixtureDeviceLaunch accepted invalid grid %v or returned an unrelated error: %v", tt.grid, err)
				}
				return
			}
			want := [3]uint32{uint32(tt.grid[0]), uint32(tt.grid[1]), uint32(tt.grid[2])}
			if err != nil || launch.Grid.Dims != want {
				t.Fatalf("grid = %v, err = %v, want %v", launch.Grid.Dims, err, want)
			}
		})
	}
}

func TestDeviceReceiptSnapshotLifecycle(t *testing.T) {
	seed := &txtar.Archive{Files: []txtar.File{
		{Name: "kernel.cu", Data: []byte("old\n")},
		{Name: deviceReceiptPath, Data: []byte("supplied by seed\n")},
	}}
	vfs, err := txtar.NewVFS(seed, map[string]txtar.Policy{"kernel.cu": {Mode: txtar.ModeWritable}})
	if err != nil {
		t.Fatal(err)
	}
	h := &harness{vfs: vfs}
	member := func(name string) string {
		t.Helper()
		arc, err := h.snapshotWithDeviceReceipt("")
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range arc.Files {
			if f.Name == name {
				return string(f.Data)
			}
		}
		return ""
	}
	if got := member(deviceReceiptPath); got != "" {
		t.Fatalf("seed claimed a receipt: %s", got)
	}
	h.lastDeviceReceipt = deviceReceiptEvidence{Iteration: 1, Revision: 0, State: "static_only", files: []txtar.File{
		{Name: deviceReceiptPath, Data: []byte("archive-only lifecycle sentinel\n")},
	}}
	if got := member(deviceReceiptPath); got != "archive-only lifecycle sentinel\n" {
		t.Fatalf("missing bound receipt: %s", got)
	}
	var manifest txtar.Manifest
	if err := json.Unmarshal([]byte(member("manifest.json")), &manifest); err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(manifest.Files, func(f txtar.ManifestFile) bool { return f.Path == deviceReceiptPath }) {
		t.Fatal("receipt missing from rebuilt manifest")
	}
	if _, err := vfs.ApplyBytes("kernel.cu", 0, []byte("new\n"), txtar.EditOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := member(deviceReceiptPath); got != "" {
		t.Fatalf("receipt survived edit: %s", got)
	}
	if _, err := vfs.Revert(0); err != nil {
		t.Fatal(err)
	}
	if got := member(deviceReceiptPath); got != "" {
		t.Fatalf("merged revision reused stale receipt: %s", got)
	}
}

func TestDeviceReceiptOfflineCompiler(t *testing.T) {
	nvcc := os.Getenv("CUDALSPMCP_TEST_NVCC")
	if nvcc == "" {
		t.Skip("set CUDALSPMCP_TEST_NVCC to an offline NVIDIA compiler")
	}
	archive := func(expr string) *txtar.Archive {
		return &txtar.Archive{Files: []txtar.File{
			{Name: "kernel.cu", Data: []byte("#include \"include/value.cuh\"\n__global__ void setvalue(int *out) {out[threadIdx.x] = value();}\n")},
			{Name: "include/value.cuh", Data: []byte("__device__ int value() {return " + expr + ";}\n")},
		}}
	}
	target := "sm_90"
	base, baseInputs, err := compileDeviceCubin(t.Context(), nvcc, target, "kernel.cu", archive("1"))
	if err != nil {
		t.Fatal(err)
	}
	cand, candInputs, err := compileDeviceCubin(t.Context(), nvcc, target, "kernel.cu", archive("2"))
	if err != nil {
		t.Fatal(err)
	}
	if len(baseInputs) < 2 || len(candInputs) < 2 || baseInputs[0].Path != "include/value.cuh" ||
		candInputs[0].Path != baseInputs[0].Path || baseInputs[0].Digest == candInputs[0].Digest ||
		baseInputs[1] != candInputs[1] {
		t.Fatalf("source/header closure failed: %v, %v", baseInputs, candInputs)
	}
	if !slices.Equal(baseInputs[2:], candInputs[2:]) {
		t.Fatal("toolkit dependency identities diverged across baseline and candidate")
	}
	if receipt.DigestBytes(base) == receipt.DigestBytes(cand) {
		t.Fatal("changing the device header did not change the cubin")
	}
	launch := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{32, 1, 1}}
	data, err := makeDeviceReceipt(kernelcheck.Checker{Disassembler: receiptDisassembler(nvcc)}, time.Now(), "kernel.cu", "setvalue", target, launch, base, cand)
	if err != nil {
		t.Fatal(err)
	}
	r, err := receipt.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	if r.Verdict != receipt.Fail || r.Timing != nil || r.Correctness != nil ||
		r.Baseline.SHA256 != receipt.DigestBytes(base) || r.Candidate.SHA256 != receipt.DigestBytes(cand) {
		t.Fatalf("misstated offline qualification: %s", data)
	}
	if !strings.Contains(r.Baseline.Kernel, "setvalue") {
		t.Fatalf("unexpected kernel symbol: %q", r.Baseline.Kernel)
	}
	report, err := receipt.Verify(t.Context(), r, base, cand, kernelcheck.VerifierRunner{StaticOnly: true})
	if err != nil || !report.Agree {
		t.Fatalf("verify device receipt = %+v, %v", report, err)
	}
}
