package sglangbridge

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func sampleOpSpec(cubinPath string) OpSpec {
	return OpSpec{
		Namespace: "sgl_kernel",
		OpName:    "rmsnorm",
		Symbol:    "sgl_rmsnorm_v1",
		CubinPath: cubinPath,
		GridExpr:  "(num_tokens, 1, 1)",
		BlockDim:  Dim3{X: 256, Y: 1, Z: 1},
		Tolerance: Tolerance{MaxAbs: 1e-4, RMSE: 1e-4},
	}
}

func TestManifestRoundTripAndValidation(t *testing.T) {
	cfg := OverrideConfig{
		HotswapAddr:   "unix:/var/run/cudahotswap.sock",
		ParityCheck:   true,
		ReloadOnMtime: true,
		Ops:           []OpSpec{sampleOpSpec("/tmp/rmsnorm.cubin")},
	}
	data, err := MarshalManifest(cfg)
	if err != nil {
		t.Fatalf("MarshalManifest: %v", err)
	}
	got, err := ParseManifest(data)
	if err != nil {
		t.Fatalf("ParseManifest: %v", err)
	}
	if got.Version != SchemaVersion {
		t.Fatalf("version = %q, want %q", got.Version, SchemaVersion)
	}
	if len(got.Ops) != 1 || got.Ops[0].QualifiedName() != "sgl_kernel::rmsnorm" {
		t.Fatalf("ops = %+v, want single sgl_kernel::rmsnorm", got.Ops)
	}

	tests := []struct {
		name string
		edit func(*OverrideConfig)
	}{
		{
			name: "empty_ops",
			edit: func(c *OverrideConfig) { c.Ops = nil },
		},
		{
			name: "duplicate_op",
			edit: func(c *OverrideConfig) { c.Ops = append(c.Ops, c.Ops[0]) },
		},
		{
			name: "bad_version",
			edit: func(c *OverrideConfig) { c.Version = "v999" },
		},
		{
			name: "bad_hotswap_addr",
			edit: func(c *OverrideConfig) { c.HotswapAddr = "http://localhost:8080" },
		},
		{
			name: "bad_namespace",
			edit: func(c *OverrideConfig) { c.Ops[0].Namespace = "1bad" },
		},
		{
			name: "bad_op_name",
			edit: func(c *OverrideConfig) { c.Ops[0].OpName = "rms-norm" },
		},
		{
			name: "symbol_with_space",
			edit: func(c *OverrideConfig) { c.Ops[0].Symbol = "bad sym" },
		},
		{
			name: "empty_cubin_path",
			edit: func(c *OverrideConfig) { c.Ops[0].CubinPath = "   " },
		},
		{
			name: "empty_grid_expr",
			edit: func(c *OverrideConfig) { c.Ops[0].GridExpr = "" },
		},
		{
			name: "zero_block_dim",
			edit: func(c *OverrideConfig) { c.Ops[0].BlockDim = Dim3{X: 0, Y: 1, Z: 1} },
		},
		{
			name: "oversized_block_dim",
			edit: func(c *OverrideConfig) { c.Ops[0].BlockDim = Dim3{X: 32, Y: 33, Z: 1} },
		},
		{
			name: "negative_max_abs",
			edit: func(c *OverrideConfig) { c.Ops[0].Tolerance.MaxAbs = -1e-6 },
		},
		{
			name: "nan_rmse",
			edit: func(c *OverrideConfig) { c.Ops[0].Tolerance.RMSE = math.NaN() },
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			bad := OverrideConfig{
				Version: SchemaVersion,
				Ops:     []OpSpec{sampleOpSpec("/tmp/rmsnorm.cubin")},
			}
			tc.edit(&bad)
			if err := bad.Validate(); err == nil {
				t.Fatalf("Validate() = nil, want error for %s", tc.name)
			}
		})
	}
}

func TestParseManifestRejectsUnknownAndTrailing(t *testing.T) {
	if _, err := ParseManifest([]byte(`{"version":"sglang-op-override/v1","extra":1,"ops":[]}`)); err == nil {
		t.Fatal("ParseManifest accepted unknown field")
	}
	if _, err := ParseManifest([]byte(`{"ops":[]}`)); err == nil {
		t.Fatal("ParseManifest accepted missing version")
	}
	valid, err := MarshalManifest(OverrideConfig{Ops: []OpSpec{sampleOpSpec("/tmp/a.cubin")}})
	if err != nil {
		t.Fatalf("MarshalManifest: %v", err)
	}
	if _, err := ParseManifest(append(valid, []byte("{}")...)); err == nil {
		t.Fatal("ParseManifest accepted trailing JSON")
	}
}

func TestCheckParity(t *testing.T) {
	spec := sampleOpSpec("/tmp/rmsnorm.cubin")

	t.Run("exact_pass", func(t *testing.T) {
		r, err := CheckParity(spec, []float64{1, 2, 3}, []float64{1, 2, 3})
		if err != nil {
			t.Fatalf("CheckParity: %v", err)
		}
		if !r.Pass || !r.Exact || r.NonFinite != 0 || *r.MaxAbs != 0 || *r.RMSE != 0 {
			t.Fatalf("unexpected report: %+v", r)
		}
	})

	t.Run("within_tolerance", func(t *testing.T) {
		r, err := CheckParityFloat32(spec, []float32{1, 2, 3}, []float32{1.00001, 2, 3})
		if err != nil {
			t.Fatalf("CheckParityFloat32: %v", err)
		}
		if !r.Pass || r.Exact {
			t.Fatalf("expected non-exact pass, got %+v", r)
		}
	})

	t.Run("max_abs_fail", func(t *testing.T) {
		r, err := CheckParity(spec, []float64{1, 2, 3}, []float64{1.01, 2, 3})
		if err != nil {
			t.Fatalf("CheckParity: %v", err)
		}
		if r.Pass || !strings.Contains(r.Reason, "max_abs") {
			t.Fatalf("expected max_abs failure, got %+v", r)
		}
	})

	t.Run("rmse_fail", func(t *testing.T) {
		tight := spec
		tight.Tolerance = Tolerance{MaxAbs: 1e-3, RMSE: 1e-5}
		r, err := CheckParity(tight, []float64{0, 0, 0, 0}, []float64{5e-4, 5e-4, 5e-4, 5e-4})
		if err != nil {
			t.Fatalf("CheckParity: %v", err)
		}
		if r.Pass || !strings.Contains(r.Reason, "rmse") {
			t.Fatalf("expected rmse failure, got %+v", r)
		}
	})

	t.Run("nan_rejected", func(t *testing.T) {
		r, err := CheckParity(spec, []float64{1, 2, 3}, []float64{1, math.NaN(), math.Inf(1)})
		if err != nil {
			t.Fatalf("CheckParity: %v", err)
		}
		if r.Pass || r.NonFinite != 2 || r.MaxAbs != nil || r.RMSE != nil {
			t.Fatalf("expected non-finite rejection with nil metrics, got %+v", r)
		}
	})

	t.Run("nonfinite_stock_errors", func(t *testing.T) {
		if _, err := CheckParity(spec, []float64{math.NaN()}, []float64{0}); err == nil {
			t.Fatal("CheckParity accepted NaN stock output")
		}
	})

	t.Run("length_mismatch_errors", func(t *testing.T) {
		if _, err := CheckParity(spec, []float64{1, 2}, []float64{1}); err == nil {
			t.Fatal("CheckParity accepted mismatched lengths")
		}
		if _, err := CheckParity(spec, nil, nil); err == nil {
			t.Fatal("CheckParity accepted empty outputs")
		}
	})
}

func TestVerifyParityReceipt(t *testing.T) {
	spec := sampleOpSpec("/tmp/rmsnorm.cubin")
	r, err := CheckParity(spec, []float64{1, 2, 3}, []float64{1, 2, 3})
	if err != nil {
		t.Fatalf("CheckParity: %v", err)
	}
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if _, err := VerifyParityReceipt(raw, spec.Tolerance); err != nil {
		t.Fatalf("VerifyParityReceipt(valid): %v", err)
	}

	// Tampered receipt: claims pass=true while non_finite > 0.
	tampered := []byte(`{"op":"sgl_kernel::rmsnorm","symbol":"s","cubin_path":"c","elements":3,"non_finite":1,"exact":false,"tolerance":{"max_abs":1e-4,"rmse":1e-4},"pass":true}`)
	if _, err := VerifyParityReceipt(tampered, spec.Tolerance); err == nil {
		t.Fatal("VerifyParityReceipt accepted non_finite=1 with pass=true")
	}

	// Tampered receipt: claims pass=true while max_abs exceeds tolerance.
	exceeded := []byte(`{"op":"sgl_kernel::rmsnorm","symbol":"s","cubin_path":"c","elements":3,"non_finite":0,"exact":false,"max_abs":0.5,"rmse":0.1,"tolerance":{"max_abs":1e-4,"rmse":1e-4},"pass":true}`)
	if _, err := VerifyParityReceipt(exceeded, spec.Tolerance); err == nil {
		t.Fatal("VerifyParityReceipt accepted max_abs > tolerance with pass=true")
	}
}

func TestWriteShim(t *testing.T) {
	if err := WriteShim(""); err == nil {
		t.Fatal("WriteShim accepted empty dir")
	}
	dir := t.TempDir()
	if err := WriteShim(dir); err != nil {
		t.Fatalf("WriteShim: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dir, ShimFilename))
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if !bytes.Equal(got, ShimSource()) {
		t.Fatal("written shim does not match ShimSource()")
	}
}

func TestPythonSelfTest(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found in PATH")
	}
	dir := t.TempDir()
	if err := WriteShim(dir); err != nil {
		t.Fatalf("WriteShim: %v", err)
	}
	cmd := exec.Command(python, filepath.Join(dir, ShimFilename), "--self-test")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("sglang_override.py --self-test failed: %v\n%s", err, out)
	}
	var summary struct {
		Pass  bool              `json:"pass"`
		Tests map[string]string `json:"tests"`
	}
	if err := json.Unmarshal(out, &summary); err != nil {
		t.Fatalf("parse self-test output: %v\n%s", err, out)
	}
	if !summary.Pass {
		t.Fatalf("self-test did not pass: %s", out)
	}
	for _, want := range []string{"manifest_load", "parity_pass", "live_reload", "parity_fail_tolerance", "parity_fail_nan"} {
		if summary.Tests[want] != "ok" {
			t.Errorf("self-test %q = %q, want ok", want, summary.Tests[want])
		}
	}
}

func TestPythonParityCheckEndToEnd(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found in PATH")
	}
	dir := t.TempDir()
	if err := WriteShim(dir); err != nil {
		t.Fatalf("WriteShim: %v", err)
	}

	cubinPath := filepath.Join(dir, "rmsnorm.cubin")
	if err := os.WriteFile(cubinPath, []byte(`{"scale":1.0,"bias":1e-5}`), 0o644); err != nil {
		t.Fatalf("WriteFile cubin: %v", err)
	}
	spec := sampleOpSpec(cubinPath)
	manifestPath := filepath.Join(dir, "override.json")
	if err := WriteManifest(manifestPath, OverrideConfig{
		ParityCheck:   true,
		ReloadOnMtime: true,
		Ops:           []OpSpec{spec},
	}); err != nil {
		t.Fatalf("WriteManifest: %v", err)
	}

	cmd := exec.Command(python, filepath.Join(dir, ShimFilename), "--manifest", manifestPath, "--parity-check")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("sglang_override.py --parity-check failed: %v\n%s", err, out)
	}
	report, err := VerifyParityReceipt(out, spec.Tolerance)
	if err != nil {
		t.Fatalf("VerifyParityReceipt: %v\n%s", err, out)
	}
	if report.Op != "sgl_kernel::rmsnorm" || !report.Pass {
		t.Fatalf("unexpected report: %+v", report)
	}

	// Flip mock cubin to emit NaN and confirm --parity-check exits non-zero.
	if err := os.WriteFile(cubinPath, []byte(`{"emit_nan":true}`), 0o644); err != nil {
		t.Fatalf("WriteFile nan cubin: %v", err)
	}
	cmdFail := exec.Command(python, filepath.Join(dir, ShimFilename), "--manifest", manifestPath, "--parity-check")
	outFail, err := cmdFail.CombinedOutput()
	if err == nil {
		t.Fatalf("expected --parity-check to fail on NaN cubin, stdout:\n%s", outFail)
	}
	if _, verr := VerifyParityReceipt(outFail, spec.Tolerance); verr == nil {
		t.Fatalf("VerifyParityReceipt accepted failing NaN receipt:\n%s", outFail)
	}
}

func ExampleCheckParity() {
	spec := OpSpec{
		Namespace: "sgl_kernel",
		OpName:    "rmsnorm",
		Symbol:    "sgl_rmsnorm_v1",
		CubinPath: "/tmp/rmsnorm.cubin",
		GridExpr:  "(num_tokens, 1, 1)",
		BlockDim:  Dim3{X: 256, Y: 1, Z: 1},
		Tolerance: Tolerance{MaxAbs: 1e-4, RMSE: 1e-4},
	}
	report, err := CheckParity(spec, []float64{1, 2, 3}, []float64{1, 2, 3})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("%s pass=%v exact=%v\n", report.Op, report.Pass, report.Exact)
	// Output:
	// sgl_kernel::rmsnorm pass=true exact=true
}
