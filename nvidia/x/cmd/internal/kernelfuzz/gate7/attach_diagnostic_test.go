package gate7_test

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestAttachBareEnvironment(t *testing.T) {
	base := []string{
		"PATH=/fixture",
		"LD_PRELOAD=stale.so",
		"CUDA_INJECTION64_PATH=old.so",
		"NVBITCOV_OUT=old.cov",
		"NVBITCOV_FLUSH_PER_LAUNCH=0",
		"NVBITCOV_KERNEL_FILTER=old",
		"NVBITCOV_TRACE_CONTEXT=1",
		"NOBANNER=0",
		"CUDA_VISIBLE_DEVICES=0",
	}
	saved := slices.Clone(base)
	want := []string{"PATH=/fixture", "CUDA_VISIBLE_DEVICES=0", "NOBANNER=1"}
	if got := calibrationEnv(base); !slices.Equal(got, want) {
		t.Fatalf("bare environment = %q, want %q", got, want)
	}
	if !slices.Equal(base, saved) {
		t.Fatalf("bare environment changed its input = %q, want %q", base, saved)
	}
}

func TestAttachDiagnosticReceiptModes(t *testing.T) {
	routeA := `{"launch":1,"sanpatch_accesses":64,"fp64_match":true}`
	nvbit := `{"launch":1,"without_sanpatch":true,"snapshot":"launch-001.cov","fp64_match":true}`
	for _, tt := range []struct {
		name            string
		row             string
		withoutSanpatch bool
		want            bool
	}{
		{"route-a", routeA, false, true},
		{"nvbit", nvbit, true, true},
		{"nvbit-as-route-a", nvbit, false, false},
		{"route-a-as-nvbit", routeA, true, false},
		{"nvbit-missing-snapshot", `{"launch":1,"without_sanpatch":true,"fp64_match":true}`, true, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "samples.jsonl")
			if err := os.WriteFile(path, []byte(tt.row+"\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			n, err := receiptSamples(path, false, tt.withoutSanpatch)
			if got := n == 1 && err == nil; got != tt.want {
				t.Fatalf("receipt samples = %d, %v; want accepted = %t", n, err, tt.want)
			}
		})
	}
}

func TestAttachChildEnvironmentUsesPreload(t *testing.T) {
	base := []string{"PATH=/fixture", "CUDA_INJECTION64_PATH=old.so", "LD_PRELOAD=other.so"}
	want := []string{
		"PATH=/fixture",
		"LD_PRELOAD=fixture.so",
		"NVBITCOV_OUT=fixture.cov",
		"NOBANNER=1",
		"NVBITCOV_FLUSH_PER_LAUNCH=1",
		"NVBITCOV_KERNEL_FILTER=gate7_calibration_probe",
		"NVBITCOV_TRACE_CONTEXT=1",
	}
	for _, name := range []string{"attach-nvbit", "attach-both"} {
		t.Run(name, func(t *testing.T) {
			got := calibrationChildEnv(base, "fixture.so", "fixture.cov", name, true)
			if !slices.Equal(got, want) {
				t.Fatalf("child environment = %q, want %q", got, want)
			}
		})
	}
}

func TestAttachTelemetry(t *testing.T) {
	const (
		primary  = "cuda stage=primary context=0x123\n"
		sanpatch = "sanpatch callback=launch-begin context=0x123\n"
		nvbit    = "nvbit callback=fixture-launch-enter context=0x123\n"
	)
	for _, tt := range []struct {
		name   string
		arm    string
		out    string
		wantOK bool
	}{
		{"route-a", "attach-route-a", primary + sanpatch, true},
		{"nvbit", "attach-nvbit", primary + nvbit, true},
		{"both", "attach-both", primary + sanpatch + nvbit, true},
		{"missing-launch", "attach-both", primary + sanpatch + "nvbit callback=context-init context=0x123\n", false},
		{"zero-handle", "attach-nvbit", primary + "nvbit callback=fixture-launch-enter context=0x0\n", false},
		{"route-a-unexpected-nvbit", "attach-route-a", primary + sanpatch + nvbit, false},
		{"nvbit-unexpected-sanpatch", "attach-nvbit", primary + sanpatch + nvbit, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := checkAttachTelemetry(tt.arm, tt.out)
			if got := err == nil; got != tt.wantOK {
				t.Fatalf("checkAttachTelemetry = %v, want ok = %t", err, tt.wantOK)
			}
		})
	}
}
