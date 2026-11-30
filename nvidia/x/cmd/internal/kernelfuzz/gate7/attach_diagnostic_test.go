package gate7_test

import (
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
	for _, name := range []string{"nvbit", "attach-nvbit"} {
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
		{"both", "nvbit", primary + sanpatch + nvbit, false},
		{"missing-launch", "nvbit", primary + "nvbit callback=context-init context=0x123\n", false},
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
