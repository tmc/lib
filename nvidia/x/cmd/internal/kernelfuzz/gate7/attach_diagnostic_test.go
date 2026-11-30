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
