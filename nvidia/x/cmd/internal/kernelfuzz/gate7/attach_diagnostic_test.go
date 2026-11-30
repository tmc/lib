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
