// Package attachenv checks and reports the loader environment of the bounded
// numerical attachment diagnostic.
package attachenv

import (
	"fmt"
	"path/filepath"
	"strings"
)

// StagedInjection is transferred to the driver environment only after sanpatch installation.
const StagedInjection = "GATE7_NVBIT_INJECTION_PATH"

// CheckInjection verifies the child starts without either CUDA load route armed.
func CheckInjection(getenv func(string) string) error {
	if err := Check(getenv, false); err != nil {
		return err
	}
	if getenv("LD_PRELOAD") != "" || !filepath.IsAbs(getenv(StagedInjection)) {
		return fmt.Errorf("delayed injection requires no preload and an absolute staged path")
	}
	return nil
}

// Check rejects alternate injection and visible preload in the Route A-only
// child. In preloaded children, require observed coverage elsewhere because
// startup can remove LD_PRELOAD after loading the tool.
func Check(getenv func(string) string, withoutNVBit bool) error {
	if getenv("CUDA_INJECTION64_PATH") != "" {
		return fmt.Errorf("unexpected CUDA_INJECTION64_PATH")
	}
	if withoutNVBit && getenv("LD_PRELOAD") != "" {
		return fmt.Errorf("unexpected LD_PRELOAD in Route A-only diagnostic")
	}
	return nil
}

// Describe reports only the diagnostic's loader and coverage settings.
func Describe(stage string, getenv func(string) string) string {
	var out strings.Builder
	fmt.Fprintf(&out, "attach-env stage=%s", stage)
	for _, key := range []string{
		"LD_PRELOAD", "CUDA_INJECTION64_PATH",
		"NVBITCOV_OUT", "NVBITCOV_FLUSH_PER_LAUNCH", "NVBITCOV_KERNEL_FILTER",
		"NVBITCOV_TRACE_CONTEXT", "NOBANNER", StagedInjection,
	} {
		fmt.Fprintf(&out, " %s=%q", key, getenv(key))
	}
	return out.String()
}
