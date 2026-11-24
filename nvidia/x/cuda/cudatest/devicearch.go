package cudatest

import (
	"context"
	"os/exec"
	"strings"
	"time"
)

// ArchFromComputeCap returns the nvcc target for a compute capability such
// as "12.1" or "10.3": the architecture-specific form (sm_121a) for the
// Hopper and Blackwell parts that have one, the plain form otherwise. It
// returns "" if cc is not a major.minor pair.
func ArchFromComputeCap(cc string) string {
	major, minor, ok := strings.Cut(strings.TrimSpace(cc), ".")
	if !ok || major == "" || minor == "" || strings.Trim(major+minor, "0123456789") != "" {
		return ""
	}
	switch v := major + minor; v {
	case "90", "100", "103", "120", "121":
		return "sm_" + v + "a"
	default:
		return "sm_" + v
	}
}

// DeviceArch returns the nvcc target of device 0, as reported by
// nvidia-smi. It fails if nvidia-smi is missing or reports nothing usable.
func DeviceArch(ctx context.Context) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader").Output()
	if err != nil {
		return "", err
	}
	f := strings.Fields(string(out))
	if len(f) == 0 {
		return "", errNoComputeCap
	}
	if a := ArchFromComputeCap(f[0]); a != "" {
		return a, nil
	}
	return "", errNoComputeCap
}

type constError string

func (e constError) Error() string { return string(e) }

const errNoComputeCap = constError("cudatest: nvidia-smi reported no compute capability")
