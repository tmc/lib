package nvl72

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// The native gate compiles emitted kernels with nvcc and runs those that a
// single GPU can execute. Multi-rank fabric and tcgen05 paths stay on
// cudahostemu.
const nvl72NativeEnv = "CUDA_NVL72_NATIVE"

type nvl72NativeGateClosedError struct{}

func (nvl72NativeGateClosedError) Error() string {
	return "nvl72: native gate is closed: CUDA_NVL72_NATIVE=1 unset, no device examined"
}

func (nvl72NativeGateClosedError) Unwrap() error { return cuda.ErrHardwarePending }

func checkNVL72NativeGate(getenv func(string) string) error {
	if getenv(nvl72NativeEnv) != "1" {
		return nvl72NativeGateClosedError{}
	}
	if _, err := lock.Inherited(getenv); err != nil {
		return fmt.Errorf("nvl72: native gate open without inherited gpu lock: %w", err)
	}
	return nil
}

// nativeTarget returns the architecture native tests build for:
// CUDA_NVL72_NATIVE_ARCH if set, else the architecture of CUDA logical
// device 0, which is where the harness launches. A build for the wrong
// architecture fails to launch, and a guessed default could build for or
// skip the wrong device, so a failed detection fails t.
func nativeTarget(t testing.TB) string {
	t.Helper()
	a, err := nativeTargetFor(os.Getenv, detectNativeTarget)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

var detectNativeTarget = sync.OnceValues(cudatest.DeviceArch)

// nativeTargetFor is nativeTarget with its environment and detector
// supplied. It returns the detector's error rather than a default.
func nativeTargetFor(getenv func(string) string, detect func() (string, error)) (string, error) {
	if a := getenv("CUDA_NVL72_NATIVE_ARCH"); a != "" {
		return a, nil
	}
	a, err := detect()
	if err != nil {
		return "", fmt.Errorf("nvl72: detect native arch (set CUDA_NVL72_NATIVE_ARCH to override): %w", err)
	}
	return a, nil
}

// requireNative skips t when the gate is closed and fails it when the gate
// is open without an inherited GPU lock. It returns nvcc.
func requireNative(t *testing.T) string {
	t.Helper()
	err := checkNVL72NativeGate(os.Getenv)
	if errors.Is(err, cuda.ErrHardwarePending) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	nvcc, _ := cudatest.NVCC(t)
	cudatest.SkipUnlessTarget(t, nvcc, nativeTarget(t))
	return nvcc
}

// nativeCompile compiles src for target with nvcc using the extra flags
// (such as -cubin or -ptx) into out.
func nativeCompile(t *testing.T, nvcc, target, src, out string, flags ...string) {
	t.Helper()
	cu := filepath.Join(t.TempDir(), "k.cu")
	if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"-std=c++17", "-arch=" + target, "-o", out}, flags...)
	args = append(args, cu)
	ctx := testdeadline.Context(t)
	if b, err := testdeadline.Command(ctx, nvcc, args...).CombinedOutput(); err != nil {
		t.Fatalf("nvcc %s: %v\n%s", strings.Join(args, " "), testdeadline.Err(ctx, err), b)
	}
}

// nativeRun builds src plus a main for the native target and returns what
// the program prints.
func nativeRun(t *testing.T, nvcc, src string) string {
	t.Helper()
	return nativeExec(t, nativeBuild(t, nvcc, src))
}

// nativeBuild builds src plus a main for the native target and returns the
// program's path.
func nativeBuild(t *testing.T, nvcc, src string) string {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "prog")
	nativeCompile(t, nvcc, nativeTarget(t), src, bin)
	return bin
}

// nativeExec runs bin with args and returns what it prints.
func nativeExec(t *testing.T, bin string, args ...string) string {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), bin, args...)
	cmd.WaitDelay = 5 * time.Second
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%s: %v\n%s", bin, err, out)
	}
	return string(out)
}

// parseFields returns the numbers on the line of out that starts with key.
func parseFields(t *testing.T, out, key string) []float64 {
	t.Helper()
	for line := range strings.Lines(out) {
		f := strings.Fields(line)
		if len(f) == 0 || f[0] != key {
			continue
		}
		v := make([]float64, len(f)-1)
		for i, s := range f[1:] {
			x, err := strconv.ParseFloat(s, 64)
			if err != nil {
				t.Fatalf("%s field %d: %v", key, i, err)
			}
			v[i] = x
		}
		return v
	}
	t.Fatalf("no %q line in output:\n%s", key, out)
	return nil
}

func cArray(ctype, name string, n int, elem func(i int) string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "static const %s %s[%d] = {", ctype, name, n)
	for i := range n {
		if i > 0 {
			b.WriteString(",")
		}
		b.WriteString(elem(i))
	}
	b.WriteString("};\n")
	return b.String()
}

func TestNVL72NativeGateClosed(t *testing.T) {
	if os.Getenv(nvl72NativeEnv) == "1" {
		t.Skip("closed-gate control applies when CUDA_NVL72_NATIVE != 1")
	}
	if err := checkNVL72NativeGate(os.Getenv); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate = %v, want ErrHardwarePending", err)
	}
	presenceOnly := func(k string) string {
		switch k {
		case nvl72NativeEnv, "GPU_LOCK_HELD":
			return "1"
		}
		return ""
	}
	if err := checkNVL72NativeGate(presenceOnly); err == nil || errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("gate with GPU_LOCK_HELD=1 = %v, want a lock error", err)
	}
}

func TestNativeTargetFor(t *testing.T) {
	errDetect := errors.New("no driver")
	for _, tt := range []struct {
		name, env, detected string
		err                 error
		want                string
		wantErr             bool
	}{
		{"unset uses detector", "", "sm_103a", nil, "sm_103a", false},
		{"set wins", "sm_100a", "sm_103a", nil, "sm_100a", false},
		{"set wins over detector error", "sm_100a", "", errDetect, "sm_100a", false},
		{"detector error fails closed", "", "", errDetect, "", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string {
				if k != "CUDA_NVL72_NATIVE_ARCH" {
					t.Errorf("getenv(%q)", k)
				}
				return tt.env
			}
			called := false
			detect := func() (string, error) { called = true; return tt.detected, tt.err }
			got, err := nativeTargetFor(getenv, detect)
			if (err != nil) != tt.wantErr || got != tt.want {
				t.Errorf("nativeTargetFor = %q, %v; want %q, error %v", got, err, tt.want, tt.wantErr)
			}
			if tt.wantErr && !errors.Is(err, errDetect) {
				t.Errorf("error %v does not wrap the detector error", err)
			}
			if tt.env != "" && called {
				t.Error("detector ran although the variable was set")
			}
		})
	}
}
