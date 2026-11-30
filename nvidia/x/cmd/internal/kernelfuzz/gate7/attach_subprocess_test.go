package gate7_test

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/coveragefile"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

func TestAttachNVBitSubprocess(t *testing.T) {
	for _, arm := range []string{"nvbit", "attach-nvbit"} {
		t.Run(arm, func(t *testing.T) {
			cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestAttachLoaderSubprocess$", "--", "strip")
			cmd.Env = calibrationChildEnv(os.Environ(), "fixture.so", "fixture.cov", arm, true)
			t.Log(attachenv.Describe("parent", os.Getenv))
			t.Log(attachenv.Describe("exec", envLookup(cmd.Env)))
			out, err := cmd.CombinedOutput()
			for line := range strings.SplitSeq(string(out), "\n") {
				if strings.HasPrefix(line, "attach-env ") {
					t.Log(line)
				}
			}
			if err != nil {
				t.Fatalf("stripped preload subprocess: %v", err)
			}
			if !strings.Contains(string(out), `attach-env stage=fixture-shim LD_PRELOAD="fixture.so" CUDA_INJECTION64_PATH=""`) {
				t.Fatal("startup shim did not receive the parent-selected preload")
			}
			if !strings.Contains(string(out), `attach-env stage=fixture-child LD_PRELOAD="" CUDA_INJECTION64_PATH="" NVBITCOV_OUT="fixture.cov" NVBITCOV_FLUSH_PER_LAUNCH="1" NVBITCOV_KERNEL_FILTER="gate7_calibration_probe" NVBITCOV_TRACE_CONTEXT="1"`) {
				t.Fatal("executed child did not report the stripped preload and retained coverage settings")
			}
		})
	}
}

func TestAttachNVBitAbsentSubprocess(t *testing.T) {
	for _, arm := range []string{"nvbit", "attach-nvbit"} {
		t.Run(arm, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "live.cov")
			cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestAttachLoaderSubprocess$", "--", "no-nvbit")
			// Request the NVBit evidence settings without loading a tool.
			cmd.Env = calibrationChildEnv(os.Environ(), "", path, arm, true)
			out, err := cmd.CombinedOutput()
			var exit *exec.ExitError
			if !errors.As(err, &exit) || exit.ExitCode() != 1 || !strings.Contains(string(out), "NVBit coverage refused: read snapshot:") {
				t.Fatalf("no-NVBit subprocess: %v\n%s", err, out)
			}
			t.Logf("no-tool child exited %d; production coverage reader rejected the missing snapshot", exit.ExitCode())
			err = checkAttachTelemetry(arm, string(out))
			if err == nil || !strings.Contains(err.Error(), `"nvbit callback=fixture-launch-enter context=" count=0, want `) {
				t.Fatalf("no-NVBit telemetry: %v", err)
			}
			t.Logf("production telemetry validator also refused: %v", err)
			if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("unexpected coverage artifact: %v", err)
			}
		})
	}
}

func TestAttachLoaderSubprocess(t *testing.T) {
	if len(os.Args) != 4 || os.Args[2] != "--" {
		t.Skip("subprocess fixture")
	}
	switch os.Args[3] {
	case "strip":
		fmt.Println(attachenv.Describe("fixture-shim", os.Getenv))
		if err := os.Unsetenv("LD_PRELOAD"); err != nil {
			t.Fatal(err)
		}
		cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestAttachLoaderSubprocess$", "--", "child")
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
		if err := cmd.Run(); err != nil {
			t.Fatal(err)
		}
	case "child":
		fmt.Println(attachenv.Describe("fixture-child", os.Getenv))
		if err := attachenv.Check(os.Getenv, false); err != nil {
			fmt.Printf("attach-env check=%q\n", err)
			t.Fatal(err)
		}
	case "no-nvbit":
		if err := attachenv.Check(os.Getenv, false); err != nil {
			t.Fatal(err)
		}
		fmt.Println("cuda stage=primary context=0x123")
		_, _, err := coveragefile.Read(os.Getenv(nvbitcov.EnvOutPath))
		if !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("want missing NVBit snapshot, got %v", err)
		}
		t.Fatalf("NVBit coverage refused: %v", err)
	default:
		t.Fatal("unknown subprocess fixture phase")
	}
}
