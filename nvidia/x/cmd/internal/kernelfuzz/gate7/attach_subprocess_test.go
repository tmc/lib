package gate7_test

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
)

func TestAttachNVBitSubprocess(t *testing.T) {
	for _, arm := range []string{"attach-nvbit", "attach-both"} {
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
	default:
		t.Fatal("unknown subprocess fixture phase")
	}
}
