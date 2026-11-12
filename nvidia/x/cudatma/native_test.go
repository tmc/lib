package cudatma

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// tmaTarget returns the architecture the fixtures are generated and compiled
// for. CUDA_TMA_NATIVE_ARCH names another target [FixtureSource] supports.
func tmaTarget() string {
	if target := os.Getenv("CUDA_TMA_NATIVE_ARCH"); target != "" {
		return target
	}
	return TargetSM121a
}

func TestCompileTMAFixture(t *testing.T) {
	if os.Getenv("CUDA_TMA_COMPILE") != "1" {
		t.Skip("compile qualification pending: CUDA_TMA_COMPILE=1 required")
	}
	nvcc, _ := cudatest.NVCC(t)
	target := tmaTarget()
	cudatest.SkipUnlessTarget(t, nvcc, target)
	s, e := FixtureSource(target, 32)
	if e != nil {
		t.Fatal(e)
	}
	d := t.TempDir()
	f := filepath.Join(d, "f.cu")
	if err := os.WriteFile(f, []byte(s), 0600); err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	if o, e := testdeadline.Command(ctx, nvcc, "-arch="+target, "-c", f, "-o", filepath.Join(d, "f.o")).CombinedOutput(); e != nil {
		t.Fatalf("compile: %v\n%s", testdeadline.Err(ctx, e), o)
	}
}
func TestNativeTMAReference(t *testing.T) {
	enabled, err := tmaNativeAdmission(os.Getenv)
	if err != nil {
		t.Fatal(err)
	}
	if !enabled {
		t.Skip("native qualification pending: CUDA_TMA_NATIVE=1 required")
	}
	target := tmaTarget()
	s, err := FixtureSource(target, 32)
	if err != nil {
		t.Fatalf("emit fixture for %s: %v", target, err)
	}
	nvcc, _ := cudatest.NVCC(t)
	cudatest.SkipUnlessTarget(t, nvcc, target)
	s += `#include <cuda_runtime.h>
int main(){float h[32],o[32];for(int i=0;i<32;i++)h[i]=i;float*d=0,*q=0;if(cudaMalloc(&d,sizeof h)||cudaMalloc(&q,sizeof o))return 2;if(cudaMemcpy(d,h,sizeof h,cudaMemcpyHostToDevice))return 3;tma_fixture<<<1,32,sizeof h>>>(d,q);if(cudaDeviceSynchronize())return 4;if(cudaMemcpy(o,q,sizeof o,cudaMemcpyDeviceToHost))return 5;for(int i=0;i<32;i++)if(o[i]!=h[i])return 6;return 0;}`
	d := t.TempDir()
	f := filepath.Join(d, "f.cu")
	if err := os.WriteFile(f, []byte(s), 0600); err != nil {
		t.Fatal(err)
	}
	x := filepath.Join(d, "f")
	ctx := testdeadline.Context(t)
	if o, e := testdeadline.Command(ctx, nvcc, "-arch="+target, f, "-o", x).CombinedOutput(); e != nil {
		t.Fatalf("compile: %v\n%s", testdeadline.Err(ctx, e), o)
	}
	if o, e := exec.CommandContext(ctx, x).CombinedOutput(); e != nil {
		t.Fatalf("native: %v\n%s", testdeadline.Err(ctx, e), o)
	}
}

// TestFixtureEmissionErrorBeforeCompilation checks the actual native harness
// on a target the emitter refuses. The child exits before any compiler or
// device call; the CPU-only parent supplies a real inherited lock identity.
func TestFixtureEmissionErrorBeforeCompilation(t *testing.T) {
	t.Setenv("GPU_LOCK_HELD", os.Getenv("GPU_LOCK_HELD"))
	ctx := testdeadline.Context(t)
	h, err := cudalock.Acquire(ctx, cudalock.WithDir(filepath.Join(t.TempDir(), "lock")))
	if err != nil {
		t.Fatal(err)
	}
	defer h.Release()
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestNativeTMAReference$", "-test.v")
	cmd.Env = append(os.Environ(),
		"CUDA_TMA_NATIVE=1",
		"CUDA_TMA_NATIVE_ARCH=invalid_fixture_target",
		"GPU_LOCK_HELD="+strconv.Itoa(h.Owner().PID),
		"GPU_LOCKDIR="+h.Dir(),
		"GPU_LOCK_DISABLED=",
		"CUDATEST_NO_LOCK=",
	)
	out, err := cmd.CombinedOutput()
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
		t.Fatalf("refused fixture exit = %v, want 1\n%s", testdeadline.Err(ctx, err), out)
	}
	if !strings.Contains(string(out), "emit fixture for invalid_fixture_target: unsupported target") {
		t.Fatalf("fixture error was not reported before compilation:\n%s", out)
	}
}

// nvccOrSkip returns an nvcc to compile with, skipping when the host has
// none. The gates below need a compiler but no device, so they run on any
// CUDA host rather than behind an opt-in variable. That matters here: the
// fixture they check did not compile at all for as long as they were
// skipped by default.
func nvccOrSkip(t *testing.T) string {
	t.Helper()
	if _, err := cudatool.LookTool("nvcc", ""); err != nil {
		t.Skipf("no nvcc on this host: %v", err)
	}
	nvcc, _ := cudatest.NVCC(t)
	return nvcc
}

// compileFixture compiles src for target and returns the output of nvcc with
// the given extra arguments, failing the test if it does not compile.
func compileFixture(t *testing.T, nvcc, target, src string, args ...string) string {
	t.Helper()
	dir := t.TempDir()
	file := filepath.Join(dir, "tma.cu")
	if err := os.WriteFile(file, []byte(src), 0600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "tma.out")
	cmd := append([]string{"-arch=" + target}, args...)
	cmd = append(cmd, file, "-o", out)
	ctx := testdeadline.Context(t)
	if o, err := testdeadline.Command(ctx, nvcc, cmd...).CombinedOutput(); err != nil {
		t.Fatalf("nvcc %v: %v\n%s", cmd, testdeadline.Err(ctx, err), o)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestCompileTMAInstructionFixture requires ptxas to accept the fixture.
//
// It is the only thing that does. TestGeneratedTMAProtocol checks that four
// instruction mnemonics appear in the text, which a source ptxas rejects
// passes just as happily: the fixture named mbarrier.try_wait.parity with a
// 32-bit destination for a predicate, and ptxas refused it with "Arguments
// mismatch" while that test stayed green.
func TestCompileTMAInstructionFixture(t *testing.T) {
	nvcc := nvccOrSkip(t)
	target := tmaTarget()
	cudatest.SkipUnlessTarget(t, nvcc, target)
	src, err := TMAFixtureSource(target)
	if err != nil {
		t.Fatal(err)
	}
	compileFixture(t, nvcc, target, src, "-c")
}

// TestTMAFixturePassesTheMapInParamSpace requires the emitted PTX to hand
// cp.async.bulk.tensor an address in parameter space.
//
// This is the defect a compile gate cannot see. A CUtensorMap parameter that
// is not __grid_constant__ compiles cleanly, but the compiler copies all 128
// bytes onto the stack and the instruction receives a generic address of that
// copy rather than the descriptor.
//
// The decisive signal is the address-space conversion: cvta.param for the
// correct form against cvta.local for the copy. Those two are what a peer's
// independent three-kernel comparison on the same toolkit isolated, and they
// hold regardless of what the kernel does with the descriptor.
//
// The vector-load assertion is the weak one of the three and is specific to
// this fixture. How many ld.param.v2.b64 loads appear depends on how much of
// the descriptor the kernel reads: a kernel that only takes its address
// copies nothing and emits none, so their absence is not evidence of the
// correct form. They are asserted here because this fixture hands the whole
// descriptor to cp.async.bulk.tensor, which makes the copy real and its
// absence meaningful -- a property of the fixture, not of the defect.
func TestTMAFixturePassesTheMapInParamSpace(t *testing.T) {
	nvcc := nvccOrSkip(t)
	target := tmaTarget()
	cudatest.SkipUnlessTarget(t, nvcc, target)
	src, err := TMAFixtureSource(target)
	if err != nil {
		t.Fatal(err)
	}
	ptx := compileFixture(t, nvcc, target, src, "-ptx")
	if !strings.Contains(ptx, "cvta.param") {
		t.Errorf("PTX has no cvta.param: the descriptor is not being read from parameter space")
	}
	if n := strings.Count(ptx, "ld.param.v2.b64"); n > 0 {
		t.Errorf("PTX copies the descriptor out of parameter space (%d vector loads); the parameter is not __grid_constant__", n)
	}
	if strings.Contains(ptx, "cvta.local") {
		t.Errorf("PTX converts a local address: the descriptor was copied to the stack")
	}
}
