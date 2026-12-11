package sanpatch_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

const nativeVictimKernelSrc = `
extern "C" __global__ void sanpatch_victim(const float* in, float* out, int idx) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = in[idx] + 1.0f;
    }
}
`

func compileVictimCubin(t *testing.T, nvcc, arch, dir string) []byte {
	t.Helper()
	srcPath := filepath.Join(dir, "victim.cu")
	outPath := filepath.Join(dir, "victim.cubin")
	if err := os.WriteFile(srcPath, []byte(nativeVictimKernelSrc), 0o644); err != nil {
		t.Fatalf("write victim.cu: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, nvcc, "-arch="+arch, "--cubin", "-o", outPath, srcPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc victim (%s): %v\n%s", arch, err, out)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read victim cubin: %v", err)
	}
	return data
}

func requireNativeSanpatchGate(t *testing.T) {
	t.Helper()
	if os.Getenv("SANPATCH_NATIVE") != "1" {
		t.Skip("native qualification pending: set SANPATCH_NATIVE=1 to run native GPU sanitizer patch qualification")
	}
	h := cudatest.EnsureLock(t)
	t.Logf("gpu-lock: %s", h.Owner().String())
}

// TestSanpatchNativeGates5And6 runs Gates 5 & 6 on real CUDA hardware:
//   - Control 0: pure-Go ELF verification of compiled patch cubins,
//   - Gate 5 non-poisoning: 8/8 repeated planted OOB (+1048576 elems) caught
//     in-process while cuda.Alloc succeeds 8/8 times after each violation,
//   - Gate 6 silent OOB: +4096-elem read caught in-process with exact Violation
//     address/size, while benign accesses report 0 violations and >=2 accesses.
//
// Because Compute Sanitizer permits one subscriber per process and requires
// subscribing before the first CUDA call, wrong-arch rejection is tested in a
// clean re-exec'd child process when SANPATCH_NATIVE_WRONG_ARCH=1 is set.
func TestSanpatchNativeGates5And6(t *testing.T) {
	requireNativeSanpatchGate(t)

	nvcc, _ := cudatest.NVCC(t)
	targetArch := os.Getenv("SANPATCH_ARCH")
	if targetArch == "" {
		targetArch = "sm_80"
		if out, err := exec.Command("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader").Output(); err == nil {
			line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
			if sm, err := cuda.ParseSM(line); err == nil {
				targetArch = sm.ArchAccelerated().Target()
			}
		}
	}
	cudatest.SkipUnlessTarget(t, nvcc, targetArch)

	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	// Control 0: compile and verify the target patch cubin before touching CUDA.
	patchArch := targetArch
	if os.Getenv("SANPATCH_NATIVE_WRONG_ARCH") == "1" {
		patchArch = "sm_86"
	}
	patchCubin, info, err := sanpatch.CompilePatchCubin(ctx, nvcc, patchArch, dir)
	if err != nil {
		t.Fatalf("CompilePatchCubin(%s): %v", patchArch, err)
	}
	t.Logf("Control 0 PASS: patch cubin arch=sm_%d symbol=%s count=%d", info.Arch, info.SymbolName, info.SymbolCount)

	victimCubin := compileVictimCubin(t, nvcc, targetArch, dir)

	// Subscribe BEFORE first CUDA call.
	oracle, err := sanpatch.Install(sanpatch.Config{PatchCubin: patchCubin})
	if err != nil {
		t.Fatalf("sanpatch.Install: %v", err)
	}
	defer func() { _ = oracle.Close() }()

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()

	pctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatalf("dev.PrimaryContext: %v", err)
	}
	rawCtx := pctx.Raw()
	stream := dev.DefaultStream()

	mod, err := cuda.LoadModule(dev, victimCubin)
	if err != nil {
		t.Fatalf("cuda.LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	kern, err := mod.Function("sanpatch_victim")
	if err != nil {
		t.Fatalf("mod.Function(sanpatch_victim): %v", err)
	}

	const nElems = 4096
	inBuf, err := cuda.Alloc[float32](dev, nElems)
	if err != nil {
		t.Fatalf("cuda.Alloc(in): %v", err)
	}
	defer func() { _ = inBuf.Close() }()
	outBuf, err := cuda.Alloc[float32](dev, 1)
	if err != nil {
		t.Fatalf("cuda.Alloc(out): %v", err)
	}
	defer func() { _ = outBuf.Close() }()

	// Unarmed warm-up launch + Rule 5 liveness check.
	if err := oracle.SetRanges(); err != nil {
		t.Fatalf("oracle.SetRanges(unarmed): %v", err)
	}
	if err := kern.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(inBuf, outBuf, int32(0)); err != nil {
		t.Fatalf("warmup launch: %v", err)
	}

	if os.Getenv("SANPATCH_NATIVE_WRONG_ARCH") == "1" {
		// Wrong-arch control MUST fail closed in CheckLiveness (patch refused by AddPatches).
		_, _ = oracle.Snapshot(rawCtx, stream.Raw())
		st := oracle.Stats()
		if err := sanpatch.CheckLiveness(st); err == nil {
			t.Fatalf("wrong-arch (%s) patch unexpectedly passed liveness: %+v", patchArch, st)
		} else {
			t.Logf("wrong-arch control PASS (failed closed): %v", err)
		}
		return
	}

	warmSnap, err := oracle.Snapshot(rawCtx, stream.Raw())
	if err != nil {
		t.Fatalf("warmup Snapshot: %v", err)
	}
	if err := sanpatch.CheckLiveness(oracle.Stats()); err != nil {
		t.Fatalf("CheckLiveness failed on %s: %v", targetArch, err)
	}
	t.Logf("liveness PASS: modules_patched=%d warmup_accesses=%d", oracle.Stats().ModulesPatched, warmSnap.Accesses)

	// Arm legal ranges for inBuf and outBuf.
	inBase, inBytes := inBuf.Allocation()
	outBase, outBytes := outBuf.Allocation()
	if err := oracle.SetRanges(
		sanpatch.Range{Lo: uint64(inBase), Hi: uint64(inBase) + inBytes},
		sanpatch.Range{Lo: uint64(outBase), Hi: uint64(outBase) + outBytes},
	); err != nil {
		t.Fatalf("oracle.SetRanges: %v", err)
	}

	// 1. Benign in-bounds launch: >=2 accesses, 0 violations.
	if err := kern.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(inBuf, outBuf, int32(0)); err != nil {
		t.Fatalf("benign launch: %v", err)
	}
	benignSnap, err := oracle.Snapshot(rawCtx, stream.Raw())
	if err != nil {
		t.Fatalf("benign Snapshot: %v", err)
	}
	if benignSnap.Accesses < 2 || benignSnap.Violations != 0 {
		t.Fatalf("benign snap = %+v, want accesses>=2 violations=0", benignSnap)
	}

	// 2. Gate 5 non-poisoning control: 8/8 repeated large OOB (+1048576 elems)
	// caught in one process with cuda.Alloc succeeding after every violation.
	const largeOff = 1048576
	for rep := range 8 {
		if err := kern.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(inBuf, outBuf, int32(nElems+largeOff)); err != nil {
			t.Fatalf("rep %d patched OOB launch failed (context poisoned?): %v", rep, err)
		}
		snap, err := oracle.Snapshot(rawCtx, stream.Raw())
		if err != nil {
			t.Fatalf("rep %d Snapshot: %v", rep, err)
		}
		v, hasV := snap.Violation()
		if !hasV || snap.Violations == 0 {
			t.Fatalf("rep %d missed planted OOB +%d: snap=%+v", rep, largeOff, snap)
		}
		probe, err := cuda.Alloc[float32](dev, 16)
		if err != nil {
			t.Fatalf("rep %d post-violation cuda.Alloc failed (context poisoned): %v", rep, err)
		}
		_ = probe.Close()
		if rep == 0 {
			t.Logf("Gate 5 rep 0 caught: pc=%#x addr=%#x size=%d", v.PC, v.Addr, v.Size)
		}
	}

	// 3. Gate 6 silent-OOB control: +4096 elems caught with exact address.
	const silentIdx = nElems + 4096
	if err := kern.Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(inBuf, outBuf, int32(silentIdx)); err != nil {
		t.Fatalf("silent OOB launch: %v", err)
	}
	silentSnap, err := oracle.Snapshot(rawCtx, stream.Raw())
	if err != nil {
		t.Fatalf("silent OOB Snapshot: %v", err)
	}
	v, ok := silentSnap.Violation()
	wantAddr := uint64(inBase) + uint64(silentIdx)*4
	if !ok || v.Addr != wantAddr || v.Size != 4 {
		t.Fatalf("silent OOB violation = (%+v, %v), want addr=%#x size=4", v, ok, wantAddr)
	}
	t.Logf("Gate 6 silent-OOB PASS: %s caught addr=%#x size=%d (violations=%d)", fmt.Sprintf("idx=%d", silentIdx), v.Addr, v.Size, silentSnap.Violations)
}
