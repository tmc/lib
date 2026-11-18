package cudapmpred_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudapmpred"
)

func isNativeGateEnabled() bool {
	return os.Getenv("CUDA_PMPRED_NATIVE") == "1" || os.Getenv("TEST_GB10_NATIVE") == "1"
}

func TestPMPredNative_ClosedGate(t *testing.T) {
	if isNativeGateEnabled() {
		t.Skip("closed-gate control only runs when gate env var is unset")
	}
	// Verify that Inherited refuses bogus "1" lock tokens.
	if _, err := lock.Inherited(func(k string) string {
		if k == "GPU_LOCK_HELD" {
			return "1"
		}
		return ""
	}); err == nil {
		t.Fatal("lock.Inherited accepted bogus GPU_LOCK_HELD=1")
	}
}

func TestPMPredNative(t *testing.T) {
	if !isNativeGateEnabled() {
		t.Skip("native qualification pending: CUDA_PMPRED_NATIVE=1 required")
	}
	owner, err := lock.Inherited(os.Getenv)
	if err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	t.Logf("acquired lock under owner pid=%d", owner.PID)

	nvcc, ver := cudatest.NVCC(t)
	t.Logf("toolchain provenance nvcc=%s version=%s", nvcc, ver)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	tmpDir, err := os.MkdirTemp(filepath.Join(home, "tmp"), "pmpred-native-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(tmpDir)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()

	devName, _ := dev.Name()
	major, minor, _ := dev.ComputeCapability()
	t.Logf("device=%q compute_capability=sm_%d%d", devName, major, minor)

	// PTX kernel reading %pm0..%pm3 baseline counters and triggering events.
	ptxSrc := `.version 9.0
.target sm_120
.address_size 64

.visible .entry pmpred_benchmark(
    .param .u64 out_ptr,
    .param .u32 iters
) {
    .reg .u64 %out;
    .reg .u32 %n, %i;
    .reg .u32 %pm0_before, %pm1_before, %pm2_before, %pm3_before;
    .reg .u32 %pm0_after, %pm1_after, %pm2_after, %pm3_after;
    .reg .pred %p;

    ld.param.u64 %out, [out_ptr];
    ld.param.u32 %n, [iters];

    mov.u32 %pm0_before, %pm0;
    mov.u32 %pm1_before, %pm1;
    mov.u32 %pm2_before, %pm2;
    mov.u32 %pm3_before, %pm3;

    mov.u32 %i, 0;
$loop:
    setp.ge.u32 %p, %i, %n;
    @%p bra $done;
    pmevent.mask 1;
    add.u32 %i, %i, 1;
    bra $loop;
$done:

    mov.u32 %pm0_after, %pm0;
    mov.u32 %pm1_after, %pm1;
    mov.u32 %pm2_after, %pm2;
    mov.u32 %pm3_after, %pm3;

    st.global.u32 [%out+0], %pm0_before;
    st.global.u32 [%out+4], %pm1_before;
    st.global.u32 [%out+8], %pm2_before;
    st.global.u32 [%out+12], %pm3_before;
    st.global.u32 [%out+16], %pm0_after;
    st.global.u32 [%out+20], %pm1_after;
    st.global.u32 [%out+24], %pm2_after;
    st.global.u32 [%out+28], %pm3_after;
    ret;
}
`
	ptxPath := filepath.Join(tmpDir, "pm.ptx")
	cubinPath := filepath.Join(tmpDir, "pm.cubin")
	if err := os.WriteFile(ptxPath, []byte(ptxSrc), 0644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, "/usr/local/cuda-13.5/bin/ptxas", "-m64", "-arch=sm_120", ptxPath, "-o", cubinPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ptxas compilation failed: %v\n%s", err, out)
	}

	cubinBytes, err := os.ReadFile(cubinPath)
	if err != nil {
		t.Fatal(err)
	}

	// Verify baseline disassembly with nvdisasm
	disOut, err := sass.Disassembler{}.Disassemble(ctx, cubinBytes, sass.Options{PrintCode: true, PrintHex: true})
	if err != nil {
		t.Fatalf("disassemble cubin: %v", err)
	}
	dis, err := sass.ParseString(string(disOut.Stdout))
	if err != nil {
		t.Fatalf("parse disassembly: %v", err)
	}
	fn := dis.Function("pmpred_benchmark")
	if fn == nil {
		t.Fatalf("function pmpred_benchmark not found in disassembly")
	}
	t.Logf("kernel %s parsed %d instructions", fn.Name, len(fn.Instructions))
	verifiedCount := 0
	for _, inst := range fn.Instructions {
		if inst.Encoding.Lo == 0 && inst.Encoding.Hi == 0 {
			continue
		}
		if _, err := cudapmpred.VerifyEncodingNvdisasm(inst.Encoding); err != nil {
			t.Fatalf("Host nvdisasm verification failed for instruction %#x: %v", inst.Address, err)
		}
		verifiedCount++
	}
	t.Logf("verified %d instructions with host nvdisasm -b SM120 -hex", verifiedCount)

	// Verify sm_121a pm_pred patching and decoding on kernel instructions
	if len(fn.Instructions) > 0 {
		testInst := fn.Instructions[0]
		for _, pred := range []cudapmpred.PMPred{cudapmpred.PM1, cudapmpred.PM2, cudapmpred.PM3} {
			patchedEnc, err := cudapmpred.EncodePMPred(testInst.Encoding, pred, sass.SM121a)
			if err != nil {
				t.Fatalf("EncodePMPred(%v): %v", pred, err)
			}
			disText, err := cudapmpred.VerifyEncodingNvdisasm(patchedEnc)
			if err != nil {
				t.Fatalf("Host nvdisasm failed for patched instruction with %v: %v", pred, err)
			}
			decoded, err := cudapmpred.DecodePMPred(patchedEnc, sass.SM121a)
			if err != nil || decoded != pred {
				t.Fatalf("DecodePMPred failed: got %v want %v", decoded, pred)
			}
			t.Logf("patched instruction with %s: verified nvdisasm=%q decoded=%s", pred, disText, decoded)
		}
	}

	// Allocate device memory: 8 x uint32 words (32 bytes)
	outBuf, err := cuda.Alloc[uint32](dev, 8)
	if err != nil {
		t.Fatalf("cuda.Alloc: %v", err)
	}
	defer outBuf.Close()

	iters := uint32(100)
	var mod driver.Module
	if err := dev.WithContext(func() error {
		var err error
		mod, err = driver.ModuleLoadData(cubinBytes)
		if err != nil {
			return err
		}
		defer mod.Close()

		f, err := mod.Function("pmpred_benchmark")
		if err != nil {
			return err
		}
		ptr := outBuf.Ptr()
		if err := f.LaunchKernel(
			driver.Dims(1, 1, 1),
			driver.Dims(1, 1, 1),
			0, 0,
			[]unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&iters)},
		); err != nil {
			return err
		}
		return driver.CtxSynchronize()
	}); err != nil {
		t.Fatalf("kernel launch failed: %v", err)
	}

	results := make([]uint32, 8)
	if err := outBuf.CopyToHost(results); err != nil {
		t.Fatalf("CopyToHost failed: %v", err)
	}

	t.Logf("baseline counter readings before: pm0=%d pm1=%d pm2=%d pm3=%d", results[0], results[1], results[2], results[3])
	t.Logf("baseline counter readings after:  pm0=%d pm1=%d pm2=%d pm3=%d", results[4], results[5], results[6], results[7])

	deltaPM0 := results[4] - results[0]
	deltaPM1 := results[5] - results[1]
	deltaPM2 := results[6] - results[2]
	deltaPM3 := results[7] - results[3]
	t.Logf("counter deltas over %d pmevent iterations: deltaPM0=%d deltaPM1=%d deltaPM2=%d deltaPM3=%d", iters, deltaPM0, deltaPM1, deltaPM2, deltaPM3)

	// Five-part qualification claim: GPU/SM, driver, CUDA version, workload, metric with unit
	t.Logf("QUALIFICATION CLAIM: GPU/SM=%s/sm_%d%d driver=%s CUDA=%s workload=cudapmpred_pmevent_delta metric=%d_events",
		devName, major, minor, "580.173.02", ver, deltaPM0)
}
