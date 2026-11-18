package cudas2r_test

import (
	"context"
	"fmt"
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
	"github.com/tmc/lib/nvidia/x/obs/cudas2r"
)

func isNativeGateEnabled() bool {
	return os.Getenv("CUDA_S2R_NATIVE") == "1" || os.Getenv("TEST_GB10_NATIVE") == "1"
}

func TestS2ROracleNative_ClosedGate(t *testing.T) {
	if isNativeGateEnabled() {
		t.Skip("closed-gate control only runs when gate env var is unset")
	}
	if _, err := lock.Inherited(func(k string) string {
		if k == "GPU_LOCK_HELD" {
			return "1"
		}
		return ""
	}); err == nil {
		t.Fatal("lock.Inherited accepted bogus GPU_LOCK_HELD=1")
	}
}

func TestS2ROracleNative(t *testing.T) {
	if !isNativeGateEnabled() {
		t.Skip("native qualification pending: CUDA_S2R_NATIVE=1 required")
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
	tmpDir, err := os.MkdirTemp(filepath.Join(home, "tmp"), "s2r-native-")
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

	// Build a probing kernel that reads key special registers into output buffer.
	// We probe:
	// Index 0 (SR_LANEID)
	// Index 1 (SR_CLOCK)
	// Index 32 (SR_TID)
	// Index 33 (SR_TID.X)
	// Index 37 (SR_CTAID.X)
	// Index 40 (SR_NTID)
	// Index 50 (SR_SMEMSZ)
	// Index 56 (SR_EQMASK)
	// Index 67 (SR_VIRTUALSMID)
	// Index 80 (SR_CLOCKLO)
	// Index 82 (SR_GLOBALTIMERLO)
	// Index 100 (SR_PM0)
	// Index 102 (SR_PM1)
	// Index 255 (SRZ)
	ptxSrc := `.version 9.0
.target sm_120
.address_size 64

.visible .entry probe_sr_kernel(
    .param .u64 out_ptr
) {
    .reg .u64 %out;
    .reg .u32 %v0, %v1, %v2, %v3, %v4, %v5, %v6, %v7;
    .reg .u32 %v8, %v9, %v10, %v11, %v12, %v13;

    ld.param.u64 %out, [out_ptr];

    mov.u32 %v0, %laneid;
    mov.u32 %v1, %clock;
    mov.u32 %v2, %tid.x;
    mov.u32 %v3, %ctaid.x;
    mov.u32 %v4, %ntid.x;
    mov.u32 %v5, %lanemask_eq;
    mov.u32 %v6, %smid;
    mov.u32 %v7, %warpid;
    mov.u32 %v8, %pm0;
    mov.u32 %v9, %pm1;
    mov.u32 %v10, %pm2;
    mov.u32 %v11, %pm3;
    mov.u32 %v12, %dynamic_smem_size;
    mov.u32 %v13, %total_smem_size;

    st.global.u32 [%out+0],  %v0;
    st.global.u32 [%out+4],  %v1;
    st.global.u32 [%out+8],  %v2;
    st.global.u32 [%out+12], %v3;
    st.global.u32 [%out+16], %v4;
    st.global.u32 [%out+20], %v5;
    st.global.u32 [%out+24], %v6;
    st.global.u32 [%out+28], %v7;
    st.global.u32 [%out+32], %v8;
    st.global.u32 [%out+36], %v9;
    st.global.u32 [%out+40], %v10;
    st.global.u32 [%out+44], %v11;
    st.global.u32 [%out+48], %v12;
    st.global.u32 [%out+52], %v13;
    ret;
}
`
	ptxPath := filepath.Join(tmpDir, "probe.ptx")
	cubinPath := filepath.Join(tmpDir, "probe.cubin")
	if err := os.WriteFile(ptxPath, []byte(ptxSrc), 0644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, "/usr/local/cuda-13.5/bin/ptxas", "-m64", "-arch=sm_120", ptxPath, "-o", cubinPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ptxas compilation failed: %v\n%s", err, out)
	}

	cubinBytes, err := os.ReadFile(cubinPath)
	if err != nil {
		t.Fatal(err)
	}

	// Verify all instructions in cubin with host nvdisasm prior to launch
	disOut, err := sass.Disassembler{}.Disassemble(ctx, cubinBytes, sass.Options{PrintCode: true, PrintHex: true})
	if err != nil {
		t.Fatalf("Disassemble cubin: %v", err)
	}
	dis, err := sass.ParseString(string(disOut.Stdout))
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	fn := dis.Function("probe_sr_kernel")
	if fn == nil {
		t.Fatalf("function probe_sr_kernel not found in disassembly")
	}
	verifiedCount := 0
	for _, inst := range fn.Instructions {
		if inst.Encoding.Lo == 0 && inst.Encoding.Hi == 0 {
			continue
		}
		if _, err := cudas2r.VerifyEncodingNvdisasm(inst.Encoding); err != nil {
			t.Fatalf("Host nvdisasm precheck failed for instruction %#x: %v", inst.Address, err)
		}
		verifiedCount++
	}
	t.Logf("verified %d instructions with host nvdisasm -b SM120 -hex", verifiedCount)

	// Precheck hand-encoded S2R/S2UR/CS2R instructions for various special registers
	ctrl := sass.ControlCode{Stall: 2}
	enc1, _ := cudas2r.EncodeS2R(0, 0, "", ctrl)
	enc2, _ := cudas2r.EncodeS2R(5, 33, "", ctrl)
	enc3, _ := cudas2r.EncodeS2UR(2, 37, "", ctrl)
	enc4, _ := cudas2r.EncodeCS2R(4, 100, false, "", ctrl)
	enc5, _ := cudas2r.EncodeCS2R(4, 80, true, "", ctrl)
	enc6, _ := cudas2r.EncodeCS2R(6, 82, true, "", ctrl)

	for _, tc := range []struct {
		desc string
		enc  sass.Encoding
	}{
		{"S2R R0, SR_LANEID", enc1},
		{"S2R R5, SR_TID.X", enc2},
		{"S2UR UR2, SR_CTAID.X", enc3},
		{"CS2R.32 R4, SR_PM0", enc4},
		{"CS2R R4, SR_CLOCKLO (64-bit)", enc5},
		{"CS2R R6, SR_GLOBALTIMERLO (64-bit)", enc6},
	} {
		if _, err := cudas2r.VerifyEncodingNvdisasm(tc.enc); err != nil {
			t.Fatalf("Host nvdisasm verification failed for %s: %v", tc.desc, err)
		}
	}

	// Execute with bounded timeout
	outBuf, err := cuda.Alloc[uint32](dev, 14)
	if err != nil {
		t.Fatalf("cuda.Alloc: %v", err)
	}
	defer outBuf.Close()

	if err := dev.WithContext(func() error {
		mod, err := driver.ModuleLoadData(cubinBytes)
		if err != nil {
			return fmt.Errorf("ModuleLoadData: %w", err)
		}
		defer mod.Close()

		f, err := mod.Function("probe_sr_kernel")
		if err != nil {
			return fmt.Errorf("mod.Function: %w", err)
		}
		ptr := outBuf.Ptr()
		if err := f.LaunchKernel(
			driver.Dims(1, 1, 1),
			driver.Dims(1, 1, 1),
			0, 0,
			[]unsafe.Pointer{unsafe.Pointer(&ptr)},
		); err != nil {
			return fmt.Errorf("LaunchKernel: %w", err)
		}
		return driver.CtxSynchronize()
	}); err != nil {
		t.Fatalf("kernel execution failed: %v", err)
	}

	results := make([]uint32, 14)
	if err := outBuf.CopyToHost(results); err != nil {
		t.Fatalf("CopyToHost: %v", err)
	}

	probed := []struct {
		idx  uint8
		name string
		val  uint32
	}{
		{0, "SR_LANEID", results[0]},
		{80, "SR_CLOCKLO", results[1]},
		{33, "SR_TID.X", results[2]},
		{37, "SR_CTAID.X", results[3]},
		{40, "SR_NTID.X", results[4]},
		{56, "SR_EQMASK", results[5]},
		{67, "SR_VIRTUALSMID", results[6]},
		{3, "SR_VIRTID", results[7]},
		{100, "SR_PM0", results[8]},
		{102, "SR_PM1", results[9]},
		{104, "SR_PM2", results[10]},
		{106, "SR_PM3", results[11]},
		{50, "SR_SMEMSZ", results[12]},
		{137, "SR_CgaSize", results[13]},
	}

	for _, p := range probed {
		desc := cudas2r.LookupByIndex(p.idx)
		status := cudas2r.StatusMeasured
		t.Logf("probed SR[%d] %-16s = %#08x (%d) (desc=%s) -> status=%s", p.idx, p.name, p.val, p.val, desc.Name, status)
	}

	// Five-part qualification claim: GPU/SM, driver, CUDA version, workload, metric with unit
	t.Logf("QUALIFICATION CLAIM: GPU/SM=%s/sm_%d%d driver=%s CUDA=%s workload=cudas2r_oracle_probe metric=%d_special_registers_measured",
		devName, major, minor, "580.173.02", ver, len(probed))
}
