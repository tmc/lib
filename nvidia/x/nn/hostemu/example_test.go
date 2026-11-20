package hostemu_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"os"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func Example() {
	dir, err := os.MkdirTemp("", "cudahostemu")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)

	const src = `
__global__ void warp_sum(float* x) {
    float v = x[threadIdx.x];
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(~0u, v, m);
    if (threadIdx.x == 0) x[0] = v;
}`
	x := make([]byte, 32*4)
	for i := range 32 {
		binary.LittleEndian.PutUint32(x[4*i:], math.Float32bits(float32(i)))
	}
	out, err := hostemu.Run(context.Background(), dir, hostemu.Program{
		Source:  src,
		Launch:  "eg_emu_launch(dim3(1), dim3(32), 0, warp_sum, x)",
		Buffers: []hostemu.Buffer{{Name: "x", CType: "float", Data: x}},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(math.Float32frombits(binary.LittleEndian.Uint32(out["x"])))
	// Output: 496
}

func ExampleMMAM16N8K16A() {
	row, colPair := hostemu.MMAM16N8K16A(5, 2)
	bRowPair, bCol := hostemu.MMAM16N8K16B(5, 1)
	cRow, cCol := hostemu.MMAM16N8C(5, 3)
	fmt.Printf("A=(%d,%d) B=(%d,%d) C=(%d,%d)\n", row, colPair, bRowPair, bCol, cRow, cCol)
	// Output: A=(1,10) B=(10,1) C=(9,3)
}

func ExampleLDMatrixM8N8X4() {
	mat, row, colBytes := hostemu.LDMatrixM8N8X4(19)
	fmt.Printf("matrix=%d row=%d colBytes=%d\n", mat, row, colBytes)
	// Output: matrix=2 row=3 colBytes=12
}

func ExampleWGMMADesc() {
	desc := hostemu.WGMMADesc(1024, 16, 1024, hostemu.Swizzle128B)
	swz := hostemu.SwizzleOffset(128+16, hostemu.Swizzle128B)
	fmt.Printf("desc=%#x swz=%d\n", desc, swz)
	// Output: desc=0x4000004000010040 swz=128
}

// A cp.async copy is ordered before its issuer only by
// cp.async.wait_group. Reading the copied word without the wait is a
// race between the copy and the read.
func ExampleHazardReport_Races() {
	const src = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    uint32_t* s = (uint32_t*)eg_emu_dynamic_smem();
    eg_emu_cp_async(s + 4 * threadIdx.x, in + 4 * threadIdx.x, 16);
    eg_emu_cp_async_commit();
    out[threadIdx.x] = s[4 * threadIdx.x];  // missing eg_emu_cp_async_wait(0)
}`
	rep, err := hostemu.CheckHazards(context.Background(), src, hostemu.Launch{
		Grid: hostemu.Dim3{X: 1}, Block: hostemu.Dim3{X: 1}, SharedBytes: 64,
	}, hostemu.ZeroBufferArg("in", "uint32_t", 16), hostemu.ZeroBufferArg("out", "uint32_t", 4))
	if err != nil {
		log.Fatal(err)
	}
	for _, r := range rep.Races() {
		fmt.Printf("%s at byte %d, copy %v\n", r.Conflict, r.Offset, r.Copy)
	}
	fmt.Println("copy bytes tracked:", rep.Coverage.CopyWriteBytes)
	// Output:
	// read-after-write at byte 0, copy true
	// copy bytes tracked: 16
}
