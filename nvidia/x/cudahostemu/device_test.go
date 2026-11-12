package cudahostemu_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// dynBaseSource reports where dynamic shared memory starts: its address
// modulo 1024 and its distance from a static shared array.
const dynBaseSource = `
extern "C" __global__ void dyn_base(unsigned int* out) {
    __shared__ unsigned int stat[3];
    extern __shared__ unsigned int s[];
    stat[threadIdx.x % 3] = threadIdx.x;
    s[threadIdx.x] = threadIdx.x;
    __syncthreads();
    if (threadIdx.x == 0) {
        out[0] = (unsigned int)((size_t)s % 1024);
        out[1] = (unsigned int)((const char*)s - (const char*)stat);
        out[2] = s[blockDim.x - 1] + stat[0] * 0u;
    }
}`

// TestDynamicSharedOnDevice compiles the kernel of TestDynamicSharedTwoSizes
// with NVRTC, launches it on a CUDA device with the same two sizes of
// dynamic shared memory, and prints the device's, the emulator's and Go's
// results side by side. They must be equal. It then prints where each puts
// the dynamic region, which is allowed to differ. It skips without a device.
func TestDynamicSharedOnDevice(t *testing.T) {
	dev := cudatest.Require(t)
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device: %s", name)
	compiled, err := nvrtcx.Compile(dynRevSource+dynBaseSource, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mod.Close)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)

	// onDevice launches the named kernel with one block-sized grid row and
	// returns its output buffer of n words.
	onDevice := func(name string, grid, block, bytes, n int, args func(out cudamem.Slice[uint32]) []any) []uint32 {
		t.Helper()
		fn, err := mod.Function(name)
		if err != nil {
			t.Fatal(err)
		}
		out, err := cudamem.Alloc[uint32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		defer dev.WithContext(out.Free)
		if err := out.CopyFromHost(slices.Repeat([]uint32{0xffffffff}, n)); err != nil {
			t.Fatal(err)
		}
		err = cudalaunch.Kernel(fn).Grid(uint32(grid), 1, 1).Block(uint32(block), 1, 1).
			SharedMem(uint32(bytes)).On(stream).Launch(args(out)...)
		if err != nil {
			t.Fatalf("launch %s with %d bytes of dynamic shared memory: %v", name, bytes, err)
		}
		if err := stream.Synchronize(nil); err != nil {
			t.Fatal(err)
		}
		got := make([]uint32, n)
		if err := out.CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		return got
	}

	for _, bytes := range dynRevSizes {
		n := bytes / 4
		host := dynRevInput(n)
		in, err := cudamem.Alloc[uint32](dev, len(host))
		if err != nil {
			t.Fatal(err)
		}
		if err := in.CopyFromHost(host); err != nil {
			t.Fatal(err)
		}
		device := onDevice("dyn_rev", dynRevBlocks, dynRevThreads, bytes, len(host), func(out cudamem.Slice[uint32]) []any {
			return []any{in, out, int32(n)}
		})
		dev.WithContext(in.Free)
		emulator, want := dynRevEmu(t, bytes), dynRevWant(host, n)
		t.Logf("dyn_rev, %d bytes of dynamic shared memory, %d blocks of %d threads, %d outputs", bytes, dynRevBlocks, dynRevThreads, len(want))
		t.Logf("  %-9s %v ... %v  sum %d", "device", device[:4], device[len(device)-4:], sum(device))
		t.Logf("  %-9s %v ... %v  sum %d", "emulator", emulator[:4], emulator[len(emulator)-4:], sum(emulator))
		t.Logf("  %-9s %v ... %v  sum %d", "go", want[:4], want[len(want)-4:], sum(want))
		if !slices.Equal(device, want) {
			t.Errorf("%d bytes: device differs from Go:\n got %v\nwant %v", bytes, device, want)
		}
		if !slices.Equal(emulator, device) {
			t.Errorf("%d bytes: emulator differs from device:\n emulator %v\n device   %v", bytes, emulator, device)
		}
	}

	const threads = 32
	device := onDevice("dyn_base", 1, threads, 4*threads, 3, func(out cudamem.Slice[uint32]) []any { return []any{out} })
	res, err := emu(t, cudahostemu.Program{
		Source:  dynBaseSource,
		Launch:  fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), %d, dyn_base, out)", threads, 4*threads),
		Buffers: []cudahostemu.Buffer{{Name: "out", CType: "unsigned int", Data: cudahostemu.Poison(12)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	emulator := words(res["out"])
	t.Logf("dyn_base: dynamic region's address mod 1024, and its offset from a 12-byte static __shared__ array")
	t.Logf("  %-9s mod 1024 = %d, offset = %d", "device", device[0], int32(device[1]))
	t.Logf("  %-9s mod 1024 = %d, offset = %d (separate storage)", "emulator", emulator[0], int32(emulator[1]))
	if device[2] != threads-1 || emulator[2] != threads-1 {
		t.Errorf("last element read back = %d on the device, %d on the emulator, want %d", device[2], emulator[2], threads-1)
	}
}

func sum(w []uint32) uint64 {
	var s uint64
	for _, v := range w {
		s += uint64(v)
	}
	return s
}
