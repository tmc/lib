package sass_test

import (
	"context"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestPatchCubinEntryExitNative_ClosedGate(t *testing.T) {
	if os.Getenv("CUDASASS_NATIVE") == "1" {
		t.Skip("closed-gate control only runs when CUDASASS_NATIVE is unset")
	}
	// Verify AuthorizeLoad refuses a bogus "1" lock token.
	if err := cudasass.AuthorizeLoad(
		cudasass.PatchedImage{Kernel: "k", Section: ".text.k", Patches: []cudasass.AppliedPatch{{Address: 0, FileOffset: 0}}},
		func(k string) string {
			if k == "GPU_LOCK_HELD" {
				return "1"
			}
			return ""
		},
	); err == nil {
		t.Fatal("AuthorizeLoad accepted GPU_LOCK_HELD=1")
	}
}

func TestPatchCubinEntryExitNative(t *testing.T) {
	if os.Getenv("CUDASASS_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDASASS_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	nvcc, ver := cudatest.NVCC(t)
	t.Logf("using nvcc=%s version=%s", nvcc, ver)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp(filepath.Join(home, "tmp"), "cudasass-native-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)

	src := `extern "C" __global__ void add_one(unsigned int *out, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        out[i] = out[i] + 1u;
    }
}
extern "C" __global__ void add_early_exit(unsigned int *out, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n) return;
    out[i] = out[i] + 7u;
}
`
	cuPath := filepath.Join(dir, "fixture.cu")
	cubinPath := filepath.Join(dir, "fixture.cubin")
	if err := os.WriteFile(cuPath, []byte(src), 0644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-cubin", cuPath, "-o", cubinPath).CombinedOutput(); err != nil {
		t.Fatalf("nvcc -cubin: %v\n%s", err, out)
	}
	origCubin, err := os.ReadFile(cubinPath)
	if err != nil {
		t.Fatal(err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()
	name, _ := dev.Name()
	major, minor, _ := dev.ComputeCapability()
	t.Logf("device=%q sm_%d%d", name, major, minor)

	const (
		gridX   = 2
		blockX  = 32
		threads = gridX * blockX // 64 threads
		nElems  = int32(48)      // exercises both taken and untaken branches in add_early_exit
		ringCap = 1024
		hdrSize = 64
		recSize = 32
	)

	outBuf, err := cuda.Alloc[uint32](dev, threads)
	if err != nil {
		t.Fatalf("Alloc outBuf: %v", err)
	}
	defer outBuf.Close()

	ringBuf, err := cuda.Alloc[byte](dev, hdrSize+ringCap*recSize)
	if err != nil {
		t.Fatalf("Alloc ringBuf: %v", err)
	}
	defer ringBuf.Close()

	runKernel := func(cubin []byte, kernelName string) []uint32 {
		t.Helper()
		hostIn := make([]uint32, threads)
		for i := range hostIn {
			hostIn[i] = uint32(i + 10)
		}
		if err := outBuf.CopyFromHost(hostIn); err != nil {
			t.Fatalf("CopyFromHost(outBuf): %v", err)
		}
		var mod driver.Module
		if err := dev.WithContext(func() error {
			var err error
			mod, err = driver.ModuleLoadData(cubin)
			if err != nil {
				return err
			}
			defer mod.Close()
			fn, err := mod.Function(kernelName)
			if err != nil {
				return err
			}
			ptr := outBuf.Ptr()
			n := nElems
			if err := fn.LaunchKernel(
				driver.Dims(gridX, 1, 1),
				driver.Dims(blockX, 1, 1),
				0, 0,
				[]unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&n)},
			); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		}); err != nil {
			t.Fatalf("runKernel(%s): %v", kernelName, err)
		}
		got := make([]uint32, threads)
		if err := outBuf.CopyToHost(got); err != nil {
			t.Fatalf("CopyToHost(outBuf): %v", err)
		}
		return got
	}

	resetRing := func() {
		t.Helper()
		zeros := make([]byte, hdrSize+ringCap*recSize)
		binary.LittleEndian.PutUint64(zeros[16:24], ringCap)
		if err := ringBuf.CopyFromHost(zeros); err != nil {
			t.Fatalf("resetRing: %v", err)
		}
	}

	readRing := func() (writeIdx uint64, host []byte) {
		t.Helper()
		host = make([]byte, hdrSize+ringCap*recSize)
		if err := ringBuf.CopyToHost(host); err != nil {
			t.Fatalf("readRing: %v", err)
		}
		writeIdx = binary.LittleEndian.Uint64(host[8:16])
		return writeIdx, host
	}

	for _, kernelName := range []string{"add_one", "add_early_exit"} {
		t.Run(kernelName, func(t *testing.T) {
			origOut := runKernel(origCubin, kernelName)

			// 1. Mode=off: bit-identical output, 0 ring entries.
			resetRing()
			patchedOff, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, kernelName, cudasass.PatchConfig{
				RingPtr: uint64(ringBuf.Ptr()),
				Mode:    cudasass.FlightModeOff,
				Mask:    1,
			})
			if err != nil {
				t.Fatalf("PatchCubinEntryExitWithConfig(off): %v", err)
			}
			offOut := runKernel(patchedOff, kernelName)
			if !slices.Equal(offOut, origOut) {
				t.Fatalf("%s Mode=off output mismatch:\ngot:  %v\nwant: %v", kernelName, offOut, origOut)
			}
			writeIdx, _ := readRing()
			if writeIdx != 0 {
				t.Fatalf("%s Mode=off ring writeIdx = %d, want 0", kernelName, writeIdx)
			}

			// 2. Mode=entry_exit: bit-identical output, 2 * threads (entry + exit per thread) records.
			resetRing()
			patchedOn, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, kernelName, cudasass.PatchConfig{
				RingPtr: uint64(ringBuf.Ptr()),
				Mode:    cudasass.FlightModeEntryExit,
				Mask:    1,
			})
			if err != nil {
				t.Fatalf("PatchCubinEntryExitWithConfig(entry_exit): %v", err)
			}
			onOut := runKernel(patchedOn, kernelName)
			if !slices.Equal(onOut, origOut) {
				t.Fatalf("%s Mode=entry_exit output mismatch:\ngot:  %v\nwant: %v", kernelName, onOut, origOut)
			}
			writeIdx, ringBytes := readRing()
			wantEntries := uint64(2 * threads)
			if writeIdx != wantEntries {
				t.Fatalf("%s Mode=entry_exit ring writeIdx = %d, want %d (entry+exit per thread)", kernelName, writeIdx, wantEntries)
			}
			var entryCount, exitCount, nonZeroClock int
			for i := uint64(0); i < writeIdx; i++ {
				rec := ringBytes[hdrSize+i*recSize : hdrSize+(i+1)*recSize]
				clk := binary.LittleEndian.Uint64(rec[0:8])
				flags := binary.LittleEndian.Uint32(rec[12:16])
				ctaid := binary.LittleEndian.Uint32(rec[20:24])
				if clk != 0 {
					nonZeroClock++
				}
				if ctaid >= gridX {
					t.Errorf("%s record[%d] ctaid = %d >= gridX %d", kernelName, i, ctaid, gridX)
				}
				switch flags {
				case 0:
					entryCount++
				case 1:
					exitCount++
				default:
					t.Errorf("%s record[%d] unexpected flags = %d", kernelName, i, flags)
				}
			}
			if entryCount != threads || exitCount != threads {
				t.Errorf("%s counts: entry=%d exit=%d, want %d each", kernelName, entryCount, exitCount, threads)
			}
			if nonZeroClock == 0 {
				t.Errorf("%s all recorded clocks were 0", kernelName)
			}
			t.Logf("%s: bit-identical=%d elems, mode=off entries=0, mode=entry_exit entries=%d (entry=%d, exit=%d, nonzero_clock=%d)",
				kernelName, len(origOut), writeIdx, entryCount, exitCount, nonZeroClock)
		})
	}
}
