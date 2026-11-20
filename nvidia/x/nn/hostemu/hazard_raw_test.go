package hostemu

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// requireClang skips a test of raw-pointer checking when the compiler is
// not clang.
func requireClang(t *testing.T) {
	t.Helper()
	cxx, err := Compiler()
	if err != nil {
		t.Skip(err)
	}
	if fam, _ := CompilerFamily(cxx); fam != "clang" {
		t.Skipf("raw-pointer checking needs clang; %s is not", cxx)
	}
}

// TestHazardRawPointers plants races that reach shared memory only
// through raw pointers, which the source rewriting cannot see, each next
// to a race-free twin. Each racy case is missed with NoRawPointers
// and caught with it. An untracked host atomic (flag) orders the two
// accesses in real time but is no GPU synchronization.
func TestHazardRawPointers(t *testing.T) {
	requireClang(t)
	const store = `
__device__ __attribute__((noinline)) void put(float* p, float v) { *p = v; }
__device__ __attribute__((noinline)) float get(const float* p) { return *p; }
`
	tests := []struct {
		name     string
		src      string
		wantRace bool
	}{
		{
			name: "device function writes a static array, no barrier",
			src: store + `
__global__ void k(float* out) {
    __shared__ float smem[64];
    static std::atomic<int> flag{0};
    if (threadIdx.x == 0) { put(&smem[3], 1.0f); flag.store(1); }
    if (threadIdx.x == 32) {
        while (flag.load() == 0) std::this_thread::yield();
        out[0] = get(&smem[3]);
    }
}`,
			wantRace: true,
		},
		{
			name: "device function writes a static array, barrier",
			src: store + `
__global__ void k(float* out) {
    __shared__ float smem[64];
    if (threadIdx.x == 0) put(&smem[3], 1.0f);
    __syncthreads();
    if (threadIdx.x == 32) out[0] = get(&smem[3]);
}`,
			wantRace: false,
		},
		{
			name: "uncast dynamic shared memory, no barrier",
			src: `
__global__ void k(float* out) {
    unsigned char* const smem = eg_emu_dynamic_smem();
    float* const f = reinterpret_cast<float*>(smem + 64);
    static std::atomic<int> flag{0};
    if (threadIdx.x == 0) { f[1] = 2.0f; flag.store(1); }
    if (threadIdx.x == 32) {
        while (flag.load() == 0) std::this_thread::yield();
        out[0] = f[1];
    }
}`,
			wantRace: true,
		},
		{
			name: "memcpy into dynamic shared memory, no barrier",
			src: `
__global__ void k(float* out) {
    unsigned char* const smem = eg_emu_dynamic_smem();
    static std::atomic<int> flag{0};
    if (threadIdx.x == 0) { std::memcpy(smem + 128, out + 4, 16); flag.store(1); }
    if (threadIdx.x == 32) {
        while (flag.load() == 0) std::this_thread::yield();
        out[0] = reinterpret_cast<float*>(smem + 128)[2];
    }
}`,
			wantRace: true,
		},
		{
			name: "uncast dynamic shared memory, distinct words",
			src: `
__global__ void k(float* out) {
    float* const f = reinterpret_cast<float*>(eg_emu_dynamic_smem() + 64);
    f[threadIdx.x] = (float)threadIdx.x;
    out[threadIdx.x] = f[threadIdx.x];
}`,
			wantRace: false,
		},
	}
	// A device function defined in the kernel's own header, outside the
	// emulator's directory, is checked too.
	inc := t.TempDir()
	if err := os.WriteFile(filepath.Join(inc, "helpers.h"), []byte("#pragma once\n"+store), 0o644); err != nil {
		t.Fatal(err)
	}
	tests = append(tests, struct {
		name     string
		src      string
		wantRace bool
	}{
		name: "device function from a user header, no barrier",
		src: `#include "helpers.h"
__global__ void k(float* out) {
    __shared__ float smem[64];
    static std::atomic<int> flag{0};
    if (threadIdx.x == 0) { put(&smem[3], 1.0f); flag.store(1); }
    if (threadIdx.x == 32) {
        while (flag.load() == 0) std::this_thread::yield();
        out[0] = smem[3];
    }
}`,
		wantRace: true,
	})
	for _, tt := range tests {
		for _, raw := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/raw=%v", tt.name, raw), func(t *testing.T) {
				t.Parallel()
				rep := checkHazards(t, tt.src, Launch{
					Grid:          Dim3{X: 1},
					Block:         Dim3{X: 64},
					SharedBytes:   1024,
					Flags:         []string{"-I", inc},
					NoRawPointers: !raw,
				}, ZeroBufferArg("out", "float", 256))
				if rep.Coverage.RawPointers != raw {
					t.Fatalf("Coverage.RawPointers = %v, want %v", rep.Coverage.RawPointers, raw)
				}
				want := tt.wantRace && raw
				if got := rep.Has(HazardSharedRace); got != want {
					t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardSharedRace, got, want, rep.Hazards)
				}
				if !want && len(rep.Hazards) != 0 {
					t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
				}
				if raw && rep.Coverage.SharedReadBytes == 0 {
					t.Errorf("no shared reads tracked: %+v", rep.Coverage)
				}
			})
		}
	}
}

// TestHazardRawPointersEmulatorExcluded checks that the emulator's own
// accesses to shared memory, which raw-pointer checking would otherwise see
// as the kernel's, are not checked. The mbarriers here live in dynamic
// shared memory that the kernel reaches through a raw pointer, and the
// emulator writes the barrier words on every arrive and reads them on
// every wait, from different threads, with no barrier between; the copies
// write shared memory from the emulator's copy code. The kernel's own
// accesses are ordered, so any hazard is the emulator's.
func TestHazardRawPointersEmulatorExcluded(t *testing.T) {
	requireClang(t)
	const src = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    unsigned char* const smem = eg_emu_dynamic_smem();
    uint64_t* const bar = reinterpret_cast<uint64_t*>(smem);
    uint32_t* const s = reinterpret_cast<uint32_t*>(smem + 128);
    const int t = threadIdx.x;
    if (t == 0) {
        for (int i = 0; i < 4; ++i) eg_emu_mbar_init(&bar[i], 32);
        eg_emu_mbar_init(&bar[4], 1);
    }
    __syncthreads();
    for (int round = 0; round < 4; ++round) {
        if (t < 32) eg_emu_mbar_arrive(&bar[round]);
        else eg_emu_mbar_wait(&bar[round], 0);
    }
    eg_emu_cp_async(s + 4 * t, in + 4 * t, 16);
    eg_emu_cp_async_commit();
    eg_emu_cp_async_wait(0);
    out[t] = s[4 * t];
    if (t == 0) {
        eg_emu_mbar_arrive_expect_tx(&bar[4], 128);
        eg_emu_cp_async_bulk(s + 256, in, 128, &bar[4]);
        eg_emu_mbar_wait(&bar[4], 0);
        out[64] = s[256];
    }
}`
	rep := checkHazards(t, src, Launch{
		Grid:        Dim3{X: 1},
		Block:       Dim3{X: 64},
		SharedBytes: 4096,
	}, BufferArg("in", "uint32_t", make([]byte, 4*4*64)), ZeroBufferArg("out", "uint32_t", 4*128))
	if len(rep.Hazards) != 0 {
		t.Fatalf("got hazards: %+v", rep.Hazards)
	}
	c := rep.Coverage
	if c.SharedReadBytes == 0 || c.CopyWriteBytes == 0 || c.Syncs["mbarrier.wait"] == 0 {
		t.Fatalf("the kernel's reads, the copies or the waits were not tracked: %+v", c)
	}
}

// TestHazardRawPointersVerdicts checks that raw-pointer checking keeps the
// verdict of every asynchronous copy case, whose shared memory the kernels
// reach through raw pointers from eg_emu_dynamic_smem: the cases that race
// without it still race, and the rest stay clean.
func TestHazardRawPointersVerdicts(t *testing.T) {
	requireClang(t)
	tests := []struct {
		name string
		src  string
		mut  int
		want bool
	}{
		{"cp.async waited", cpAsyncSrc, 0, false},
		{"cp.async read before wait_group", cpAsyncSrc, 1, true},
		{"cp.async neighbour stage without barrier", cpAsyncSrc, 4, true},
		{"cp.async neighbour stage after barrier", cpAsyncSrc, 5, false},
		{"bulk copy waited", bulkSrc, 0, false},
		{"bulk copy not waited", bulkSrc, 1, true},
		{"bulk copies within the expected tx count", bulkTxSrc, 0, false},
		{"bulk copies beyond the expected tx count", bulkTxSrc, 1, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			rep, err := CheckHazards(testdeadline.Context(t), tt.src, Launch{
				Kernel:      "k",
				Grid:        Dim3{X: 1},
				Block:       Dim3{X: 64},
				SharedBytes: 2048,
				Flags:       []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
			}, BufferArg("in", "uint32_t", make([]byte, 4*4*2*64)), ZeroBufferArg("out", "uint32_t", 4*64))
			if errors.Is(err, ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil && (rep == nil || !tt.want) {
				t.Fatalf("CheckHazards: %v", err)
			}
			if got := rep.Has(HazardSharedRace); got != tt.want {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardSharedRace, got, tt.want, rep.Hazards)
			}
			if !tt.want {
				for _, h := range rep.Hazards {
					t.Errorf("unexpected hazard: %+v", h)
				}
			}
		})
	}
}

// TestHazardRawPointersMode checks that a report says which mode ran:
// raw-pointer checking under clang unless NoRawPointers is set, and the
// rewritten arrays alone otherwise, so a clean report from another
// compiler is not read as checking more than it did.
func TestHazardRawPointersMode(t *testing.T) {
	cxx, err := Compiler()
	if err != nil {
		t.Skip(err)
	}
	fam, err := CompilerFamily(cxx)
	if err != nil {
		t.Fatal(err)
	}
	for _, no := range []bool{false, true} {
		rep := checkHazards(t, "__global__ void k() {}", Launch{NoRawPointers: no})
		if want := fam == "clang" && !no; rep.Coverage.RawPointers != want {
			t.Errorf("%s, NoRawPointers %v: Coverage.RawPointers = %v, want %v", fam, no, rep.Coverage.RawPointers, want)
		}
	}
}
