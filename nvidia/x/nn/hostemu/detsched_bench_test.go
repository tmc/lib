package hostemu

import (
	"context"
	"testing"
)

const detSchedAtomicBenchSrc = `
__global__ void atomic_grid_bench(uint64_t* buf, int n_words, int rounds, int use_u64) {
    const unsigned fid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = gridDim.x * blockDim.x;
    for (int r = 0; r < rounds; ++r) {
        for (int w = static_cast<int>(fid); w < n_words; w += static_cast<int>(total)) {
            if (use_u64) {
                cuda::atomic_ref<uint64_t, cuda::thread_scope_device> a(buf[w]);
                if (r % 2 == 0) {
                    a.store(static_cast<uint64_t>(r + 1), cuda::memory_order_release);
                } else {
                    (void)a.load(cuda::memory_order_acquire);
                }
            } else {
                auto* p32 = reinterpret_cast<uint32_t*>(buf);
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device> a(p32[w]);
                if (r % 2 == 0) {
                    a.store(static_cast<uint32_t>(r + 1), cuda::memory_order_release);
                } else {
                    (void)a.load(cuda::memory_order_acquire);
                }
            }
        }
        cooperative_groups::this_grid().sync();
    }
}
`

// BenchmarkDetSchedLargeGridAtomics measures detsched.h launch latency on
// large-grid, atomic-heavy workloads with 32-bit and 64-bit release/acquire
// synchronization across 64–256 fibers and 4096 distinct atomic locations.
func BenchmarkDetSchedLargeGridAtomics(b *testing.B) {
	ctx := context.Background()
	w, err := CompileDetWorker(ctx, b.TempDir(), DetKernel{
		Source:     detSchedAtomicBenchSrc,
		KernelName: "atomic_grid_bench",
		Buffers:    []DetBufferSpec{{Name: "buf", CType: "uint64_t"}},
		Scalars: []DetScalarSpec{
			{Name: "n_words", CType: "int"},
			{Name: "rounds", CType: "int"},
			{Name: "use_u64", CType: "int"},
		},
	})
	if err != nil {
		b.Skipf("CompileDetWorker: %v", err)
	}
	b.Cleanup(func() { _ = w.Close() })

	cases := []struct {
		name   string
		gridX  int
		blockX int
		words  int
		rounds int
		useU64 uint64
	}{
		{name: "u32_64fibers_4096w", gridX: 16, blockX: 4, words: 4096, rounds: 4, useU64: 0},
		{name: "u32_256fibers_4096w", gridX: 64, blockX: 4, words: 4096, rounds: 4, useU64: 0},
		{name: "u64_256fibers_4096w", gridX: 64, blockX: 4, words: 4096, rounds: 4, useU64: 1},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			buf := make([]byte, tc.words*8)
			launch := DetLaunch{
				Grid:        Dim3{X: tc.gridX, Y: 1, Z: 1},
				Block:       Dim3{X: tc.blockX, Y: 1, Z: 1},
				SMCount:     tc.gridX,
				BlocksPerSM: 1,
				MaxSteps:    5_000_000,
				UseSeed:     true,
				Seed:        42,
				Scalars:     []uint64{uint64(tc.words), uint64(tc.rounds), tc.useU64},
				Buffers:     [][]byte{buf},
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				r, err := w.Run(ctx, launch)
				if err != nil {
					b.Fatalf("Run: %v", err)
				}
				if r.Status != DetOK {
					b.Fatalf("status = %v, want %v", r.Status, DetOK)
				}
				if len(r.Hazards) != 0 {
					b.Fatalf("unexpected hazards: %+v", r.Hazards)
				}
			}
		})
	}
}
