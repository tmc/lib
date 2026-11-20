package hostemu

import "testing"

// TestHazardHappensBefore plants races that only a per-thread
// happens-before order catches, each next to a race-free twin. An
// untracked host atomic (flag) orders the two accesses in real time, so
// the racy pair always executes in the same order, but it is not a GPU
// synchronization and gives no happens-before edge.
func TestHazardHappensBefore(t *testing.T) {
	tests := []struct {
		name     string
		src      string
		block    int
		wantRace bool
	}{
		{
			name: "named barriers of disjoint warp pairs do not order each other",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[64];
    static std::atomic<int> flag{0};
    const int tid = threadIdx.x;
    if (tid == 0) smem[0] = 1.0f;
    if (tid < 64) eg_emu_bar_sync(1, 64);
    else eg_emu_bar_sync(2, 64);
    if (tid == 0) flag.store(1);
    if (tid == 64) {
        while (flag.load() == 0) std::this_thread::yield();
        out[0] = smem[0];
    }
}`,
			block:    128,
			wantRace: true,
		},
		{
			name: "named barrier orders its own participants",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[64];
    const int tid = threadIdx.x;
    if (tid == 0) smem[0] = 1.0f;
    if (tid < 64) eg_emu_bar_sync(1, 64);
    else eg_emu_bar_sync(2, 64);
    if (tid == 32) out[0] = smem[0];
}`,
			block:    128,
			wantRace: false,
		},
		{
			// A satisfied wait returns only once every other thread of the
			// block is blocked or done, so thread 32's read happens before
			// thread 0's wait completes and thread 0's write after it.
			name: "one thread's mbarrier wait does not order other warps",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[64];
    __shared__ uint64_t bar;
    const int tid = threadIdx.x;
    if (tid == 0) eg_emu_mbar_init(&bar, 1);
    __syncthreads();
    if (tid == 32) out[0] = smem[0];
    if (tid == 64) eg_emu_mbar_arrive(&bar);
    if (tid == 0) {
        eg_emu_mbar_wait(&bar, 0);
        smem[0] = 1.0f;
    }
}`,
			block:    96,
			wantRace: true,
		},
		{
			name: "mbarrier wait orders the waiter after every arriver",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[64];
    __shared__ uint64_t bar;
    const int tid = threadIdx.x;
    if (tid == 0) eg_emu_mbar_init(&bar, 2);
    __syncthreads();
    if (tid == 32) {
        out[0] = smem[0];
        eg_emu_mbar_arrive(&bar);
    }
    if (tid == 64) eg_emu_mbar_arrive(&bar);
    if (tid == 0) {
        eg_emu_mbar_wait(&bar, 0);
        smem[0] = 1.0f;
    }
}`,
			block:    96,
			wantRace: false,
		},
		{
			name: "lanes of one warp race without __syncwarp",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[32];
    static std::atomic<int> flag{0};
    if (threadIdx.x == 0) {
        smem[0] = 7.0f;
        flag.store(1);
    }
    if (threadIdx.x == 1) {
        while (flag.load() == 0) std::this_thread::yield();
        out[0] = smem[0];
    }
}`,
			block:    32,
			wantRace: true,
		},
		{
			name: "__syncwarp orders lanes of one warp",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[32];
    if (threadIdx.x == 0) smem[0] = 7.0f;
    __syncwarp();
    if (threadIdx.x == 1) out[0] = smem[0];
}`,
			block:    32,
			wantRace: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			rep := checkHazards(t, tt.src, Launch{
				Grid:        Dim3{X: 1},
				Block:       Dim3{X: tt.block},
				SharedBytes: 1024,
			})
			if got := rep.Has(HazardSharedRace); got != tt.wantRace {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardSharedRace, got, tt.wantRace, rep.Hazards)
			}
			if !tt.wantRace && len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
		})
	}
}
