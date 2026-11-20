package hostemu

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func checkHazards(t *testing.T, src string, launch Launch, args ...Arg) *HazardReport {
	t.Helper()
	rep, err := CheckHazards(testdeadline.Context(t), src, launch, args...)
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CheckHazards: %v", err)
	}
	return rep
}

func TestHazardSharedRace(t *testing.T) {
	tests := []struct {
		name     string
		src      string
		block    int
		wantRace bool
	}{
		{
			name: "warp 0 writes smem[0] and warp 1 reads without syncthreads",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[64];
    if (threadIdx.x == 0) {
        smem[0] = 42.0f;
    }
    if (threadIdx.x == 32) {
        out[0] = smem[0];
    }
}`,
			block:    64,
			wantRace: true,
		},
		{
			name: "warp 0 writes smem[0] and warp 1 reads with syncthreads",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[64];
    if (threadIdx.x == 0) {
        smem[0] = 42.0f;
    }
    __syncthreads();
    if (threadIdx.x == 32) {
        out[0] = smem[0];
    }
}`,
			block:    64,
			wantRace: false,
		},
		{
			name: "explicit eg_emu_smem_write and eg_emu_smem_read without barrier",
			src: `
__global__ void k(uint32_t* out) {
    uint32_t* smem = (uint32_t*)eg_emu_dynamic_smem();
    if (threadIdx.x == 0) {
        eg_emu_smem_write(&smem[0], sizeof(uint32_t));
        smem[0] = 99u;
    }
    if (threadIdx.x == 32) {
        eg_emu_smem_read(&smem[0], sizeof(uint32_t));
        out[0] = smem[0];
    }
}`,
			block:    64,
			wantRace: true,
		},
		{
			name: "explicit eg_emu_smem_write and eg_emu_smem_read synchronized by bar_sync",
			src: `
__global__ void k(uint32_t* out) {
    uint32_t* smem = (uint32_t*)eg_emu_dynamic_smem();
    if (threadIdx.x == 0) {
        eg_emu_smem_write(&smem[0], sizeof(uint32_t));
        smem[0] = 99u;
    }
    eg_emu_bar_sync(1, 64);
    if (threadIdx.x == 32) {
        eg_emu_smem_read(&smem[0], sizeof(uint32_t));
        out[0] = smem[0];
    }
}`,
			block:    64,
			wantRace: false,
		},
		{
			name: "same warp write and read without CTA barrier",
			src: `
__global__ void k(float* out) {
    __shared__ float smem[32];
    if (threadIdx.x == 0) {
        smem[0] = 7.0f;
    }
    __syncwarp();
    if (threadIdx.x == 1) {
        out[0] = smem[0];
    }
}`,
			block:    32,
			wantRace: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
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

// TestHazardAtomics checks atomics on shared memory against one another
// and against plain accesses. Two atomics never race, but an atomic that
// does not race with another must not hide it from a third thread. Warps
// 1 and 2 synchronize on named barrier 1 without warp 0; an untracked
// host atomic (step) orders the accesses in real time only.
func TestHazardAtomics(t *testing.T) {
	const pre = `
static std::atomic<int> step{0};
#define AFTER(n) do { while (step.load() < (n)) std::this_thread::yield(); } while (0)
`
	tests := []struct {
		name string
		body string
		want string // the conflict; empty for no race
		peer int
	}{
		{
			name: "two atomicAdds, then a read ordered after the second only",
			body: `
    if (t == 0) { atomicAdd(&u[3], 1u); step.store(1); }
    if (t == 32) { AFTER(1); atomicAdd(&u[3], 1u); }
    if (t / 32 == 1) eg_emu_bar_sync(1, 64);
    if (t / 32 == 2) { eg_emu_bar_sync(1, 64); if (t == 64) out[0] = u[3]; }`,
			want: "read-after-write",
			peer: 0,
		},
		{
			name: "two atomicAdds, then a read ordered after both",
			body: `
    if (t == 0) { atomicAdd(&u[3], 1u); step.store(1); }
    if (t == 32) { AFTER(1); atomicAdd(&u[3], 1u); }
    __syncthreads();
    if (t == 64) out[0] = u[3];`,
		},
		{
			name: "two failed atomicCASes, then a write ordered after the second only",
			body: `
    if (t == 0) { atomicCAS(&u[3], 7u, 1u); step.store(1); }
    if (t == 32) { AFTER(1); atomicCAS(&u[3], 7u, 1u); }
    if (t / 32 == 1) eg_emu_bar_sync(1, 64);
    if (t / 32 == 2) { eg_emu_bar_sync(1, 64); if (t == 64) u[3] = 2u; }`,
			want: "write-after-read",
			peer: 0,
		},
		{
			name: "atomics of different sizes overlapping",
			body: `
    if (t == 0) { atomicAdd(&u[3], 1u); step.store(1); }
    if (t == 32) { AFTER(1); atomicAdd((unsigned long long*)&u[2], 1ull); }`,
			want: "write-after-write",
			peer: 0,
		},
		{
			name: "atomics of one size at one address",
			body: `
    if (t == 0) { atomicAdd(&u[3], 1u); step.store(1); }
    if (t == 32) { AFTER(1); atomicExch(&u[3], 5u); }`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			src := pre + `
__global__ void k(unsigned* out) {
    unsigned* u = (unsigned*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    if (t == 1) for (int i = 0; i < 8; i++) u[i] = 0;
    __syncthreads();` + tt.body + `
}`
			for _, no := range []bool{false, true} {
				rep := checkHazards(t, src, Launch{Grid: Dim3{X: 1}, Block: Dim3{X: 96}, SharedBytes: 1024, NoRawPointers: no},
					ZeroBufferArg("out", "unsigned", 4))
				races := rep.Races()
				if len(rep.Hazards) != len(races) {
					t.Fatalf("NoRawPointers %v: hazards %+v", no, rep.Hazards)
				}
				if tt.want == "" {
					if len(races) != 0 {
						t.Errorf("NoRawPointers %v: races %+v, want none", no, races)
					}
					continue
				}
				if len(races) == 0 || races[0].Conflict != tt.want || races[0].Peer != tt.peer {
					t.Errorf("NoRawPointers %v: races %+v, want %s with thread %d", no, races, tt.want, tt.peer)
				}
			}
		})
	}
}

// TestHazardFenceFlagFalsePositive pins a known false positive. Thread 0
// writes data, fences, and sets a flag with an atomic; thread 32 spins on
// the flag with atomics, fences, and reads the data. Under the PTX memory
// model the two fences synchronize, so the handoff is correct, but
// CheckHazards does not model __threadfence and reports the read as a
// race. When fences are modelled this test should fail and be inverted.
func TestHazardFenceFlagFalsePositive(t *testing.T) {
	const src = `
__global__ void k(float* out) {
    float* s = (float*)eg_emu_dynamic_smem();
    unsigned* flag = (unsigned*)eg_emu_dynamic_smem() + 8;
    if (threadIdx.x == 0) {
        s[3] = 1.0f;
        __threadfence();
        atomicExch(flag, 1u);
    }
    if (threadIdx.x == 32) {
        while (atomicAdd(flag, 0u) == 0) std::this_thread::yield();
        __threadfence();
        out[0] = s[3];
    }
}`
	for _, no := range []bool{false, true} {
		rep := checkHazards(t, src, Launch{Grid: Dim3{X: 1}, Block: Dim3{X: 64}, SharedBytes: 1024, NoRawPointers: no},
			ZeroBufferArg("out", "float", 4))
		races := rep.Races()
		if len(races) != 1 || len(rep.Hazards) != 1 {
			t.Fatalf("NoRawPointers %v: hazards %+v, want the one known false positive", no, rep.Hazards)
		}
		if r := races[0]; r.Conflict != "read-after-write" || r.Offset != 12 || r.Thread != 32 || r.Peer != 0 {
			t.Errorf("NoRawPointers %v: race %+v, want read-after-write at offset 12, thread 32 after thread 0", no, r)
		}
	}
}

func TestHazardDSMEMBeforeWait(t *testing.T) {
	tests := []struct {
		name      string
		src       string
		wantDSMEM bool
	}{
		{
			name: "map_shared_rank to peer CTA before cluster_wait",
			src: `
__global__ void k(int* out) {
    EG_EMU_SHARED(int, smem, [32]);
    if (threadIdx.x == 0) {
        smem[0] = 100 + blockIdx.x;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int* peer = eg_emu_map_shared_rank(smem, 1);
        out[0] = peer[0];
    }
}`,
			wantDSMEM: true,
		},
		{
			name: "cluster_arrive and cluster_wait before map_shared_rank",
			src: `
__global__ void k(int* out) {
    EG_EMU_SHARED(int, smem, [32]);
    if (threadIdx.x == 0) {
        smem[0] = 100 + blockIdx.x;
    }
    eg_emu_cluster_arrive();
    eg_emu_cluster_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int* peer = eg_emu_map_shared_rank(smem, 1);
        out[0] = peer[0];
    }
}`,
			wantDSMEM: false,
		},
		{
			name: "peer CTA exits early before DSMEM access",
			src: `
__global__ void k(int* out) {
    EG_EMU_SHARED(int, smem, [32]);
    if (blockIdx.x == 1) {
        return;
    }
    eg_emu_cluster_arrive();
    eg_emu_cluster_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int* peer = eg_emu_map_shared_rank(smem, 1);
        out[0] = peer[0];
    }
}`,
			wantDSMEM: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := checkHazards(t, tt.src, Launch{
				Grid:        Dim3{X: 2},
				Block:       Dim3{X: 32},
				Cluster:     2,
				SharedBytes: 1024,
			})
			if got := rep.Has(HazardDSMEMBeforeWait); got != tt.wantDSMEM {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardDSMEMBeforeWait, got, tt.wantDSMEM, rep.Hazards)
			}
			if !tt.wantDSMEM && len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
		})
	}
}

func TestHazardWGMMADivergence(t *testing.T) {
	tests := []struct {
		name           string
		src            string
		wantDivergence bool
	}{
		{
			name: "half warpgroup calls eg_emu_wgmma_commit_group",
			src: `
__global__ void k() {
    if (threadIdx.x < 64) {
        eg_emu_wgmma_commit_group();
    }
}`,
			wantDivergence: true,
		},
		{
			name: "thread-dependent WGMMA loop bound across warps in warpgroup",
			src: `
__global__ void k(float* out) {
    float d[32] = {};
    uint64_t da = 0, db = 0;
    eg_emu_wgmma_fence();
    int trips = 1 + (threadIdx.x / 32);
    for (int step = 0; step < trips; ++step) {
        eg_emu_wgmma_m64n64k16_f16(d, da, db);
    }
    eg_emu_wgmma_commit_group();
    eg_emu_wgmma_wait_group(0);
    out[threadIdx.x] = d[0];
}`,
			wantDivergence: true,
		},
		{
			name: "uniform 128-thread warpgroup WGMMA loop",
			src: `
__global__ void k(float* out) {
    float d[32] = {};
    uint64_t da = 0, db = 0;
    eg_emu_wgmma_fence();
    for (int step = 0; step < 4; ++step) {
        eg_emu_wgmma_m64n64k16_f16(d, da, db);
    }
    eg_emu_wgmma_commit_group();
    eg_emu_wgmma_wait_group(0);
    out[threadIdx.x] = d[0];
}`,
			wantDivergence: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := checkHazards(t, tt.src, Launch{
				Grid:        Dim3{X: 1},
				Block:       Dim3{X: 128},
				SharedBytes: 16384,
			})
			if got := rep.Has(HazardWGMMADivergence); got != tt.wantDivergence {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardWGMMADivergence, got, tt.wantDivergence, rep.Hazards)
			}
			if tt.wantDivergence {
				for _, h := range rep.Hazards {
					if h.Kind == HazardWGMMADivergence && !strings.Contains(h.Detail, "C7519") {
						t.Errorf("expected C7519 in divergence detail, got %q", h.Detail)
					}
				}
			} else if len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
		})
	}
}

func TestHazardNamedBarrierCount(t *testing.T) {
	tests := []struct {
		name         string
		src          string
		block        int
		wantMismatch bool
	}{
		{
			name: "only 32 threads arrive at eg_emu_bar_sync(1, 64)",
			src: `
__global__ void k() {
    if (threadIdx.x < 32) {
        eg_emu_bar_sync(1, 64);
    }
}`,
			block:        64,
			wantMismatch: true,
		},
		{
			name: "non-multiple of 32 count at eg_emu_bar_sync",
			src: `
__global__ void k() {
    eg_emu_bar_sync(1, 48);
}`,
			block:        64,
			wantMismatch: true,
		},
		{
			name: "partial named barrier hits syncthreads",
			src: `
__global__ void k() {
    if (threadIdx.x < 32) {
        eg_emu_bar_sync(2, 64);
    } else {
        __syncthreads();
    }
}`,
			block:        64,
			wantMismatch: true,
		},
		{
			name: "matching 64 threads arrive at eg_emu_bar_sync(1, 64)",
			src: `
__global__ void k() {
    if (threadIdx.x < 64) {
        eg_emu_bar_sync(1, 64);
    }
}`,
			block:        64,
			wantMismatch: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := checkHazards(t, tt.src, Launch{
				Grid:  Dim3{X: 1},
				Block: Dim3{X: tt.block},
			})
			if got := rep.Has(HazardNamedBarrierCount); got != tt.wantMismatch {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardNamedBarrierCount, got, tt.wantMismatch, rep.Hazards)
			}
			if !tt.wantMismatch && len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
		})
	}
}
