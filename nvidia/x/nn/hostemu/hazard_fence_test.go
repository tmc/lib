package hostemu

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// fenceSrc wraps a kernel body for TestHazardFences: s is shared data, f
// shared flags and F a 64-bit shared flag after them, all zeroed before
// the body, and g global flags.
// SPIN(c) waits in real time for c; AFTER(n) waits for an untracked host
// step, which orders nothing for the checker.
const fenceSrc = `
static std::atomic<int> step{0};
#define SPIN(c) do { while (!(c)) std::this_thread::yield(); } while (0)
#define AFTER(n) SPIN(step.load() >= (n))
__global__ void k(float* out, unsigned* g) {
    float* s = (float*)eg_emu_dynamic_smem();
    unsigned* f = (unsigned*)eg_emu_dynamic_smem() + 64;
    unsigned long long* F = (unsigned long long*)eg_emu_dynamic_smem() + 64;
    const int t = threadIdx.x;
    if (t == 1) { for (int i = 0; i < 8; i++) f[i] = 0; F[0] = 0; }
    __syncthreads();
    BODY
}`

// TestHazardFences checks the fence model: a fence before an atomic
// write and a fence after an atomic read that observes it synchronize,
// if both fences' scopes include both threads, and nothing else does.
// Every case runs in both CheckHazards modes; want is the race between
// threads 0 (or rank 1's thread 0) and the reader of s[3].
func TestHazardFences(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		cluster bool
		race    bool
		rawOnly bool // the race needs raw-pointer checking to see a plain write through a cast pointer or to global memory
	}{
		{
			name: "shared flag, __threadfence on both sides",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&f[0], 1u); }
    if (t == 32) { SPIN(atomicAdd(&f[0], 0u) != 0); __threadfence(); out[0] = s[3]; }`,
		},
		{
			name: "global flag, __threadfence on both sides",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&g[0], 1u); }
    if (t == 32) { SPIN(atomicAdd(&g[0], 0u) != 0); __threadfence(); out[0] = s[3]; }`,
		},
		{
			name: "__threadfence_block on both sides",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence_block(); atomicExch(&f[0], 1u); }
    if (t == 32) { SPIN(atomicAdd(&f[0], 0u) != 0); __threadfence_block(); out[0] = s[3]; }`,
		},
		{
			name: "consumer spins with a failed atomicCAS",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&f[0], 1u); }
    if (t == 32) { SPIN(atomicCAS(&f[0], 7u, 7u) != 0); __threadfence(); out[0] = s[3]; }`,
		},
		{
			name: "two producers' atomicAdds, one consumer",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicAdd(&f[0], 1u); }
    if (t == 32) { s[4] = 1.0f; __threadfence(); atomicAdd(&f[0], 1u); }
    if (t == 64) { SPIN(atomicAdd(&f[0], 0u) == 2); __threadfence(); out[0] = s[3] + s[4]; }`,
		},
		{
			name: "no producer fence",
			body: `
    if (t == 0) { s[3] = 1.0f; atomicExch(&f[0], 1u); }
    if (t == 32) { SPIN(atomicAdd(&f[0], 0u) != 0); __threadfence(); out[0] = s[3]; }`,
			race: true,
		},
		{
			name: "no consumer fence",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&f[0], 1u); }
    if (t == 32) { SPIN(atomicAdd(&f[0], 0u) != 0); out[0] = s[3]; }`,
			race: true,
		},
		{
			name: "producer fence after the flag",
			body: `
    if (t == 0) { s[3] = 1.0f; atomicExch(&f[0], 1u); __threadfence(); }
    if (t == 32) { SPIN(atomicAdd(&f[0], 0u) != 0); __threadfence(); out[0] = s[3]; }`,
			race: true,
		},
		{
			name: "consumer fence before the spin",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&f[0], 1u); }
    if (t == 32) { __threadfence(); SPIN(atomicAdd(&f[0], 0u) != 0); out[0] = s[3]; }`,
			race: true,
		},
		{
			name: "consumer acquires another thread's flag",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&f[0], 1u); }
    if (t == 64) { __threadfence(); atomicExch(&f[1], 1u); }
    if (t == 32) { SPIN(atomicAdd(&f[1], 0u) != 0); __threadfence(); out[0] = s[3]; }`,
			race: true,
		},
		{
			name: "fences that do not observe each other",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); step.store(1); }
    if (t == 32) { AFTER(1); __threadfence(); out[0] = s[3]; }`,
			race: true,
		},
		{
			// A partial plain write to the 64-bit flag ends its chain:
			// thread 64 observes thread 32's value, which releases nothing.
			name: "plain write over part of the flag",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(F, 1ull); step.store(1); }
    if (t == 32) { AFTER(1); ((unsigned*)F)[0] = 2u; step.store(2); }
    if (t == 64) { AFTER(2); SPIN(atomicAdd(F, 0ull) != 0); __threadfence(); out[0] = s[3]; }`,
			race:    true,
			rawOnly: true,
		},
		{
			// Thread 32's acquire orders its plain reset after thread 0's
			// flag, so the reset races nothing; thread 96 then sets the flag
			// with no fence, and thread 64 observes only that. Thread 64
			// first touches the flag after step 2: an earlier poll could
			// observe thread 0's write, which the fence would rightly join.
			name: "race-free plain reset of a global flag",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&g[0], 1u); }
    if (t == 32) { SPIN(atomicAdd(&g[0], 0u) == 1); __threadfence(); g[0] = 0; step.store(1); }
    if (t == 96) { AFTER(1); atomicExch(&g[0], 2u); step.store(2); }
    if (t == 64) { AFTER(2); SPIN(atomicAdd(&g[0], 0u) == 2); __threadfence(); out[0] = s[3]; }`,
			race:    true,
			rawOnly: true,
		},
		{
			name: "__threadfence across a cluster through DSMEM",
			body: `
    const int rank = blockIdx.x % 2;
    eg_emu_cluster_sync();
    if (rank == 1 && t == 0) {
        eg_emu_map_shared_rank(s, 0)[3] = 1.0f;
        __threadfence();
        atomicExch(eg_emu_map_shared_rank(f, 0), 1u);
    }
    if (rank == 0 && t == 0) { SPIN(atomicAdd(&f[0], 0u) != 0); __threadfence(); out[0] = s[3]; }
    eg_emu_cluster_sync();`,
			cluster: true,
		},
		{
			name: "__threadfence_block across a cluster through DSMEM",
			body: `
    const int rank = blockIdx.x % 2;
    eg_emu_cluster_sync();
    if (rank == 1 && t == 0) {
        eg_emu_map_shared_rank(s, 0)[3] = 1.0f;
        __threadfence_block();
        atomicExch(eg_emu_map_shared_rank(f, 0), 1u);
    }
    if (rank == 0 && t == 0) { SPIN(atomicAdd(&f[0], 0u) != 0); __threadfence(); out[0] = s[3]; }
    eg_emu_cluster_sync();`,
			cluster: true,
			race:    true,
		},
		{
			name: "__threadfence after a .relaxed mbarrier wait",
			body: `
    uint64_t* bar = (uint64_t*)g;
    __shared__ uint64_t mbar[1];
    if (t == 0) eg_emu_mbar_init(&mbar[0], 1);
    __syncthreads();
    if (t == 0) { s[3] = 1.0f; __threadfence_block(); eg_emu_mbar_arrive_sem(&mbar[0], 1, EG_EMU_RELAXED); }
    if (t == 32) { eg_emu_mbar_wait_sem(&mbar[0], 0, EG_EMU_RELAXED); __threadfence_block(); out[0] = s[3]; }
    (void)bar;`,
		},
	}
	for _, tt := range tests {
		for _, no := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/NoRawPointers=%v", tt.name, no), func(t *testing.T) {
				t.Parallel()
				launch := Launch{Grid: Dim3{X: 1}, Block: Dim3{X: 128}, SharedBytes: 1024, NoRawPointers: no}
				if tt.cluster {
					launch.Grid, launch.Cluster = Dim3{X: 2}, 2
				}
				src := strings.Replace(fenceSrc, "BODY", tt.body, 1)
				rep := checkHazards(t, src, launch, ZeroBufferArg("out", "float", 4), ZeroBufferArg("g", "unsigned", 64))
				want := tt.race && (!tt.rawOnly || rep.Coverage.RawPointers)
				var got bool
				for _, r := range rep.Races() {
					if r.Offset == 12 {
						got = true
					}
				}
				if got != want {
					t.Errorf("race on s[3] = %v, want %v; hazards %+v", got, want, rep.Hazards)
				}
				for _, h := range rep.Hazards {
					if h.Kind != HazardSharedRace {
						t.Errorf("hazard %+v", h)
					}
				}
			})
		}
	}
}

// TestHazardFenceFalsePositives pins the known false positives of the
// fence model: handoffs the PTX memory model orders that CheckHazards
// reports as a race on s[3]. When the model covers one, its case fails
// here and moves to TestHazardFences.
func TestHazardFenceFalsePositives(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{
			// A volatile load is strong (relaxed.sys) in PTX, but the
			// checker sees a plain read, which acquires nothing.
			name: "consumer spins with a volatile load",
			body: `
    if (t == 0) { s[3] = 1.0f; __threadfence(); atomicExch(&f[0], 1u); }
    if (t == 32) { SPIN(((volatile unsigned*)f)[0] != 0); __threadfence(); out[0] = s[3]; }`,
		},
	}
	for _, tt := range tests {
		for _, no := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/NoRawPointers=%v", tt.name, no), func(t *testing.T) {
				t.Parallel()
				src := strings.Replace(fenceSrc, "BODY", tt.body, 1)
				rep := checkHazards(t, src, Launch{Grid: Dim3{X: 1}, Block: Dim3{X: 128}, SharedBytes: 1024, NoRawPointers: no},
					ZeroBufferArg("out", "float", 4), ZeroBufferArg("g", "unsigned", 64))
				var got bool
				for _, r := range rep.Races() {
					if r.Offset == 12 && r.Thread == 32 && r.Peer == 0 {
						got = true
					}
				}
				if !got {
					t.Errorf("no race on s[3] between threads 32 and 0, want the known false positive; hazards %+v", rep.Hazards)
				}
			})
		}
	}
}

// TestHazardNestedAtomics checks that an atomic function whose operands
// call atomic functions runs: the checker evaluates operands before it
// orders the call, so it must not hold its lock while they run. Each
// case has a deadline, as a regression hangs.
func TestHazardNestedAtomics(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{"atomicAdd of an atomicAdd", `atomicAdd(&f[0], atomicAdd(&f[1], 1u));`},
		{"atomicExch of an atomicMax", `atomicExch(&f[0], atomicMax(&f[1], 3u));`},
		{"atomicOr of an atomicAnd of an atomicMin", `atomicOr(&f[0], atomicAnd(&f[1], atomicMin(&f[2], 5u)));`},
		{"atomicCAS with atomic operands", `atomicCAS(&f[0], atomicAdd(&f[1], 0u), atomicExch(&f[2], 1u));`},
		{"atomicAdd of an atomicCAS", `atomicAdd(&f[0], atomicCAS(&f[1], 0u, 1u));`},
		{"atomicAdd on a global word of an atomicAdd", `atomicAdd(&g[0], atomicAdd(&g[1], 1u));`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithTimeout(testdeadline.Context(t), time.Minute)
			defer cancel()
			src := strings.Replace(fenceSrc, "BODY", "if (t == 0) { "+tt.body+" }", 1)
			rep, err := CheckHazards(ctx, src, Launch{Grid: Dim3{X: 1}, Block: Dim3{X: 128}, SharedBytes: 1024},
				ZeroBufferArg("out", "float", 4), ZeroBufferArg("g", "unsigned", 64))
			if errors.Is(err, ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatalf("CheckHazards: %v", err)
			}
			if len(rep.Hazards) != 0 {
				t.Errorf("hazards %+v", rep.Hazards)
			}
		})
	}
}
