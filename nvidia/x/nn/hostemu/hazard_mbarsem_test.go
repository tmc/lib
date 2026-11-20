package hostemu

import (
	"fmt"
	"strings"
	"testing"
)

// mbarSemSrc has thread 64 write shared memory and arrive, and thread 32
// wait and read it, with the qualifiers ARRIVE and WAIT and an optional
// fence.acq_rel on either side.
const mbarSemSrc = `
__global__ void k(float* out) {
    __shared__ float smem[64];
    __shared__ uint64_t bar[1];
    const int tid = threadIdx.x;
    if (tid == 0) eg_emu_mbar_init(&bar[0], 1);
    __syncthreads();
    if (tid == 64) {
        smem[0] = 1.0f;
#if ARRIVE_FENCE
        eg_emu_fence_acq_rel(0);
#endif
        eg_emu_mbar_arrive_sem(&bar[0], 1, ARRIVE);
    }
    if (tid == 32) {
        eg_emu_mbar_wait_sem(&bar[0], 0, WAIT);
#if WAIT_FENCE
        eg_emu_fence_acq_rel(0);
#endif
        out[0] = smem[0];
    }
}`

// clusterSemSrc has thread 0 of CTA rank 1 write CTA rank 0's shared
// memory and arrive on rank 0's mbarrier, with qualifiers ARRIVE, and
// thread 0 of rank 0 wait, with WAIT, and read it. ARRIVE_FENCE and
// WAIT_FENCE add a fence.acq_rel.cluster on either side; MCAST makes the
// arrive a multicast to rank 0.
const clusterSemSrc = `
__global__ void k(int* out) {
    __shared__ int data[32];
    __shared__ uint64_t bar[1];
    const int rank = blockIdx.x % 2;
    if (threadIdx.x == 0) eg_emu_mbar_init(&bar[0], 1);
    eg_emu_cluster_sync();
    if (rank == 1 && threadIdx.x == 0) {
        auto peer = eg_emu_map_shared_rank(data, 0);
        peer[0] = 5;
#if ARRIVE_FENCE
        eg_emu_fence_acq_rel(EG_EMU_SCOPE_CLUSTER);
#endif
#if MCAST
        eg_emu_mbar_arrive_multicast_sem(&bar[0], 1, 1u, ARRIVE);
#else
        eg_emu_mbar_arrive_cluster_sem(eg_emu_map_shared_rank(&bar[0], 0), 1, ARRIVE);
#endif
    }
    if (rank == 0 && threadIdx.x == 0) {
        eg_emu_mbar_wait_sem(&bar[0], 0, WAIT);
#if WAIT_FENCE
        eg_emu_fence_acq_rel(EG_EMU_SCOPE_CLUSTER);
#endif
        out[0] = data[0];
    }
    eg_emu_cluster_sync();
}`

// TestHazardMBarrierOrdering checks the mbarrier ordering model: a
// .relaxed arrive or wait makes no happens-before edge unless a
// fence.acq_rel promotes it, and an arrive from another CTA synchronizes
// only at .cluster scope. A fence promotes a relaxed operation only to
// the narrower of its own scope and the operation's. On sm_121a ptxas emits the same SASS for .relaxed
// and .release CTA arrives, so the model is the only check of these
// qualifiers. The mutate cases break one rule in the detector and must flip
// their case's verdict.
func TestHazardMBarrierOrdering(t *testing.T) {
	tests := []struct {
		name     string
		cluster  bool
		loose    bool
		flags    []string
		wantRace bool
		wantWhy  string
	}{
		{name: "release arrive, acquire wait", flags: sem("0", "0"), wantRace: false},
		{name: "relaxed arrive", flags: sem("EG_EMU_RELAXED", "0"), wantRace: true, wantWhy: "arrive is .relaxed"},
		{name: "fence then relaxed arrive", flags: sem("EG_EMU_RELAXED", "0", "-DARRIVE_FENCE=1"), wantRace: false},
		{name: "relaxed wait", flags: sem("0", "EG_EMU_RELAXED"), wantRace: true, wantWhy: "wait is .relaxed"},
		{name: "relaxed wait then fence", flags: sem("0", "EG_EMU_RELAXED", "-DWAIT_FENCE=1"), wantRace: false},
		{name: "mutate: relaxed arrive releases", flags: sem("EG_EMU_RELAXED", "0", "-DEG_EMU_HB_MUTATE=1"), wantRace: false},
		{name: "cluster arrive, cluster wait", cluster: true, flags: sem("EG_EMU_SCOPE_CLUSTER", "EG_EMU_SCOPE_CLUSTER"), wantRace: false},
		{name: "cta arrive to peer CTA", cluster: true, flags: sem("0", "EG_EMU_SCOPE_CLUSTER"), wantRace: true, wantWhy: "is .cta-scoped and does not reach"},
		{name: "mutate: no scope rule", cluster: true, flags: sem("0", "EG_EMU_SCOPE_CLUSTER", "-DEG_EMU_HB_MUTATE=2"), wantRace: false},
		{name: "cluster arrive, cta wait", cluster: true, flags: sem("EG_EMU_SCOPE_CLUSTER", "0"), wantRace: true, wantWhy: "wait is .cta-scoped"},
		{name: "cluster arrive, cta wait, permissive", cluster: true, loose: true, flags: sem("EG_EMU_SCOPE_CLUSTER", "0"), wantRace: false},
		{name: "cluster fence then relaxed cluster arrive", cluster: true, flags: sem("EG_EMU_RELAXED|EG_EMU_SCOPE_CLUSTER", "EG_EMU_SCOPE_CLUSTER", "-DARRIVE_FENCE=1"), wantRace: false},
		{name: "cluster fence then relaxed cta arrive", cluster: true, flags: sem("EG_EMU_RELAXED", "EG_EMU_SCOPE_CLUSTER", "-DARRIVE_FENCE=1"), wantRace: true, wantWhy: "is .cta-scoped and does not reach"},
		{name: "relaxed cluster wait then cluster fence", cluster: true, flags: sem("EG_EMU_SCOPE_CLUSTER", "EG_EMU_RELAXED|EG_EMU_SCOPE_CLUSTER", "-DWAIT_FENCE=1"), wantRace: false},
		{name: "multicast cluster arrive", cluster: true, flags: sem("EG_EMU_SCOPE_CLUSTER", "EG_EMU_SCOPE_CLUSTER", "-DMCAST=1"), wantRace: false},
		{name: "multicast cta arrive", cluster: true, flags: sem("0", "EG_EMU_SCOPE_CLUSTER", "-DMCAST=1"), wantRace: true, wantWhy: "is .cta-scoped and does not reach"},
		{name: "relaxed cta wait then cluster fence", cluster: true, flags: sem("EG_EMU_SCOPE_CLUSTER", "EG_EMU_RELAXED", "-DWAIT_FENCE=1"), wantRace: true, wantWhy: "wait is .cta-scoped"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			src, launch := mbarSemSrc, Launch{Grid: Dim3{X: 1}, Block: Dim3{X: 96}, SharedBytes: 1024}
			if tt.cluster {
				src, launch = clusterSemSrc, Launch{Grid: Dim3{X: 2}, Block: Dim3{X: 32}, Cluster: 2, SharedBytes: 1024}
			}
			launch.Flags = tt.flags
			launch.PermissiveScopes = tt.loose
			rep := checkHazards(t, src, launch)
			if got := rep.Has(HazardSharedRace); got != tt.wantRace {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardSharedRace, got, tt.wantRace, rep.Hazards)
			}
			if !tt.wantRace && len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
			if tt.wantWhy != "" && !strings.Contains(rep.Hazards[0].Detail, tt.wantWhy) {
				t.Errorf("detail %q does not say %q", rep.Hazards[0].Detail, tt.wantWhy)
			}
		})
	}
}

func sem(arrive, wait string, extra ...string) []string {
	return append([]string{fmt.Sprintf("-DARRIVE=(%s)", arrive), fmt.Sprintf("-DWAIT=(%s)", wait)}, extra...)
}
