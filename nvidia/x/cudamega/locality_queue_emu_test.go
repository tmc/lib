package cudamega

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// localityEmuSource is LocalityQueueSource with each CTA's domain taken
// from the fake_home buffer, and kernels that record every claim: by CTA
// and by cluster.
const localityEmuSource = `
static const unsigned* fake_home;
#define CUDAMEGA_LOCALITY_HOME fake_home[blockIdx.x]
` + LocalityQueueSource + `
__device__ void record(unsigned item, unsigned d, unsigned home, bool lead, unsigned* hits, unsigned* from, unsigned* claimer, unsigned* seen) {
    if (lead) {
        atomicAdd(&hits[item], 1u);
        from[item] = d;
        claimer[item] = home;
    }
    atomicAdd(&seen[item], 1u);
}

__global__ void claim_blocks(cudamega_locality_queues q, unsigned* hits, unsigned* from, unsigned* claimer, unsigned* seen) {
    extern __shared__ unsigned slot[];
    const unsigned home = cudamega_locality_home();
    for (;;) {
        unsigned d;
        const unsigned item = cudamega_locality_claim_block(q, home, slot, &d);
        if (item == CUDAMEGA_LOCALITY_NONE) {
            break;
        }
        record(item, d, home, threadIdx.x == 0, hits, from, claimer, seen);
    }
}

__global__ void claim_clusters(cudamega_locality_queues q, unsigned* hits, unsigned* from, unsigned* claimer, unsigned* seen) {
    extern __shared__ unsigned slot[];
    const unsigned home = cudamega_locality_home();
    const bool lead = cooperative_groups::this_cluster().block_rank() == 0 && threadIdx.x == 0;
    for (;;) {
        unsigned d;
        const unsigned item = cudamega_locality_claim_cluster(q, home, slot, &d);
        if (item == CUDAMEGA_LOCALITY_NONE) {
            break;
        }
        record(item, d, home, lead, hits, from, claimer, seen);
    }
}
`

type localityRun struct {
	hits, from, claimer, seen []uint32
}

// A localityCase is one launch: CTA b has domain home[b], and CTAs run in
// clusters of cluster when cluster > 1.
type localityCase struct {
	q       LocalityQueues
	home    []uint32
	cluster int
}

// runLocalityQueues drains each case's queues with CTAs of threads
// threads, under one cudahostemu program, and returns what each recorded.
func runLocalityQueues(t *testing.T, cases []localityCase, threads int) []localityRun {
	t.Helper()
	var launch strings.Builder
	var bufs []cudahostemu.Buffer
	for k, c := range cases {
		n := len(c.q.Items)
		buf := func(name string, data []byte) {
			bufs = append(bufs, cudahostemu.Buffer{Name: fmt.Sprintf("%s%d", name, k), CType: "unsigned", Data: data})
		}
		buf("home", u32le(c.home...))
		buf("starts", u32le(c.q.Starts...))
		buf("items", u32le(c.q.Items...))
		buf("heads", u32le(c.q.Heads()...))
		buf("hits", make([]byte, 4*n))
		buf("from", cudahostemu.Poison(4*n))
		buf("claimer", cudahostemu.Poison(4*n))
		buf("seen", make([]byte, 4*n))
		fmt.Fprintf(&launch, "fake_home = home%d; ", k)
		args := fmt.Sprintf("cudamega_locality_queues{starts%[1]d, items%[1]d, heads%[1]d, %[2]du, %[3]du}, hits%[1]d, from%[1]d, claimer%[1]d, seen%[1]d", k, c.q.Domains, c.q.StealFlag())
		if c.cluster > 1 {
			fmt.Fprintf(&launch, "eg_emu_launch_cluster(dim3(%d), dim3(%d), 8, %d, claim_clusters, %s); ", len(c.home), threads, c.cluster, args)
		} else {
			fmt.Fprintf(&launch, "eg_emu_launch(dim3(%d), dim3(%d), 8, claim_blocks, %s); ", len(c.home), threads, args)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	res, err := cudahostemu.Run(ctx, t.TempDir(), cudahostemu.Program{
		Source:   localityEmuSource,
		Launch:   launch.String(),
		Schedule: cudahostemu.Schedule{Concurrent: true, Points: true, Seed: 7},
		Buffers:  bufs,
	})
	if err != nil {
		t.Fatal(err)
	}
	runs := make([]localityRun, len(cases))
	for k, c := range cases {
		get := func(name string) []uint32 { return leU32(res[fmt.Sprintf("%s%d", name, k)]) }
		r := localityRun{hits: get("hits"), from: get("from"), claimer: get("claimer"), seen: get("seen")}
		// Every thread of the claiming CTA, or cluster, received the item.
		for i, h := range r.hits {
			if want := h * uint32(threads*max(c.cluster, 1)); r.seen[i] != want {
				t.Errorf("case %d: item %d claimed %d times was seen by %d threads, want %d", k, i, h, r.seen[i], want)
			}
		}
		runs[k] = r
	}
	return runs
}

// TestLocalityQueuesHostEmu drains locality queues under cudahostemu, with
// each CTA's domain from a fake source in place of %locality_domain_id,
// and checks every item's claim with CheckClaims.
func TestLocalityQueuesHostEmu(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("no host C++ compiler: %v", err)
	}
	// Items 0-11 in domain 0, 12-23 in domain 1, and four in neither.
	home := make([]int, 28)
	for i := range home {
		home[i] = min(i/12, 2)
		if home[i] == 2 {
			home[i] = -1
		}
	}
	plan := func(steal bool) LocalityQueues {
		q, err := PlanLocalityQueues(2, home, steal)
		if err != nil {
			t.Fatal(err)
		}
		return q
	}
	type test struct {
		name       string
		q          LocalityQueues
		ctas       []uint32
		cluster    int
		wantLocal  int
		wantStolen int
		wantErr    error
	}
	tests := []test{
		{name: "each domain drains its own", q: plan(false), ctas: []uint32{0, 1, 0, 1, 1, 0}, wantLocal: 28},
		{name: "domain beyond the plan folds", q: plan(false), ctas: []uint32{2, 3, 2, 3}, wantLocal: 28},
		{name: "steal drains a domain with no CTAs", q: plan(true), ctas: []uint32{0, 0, 0}, wantLocal: 14, wantStolen: 14},
		{name: "no steal leaves it", q: plan(false), ctas: []uint32{0, 0, 0}, wantLocal: 14, wantErr: ErrUnclaimed},
		{name: "clusters", q: plan(false), ctas: []uint32{0, 0, 1, 1, 0, 0, 1, 1}, cluster: 2, wantLocal: 28},
		{name: "clusters steal", q: plan(true), ctas: []uint32{1, 1, 1, 1}, cluster: 2, wantLocal: 14, wantStolen: 14},
	}
	// Sixteen CTAs race for one item per domain: those that see a queue
	// not yet empty must not claim past its end into the next queue.
	contended, err := PlanLocalityQueues(2, []int{0, 1}, true)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		tests = append(tests, test{name: fmt.Sprintf("contended %d", i), q: contended, ctas: make([]uint32, 16), wantLocal: 1, wantStolen: 1})
	}
	cases := make([]localityCase, len(tests))
	for i, tt := range tests {
		cases[i] = localityCase{q: tt.q, home: tt.ctas, cluster: tt.cluster}
	}
	runs := runLocalityQueues(t, cases, 32)
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := runs[i]
			c, err := tt.q.CheckClaims(r.hits, r.from, r.claimer)
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("CheckClaims() error = %v, want %v", err, tt.wantErr)
			}
			if c.Local != tt.wantLocal || c.Stolen != tt.wantStolen {
				t.Errorf("claims = %+v, want %d local, %d stolen", c, tt.wantLocal, tt.wantStolen)
			}
		})
	}
}
