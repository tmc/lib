package cudamega

import (
	"errors"
	"fmt"
	"math"
)

// LocalityQueueSource is CUDA C++ for a persistent kernel whose CTAs, or
// clusters, claim work from the queue of their own locality domain. It
// includes [LocalityDomainSource].
//
// A CTA reads its domain at run time, from %locality_domain_id, rather
// than inferring which SMs are near which memory from timings. The host
// sorts work items into one queue per domain with [PlanLocalityQueues],
// by the domain of the memory each item reads (see cudamem.AllocLocalized
// and cudamem.LocalityDomain), and passes the queues as a
//
//	struct cudamega_locality_queues {
//	    const unsigned* starts;  // Domains+1 offsets into items
//	    const unsigned* items;   // item indices, grouped by domain
//	    unsigned* heads;         // one claim counter per domain, zeroed per launch
//	    unsigned domains;
//	    unsigned steal;          // nonzero: claim from other domains once home is empty
//	};
//
// Three claim functions return the next item index, or
// CUDAMEGA_LOCALITY_NONE when no queue they may take from holds work, and
// store the domain whose queue the item came from:
//
//	unsigned cudamega_locality_claim(q, home, &from)
//	    // one thread
//	unsigned cudamega_locality_claim_block(q, home, slot, &from)
//	    // every thread of the CTA; slot is 2 words of the CTA's shared memory
//	unsigned cudamega_locality_claim_cluster(q, home, slot, &from)
//	    // every thread of the cluster; one item for the whole cluster
//
// home is the claiming CTA's domain, usually cudamega_locality_home(),
// which reads %locality_domain_id; a domain at or beyond q.domains folds
// to home % q.domains, so a plan of one domain serves any device.
// Defining CUDAMEGA_LOCALITY_HOME as an expression replaces the register
// read, which is how a test gives CTAs domains on hardware that has one,
// or under emulation. A cluster's CTAs share a GPC and so a domain; its
// rank-0 CTA claims for all of them.
//
// Claims go to the home queue first and, when q.steal is set, to the
// other domains' queues in turn, home+1 first. Without steal a CTA stops
// when its home queue is empty, so the items of a domain on which no CTA
// runs are never claimed; [LocalityQueues.CheckClaims] reports them.
//
// The register exists in PTX 9.5 (CUDA 13.5) on sm_100 and later. Built
// by an older toolkit, or for an older target, cudamega_locality_home
// returns 0 and every CTA claims from domain 0 first.
const LocalityQueueSource = LocalityDomainSource + `
#if defined(__CUDACC__) && !defined(CUDAHOSTEMU)
#include <cooperative_groups.h>
#endif

#define CUDAMEGA_LOCALITY_NONE 0xffffffffu

struct cudamega_locality_queues {
    const unsigned* starts;
    const unsigned* items;
    unsigned* heads;
    unsigned domains;
    unsigned steal;
};

__device__ __forceinline__ unsigned cudamega_locality_home() {
#ifdef CUDAMEGA_LOCALITY_HOME
    return (unsigned)(CUDAMEGA_LOCALITY_HOME);
#else
    return cudamega_locality_domain_id();
#endif
}

__device__ __forceinline__ unsigned cudamega_locality_claim(cudamega_locality_queues q, unsigned home, unsigned* from) {
    if (q.domains == 0u) {
        return CUDAMEGA_LOCALITY_NONE;
    }
    const unsigned tries = q.steal ? q.domains : 1u;
    for (unsigned k = 0; k < tries; ++k) {
        const unsigned d = (home + k) % q.domains;
        const unsigned n = q.starts[d + 1] - q.starts[d];
        // An exhausted queue is read, not incremented, so its counter
        // stays near n however many CTAs poll it.
        if (*(volatile unsigned*)&q.heads[d] >= n) {
            continue;
        }
        const unsigned i = atomicAdd(&q.heads[d], 1u);
        if (i < n) {
            *from = d;
            return q.items[q.starts[d] + i];
        }
    }
    return CUDAMEGA_LOCALITY_NONE;
}

__device__ __forceinline__ unsigned cudamega_locality_claim_block(cudamega_locality_queues q, unsigned home, unsigned* slot, unsigned* from) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        unsigned d = 0u;
        slot[0] = cudamega_locality_claim(q, home, &d);
        slot[1] = d;
    }
    __syncthreads();
    const unsigned item = slot[0];
    *from = slot[1];
    // No thread may claim again, overwriting slot, before all have read it.
    __syncthreads();
    return item;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned cudamega_locality_claim_cluster(cudamega_locality_queues q, unsigned home, unsigned* slot, unsigned* from) {
    auto cluster = cooperative_groups::this_cluster();
    if (cluster.block_rank() == 0 && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        unsigned d = 0u;
        slot[0] = cudamega_locality_claim(q, home, &d);
        slot[1] = d;
    }
    cluster.sync();
    const unsigned* lead = cluster.map_shared_rank(slot, 0);
    const unsigned item = lead[0];
    *from = lead[1];
    cluster.sync();
    return item;
}
#endif
`

// LocalityQueues are the per-domain work queues of a persistent kernel
// built with [LocalityQueueSource]. Queue d holds
// Items[Starts[d]:Starts[d+1]], the indices of the items whose data lies
// in domain d, in their original order.
type LocalityQueues struct {
	Domains int
	Starts  []uint32
	Items   []uint32
	Steal   bool
}

// PlanLocalityQueues sorts items 0 to len(home)-1 into one queue per
// domain: item i goes to queue home[i]. A home of -1, the domain
// cudamem.LocalityDomain reports for memory in no domain, may go anywhere,
// and such items are dealt to the queues in turn, shortest first. steal
// sets [LocalityQueues.Steal].
func PlanLocalityQueues(domains int, home []int, steal bool) (LocalityQueues, error) {
	if domains <= 0 {
		return LocalityQueues{}, fmt.Errorf("cudamega: %d locality domains", domains)
	}
	if len(home) > math.MaxUint32-1 {
		return LocalityQueues{}, fmt.Errorf("cudamega: %d work items", len(home))
	}
	queues := make([][]uint32, domains)
	var floating []uint32
	for i, d := range home {
		switch {
		case d == -1:
			floating = append(floating, uint32(i))
		case d < 0 || d >= domains:
			return LocalityQueues{}, fmt.Errorf("cudamega: item %d in domain %d of %d", i, d, domains)
		default:
			queues[d] = append(queues[d], uint32(i))
		}
	}
	for _, i := range floating {
		short := 0
		for d := range queues {
			if len(queues[d]) < len(queues[short]) {
				short = d
			}
		}
		queues[short] = append(queues[short], i)
	}
	q := LocalityQueues{Domains: domains, Starts: make([]uint32, domains+1), Items: make([]uint32, 0, len(home)), Steal: steal}
	for d, items := range queues {
		q.Items = append(q.Items, items...)
		q.Starts[d+1] = uint32(len(q.Items))
	}
	return q, nil
}

// Len returns the number of items in queue d.
func (q LocalityQueues) Len(d int) int { return int(q.Starts[d+1] - q.Starts[d]) }

// Heads returns the claim counters a launch starts from: one zero per
// domain. A launch consumes them, so each launch needs a fresh copy.
func (q LocalityQueues) Heads() []uint32 { return make([]uint32, q.Domains) }

// StealFlag returns the value of the steal field of
// cudamega_locality_queues.
func (q LocalityQueues) StealFlag() uint32 {
	if q.Steal {
		return 1
	}
	return 0
}

// LocalityClaims counts the claims of one launch.
type LocalityClaims struct {
	Local  int // items claimed by a CTA of the item's domain
	Stolen int // items claimed by a CTA of another domain
}

// ErrUnclaimed reports work items a launch never claimed.
var ErrUnclaimed = errors.New("cudamega: work items left unclaimed")

// CheckClaims checks what a launch recorded for each item i: hits[i], the
// number of times it was claimed; from[i], the domain whose queue it came
// from; and claimer[i], the home domain of the CTA that claimed it, as
// cudamega_locality_home returned it. Every item must be claimed exactly
// once, from its own queue, and, without Steal, by a CTA of its domain.
// An item never claimed gives an error wrapping [ErrUnclaimed].
func (q LocalityQueues) CheckClaims(hits, from, claimer []uint32) (LocalityClaims, error) {
	n := len(q.Items)
	if len(hits) != n || len(from) != n || len(claimer) != n {
		return LocalityClaims{}, fmt.Errorf("cudamega: claim records of %d, %d and %d items, want %d", len(hits), len(from), len(claimer), n)
	}
	var c LocalityClaims
	var unclaimed []int
	for d := range q.Domains {
		for _, i := range q.Items[q.Starts[d]:q.Starts[d+1]] {
			switch hits[i] {
			case 0:
				unclaimed = append(unclaimed, int(i))
				continue
			case 1:
			default:
				return LocalityClaims{}, fmt.Errorf("cudamega: item %d claimed %d times", i, hits[i])
			}
			if from[i] != uint32(d) {
				return LocalityClaims{}, fmt.Errorf("cudamega: item %d of domain %d claimed from queue %d", i, d, from[i])
			}
			if claimer[i]%uint32(q.Domains) == uint32(d) {
				c.Local++
				continue
			}
			if !q.Steal {
				return LocalityClaims{}, fmt.Errorf("cudamega: item %d of domain %d claimed by a CTA of domain %d without stealing", i, d, claimer[i])
			}
			c.Stolen++
		}
	}
	if len(unclaimed) > 0 {
		return c, fmt.Errorf("%w: %d of %d, first %d", ErrUnclaimed, len(unclaimed), n, unclaimed[0])
	}
	return c, nil
}
