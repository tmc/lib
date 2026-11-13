package cudamega

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// LocalityQueueSource is CUDA C++ for a persistent kernel whose CTAs, or
// clusters, claim work by where they run: from the queue of their own
// locality domain, and, on a supplemental SM, from a best-effort queue.
// It includes [LocalityDomainSource].
//
// A CTA reads its place at run time, from %locality_domain_id and
// %locality_domain_supplemental_sm, rather than inferring which SMs are
// near which memory from timings. The host sorts work items into one
// queue per domain, by the domain of the memory each item reads (see
// cudamem.AllocLocalized and cudamem.LocalityDomain), and a best-effort
// queue, with [PlanLocalityQueues], and passes them as a
//
//	struct cudamega_locality_queues {
//	    const unsigned* starts;  // domains+2 offsets into items
//	    const unsigned* items;   // item indices: queue 0 .. domains-1, then best-effort
//	    unsigned* heads;         // domains+1 claim counters, zeroed per launch
//	    unsigned domains;
//	    unsigned steal;          // nonzero: claim from other domains' queues
//	};
//
// cudamega_locality_place() returns the CTA's place: its domain, with
// CUDAMEGA_LOCALITY_SUPPLEMENTAL (bit 31) set on a supplemental SM, the
// split the PTX ISA shows as
//
//	mov.u32 %r1, %locality_domain_supplemental_sm;
//	setp.eq.u32 %p1, %r1, 1;
//	@%p1 bra supplemental_path;
//
// (see [EmitLocalitySupplementalBranch]). Supplemental SMs are those a
// domain has beyond DevAttrLocalityDomainMultiprocessorCount; a green
// context includes them only when asked (cudagreen.DomainSpec.Supplemental),
// so a kernel treats them as best-effort capacity. The claim order is:
//
//	stable SM:       home queue; other domains' queues if steal; best-effort queue
//	supplemental SM: best-effort queue; then, if steal, home and other domains' queues
//
// so a domain's guaranteed work runs on its stable SMs, and best-effort
// work runs wherever there is room, including where no SM is
// supplemental. Three claim functions return the next item index, or
// CUDAMEGA_LOCALITY_NONE when no queue they may take from holds work, and
// store the queue the item came from (domains for the best-effort queue):
//
//	unsigned cudamega_locality_claim(q, place, &from)
//	    // one thread
//	unsigned cudamega_locality_claim_block(q, place, slot, &from)
//	    // every thread of the CTA; slot is 2 words of the CTA's shared memory
//	unsigned cudamega_locality_claim_cluster(q, place, slot, &from)
//	    // every thread of the cluster; one item for the whole cluster
//
// A domain at or beyond q.domains folds to domain % q.domains, so a plan
// of one domain serves any device. Defining CUDAMEGA_LOCALITY_HOME or
// CUDAMEGA_LOCALITY_SUPPLEMENTAL_SM as an expression replaces the
// register read, which is how a test gives CTAs places under emulation or
// on hardware that has one domain. A cluster's CTAs share a GPC and so a
// place; its rank-0 CTA claims for all of them. Without steal, the items
// of a domain on which no stable CTA runs are never claimed;
// [LocalityQueues.CheckClaims] reports them.
//
// Where [LocalityDomainSource] cannot read the registers, the place is
// domain 0 and not supplemental.
const LocalityQueueSource = LocalityDomainSource + `
#if defined(__CUDACC__) && !defined(CUDAHOSTEMU)
#include <cooperative_groups.h>
#endif

#define CUDAMEGA_LOCALITY_NONE 0xffffffffu
#define CUDAMEGA_LOCALITY_SUPPLEMENTAL 0x80000000u

struct cudamega_locality_queues {
    const unsigned* starts;
    const unsigned* items;
    unsigned* heads;
    unsigned domains;
    unsigned steal;
};

__device__ __forceinline__ unsigned cudamega_locality_place() {
#ifdef CUDAMEGA_LOCALITY_HOME
    unsigned home = (unsigned)(CUDAMEGA_LOCALITY_HOME);
#else
    unsigned home = cudamega_locality_domain_id();
#endif
#ifdef CUDAMEGA_LOCALITY_SUPPLEMENTAL_SM
    const unsigned supplemental = (unsigned)(CUDAMEGA_LOCALITY_SUPPLEMENTAL_SM);
#else
    const unsigned supplemental = cudamega_locality_domain_supplemental_sm();
#endif
    home &= ~CUDAMEGA_LOCALITY_SUPPLEMENTAL;
    return supplemental == 1u ? home | CUDAMEGA_LOCALITY_SUPPLEMENTAL : home;
}

// cudamega_locality_take claims the next item of queue d, if any.
__device__ __forceinline__ unsigned cudamega_locality_take(cudamega_locality_queues q, unsigned d, unsigned* from) {
    const unsigned n = q.starts[d + 1] - q.starts[d];
    // An exhausted queue is read, not incremented, so its counter stays
    // near n however many CTAs poll it.
    if (*(volatile unsigned*)&q.heads[d] >= n) {
        return CUDAMEGA_LOCALITY_NONE;
    }
    const unsigned i = atomicAdd(&q.heads[d], 1u);
    if (i >= n) {
        return CUDAMEGA_LOCALITY_NONE;
    }
    *from = d;
    return q.items[q.starts[d] + i];
}

__device__ __forceinline__ unsigned cudamega_locality_claim(cudamega_locality_queues q, unsigned place, unsigned* from) {
    if (q.domains == 0u) {
        return CUDAMEGA_LOCALITY_NONE;
    }
    const unsigned home = (place & ~CUDAMEGA_LOCALITY_SUPPLEMENTAL) % q.domains;
    const bool supplemental = (place & CUDAMEGA_LOCALITY_SUPPLEMENTAL) != 0u;
    unsigned item;
    if (supplemental) {
        if ((item = cudamega_locality_take(q, q.domains, from)) != CUDAMEGA_LOCALITY_NONE || !q.steal) {
            return item;
        }
    }
    const unsigned tries = q.steal ? q.domains : 1u;
    for (unsigned k = 0; k < tries; ++k) {
        if ((item = cudamega_locality_take(q, (home + k) % q.domains, from)) != CUDAMEGA_LOCALITY_NONE) {
            return item;
        }
    }
    return supplemental ? CUDAMEGA_LOCALITY_NONE : cudamega_locality_take(q, q.domains, from);
}

__device__ __forceinline__ unsigned cudamega_locality_claim_block(cudamega_locality_queues q, unsigned place, unsigned* slot, unsigned* from) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        unsigned d = 0u;
        slot[0] = cudamega_locality_claim(q, place, &d);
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
__device__ __forceinline__ unsigned cudamega_locality_claim_cluster(cudamega_locality_queues q, unsigned place, unsigned* slot, unsigned* from) {
    auto cluster = cooperative_groups::this_cluster();
    if (cluster.block_rank() == 0 && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        unsigned d = 0u;
        slot[0] = cudamega_locality_claim(q, place, &d);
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

// LocalitySupplemental is the bit of a place, as cudamega_locality_place
// returns it and [LocalityQueues.CheckClaims] reads it, that marks a
// supplemental SM.
const LocalitySupplemental = 1 << 31

// EmitLocalitySupplementalBranch emits the PTX that sends a thread on a
// supplemental SM to label, reading %locality_domain_supplemental_sm into
// reg and testing it into pred:
//
//	mov.u32 reg, %locality_domain_supplemental_sm;
//	setp.eq.u32 pred, reg, 1;
//	@pred bra label;
//
// A thread on a stable SM falls through.
func EmitLocalitySupplementalBranch(reg, pred, label string) (string, error) {
	mov, err := EmitLocalityDomainSupplementalSM(reg)
	if err != nil {
		return "", err
	}
	pred, label = strings.TrimSpace(pred), strings.TrimSpace(label)
	if pred == "" || label == "" {
		return "", errors.New("cudamega: empty predicate or label operand")
	}
	return fmt.Sprintf("%s\nsetp.eq.u32 %s, %s, 1;\n@%s bra %s;", mov, pred, strings.TrimSpace(reg), pred, label), nil
}

// LocalityQueues are the work queues of a persistent kernel built with
// [LocalityQueueSource]: one per domain and a best-effort queue. Queue d,
// for d from 0 to Domains, holds Items[Starts[d]:Starts[d+1]]; queue
// Domains is the best-effort queue. Items keep their original order
// within a queue.
type LocalityQueues struct {
	Domains int
	Starts  []uint32 // Domains+2 offsets
	Items   []uint32
	Steal   bool
}

// Homes of work items that [PlanLocalityQueues] places by rule rather
// than by domain.
const (
	// AnyDomain is the domain cudamem.LocalityDomain reports for memory
	// in no domain. Such an item goes to the shortest domain queue.
	AnyDomain = -1
	// BestEffort marks an item for the best-effort queue, which
	// supplemental SMs take first and stable SMs take last.
	BestEffort = -2
)

// PlanLocalityQueues sorts items 0 to len(home)-1 into queues: item i
// goes to the queue of domain home[i], to the best-effort queue if
// home[i] is [BestEffort], or, if it is [AnyDomain], to whichever domain
// queue is then shortest, after every item with a domain is placed.
// steal sets [LocalityQueues.Steal].
func PlanLocalityQueues(domains int, home []int, steal bool) (LocalityQueues, error) {
	if domains <= 0 {
		return LocalityQueues{}, fmt.Errorf("cudamega: %d locality domains", domains)
	}
	if len(home) > math.MaxUint32-1 {
		return LocalityQueues{}, fmt.Errorf("cudamega: %d work items", len(home))
	}
	queues := make([][]uint32, domains+1)
	var floating []uint32
	for i, d := range home {
		switch {
		case d == AnyDomain:
			floating = append(floating, uint32(i))
		case d == BestEffort:
			queues[domains] = append(queues[domains], uint32(i))
		case d < 0 || d >= domains:
			return LocalityQueues{}, fmt.Errorf("cudamega: item %d in domain %d of %d", i, d, domains)
		default:
			queues[d] = append(queues[d], uint32(i))
		}
	}
	for _, i := range floating {
		short := 0
		for d := range domains {
			if len(queues[d]) < len(queues[short]) {
				short = d
			}
		}
		queues[short] = append(queues[short], i)
	}
	q := LocalityQueues{Domains: domains, Starts: make([]uint32, domains+2), Items: make([]uint32, 0, len(home)), Steal: steal}
	for d, items := range queues {
		q.Items = append(q.Items, items...)
		q.Starts[d+1] = uint32(len(q.Items))
	}
	return q, nil
}

// Len returns the number of items in queue d; queue Domains is the
// best-effort queue.
func (q LocalityQueues) Len(d int) int { return int(q.Starts[d+1] - q.Starts[d]) }

// Heads returns the claim counters a launch starts from: one zero per
// queue. A launch consumes them, so each launch needs a fresh copy.
func (q LocalityQueues) Heads() []uint32 { return make([]uint32, q.Domains+1) }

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
	Local  int // domain items claimed by a stable SM of the item's domain
	Stolen int // domain items claimed by another domain or a supplemental SM
	// BestEffort counts best-effort items, and BestEffortSupplemental
	// those of them claimed on supplemental SMs.
	BestEffort, BestEffortSupplemental int
}

// ErrUnclaimed reports work items a launch never claimed.
var ErrUnclaimed = errors.New("cudamega: work items left unclaimed")

// CheckClaims checks what a launch recorded for each item i: hits[i], the
// number of times it was claimed; from[i], the queue it came from; and
// claimer[i], the place of the CTA that claimed it, as
// cudamega_locality_place returned it. Every item must be claimed exactly
// once, from its own queue, and, without Steal, a domain item by a stable
// SM of its domain. An item never claimed gives an error wrapping
// [ErrUnclaimed].
func (q LocalityQueues) CheckClaims(hits, from, claimer []uint32) (LocalityClaims, error) {
	n := len(q.Items)
	if len(hits) != n || len(from) != n || len(claimer) != n {
		return LocalityClaims{}, fmt.Errorf("cudamega: claim records of %d, %d and %d items, want %d", len(hits), len(from), len(claimer), n)
	}
	var c LocalityClaims
	var unclaimed []int
	for d := range q.Domains + 1 {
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
				return LocalityClaims{}, fmt.Errorf("cudamega: item %d of queue %d claimed from queue %d", i, d, from[i])
			}
			supplemental := claimer[i]&LocalitySupplemental != 0
			switch {
			case d == q.Domains:
				c.BestEffort++
				if supplemental {
					c.BestEffortSupplemental++
				}
			case !supplemental && claimer[i]%uint32(q.Domains) == uint32(d):
				c.Local++
			case !q.Steal:
				return LocalityClaims{}, fmt.Errorf("cudamega: item %d of domain %d claimed at place %#x without stealing", i, d, claimer[i])
			default:
				c.Stolen++
			}
		}
	}
	if len(unclaimed) > 0 {
		return c, fmt.Errorf("%w: %d of %d, first %d", ErrUnclaimed, len(unclaimed), n, unclaimed[0])
	}
	return c, nil
}
