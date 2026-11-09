package cudatma

import (
	"fmt"
	"strings"
)

// TMATileSpec describes a tiled TMA transfer of rank one through five between
// global memory and shared memory.
//
// A GlobalToShared load completes on an mbarrier with complete_tx byte
// accounting:
//
//	cp.async.bulk.tensor.<rank>d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem], [tmap, {c0, ...}], [mbar];
//
// With Multicast set the load writes the same tile into every CTA of the
// cluster selected by a 16-bit CTA mask and signals each CTA's barrier at the
// same shared offset. A SharedToGlobal store completes through the bulk
// async-group:
//
//	cp.async.bulk.tensor.<rank>d.global.shared::cta.tile.bulk_group [tmap, {c0, ...}], [smem];
//
// and is retired with cp.async.bulk.commit_group followed by
// [BulkWaitGroup]. These are the instructions behind Gluon's tma.async_load
// (including multicast=True), tma.async_store and tma.store_wait.
type TMATileSpec struct {
	Target    string
	Rank      int
	Direction Direction
	Multicast bool
	L2Policy  *L2CachePolicySpec
}

// validTMATileTarget reports whether target supports tiled
// cp.async.bulk.tensor, which requires sm_90 or later.
func validTMATileTarget(target string) bool {
	return target == TargetSM90a || target == TargetSM120a || isAdmittedTMATarget(target)
}

// Validate checks the target, rank and direction, and that Multicast is only
// requested for a load on a target that implements it in hardware.
//
// ptxas accepts .multicast::cluster for sm_120a and sm_121a, but it does not
// lower it to a multicast TMA: ptxas 13.5 for sm_121a emits a
// CALL.ABS.NOINC to __cuda_syscall_cp_async_bulk_tensor_<rank>d_tile_multicast
// where sm_90a and sm_100a emit UTMALDG.<rank>D.MULTICAST. Validate refuses
// those targets rather than hand them a driver call in the load path.
func (s TMATileSpec) Validate() error {
	if !validTMATileTarget(s.Target) {
		return fmt.Errorf("unsupported tma tile target %q", s.Target)
	}
	if s.Rank < 1 || s.Rank > MaxRank {
		return fmt.Errorf("rank %d must be between 1 and %d", s.Rank, MaxRank)
	}
	switch s.Direction {
	case GlobalToShared:
		if s.Multicast && (s.Target == TargetSM120a || s.Target == TargetSM121a) {
			return fmt.Errorf("target %q has no hardware multicast tma", s.Target)
		}
	case SharedToGlobal:
		if s.Multicast {
			return fmt.Errorf("multicast applies only to global-to-shared loads")
		}
	default:
		return fmt.Errorf("unsupported tma tile direction %d", s.Direction)
	}
	if s.L2Policy != nil {
		if err := s.L2Policy.Validate(); err != nil {
			return fmt.Errorf("L2 policy: %w", err)
		}
	}
	return nil
}

// FormatPTX returns the instruction as an inline-asm template.
//
// For a load, %0 is the 32-bit shared destination, %1 the 64-bit tensor-map
// address, %2 through %(rank+1) the s32 coordinates (innermost first), and
// the next operand the 32-bit mbarrier address; then the 16-bit CTA mask when
// Multicast is set, and the 64-bit cache policy when L2Policy is set.
//
// For a store, %0 is the tensor-map address, %1 through %rank the
// coordinates, the next operand the 32-bit shared source, and then the cache
// policy when L2Policy is set.
func (s TMATileSpec) FormatPTX() (string, error) {
	if err := s.Validate(); err != nil {
		return "", err
	}
	operand := 0
	next := func() string {
		op := fmt.Sprintf("%%%d", operand)
		operand++
		return op
	}
	coords := func() string {
		c := make([]string, s.Rank)
		for i := range c {
			c[i] = next()
		}
		return strings.Join(c, ", ")
	}
	var b strings.Builder
	if s.Direction == GlobalToShared {
		fmt.Fprintf(&b, "cp.async.bulk.tensor.%dd.shared::cluster.global.tile.mbarrier::complete_tx::bytes", s.Rank)
		if s.Multicast {
			b.WriteString(".multicast::cluster")
		}
		if s.L2Policy != nil {
			b.WriteString(".L2::cache_hint")
		}
		dst := next()
		tmap := next()
		c := coords()
		fmt.Fprintf(&b, " [%s], [%s, {%s}], [%s]", dst, tmap, c, next())
		if s.Multicast {
			fmt.Fprintf(&b, ", %s", next())
		}
	} else {
		fmt.Fprintf(&b, "cp.async.bulk.tensor.%dd.global.shared::cta.tile.bulk_group", s.Rank)
		if s.L2Policy != nil {
			b.WriteString(".L2::cache_hint")
		}
		tmap := next()
		c := coords()
		fmt.Fprintf(&b, " [%s, {%s}], [%s]", tmap, c, next())
	}
	if s.L2Policy != nil {
		fmt.Fprintf(&b, ", %s", next())
	}
	b.WriteString(";")
	return b.String(), nil
}

// BulkWaitGroup emits cp.async.bulk.wait_group, which waits until at most
// pending bulk async-groups committed by the executing thread are still in
// flight. With read set it waits only until those groups have finished
// reading their shared-memory sources (the .read modifier), which is enough
// to reuse a TMA store's staging buffer but does not make the writes visible
// in global memory. This is Gluon's tma.store_wait(pending, read_only).
func BulkWaitGroup(pending int, read bool) (string, error) {
	if pending < 0 || pending > maxWaitGroupPending {
		return "", fmt.Errorf("cudatma: wait_group pending count %d out of range [0, %d]", pending, maxWaitGroupPending)
	}
	if read {
		return fmt.Sprintf("cp.async.bulk.wait_group.read %d;", pending), nil
	}
	return fmt.Sprintf("cp.async.bulk.wait_group %d;", pending), nil
}
