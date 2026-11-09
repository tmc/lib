package cudapipeline

import (
	"fmt"
	"strings"
)

// maxMBarrierCount is the largest arrival or transaction count an mbarrier
// phase holds: 2^20-1 (PTX ISA 9.5 Section 9.7.15.16.3).
const maxMBarrierCount = 1<<20 - 1

func checkMBarrierOperand(mbarAddr string) error {
	if strings.TrimSpace(mbarAddr) == "" {
		return fmt.Errorf("cudapipeline: empty mbarrier address operand")
	}
	return nil
}

// EmitMBarrierArrive returns an mbarrier.arrive that performs count
// arrive-on operations with release semantics.
//
// With remote unset it arrives on a barrier in the executing CTA:
//
//	mbarrier.arrive.release.cta.shared::cta.b64 _, [mbar], count;
//
// With remote set, mbarAddr must be a shared::cluster address of a barrier in
// another CTA of the cluster (from mapa.shared::cluster), and the arrival
// has cluster scope:
//
//	mbarrier.arrive.release.cluster.shared::cluster.b64 _, [mbar], count;
//
// The remote form is what Gluon's mbarrier.arrive(..., from_cta=...) lowers
// to; the count operand is Gluon's count argument. Both forms need sm_90 or
// later, as do the other cluster-scope and .relaxed forms below.
func EmitMBarrierArrive(mbarAddr string, count int, remote bool) (string, error) {
	if err := checkMBarrierOperand(mbarAddr); err != nil {
		return "", err
	}
	if count < 1 || count > maxMBarrierCount {
		return "", fmt.Errorf("cudapipeline: mbarrier arrive count %d out of range [1, %d]", count, maxMBarrierCount)
	}
	if remote {
		return fmt.Sprintf("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%s], %d;", mbarAddr, count), nil
	}
	return fmt.Sprintf("mbarrier.arrive.release.cta.shared::cta.b64 _, [%s], %d;", mbarAddr, count), nil
}

// EmitMBarrierExpectTx returns an mbarrier.expect_tx that raises the pending
// transaction count of the barrier's current phase by txBytes without
// arriving. With remote set, mbarAddr is a shared::cluster address and the
// operation has cluster scope:
//
//	mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [mbar], txBytes;
//	mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [mbar], txBytes;
//
// Pair it with a separate arrive when one thread accounts for bytes that
// several TMA loads deliver; [EmitArriveExpectTx] does both in one step.
func EmitMBarrierExpectTx(mbarAddr string, txBytes int, remote bool) (string, error) {
	if err := checkMBarrierOperand(mbarAddr); err != nil {
		return "", err
	}
	if txBytes < 0 || txBytes > maxMBarrierCount {
		return "", fmt.Errorf("cudapipeline: mbarrier transaction count %d out of range [0, %d]", txBytes, maxMBarrierCount)
	}
	if remote {
		return fmt.Sprintf("mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [%s], %d;", mbarAddr, txBytes), nil
	}
	return fmt.Sprintf("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%s], %d;", mbarAddr, txBytes), nil
}

// EmitArriveExpectTxRemote returns an arrive.expect_tx on a barrier in another
// CTA of the cluster, addressed by a shared::cluster address:
//
//	mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [mbar], txBytes;
//
// This is Gluon's mbarrier.expect(..., from_cta=...).
func EmitArriveExpectTxRemote(mbarAddr string, txBytes int) (string, error) {
	if err := checkMBarrierOperand(mbarAddr); err != nil {
		return "", err
	}
	if txBytes < 0 || txBytes > maxMBarrierCount {
		return "", fmt.Errorf("cudapipeline: mbarrier transaction count %d out of range [0, %d]", txBytes, maxMBarrierCount)
	}
	return fmt.Sprintf("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%s], %d;", mbarAddr, txBytes), nil
}

// EmitMBarrierInvalidate returns the mbarrier.inval that ends a barrier's
// lifetime, after which its shared memory may be reused for other data:
//
//	mbarrier.inval.shared::cta.b64 [mbar];
func EmitMBarrierInvalidate(mbarAddr string) (string, error) {
	if err := checkMBarrierOperand(mbarAddr); err != nil {
		return "", err
	}
	return fmt.Sprintf("mbarrier.inval.shared::cta.b64 [%s];", mbarAddr), nil
}

// AsyncProxySpace selects the state space a fence.proxy.async orders between
// the generic proxy and the async proxy (TMA, wgmma and tcgen05 operand
// reads).
type AsyncProxySpace string

// The state spaces fence.proxy.async admits. AsyncProxyAll leaves the space
// unqualified and orders all of them.
const (
	AsyncProxyAll           AsyncProxySpace = ""
	AsyncProxySharedCTA     AsyncProxySpace = "shared::cta"
	AsyncProxySharedCluster AsyncProxySpace = "shared::cluster"
	AsyncProxyGlobal        AsyncProxySpace = "global"
)

// EmitFenceProxyAsync returns the bidirectional proxy fence that makes
// generic-proxy writes to space visible to later async-proxy operations, and
// async-proxy writes visible to later generic accesses. Gluon's
// fence_async_shared() is AsyncProxySharedCTA and
// fence_async_shared(cluster=True) is AsyncProxySharedCluster.
func EmitFenceProxyAsync(space AsyncProxySpace) (string, error) {
	switch space {
	case AsyncProxyAll:
		return "fence.proxy.async;", nil
	case AsyncProxySharedCTA, AsyncProxySharedCluster, AsyncProxyGlobal:
		return "fence.proxy.async." + string(space) + ";", nil
	}
	return "", fmt.Errorf("cudapipeline: unsupported async proxy space %q", space)
}

// EmitClusterBarrier returns a full cluster barrier: every thread of every CTA
// in the cluster arrives, then waits for all others. With relaxed set the
// arrive carries no release semantics, so it orders execution but not memory;
// that is Gluon's cluster.barrier(relaxed=True).
func EmitClusterBarrier(relaxed bool) string {
	if relaxed {
		return "barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;"
	}
	return "barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;"
}
