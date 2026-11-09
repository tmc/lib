package cudapipeline

import (
	"fmt"
	"strings"
)

// CPAsyncSpec describes one Ampere-style cp.async copy of Bytes bytes from
// global to shared memory, the instruction behind Gluon's
// ampere.async_copy.async_load.
//
// CacheGlobal selects .cg, which bypasses L1 and requires a 16-byte copy;
// otherwise the copy is .ca. A non-empty SrcSize names a 32-bit register
// holding how many source bytes to read; the remaining Bytes-SrcSize bytes of
// the destination are zero-filled. Setting it to 0 for masked-off lanes is
// how a predicated load is expressed without a branch.
type CPAsyncSpec struct {
	Bytes       int
	CacheGlobal bool
	SrcSize     string
}

// FormatPTX returns the cp.async instruction copying from the global address
// src into the shared address dst:
//
//	cp.async.ca.shared.global [dst], [src], bytes{, srcsize};
func (s CPAsyncSpec) FormatPTX(dst, src string) (string, error) {
	switch s.Bytes {
	case 4, 8:
		if s.CacheGlobal {
			return "", fmt.Errorf("cudapipeline: cp.async.cg requires 16 bytes, not %d", s.Bytes)
		}
	case 16:
	default:
		return "", fmt.Errorf("cudapipeline: cp.async copies 4, 8 or 16 bytes, not %d", s.Bytes)
	}
	if strings.TrimSpace(dst) == "" || strings.TrimSpace(src) == "" {
		return "", fmt.Errorf("cudapipeline: empty cp.async address operand")
	}
	level := "ca"
	if s.CacheGlobal {
		level = "cg"
	}
	if s.SrcSize != "" {
		return fmt.Sprintf("cp.async.%s.shared.global [%s], [%s], %d, %s;", level, dst, src, s.Bytes, s.SrcSize), nil
	}
	return fmt.Sprintf("cp.async.%s.shared.global [%s], [%s], %d;", level, dst, src, s.Bytes), nil
}

// EmitCPAsyncCommitGroup returns the cp.async.commit_group that closes the
// executing thread's current group of cp.async copies.
func EmitCPAsyncCommitGroup() string {
	return "cp.async.commit_group;"
}

// EmitCPAsyncWaitGroup returns a cp.async.wait_group that blocks until at most
// pending of the executing thread's committed groups are incomplete.
//
// pending must be in [0, 63]. ptxas accepts any immediate, but it lowers the
// wait to DEPBAR.LE SB0 with a 6-bit count and saturates larger values: for
// sm_80, N = 64 and N = 1000 both assemble to DEPBAR.LE SB0, 0x3f, the same
// instruction as N = 63.
func EmitCPAsyncWaitGroup(pending int) (string, error) {
	if pending < 0 || pending > 63 {
		return "", fmt.Errorf("cudapipeline: cp.async.wait_group pending count %d out of range [0, 63]", pending)
	}
	return fmt.Sprintf("cp.async.wait_group %d;", pending), nil
}

// EmitCPAsyncMBarrierArrive returns a cp.async.mbarrier.arrive, which makes
// the barrier at mbarAddr track completion of all prior cp.async copies of
// the executing thread: an arrive-on is triggered once they land. It replaces
// commit_group and wait_group when the consumer waits on an mbarrier phase,
// and is Gluon's ampere.async_copy.mbarrier_arrive.
//
// By default the barrier's pending count is incremented before the
// asynchronous arrive, so the arrive is net zero against the count given to
// mbarrier.init. With noinc set it is not, and the arrive consumes one of the
// expected arrivals (Gluon's increment_count=False).
func EmitCPAsyncMBarrierArrive(mbarAddr string, noinc bool) (string, error) {
	if err := checkMBarrierOperand(mbarAddr); err != nil {
		return "", err
	}
	if noinc {
		return fmt.Sprintf("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%s];", mbarAddr), nil
	}
	return fmt.Sprintf("cp.async.mbarrier.arrive.shared::cta.b64 [%s];", mbarAddr), nil
}
