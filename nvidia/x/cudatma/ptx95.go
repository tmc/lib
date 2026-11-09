package cudatma

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudaptx"
)

// AllocClass specifies the PTX 9.5 .alloc_class qualifier for
// tensormap.replace.tile.global_address.
//
// Per PTX ISA 9.5 Section 9.7.10.29, replacing global_address without an
// explicit .alloc_class qualifier resets the tensor map's allocation class to
// Small. Using a derived 4 GiB (32-bit byte-offset) threshold for a single
// contiguous allocation, Small addresses allocations of <= 4 GiB whereas
// allocations of > 4 GiB require Large.
type AllocClass string

const (
	// AllocSmall sets the tensor map allocation class to Small (derived
	// single-allocation threshold <= 4 GiB).
	AllocSmall AllocClass = "alloc_small"
	// AllocLarge sets the tensor map allocation class to Large (derived
	// single-allocation threshold > 4 GiB).
	AllocLarge AllocClass = "alloc_large"
	// AllocSame preserves the tensor map's existing allocation class across
	// a global_address replacement.
	AllocSame AllocClass = "alloc_same"
)

// Valid reports whether c is one of the PTX 9.5 .alloc_class qualifiers.
func (c AllocClass) Valid() bool {
	switch c {
	case AllocSmall, AllocLarge, AllocSame:
		return true
	default:
		return false
	}
}

// String returns the PTX qualifier token without a leading dot.
func (c AllocClass) String() string {
	return string(c)
}

// maxWaitGroupPending is the maximum immediate operand N accepted by
// cp.async.bulk.wait_group, matching the 6-bit pending async-group count field
// (0..63; N = 0 lowers to DEPBAR.LE SB0, 0x0 on sm_121a, while the upper bound
// N = 63 -> DEPBAR.LE SB0, 0x3f is unmeasured).
const maxWaitGroupPending = 63

// EmitReplaceGlobalAddress emits a PTX 9.5 tensormap.replace.tile.global_address
// instruction targeting a descriptor in .shared::cta state space with an
// explicit .alloc_class qualifier:
//
//	tensormap.replace.tile.global_address.<class>.shared::cta.b1024.b64 [desc], addr;
func EmitReplaceGlobalAddress(desc, addr string, class AllocClass) (string, error) {
	return emitReplaceGlobalAddressSpace(desc, addr, class, "shared::cta")
}

// EmitReplaceGlobalAddressGlobal emits a PTX 9.5 tensormap.replace.tile.global_address
// instruction targeting a descriptor in .global state space with an explicit
// .alloc_class qualifier:
//
//	tensormap.replace.tile.global_address.<class>.global.b1024.b64 [desc], addr;
func EmitReplaceGlobalAddressGlobal(desc, addr string, class AllocClass) (string, error) {
	return emitReplaceGlobalAddressSpace(desc, addr, class, "global")
}

func emitReplaceGlobalAddressSpace(desc, addr string, class AllocClass, space string) (string, error) {
	desc = trimBracketedOperand(desc)
	addr = strings.TrimSpace(addr)
	if desc == "" {
		return "", errors.New("cudatma: empty descriptor operand")
	}
	if addr == "" {
		return "", errors.New("cudatma: empty global address operand")
	}
	if !class.Valid() {
		return "", fmt.Errorf("cudatma: invalid alloc_class %q: want %q, %q, or %q", class, AllocSmall, AllocLarge, AllocSame)
	}
	return fmt.Sprintf("tensormap.replace.tile.global_address.%s.%s.b1024.b64 [%s], %s;", class, space, desc, addr), nil
}

// EmitQueryAllocClassLarge emits a PTX 9.5 tensormap.query.alloc_class_large
// instruction reading a 1024-bit tensor map descriptor in .global state space
// and writing a predicate register:
//
//	tensormap.query.alloc_class_large.global.b1024 predicate, [desc];
func EmitQueryAllocClassLarge(predicate, desc string) (string, error) {
	return emitQueryAllocClassLargeSpace(predicate, desc, "global")
}

// EmitQueryAllocClassLargeSharedCTA emits a PTX 9.5 tensormap.query.alloc_class_large
// instruction reading a 1024-bit tensor map descriptor in .shared::cta state
// space and writing a predicate register:
//
//	tensormap.query.alloc_class_large.shared::cta.b1024 predicate, [desc];
func EmitQueryAllocClassLargeSharedCTA(predicate, desc string) (string, error) {
	return emitQueryAllocClassLargeSpace(predicate, desc, "shared::cta")
}

func emitQueryAllocClassLargeSpace(predicate, desc, space string) (string, error) {
	predicate = strings.TrimSpace(predicate)
	desc = trimBracketedOperand(desc)
	if predicate == "" {
		return "", errors.New("cudatma: empty predicate operand")
	}
	if desc == "" {
		return "", errors.New("cudatma: empty descriptor operand")
	}
	return fmt.Sprintf("tensormap.query.alloc_class_large.%s.b1024 %s, [%s];", space, predicate, desc), nil
}

// EmitWaitGroupAsyncProxy emits a PTX 9.5 cp.async.bulk.wait_group instruction
// with the .sync_restrict::proxy::async qualifier:
//
//	cp.async.bulk.wait_group.sync_restrict::proxy::async N;
//
// Per PTX ISA 9.5 Section 9.7.10.28.6.2, .sync_restrict::proxy::async waits
// only for bulk async-proxy operations without stalling the generic proxy, and
// cannot be combined with the .read modifier.
func EmitWaitGroupAsyncProxy(pending int) (string, error) {
	if pending < 0 || pending > maxWaitGroupPending {
		return "", fmt.Errorf("cudatma: wait_group pending count %d out of range [0, %d]", pending, maxWaitGroupPending)
	}
	return fmt.Sprintf("cp.async.bulk.wait_group.sync_restrict::proxy::async %d;", pending), nil
}

// EmitPrefetchTile2DL2 emits a PTX 9.5 2D tensor tile L2 prefetch instruction
// with an .L2::cache_hint eviction policy descriptor:
//
//	cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [desc, {c0, c1}], policy;
func EmitPrefetchTile2DL2(desc, c0, c1, policy string) (string, error) {
	desc = trimBracketedOperand(desc)
	c0 = strings.TrimSpace(c0)
	c1 = strings.TrimSpace(c1)
	policy = strings.TrimSpace(policy)
	if desc == "" {
		return "", errors.New("cudatma: empty descriptor operand")
	}
	if c0 == "" || c1 == "" {
		return "", errors.New("cudatma: empty 2D tile coordinate operand")
	}
	if policy == "" {
		return "", errors.New("cudatma: empty cache policy operand")
	}
	return fmt.Sprintf("cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%s, {%s, %s}], %s;", desc, c0, c1, policy), nil
}

// AuditTensormapReplaceAllocClass checks all instructions in m for PTX 9.5
// tensormap.replace.tile.global_address, cp.async.bulk.wait_group, and
// cp.async.bulk.prefetch rules:
//   - Any tensormap.replace instruction modifying global_address must include
//     an explicit .alloc_small, .alloc_large, or .alloc_same qualifier (PTX ISA
//     9.5 Section 9.7.10.29) so it does not silently reset the descriptor
//     allocation class to Small.
//   - Any cp.async.bulk.wait_group instruction with .sync_restrict::proxy::async
//     (PTX ISA 9.5 Section 9.7.10.28.6.2) must not also specify .read, and must
//     not execute while a preceding .bulk_group transfer is uncommitted (before
//     its cp.async.bulk.commit_group).
//   - Any cp.async.bulk.prefetch instruction must use the concrete
//     .L2::cache_hint modifier rather than the grammar placeholder
//     .level::cache_hint.
func AuditTensormapReplaceAllocClass(m *cudaptx.Module) error {
	if m == nil {
		return errors.New("cudatma: nil PTX module")
	}
	for _, k := range m.Kernels {
		uncommittedBulkCopy := false
		for _, inst := range k.Instructions {
			op := inst.Opcode
			switch {
			case strings.HasPrefix(op, "tensormap.") &&
				strings.Contains(op, ".replace.") &&
				strings.Contains(op, ".global_address"):
				if !strings.Contains(op, ".alloc_small.") &&
					!strings.Contains(op, ".alloc_large.") &&
					!strings.Contains(op, ".alloc_same.") {
					return fmt.Errorf(
						"cudatma: %s line %d: %q omits PTX 9.5 .alloc_class (.alloc_small, .alloc_large, or .alloc_same) and resets descriptor allocation class to Small",
						k.Name, inst.Line, op,
					)
				}
			case strings.HasPrefix(op, "cp.async.bulk") && strings.Contains(op, ".bulk_group"):
				uncommittedBulkCopy = true
			case strings.HasPrefix(op, "cp.async.bulk.commit_group"):
				uncommittedBulkCopy = false
			case strings.HasPrefix(op, "cp.async.bulk.wait_group") &&
				strings.Contains(op, ".sync_restrict::proxy::async"):
				if strings.Contains(op, ".read") {
					return fmt.Errorf(
						"cudatma: %s line %d: %q combines .read with .sync_restrict::proxy::async",
						k.Name, inst.Line, op,
					)
				}
				if uncommittedBulkCopy {
					return fmt.Errorf(
						"cudatma: %s line %d: %q precedes cp.async.bulk.commit_group while a .bulk_group transfer is uncommitted",
						k.Name, inst.Line, op,
					)
				}
			case strings.HasPrefix(op, "cp.async.bulk.prefetch") &&
				strings.Contains(op, ".level::cache_hint"):
				return fmt.Errorf(
					"cudatma: %s line %d: %q uses grammar placeholder .level::cache_hint; want .L2::cache_hint",
					k.Name, inst.Line, op,
				)
			}
		}
	}
	return nil
}

// verifyAsyncProxyWaitSASSPosition is a lowering-present check on nvdisasm SASS
// disassembly: it verifies that UBLKCP, DEPBAR, and a second UBLKCP appear in
// that order. Note that in the R2 ordering mutant (copy1, wait, commit, copy2)
// a no-op DEPBAR would still sit between the two UBLKCP instructions if emitted
// by ptxas (unmeasured), so this check verifies lowering presence rather than
// distinguishing R2; R2 is caught statically by PTX text order and
// AuditTensormapReplaceAllocClass.
func verifyAsyncProxyWaitSASSPosition(sass string) error {
	firstCopy := strings.Index(sass, "UBLKCP")
	if firstCopy < 0 {
		return errors.New("cudatma: SASS missing first UBLKCP instruction")
	}
	restAfterFirst := sass[firstCopy+len("UBLKCP"):]
	depbarRel := strings.Index(restAfterFirst, "DEPBAR")
	if depbarRel < 0 {
		return errors.New("cudatma: SASS missing DEPBAR after first UBLKCP")
	}
	restAfterDepbar := restAfterFirst[depbarRel+len("DEPBAR"):]
	secondCopyRel := strings.Index(restAfterDepbar, "UBLKCP")
	if secondCopyRel < 0 {
		return errors.New("cudatma: SASS missing second UBLKCP after DEPBAR")
	}
	return nil
}

// PTX95AllocClassFixtureSource returns a CUDA C++ kernel source string for
// sm_121a (and sm_100a / sm_103a / sm_120a) that exercises PTX 9.5
// tensormap.replace.tile.global_address.<alloc_class> (Section 9.7.10.29),
// tensormap.query.alloc_class_large, and a chained async-proxy copy
// synchronized by cp.async.bulk.wait_group.sync_restrict::proxy::async 0
// (Section 9.7.10.28.6.2).
//
// Because .sync_restrict::proxy::async orders prior async-proxy accesses before
// subsequent async-proxy accesses (not generic-proxy loads), the kernel chains:
//  1. First async-proxy write: cp.async.bulk.global.shared::cta.bulk_group from
//     smem_src to bulk_dst in global memory, followed by cp.async.bulk.commit_group.
//  2. Restricted wait: cp.async.bulk.wait_group.sync_restrict::proxy::async 0,
//     ordering the async-proxy write to bulk_dst before the next async-proxy read.
//  3. Second async-proxy read: cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes
//     from bulk_dst into a second shared buffer smem_dst, synchronized via mbarrier
//     before reading smem_dst[0] and smem_dst[3].
//
// The device data check on smem_dst[0] and smem_dst[3] is a positive control
// only: under the R2 ordering mutant (wait before commit_group) the second copy
// races the first on hardware (unmeasured and not expected to fail reliably on
// a single run); R2 is rejected statically by AuditTensormapReplaceAllocClass
// and the PTX text-order check.
//
// The kernel writes six words to out_status:
//   - out_status[0]: predicate result after .alloc_large replacement (expected 1)
//   - out_status[1]: predicate result after .alloc_same replacement following .alloc_large (expected 1)
//   - out_status[2]: predicate result after .alloc_small replacement (expected 0)
//   - out_status[3]: predicate result after .alloc_same replacement following .alloc_small (expected 0)
//   - out_status[4]: smem_dst[0] read after the chained async-proxy copy (expected 0x13579bdf)
//   - out_status[5]: smem_dst[3] read after the chained async-proxy copy (expected 0x76543210)
func PTX95AllocClassFixtureSource(target string) (string, error) {
	switch strings.TrimSpace(target) {
	case TargetSM100a, TargetSM103a, TargetSM120a, TargetSM121a:
	default:
		return "", fmt.Errorf("cudatma: PTX 9.5 alloc_class and async-proxy wait fixture target %q: %w", target, cudaerrors.ErrUnsupported)
	}
	replaceLarge, err := EmitReplaceGlobalAddressGlobal("%0", "%1", AllocLarge)
	if err != nil {
		return "", err
	}
	replaceSame, err := EmitReplaceGlobalAddressGlobal("%0", "%1", AllocSame)
	if err != nil {
		return "", err
	}
	replaceSmall, err := EmitReplaceGlobalAddressGlobal("%0", "%1", AllocSmall)
	if err != nil {
		return "", err
	}
	queryLarge, err := EmitQueryAllocClassLarge("p", "%0")
	if err != nil {
		return "", err
	}
	waitAsyncProxy, err := EmitWaitGroupAsyncProxy(0)
	if err != nil {
		return "", err
	}
	src := fmt.Sprintf(`extern "C" __global__ void cudatma_ptx95_alloc_class_and_async_proxy_probe(
    unsigned char* __restrict__ desc_global,
    const void* __restrict__ replacement_addr,
    unsigned int* __restrict__ bulk_dst,
    unsigned int* __restrict__ out_status
) {
    __shared__ __align__(16) unsigned int smem_src[4];
    __shared__ __align__(16) unsigned int smem_dst[4];
    __shared__ __align__(8) unsigned long long mbar;
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    unsigned int is_large_after_large = 0u;
    unsigned int is_large_after_same_large = 0u;
    unsigned int is_large_after_small = 1u;
    unsigned int is_large_after_same_small = 1u;
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  %s\n\t"
        "  fence.proxy.tensormap::generic.release.gpu;\n\t"
        "  %s\n\t"
        "  selp.u32 %%0, 1, 0, p;\n\t"
        "}"
        : "=r"(is_large_after_large)
        : "l"(desc_global), "l"(replacement_addr)
        : "memory"
    );
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  %s\n\t"
        "  fence.proxy.tensormap::generic.release.gpu;\n\t"
        "  %s\n\t"
        "  selp.u32 %%0, 1, 0, p;\n\t"
        "}"
        : "=r"(is_large_after_same_large)
        : "l"(desc_global), "l"(replacement_addr)
        : "memory"
    );
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  %s\n\t"
        "  fence.proxy.tensormap::generic.release.gpu;\n\t"
        "  %s\n\t"
        "  selp.u32 %%0, 1, 0, p;\n\t"
        "}"
        : "=r"(is_large_after_small)
        : "l"(desc_global), "l"(replacement_addr)
        : "memory"
    );
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  %s\n\t"
        "  fence.proxy.tensormap::generic.release.gpu;\n\t"
        "  %s\n\t"
        "  selp.u32 %%0, 1, 0, p;\n\t"
        "}"
        : "=r"(is_large_after_same_small)
        : "l"(desc_global), "l"(replacement_addr)
        : "memory"
    );

    smem_src[0] = 0x13579bdfu;
    smem_src[1] = 0x2468ace0u;
    smem_src[2] = 0xfedcba98u;
    smem_src[3] = 0x76543210u;
    smem_dst[0] = 0u;
    smem_dst[1] = 0u;
    smem_dst[2] = 0u;
    smem_dst[3] = 0u;
    unsigned int smem_src_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_src));
    unsigned int smem_dst_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    unsigned int mbar_addr = static_cast<unsigned int>(__cvta_generic_to_shared(&mbar));
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%%3], 1;\n\t"
        "fence.mbarrier_init.release.cluster;\n\t"
        "fence.proxy.async.shared::cta;\n\t"
        "cp.async.bulk.global.shared::cta.bulk_group [%%0], [%%1], 16;\n\t"
        "cp.async.bulk.commit_group;\n\t"
        "%s\n\t"
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%3], 16;\n\t"
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%%2], [%%0], 16, [%%3];\n\t"
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  WAIT_MBAR:\n\t"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%%3], 0;\n\t"
        "  @!p bra WAIT_MBAR;\n\t"
        "}\n\t"
        :: "l"(bulk_dst), "r"(smem_src_addr), "r"(smem_dst_addr), "r"(mbar_addr)
        : "memory"
    );

    out_status[0] = is_large_after_large;
    out_status[1] = is_large_after_same_large;
    out_status[2] = is_large_after_small;
    out_status[3] = is_large_after_same_small;
    out_status[4] = smem_dst[0];
    out_status[5] = smem_dst[3];
}
`,
		strings.ReplaceAll(replaceLarge, "%", "%%"),
		strings.ReplaceAll(queryLarge, "%", "%%"),
		strings.ReplaceAll(replaceSame, "%", "%%"),
		strings.ReplaceAll(queryLarge, "%", "%%"),
		strings.ReplaceAll(replaceSmall, "%", "%%"),
		strings.ReplaceAll(queryLarge, "%", "%%"),
		strings.ReplaceAll(replaceSame, "%", "%%"),
		strings.ReplaceAll(queryLarge, "%", "%%"),
		waitAsyncProxy,
	)
	src = strings.ReplaceAll(src, "[%%0], %%1;", "[%1], %2;")
	src = strings.ReplaceAll(src, "p, [%%0];", "p, [%1];")
	return src, nil
}

func trimBracketedOperand(op string) string {
	op = strings.TrimSpace(op)
	if strings.HasPrefix(op, "[") && strings.HasSuffix(op, "]") {
		op = strings.TrimSpace(op[1 : len(op)-1])
	}
	return op
}
