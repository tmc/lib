package nvl72

import (
	"fmt"
	"strings"
)

// Operation identifies an emitted fabric kernel. Reductions add uint32 values
// modulo 2^32. PullReduce requires a multicast endpoint with pull support.
type Operation string

// Supported fabric operations.
const (
	Put        Operation = "put"
	Get        Operation = "get"
	Reduce     Operation = "red"
	PullReduce Operation = "pullred"
)

// Plan describes a single-CTA transfer. Bytes must be a positive multiple of
// 16 and at most 32768. Each launch uses exactly one block of 32 threads.
// The buffer is a global pointer; offset addresses endpoint resources. Both
// must be 16-byte aligned. The endpoint range must contain the entire transfer.
type FabricPlan struct {
	Operation Operation
	Bytes     int
	Target    string
}

// EmitPTX returns a standalone PTX 9.5 kernel named fabric_transfer. Parameters
// are (global buffer:u64, endpoint:u32, offset:u64, status:u64). Status points
// to two uint32 words (failure predicate, opaque report byte). A failed read
// does not copy its undefined shared-memory result to the global buffer.
// Compiler assembly and device execution are separate qualification gates.
func (p FabricPlan) EmitPTX() (string, error) {
	if p.Bytes <= 0 || p.Bytes%16 != 0 || p.Bytes > 32768 {
		return "", fmt.Errorf("cudafabric: bytes %d must be a multiple of 16 in [16, 32768]", p.Bytes)
	}
	switch p.Target {
	case "sm_100a", "sm_103a", "sm_121a":
	default:
		return "", fmt.Errorf("cudafabric: unsupported emission target %q", p.Target)
	}
	var inst string
	tx := p.Bytes
	switch p.Operation {
	case Put:
		inst = "fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 [%le, %off], [buf], %d, [bar];"
		tx /= 16
	case Get:
		inst = "fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes.mbarrier::report::fabric.relaxed.sys.b128 [buf], [%le, %off], %d, [bar];"
	case Reduce:
		inst = "fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u32 [%le, %off], [buf], %d, [bar];"
		tx /= 16
	case PullReduce:
		inst = "fabric.try_pullred.async.multimem.shared::cta.mbarrier::complete_tx::bytes.mbarrier::report::fabric.relaxed.sys.add.u32.sync [buf], [%le, %off], %d, [bar], 0xffffffff;"
	default:
		return "", fmt.Errorf("cudafabric: unknown operation %q", p.Operation)
	}
	// Percent signs in the instruction are PTX registers, not format directives.
	inst = strings.ReplaceAll(inst, "%d", fmt.Sprint(p.Bytes))
	var b strings.Builder
	fmt.Fprintf(&b, ".version 9.5\n.target %s\n.address_size 64\n", p.Target)
	fmt.Fprintf(&b, `.visible .entry fabric_transfer(.param .u64 buffer, .param .u32 endpoint, .param .u64 offset, .param .u64 status) {
 .reg .pred %%leader, %%done, %%failed, %%again;
 .reg .b8 %%report;
 .reg .b32 %%thread, %%le, %%i, %%word, %%flag, %%report32, %%base, %%smem;
 .reg .b64 %%ptr, %%off, %%status, %%state, %%addr, %%delta;
 .shared .align 8 .b64 bar;
 .shared .align 16 .b8 buf[%d];
 ld.param.u64 %%ptr, [buffer];
 ld.param.u32 %%le, [endpoint];
 ld.param.u64 %%off, [offset];
 ld.param.u64 %%status, [status];
 cvta.to.global.u64 %%ptr, %%ptr;
 cvta.to.global.u64 %%status, %%status;
 mov.u32 %%base, buf;
 mov.u32 %%thread, %%tid.x;
 setp.eq.u32 %%leader, %%thread, 0;
 @!%%leader bra INITIALIZED;
 mbarrier.init.layout::v1.shared::cta.b64 [bar], 1;
`, p.Bytes)
	if p.Operation == Put || p.Operation == Reduce {
		fmt.Fprintf(&b, ` mov.u32 %%i, 0;
LOAD:
 cvt.u64.u32 %%delta, %%i;
 add.u64 %%addr, %%ptr, %%delta;
 ld.global.u32 %%word, [%%addr];
 add.u32 %%smem, %%base, %%i;
 st.shared.u32 [%%smem], %%word;
 add.u32 %%i, %%i, 4;
 setp.lt.u32 %%again, %%i, %d;
 @%%again bra LOAD;
 fence.proxy.async.shared::cta;
`, p.Bytes)
	}
	b.WriteString("INITIALIZED:\n bar.sync 0;\n")
	if p.Operation != PullReduce {
		b.WriteString(" @!%leader bra SUBMITTED;\n")
	}
	b.WriteString(" " + inst + "\n fabric.submit.commit_group;\n fabric.wait.sync_restrict::read 0;\n")
	b.WriteString("SUBMITTED:\n bar.sync 0;\n @!%leader bra FINISHED;\n")
	fmt.Fprintf(&b, ` mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %%state, [bar], %d;
WAIT:
 mbarrier.try_wait.phase_type::primary.acquire.cta.shared::cta.b64 %%done|%%failed, %%report, [bar], %%state;
 @!%%done bra WAIT;
 selp.u32 %%flag, 1, 0, %%failed;
 cvt.u32.u8 %%report32, %%report;
 st.global.u32 [%%status], %%flag;
 st.global.u32 [%%status+4], %%report32;
 @%%failed bra CLEANUP;
`, tx)
	if p.Operation == Get || p.Operation == PullReduce {
		fmt.Fprintf(&b, ` mov.u32 %%i, 0;
STORE:
 add.u32 %%smem, %%base, %%i;
 ld.shared.u32 %%word, [%%smem];
 cvt.u64.u32 %%delta, %%i;
 add.u64 %%addr, %%ptr, %%delta;
 st.global.u32 [%%addr], %%word;
 add.u32 %%i, %%i, 4;
 setp.lt.u32 %%again, %%i, %d;
 @%%again bra STORE;
`, p.Bytes)
	}
	b.WriteString("CLEANUP:\n mbarrier.inval.shared::cta.b64 [bar];\nFINISHED:\n bar.sync 0;\n ret;\n}\n")
	return b.String(), nil
}
