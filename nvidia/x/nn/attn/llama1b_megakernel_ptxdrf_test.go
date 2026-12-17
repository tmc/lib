package attn

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxdrf"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ring"
)

// Representative PTX lowered from the tile-ready sync primitives in
// llama1b_megakernel.go (mega_tile_signal / mega_tile_wait / eg_wait_ge).
// A consumer's thread 0 sets %p4 (c != 0u) when its bounded spin aborts,
// and every thread skips the tile on bar.red.or.pred over it
// (__syncthreads_or), as mega_tile_wait does on a device.
// MEGA_SLOT_RMSNORM = 1 (byte offset +8 on bar_slot);
// MEGA_SLOT_LM_HEAD = 8 (byte offset +64 on bar_slot).
const (
	// RMSNorm 1-to-N producer (CTA 0): multi-thread st.global.cg.f32 into
	// norm_out_global, CTA gather bar.sync 0, thread-0 fence.acq_rel.gpu +
	// epoch-tagged atomicMax/atomicAdd on bar_slot + MEGA_SLOT_RMSNORM (+8).
	llamaRMSNormProdGPUPTX = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry llama_rmsnorm_prod(
	.param .u64 tile_data,
	.param .u64 bar_slot,
	.param .u32 norm_epoch
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [tile_data];
	ld.param.u64 %rd2, [bar_slot];
	ld.param.u32 %r2, [norm_epoch];
	mov.f32 %f1, 0f3F800000;
	st.global.cg.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	fence.acq_rel.gpu;
	cvt.u64.u32 %rd4, %r2;
	shl.b64 %rd5, %rd4, 32;
	add.s64 %rd3, %rd2, 8;
	atom.global.max.u64 %rd6, [%rd3], %rd5;
	atom.global.add.u64 %rd7, [%rd3], 1;
L_done:
	ret;
}
`

	// RMSNorm 1-to-N consumer (CTAs 1..N-1): thread-0 bounded acquire-poll
	// loop (ld.acquire.gpu.global.u64) on bar_slot + 8, fence.acq_rel.gpu,
	// CTA broadcast bar.red.or.pred over the abort, then all-thread QKV
	// ld.global.cg.f32 unless it is set.
	llamaRMSNormConsGPUPTX = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry llama_rmsnorm_cons(
	.param .u64 tile_data,
	.param .u64 bar_slot,
	.param .u32 norm_epoch
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [tile_data];
	ld.param.u64 %rd2, [bar_slot];
	ld.param.u32 %r2, [norm_epoch];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p4, %r1, %r1;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_join;
	cvt.u64.u32 %rd4, %r2;
	shl.b64 %rd5, %rd4, 32;
	or.b64 %rd5, %rd5, 1;
	add.s64 %rd3, %rd2, 8;
	mov.u64 %rd6, 0;
L_spin:
	ld.acquire.gpu.global.u64 %rd7, [%rd3];
	setp.ge.u64 %p2, %rd7, %rd5;
	@%p2 bra L_acquired;
	add.u64 %rd6, %rd6, 1;
	setp.lt.u64 %p3, %rd6, 16777216;
	@%p3 bra L_spin;
	setp.eq.u32 %p4, %r1, %r1;
	bra L_join;
L_acquired:
	fence.acq_rel.gpu;
L_join:
	bar.red.or.pred %p5, 0, %p4;
	@%p5 bra L_abort;
	ld.global.cg.f32 %f1, [%rd1];
L_abort:
	ret;
}
`

	// RMSNorm 1-to-N consumer with rotated spin-wait loop (L_spin placed
	// textually after L_body, matching nvcc loop rotation on sm_80/sm_90).
	llamaRMSNormConsRotatedGPUPTX = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry llama_rmsnorm_cons_rotated(
	.param .u64 tile_data,
	.param .u64 bar_slot,
	.param .u32 norm_epoch
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [tile_data];
	ld.param.u64 %rd2, [bar_slot];
	ld.param.u32 %r2, [norm_epoch];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p4, %r1, %r1;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_join;
	cvt.u64.u32 %rd4, %r2;
	shl.b64 %rd5, %rd4, 32;
	or.b64 %rd5, %rd5, 1;
	add.s64 %rd3, %rd2, 8;
	mov.u64 %rd6, 0;
	bra L_spin;
L_body:
	ld.global.cg.f32 %f1, [%rd1];
	ret;
L_spin:
	ld.acquire.gpu.global.u64 %rd7, [%rd3];
	setp.ge.u64 %p2, %rd7, %rd5;
	@%p2 bra L_acquired;
	add.u64 %rd6, %rd6, 1;
	setp.lt.u64 %p3, %rd6, 16777216;
	@%p3 bra L_spin;
	setp.eq.u32 %p4, %r1, %r1;
	bra L_join;
L_acquired:
	fence.acq_rel.gpu;
L_join:
	bar.red.or.pred %p5, 0, %p4;
	@!%p5 bra L_body;
	ret;
}
`

	// LM-head N-to-1 fan-in producer (all CTAs): writes cta_best_val, CTA
	// gather bar.sync 0, thread-0 fence.acq_rel.gpu + epoch-tagged
	// atomicMax/atomicAdd on bar_slot + MEGA_SLOT_LM_HEAD (+64).
	llamaLMHeadProdGPUPTX = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry llama_lmhead_prod(
	.param .u64 tile_data,
	.param .u64 bar_slot
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [tile_data];
	ld.param.u64 %rd2, [bar_slot];
	mov.f32 %f1, 0f40000000;
	st.global.cg.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	fence.acq_rel.gpu;
	mov.u64 %rd5, 4294967296;
	add.s64 %rd3, %rd2, 64;
	atom.global.max.u64 %rd6, [%rd3], %rd5;
	atom.global.add.u64 %rd7, [%rd3], 1;
L_done:
	ret;
}
`

	// LM-head N-to-1 fan-in consumer (CTA 0): thread-0 bounded acquire-poll
	// loop on bar_slot + 64 waiting for (1<<32)|gridDim.x, fence.acq_rel.gpu,
	// CTA broadcast bar.red.or.pred over the abort, then ld.global.cg.f32
	// from cta_best_val unless it is set.
	llamaLMHeadConsGPUPTX = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry llama_lmhead_cons(
	.param .u64 tile_data,
	.param .u64 bar_slot,
	.param .u32 grid_ctas
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [tile_data];
	ld.param.u64 %rd2, [bar_slot];
	ld.param.u32 %r2, [grid_ctas];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p4, %r1, %r1;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_join;
	cvt.u64.u32 %rd4, %r2;
	or.b64 %rd5, %rd4, 4294967296;
	add.s64 %rd3, %rd2, 64;
	mov.u64 %rd6, 0;
L_spin:
	ld.acquire.gpu.global.u64 %rd7, [%rd3];
	setp.ge.u64 %p2, %rd7, %rd5;
	@%p2 bra L_acquired;
	add.u64 %rd6, %rd6, 1;
	setp.lt.u64 %p3, %rd6, 16777216;
	@%p3 bra L_spin;
	setp.eq.u32 %p4, %r1, %r1;
	bra L_join;
L_acquired:
	fence.acq_rel.gpu;
L_join:
	bar.red.or.pred %p5, 0, %p4;
	@%p5 bra L_abort;
	ld.global.cg.f32 %f1, [%rd1];
L_abort:
	ret;
}
`

	// LM-head N-to-1 consumer with rotated spin-wait loop.
	llamaLMHeadConsRotatedGPUPTX = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry llama_lmhead_cons_rotated(
	.param .u64 tile_data,
	.param .u64 bar_slot,
	.param .u32 grid_ctas
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [tile_data];
	ld.param.u64 %rd2, [bar_slot];
	ld.param.u32 %r2, [grid_ctas];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p4, %r1, %r1;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_join;
	cvt.u64.u32 %rd4, %r2;
	or.b64 %rd5, %rd4, 4294967296;
	add.s64 %rd3, %rd2, 64;
	mov.u64 %rd6, 0;
	bra L_spin;
L_body:
	ld.global.cg.f32 %f1, [%rd1];
	ret;
L_spin:
	ld.acquire.gpu.global.u64 %rd7, [%rd3];
	setp.ge.u64 %p2, %rd7, %rd5;
	@%p2 bra L_acquired;
	add.u64 %rd6, %rd6, 1;
	setp.lt.u64 %p3, %rd6, 16777216;
	@%p3 bra L_spin;
	setp.eq.u32 %p4, %r1, %r1;
	bra L_join;
L_acquired:
	fence.acq_rel.gpu;
L_join:
	bar.red.or.pred %p5, 0, %p4;
	@!%p5 bra L_body;
	ret;
}
`
)

// promotePTXToSysScope turns a GPU-scope fixture into the PTX the kernel
// emits with TileReadySysScope: system-scope fences and acquire polls, and
// the signal's atomicMax_system and atomicAdd_system as .sys atomics.
func promotePTXToSysScope(ptx string) string {
	s := strings.ReplaceAll(ptx, "fence.acq_rel.gpu;", "fence.acq_rel.sys;")
	s = strings.ReplaceAll(s, "ld.acquire.gpu.global.u64", "ld.acquire.sys.global.u64")
	return strings.ReplaceAll(s, "atom.global.", "atom.sys.global.")
}

// demotePTXAtomicsToGPUScope gives the signal atomics their default .gpu
// scope, as atomicMax and atomicAdd did in TileReadySysScope mode before
// it signalled with the _system atomics.
func demotePTXAtomicsToGPUScope(ptx string) string {
	return strings.ReplaceAll(ptx, "atom.sys.global.", "atom.global.")
}

func TestLlama1BMegakernelTileReadyPTXDRF(t *testing.T) {
	t.Run("source_contract", func(t *testing.T) {
		base := Llama32_1BConfig()
		cases := []struct {
			name     string
			sysScope bool
			spin     uint64
			want     []string
		}{
			{
				name:     "gpu_scope",
				sysScope: false,
				want: []string{
					"#define MEGA_TILE_READY_SYNC 1",
					"#define MEGA_TILE_SYS false",
					fmt.Sprintf("#define MEGA_SPIN_LIMIT %dull", DefaultSpinLimit),
					"fence.acq_rel.gpu;",
					"ld.acquire.gpu.global.u64",
					"mega_tile_fence_release<SYS>();",
					"mega_tile_fence_acquire<SYS>();",
					"atomicMax(slot, (unsigned long long)epoch << 32);",
					"atomicAdd(slot, (unsigned long long)n);",
					"eg_wait_ge<SYS>(slot, want, eg_now_ns() + MEGA_SYNC_BUDGET_NS, abort, MEGA_SPIN_LIMIT)",
					"STEPDESC_ABORT_SPIN_EXHAUSTED",
					"STEPDESC_ABORT_DEADLINE",
					"mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u);",
					"mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u, abort, where)",
					"mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, 1u);",
					"mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, gridDim.x, abort, MEGA_WHERE(10, 0))",
				},
			},
			{
				name:     "sys_scope",
				sysScope: true,
				spin:     2048,
				want: []string{
					"#define MEGA_TILE_READY_SYNC 1",
					"#define MEGA_TILE_SYS true",
					"#define MEGA_SPIN_LIMIT 2048ull",
					"fence.acq_rel.sys;",
					"ld.acquire.sys.global.u64",
					"atomicMax_system(slot, (unsigned long long)epoch << 32);",
					"atomicAdd_system(slot, (unsigned long long)n);",
					"mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u);",
					"mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u, abort, where)",
					"mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, 1u);",
					"mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, gridDim.x, abort, MEGA_WHERE(10, 0))",
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cfg := base
				cfg.TileReadySync = true
				cfg.TileReadySysScope = tc.sysScope
				cfg.SpinLimit = tc.spin
				src, _, err := LlamaDecodeMegakernelSource(cfg)
				if err != nil {
					t.Fatalf("LlamaDecodeMegakernelSource: %v", err)
				}
				for _, snippet := range tc.want {
					if !strings.Contains(src, snippet) {
						t.Errorf("emitted tile-ready CUDA source missing %q", snippet)
					}
				}
			})
		}
	})

	t.Run("valid_handoffs", func(t *testing.T) {
		gpuOpt := ptxdrf.HandoffOptions{
			MinScope:            ptxdrf.ScopeGPU,
			MultiThreadProducer: true,
			MultiThreadConsumer: true,
			SemParam:            "bar_slot",
			DataParam:           "tile_data",
		}
		sysOpt := gpuOpt
		sysOpt.MinScope = ptxdrf.ScopeSys

		cases := []struct {
			name      string
			prod      string
			cons      string
			opt       ptxdrf.HandoffOptions
			wantScope ptxdrf.MemScope
		}{
			{
				name:      "rmsnorm_1_to_N_gpu",
				prod:      llamaRMSNormProdGPUPTX,
				cons:      llamaRMSNormConsGPUPTX,
				opt:       gpuOpt,
				wantScope: ptxdrf.ScopeGPU,
			},
			{
				// A volatile poll is a relaxed system-scope read; the
				// fence.acq_rel.gpu after it makes an acquire pattern.
				// The fence follows each read: the checker's ordering
				// paths do not use the bar.red.or result, so a fence on
				// the success path alone leaves the abort path, which
				// skips the load, unfenced.
				name: "rmsnorm_1_to_N_gpu_volatile_poll",
				prod: llamaRMSNormProdGPUPTX,
				cons: strings.Replace(llamaRMSNormConsGPUPTX,
					"ld.acquire.gpu.global.u64 %rd7, [%rd3];",
					"ld.volatile.global.u64 %rd7, [%rd3];\n\tfence.acq_rel.gpu;", 1),
				opt:       gpuOpt,
				wantScope: ptxdrf.ScopeGPU,
			},
			{
				name:      "rmsnorm_1_to_N_gpu_rotated_spin",
				prod:      llamaRMSNormProdGPUPTX,
				cons:      llamaRMSNormConsRotatedGPUPTX,
				opt:       gpuOpt,
				wantScope: ptxdrf.ScopeGPU,
			},
			{
				name:      "rmsnorm_1_to_N_sys",
				prod:      promotePTXToSysScope(llamaRMSNormProdGPUPTX),
				cons:      promotePTXToSysScope(llamaRMSNormConsRotatedGPUPTX),
				opt:       sysOpt,
				wantScope: ptxdrf.ScopeSys,
			},
			{
				name:      "lmhead_N_to_1_gpu",
				prod:      llamaLMHeadProdGPUPTX,
				cons:      llamaLMHeadConsGPUPTX,
				opt:       gpuOpt,
				wantScope: ptxdrf.ScopeGPU,
			},
			{
				name:      "lmhead_N_to_1_gpu_rotated_spin",
				prod:      llamaLMHeadProdGPUPTX,
				cons:      llamaLMHeadConsRotatedGPUPTX,
				opt:       gpuOpt,
				wantScope: ptxdrf.ScopeGPU,
			},
			{
				name:      "lmhead_N_to_1_sys",
				prod:      promotePTXToSysScope(llamaLMHeadProdGPUPTX),
				cons:      promotePTXToSysScope(llamaLMHeadConsRotatedGPUPTX),
				opt:       sysOpt,
				wantScope: ptxdrf.ScopeSys,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				rep, err := ptxdrf.CheckTileHandoff([]byte(tc.prod), []byte(tc.cons), tc.opt)
				if err != nil {
					t.Fatalf("CheckTileHandoff: %v", err)
				}
				if rep.Verdict != ptxdrf.Proved || len(rep.Findings) != 0 {
					t.Fatalf("Verdict = %v, Findings = %+v; want %v with 0 findings", rep.Verdict, rep.Findings, ptxdrf.Proved)
				}
				if rep.ProducerSignalLine == 0 || rep.ConsumerAcquireLine == 0 {
					t.Errorf("signal/acquire lines = (%d, %d), want both non-zero", rep.ProducerSignalLine, rep.ConsumerAcquireLine)
				}
				if rep.ProducerScope < tc.wantScope || rep.ConsumerScope < tc.wantScope {
					t.Errorf("scopes = (prod:%s, cons:%s), want >= %s", rep.ProducerScope, rep.ConsumerScope, tc.wantScope)
				}
			})
		}
	})

	t.Run("mutated_handoffs", func(t *testing.T) {
		gpuOpt := ptxdrf.HandoffOptions{
			MinScope:            ptxdrf.ScopeGPU,
			MultiThreadProducer: true,
			MultiThreadConsumer: true,
			SemParam:            "bar_slot",
			DataParam:           "tile_data",
		}
		sysOpt := gpuOpt
		sysOpt.MinScope = ptxdrf.ScopeSys

		mustReplace := func(t *testing.T, src, old, repl string) string {
			t.Helper()
			if !strings.Contains(src, old) {
				t.Fatalf("mutation target %q not found in PTX fixture", old)
			}
			return strings.Replace(src, old, repl, 1)
		}

		cases := []struct {
			name     string
			prod     string
			cons     string
			opt      ptxdrf.HandoffOptions
			wantSide string
			wantKind ptxdrf.HandoffFindingKind
		}{
			{
				name:     "rmsnorm_drop_producer_release_fence",
				prod:     mustReplace(t, llamaRMSNormProdGPUPTX, "fence.acq_rel.gpu;", ""),
				cons:     llamaRMSNormConsGPUPTX,
				opt:      gpuOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingMissingRelease,
			},
			{
				name:     "rmsnorm_downgrade_producer_fence_to_cta",
				prod:     mustReplace(t, llamaRMSNormProdGPUPTX, "fence.acq_rel.gpu;", "fence.acq_rel.cta;"),
				cons:     llamaRMSNormConsGPUPTX,
				opt:      gpuOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingUnderscopedSync,
			},
			{
				name:     "rmsnorm_drop_producer_cta_gather",
				prod:     mustReplace(t, llamaRMSNormProdGPUPTX, "bar.sync 0;", ""),
				cons:     llamaRMSNormConsGPUPTX,
				opt:      gpuOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingMissingGather,
			},
			{
				name: "rmsnorm_drop_consumer_acquire_and_fence",
				prod: llamaRMSNormProdGPUPTX,
				cons: mustReplace(t,
					mustReplace(t, llamaRMSNormConsGPUPTX, "ld.acquire.gpu.global.u64", "ld.relaxed.gpu.global.u64"),
					"fence.acq_rel.gpu;", "",
				),
				opt:      gpuOpt,
				wantSide: "consumer",
				wantKind: ptxdrf.FindingWeakConsumerPoll,
			},
			{
				name: "rmsnorm_volatile_consumer_poll_no_fence",
				prod: llamaRMSNormProdGPUPTX,
				cons: mustReplace(t,
					mustReplace(t, llamaRMSNormConsGPUPTX, "ld.acquire.gpu.global.u64", "ld.volatile.global.u64"),
					"fence.acq_rel.gpu;", "",
				),
				opt:      gpuOpt,
				wantSide: "consumer",
				wantKind: ptxdrf.FindingWeakConsumerPoll,
			},
			{
				name: "rmsnorm_downgrade_consumer_to_cta",
				prod: llamaRMSNormProdGPUPTX,
				cons: mustReplace(t,
					mustReplace(t, llamaRMSNormConsGPUPTX, "ld.acquire.gpu.global.u64", "ld.acquire.cta.global.u64"),
					"fence.acq_rel.gpu;", "fence.acq_rel.cta;",
				),
				opt:      gpuOpt,
				wantSide: "consumer",
				wantKind: ptxdrf.FindingUnderscopedSync,
			},
			{
				name:     "rmsnorm_drop_consumer_cta_broadcast",
				prod:     llamaRMSNormProdGPUPTX,
				cons:     mustReplace(t, llamaRMSNormConsGPUPTX, "bar.red.or.pred %p5, 0, %p4;", "mov.pred %p5, %p4;"),
				opt:      gpuOpt,
				wantSide: "consumer",
				wantKind: ptxdrf.FindingMissingBroadcast,
			},
			{
				name:     "lmhead_drop_producer_release_fence",
				prod:     mustReplace(t, llamaLMHeadProdGPUPTX, "fence.acq_rel.gpu;", ""),
				cons:     llamaLMHeadConsGPUPTX,
				opt:      gpuOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingMissingRelease,
			},
			{
				name:     "lmhead_downgrade_producer_fence_to_cta",
				prod:     mustReplace(t, llamaLMHeadProdGPUPTX, "fence.acq_rel.gpu;", "fence.acq_rel.cta;"),
				cons:     llamaLMHeadConsRotatedGPUPTX,
				opt:      gpuOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingUnderscopedSync,
			},
			{
				name: "lmhead_drop_consumer_acquire_and_fence",
				prod: llamaLMHeadProdGPUPTX,
				cons: mustReplace(t,
					mustReplace(t, llamaLMHeadConsRotatedGPUPTX, "ld.acquire.gpu.global.u64", "ld.relaxed.gpu.global.u64"),
					"fence.acq_rel.gpu;", "",
				),
				opt:      gpuOpt,
				wantSide: "consumer",
				wantKind: ptxdrf.FindingWeakConsumerPoll,
			},
			// TileReadySysScope with the signal's .gpu atomics (atomicMax
			// and atomicAdd), as the kernel had it. Observation order
			// needs the signal and the poll to be morally strong (PTX
			// 8.7, 8.9.2), so after fence.acq_rel.sys the hand-off holds
			// for a consumer on the same GPU but not for one outside it,
			// which MinScope sys allows.
			{
				name:     "rmsnorm_1_to_N_sys_gpu_signal_atomics",
				prod:     demotePTXAtomicsToGPUScope(promotePTXToSysScope(llamaRMSNormProdGPUPTX)),
				cons:     promotePTXToSysScope(llamaRMSNormConsRotatedGPUPTX),
				opt:      sysOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingUnderscopedSync,
			},
			{
				name:     "lmhead_N_to_1_sys_gpu_signal_atomics",
				prod:     demotePTXAtomicsToGPUScope(promotePTXToSysScope(llamaLMHeadProdGPUPTX)),
				cons:     promotePTXToSysScope(llamaLMHeadConsRotatedGPUPTX),
				opt:      sysOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingUnderscopedSync,
			},
			{
				name:     "gpu_scope_rejected_under_sys_requirement",
				prod:     llamaRMSNormProdGPUPTX,
				cons:     llamaRMSNormConsGPUPTX,
				opt:      sysOpt,
				wantSide: "producer",
				wantKind: ptxdrf.FindingUnderscopedSync,
			},
			{
				name:     "mismatched_slot_offset_rmsnorm_vs_lmhead",
				prod:     llamaRMSNormProdGPUPTX,
				cons:     llamaLMHeadConsGPUPTX,
				opt:      gpuOpt,
				wantSide: "handoff",
				wantKind: ptxdrf.FindingSemaphoreMismatch,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				rep, err := ptxdrf.CheckTileHandoff([]byte(tc.prod), []byte(tc.cons), tc.opt)
				if err != nil {
					t.Fatalf("CheckTileHandoff: %v", err)
				}
				if rep.Verdict != ptxdrf.Racy {
					t.Fatalf("Verdict = %v, want %v (findings = %+v)", rep.Verdict, ptxdrf.Racy, rep.Findings)
				}
				found := false
				for _, f := range rep.Findings {
					if f.Side == tc.wantSide && f.Kind == tc.wantKind {
						found = true
						break
					}
				}
				if !found {
					t.Errorf("findings = %+v, want finding with Side=%q Kind=%q", rep.Findings, tc.wantSide, tc.wantKind)
				}
			})
		}
	})
}

// ptxdrfNativeHarnessEntries appends thin __global__ entry wrappers to the
// real emitted LlamaDecodeMegakernelSource so nvcc compiles the exact
// mega_tile_signal<MEGA_TILE_SYS> and mega_tile_wait<MEGA_TILE_SYS> device
// helpers into standalone producer/consumer PTX entries for CheckTileHandoff.
const ptxdrfNativeHarnessEntries = `
extern "C" __global__ void ptxdrf_rmsnorm_prod(
    float* norm_out,
    unsigned long long* bar_slot,
    unsigned int norm_epoch
) {
    mega_st_cg(norm_out + threadIdx.x, 1.0f);
    mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u);
}

extern "C" __global__ void ptxdrf_rmsnorm_cons(
    const float* norm_out,
    unsigned long long* bar_slot,
    unsigned int norm_epoch,
    float* dst
) {
    if (mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u, nullptr, MEGA_WHERE(1, 0)) != 0u) {
        return;
    }
    dst[threadIdx.x] = mega_ld_cg(norm_out + threadIdx.x);
}

extern "C" __global__ void ptxdrf_lmhead_prod(
    float* cta_best_val,
    unsigned long long* bar_slot
) {
    mega_st_cg(cta_best_val + threadIdx.x, 2.0f);
    mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, 1u);
}

extern "C" __global__ void ptxdrf_lmhead_cons(
    const float* cta_best_val,
    unsigned long long* bar_slot,
    unsigned int expected_ctas,
    float* dst
) {
    if (expected_ctas == 0u) {
        return;
    }
    if (mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, expected_ctas, nullptr, MEGA_WHERE(10, 0)) != 0u) {
        return;
    }
    dst[threadIdx.x] = mega_ld_cg(cta_best_val + threadIdx.x);
}
`

func TestLlama1BMegakernelTileReadyPTXDRFNative(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_PTXDRF_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_PTXDRF_NATIVE_TEST=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	nvcc, _ := cudatest.NVCC(t)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	tmpBase := filepath.Join(home, "tmp")
	if err := os.MkdirAll(tmpBase, 0o755); err != nil {
		t.Fatalf("MkdirAll(%s): %v", tmpBase, err)
	}
	dir, err := os.MkdirTemp(tmpBase, "llama1b-ptxdrf-")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(ring.Header), 0o644); err != nil {
		t.Fatalf("write cudaprofile.cuh: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		t.Fatalf("write iket.cuh: %v", err)
	}

	modes := []struct {
		name      string
		sysScope  bool
		wantScope ptxdrf.MemScope
	}{
		{name: "gpu_scope", sysScope: false, wantScope: ptxdrf.ScopeGPU},
		{name: "sys_scope", sysScope: true, wantScope: ptxdrf.ScopeSys},
	}

	for _, mode := range modes {
		t.Run(mode.name, func(t *testing.T) {
			cfg := Llama32_1BConfig()
			cfg.TileReadySync = true
			cfg.TileReadySysScope = mode.sysScope

			src, entry, err := LlamaDecodeMegakernelSource(cfg)
			if err != nil {
				t.Fatalf("LlamaDecodeMegakernelSource: %v", err)
			}

			cuPath := filepath.Join(dir, "llama1b_tile_ready_"+mode.name+".cu")
			ptxPath := filepath.Join(dir, "llama1b_tile_ready_"+mode.name+".ptx")
			if err := os.WriteFile(cuPath, []byte(src+ptxdrfNativeHarnessEntries), 0o644); err != nil {
				t.Fatalf("write %s: %v", cuPath, err)
			}

			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()

			cmd := exec.CommandContext(ctx, nvcc, "-ptx", "-arch=sm_80", "-I", dir, "-o", ptxPath, cuPath)
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			if err := cmd.Run(); err != nil {
				t.Fatalf("nvcc -ptx (%s): %v\n%s", mode.name, err, stderr.String())
			}

			ptxBytes, err := os.ReadFile(ptxPath)
			if err != nil {
				t.Fatalf("read %s: %v", ptxPath, err)
			}

			// Verify the full emitted megakernel entry is present and parses cleanly.
			mod, err := ptxast.Parse(ptxBytes)
			if err != nil {
				t.Fatalf("ptxast.Parse(%s): %v", mode.name, err)
			}
			foundMain := false
			for _, d := range mod.Decls {
				if fn, ok := d.(*ptxast.Func); ok && fn.Entry && fn.Name == entry {
					foundMain = true
					break
				}
			}
			if !foundMain {
				t.Fatalf("compiled PTX missing main megakernel entry %q", entry)
			}

			handoffs := []struct {
				name string
				prod string
				cons string
			}{
				{name: "rmsnorm_1_to_N", prod: "ptxdrf_rmsnorm_prod", cons: "ptxdrf_rmsnorm_cons"},
				{name: "lmhead_N_to_1", prod: "ptxdrf_lmhead_prod", cons: "ptxdrf_lmhead_cons"},
			}
			for _, h := range handoffs {
				t.Run(h.name, func(t *testing.T) {
					rep, err := ptxdrf.CheckTileHandoff(ptxBytes, nil, ptxdrf.HandoffOptions{
						ProducerEntry:       h.prod,
						ConsumerEntry:       h.cons,
						MinScope:            mode.wantScope,
						MultiThreadProducer: true,
						MultiThreadConsumer: true,
					})
					if err != nil {
						t.Fatalf("CheckTileHandoff(%s->%s): %v", h.prod, h.cons, err)
					}
					if rep.Verdict != ptxdrf.Proved || len(rep.Findings) != 0 {
						t.Fatalf("Verdict = %v, Findings = %+v; want %v with 0 findings", rep.Verdict, rep.Findings, ptxdrf.Proved)
					}
					if rep.ProducerScope < mode.wantScope || rep.ConsumerScope < mode.wantScope {
						t.Errorf("scopes = (prod:%s, cons:%s), want >= %s", rep.ProducerScope, rep.ConsumerScope, mode.wantScope)
					}
				})
			}
		})
	}
}

// tileWaitAbortHarness launches a consumer of the real mega_tile_wait on
// 2 CTAs of 128 threads. Each thread past the wait counts itself in
// reads and copies the tile into dst. With argument "signal" the slot is
// set beforehand, so the wait succeeds; otherwise nothing signals it and
// the wait must give up. It prints the abort record, reads, and how many
// dst entries changed.
const tileWaitAbortHarness = `
#include <cstdio>
#include <cstring>

extern "C" __global__ void ptxdrf_tile_wait_abort(
    const float* tile,
    unsigned long long* bar_slot,
    unsigned int* abort,
    unsigned int* reads,
    float* dst
) {
    if (mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, 1u, 1u, abort, MEGA_WHERE(1, 3)) != 0u) {
        return;
    }
    atomicAdd(reads, 1u);
    dst[blockIdx.x * blockDim.x + threadIdx.x] = mega_ld_cg(tile + threadIdx.x);
}

int main(int argc, char** argv) {
    const int grid = 2, block = 128, words = 4 + 256;
    const bool signal = argc > 1 && strcmp(argv[1], "signal") == 0;
    float *tile, *dst;
    unsigned long long* slot;
    unsigned int *abort, *reads;
    if (cudaMalloc(&tile, block * sizeof(float)) || cudaMalloc(&dst, grid * block * sizeof(float)) ||
        cudaMalloc(&slot, 64 * sizeof(unsigned long long)) || cudaMalloc(&abort, words * sizeof(unsigned int)) ||
        cudaMalloc(&reads, sizeof(unsigned int))) {
        fprintf(stderr, "cudaMalloc failed\n");
        return 2;
    }
    float h[256];
    for (int i = 0; i < block; i++) h[i] = 7.0f;
    cudaMemcpy(tile, h, block * sizeof(float), cudaMemcpyHostToDevice);
    for (int i = 0; i < grid * block; i++) h[i] = -1.0f;
    cudaMemcpy(dst, h, grid * block * sizeof(float), cudaMemcpyHostToDevice);
    unsigned long long s[64] = {0};
    if (signal) s[MEGA_SLOT_RMSNORM] = (1ull << 32) | 1ull;
    cudaMemcpy(slot, s, sizeof s, cudaMemcpyHostToDevice);
    cudaMemset(abort, 0, words * sizeof(unsigned int));
    cudaMemset(reads, 0, sizeof(unsigned int));
    ptxdrf_tile_wait_abort<<<grid, block>>>(tile, slot, abort, reads, dst);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "kernel: %s\n", cudaGetErrorString(err));
        return 3;
    }
    unsigned int w[4 + 256], r;
    cudaMemcpy(w, abort, sizeof w, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r, reads, sizeof r, cudaMemcpyDeviceToHost);
    cudaMemcpy(h, dst, grid * block * sizeof(float), cudaMemcpyDeviceToHost);
    int changed = 0;
    for (int i = 0; i < grid * block; i++) changed += h[i] != -1.0f;
    printf("ABORT");
    for (int i = 0; i < 4 + grid; i++) printf(" %u", w[i]);
    printf("\nREADS %u\nCHANGED %d\n", r, changed);
    return 0;
}
`

// TestLlama1BMegakernelTileWaitAbortNative runs mega_tile_wait on a
// device with nothing signalling the slot: every thread must see the
// abort, none may read the tile, and the host must decode the abort
// record. The same launch with the slot signalled is the control.
func TestLlama1BMegakernelTileWaitAbortNative(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_PTXDRF_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_PTXDRF_NATIVE_TEST=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	nvcc, _ := cudatest.NVCC(t)

	dir := t.TempDir()
	for name, body := range map[string]string{"cudaprofile.cuh": ring.Header, "iket.cuh": iket.Header} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfg := Llama32_1BConfig()
	cfg.TileReadySync = true
	cfg.BarrierTimeout = time.Millisecond
	src, _, err := LlamaDecodeMegakernelSource(cfg)
	if err != nil {
		t.Fatalf("LlamaDecodeMegakernelSource: %v", err)
	}
	cuPath := filepath.Join(dir, "tile_wait_abort.cu")
	binPath := filepath.Join(dir, "tile_wait_abort")
	if err := os.WriteFile(cuPath, []byte(src+tileWaitAbortHarness), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	build := exec.CommandContext(ctx, nvcc, "-O2", "-arch=native", "-I", dir, "-o", binPath, cuPath)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("nvcc: %v\n%s", err, out)
	}

	run := func(t *testing.T, args ...string) (words []uint32, reads, changed int) {
		t.Helper()
		out, err := exec.CommandContext(ctx, binPath, args...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s %v: %v\n%s", binPath, args, err, out)
		}
		t.Logf("device output:\n%s", out)
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			f := strings.Fields(line)
			switch {
			case len(f) > 1 && f[0] == "ABORT":
				for _, x := range f[1:] {
					var v uint32
					fmt.Sscan(x, &v)
					words = append(words, v)
				}
			case len(f) == 2 && f[0] == "READS":
				fmt.Sscan(f[1], &reads)
			case len(f) == 2 && f[0] == "CHANGED":
				fmt.Sscan(f[1], &changed)
			}
		}
		if len(words) != 6 {
			t.Fatalf("abort record has %d words, want 6:\n%s", len(words), out)
		}
		return words, reads, changed
	}

	t.Run("signalled", func(t *testing.T) {
		w, reads, changed := run(t, "signal")
		if w[0] != 0 || w[1] != 0 {
			t.Errorf("abort record %v: cause or where set on a signalled slot", w)
		}
		if reads != 256 || changed != 256 {
			t.Errorf("reads=%d changed=%d, want 256 and 256", reads, changed)
		}
	})
	t.Run("timeout", func(t *testing.T) {
		w, reads, changed := run(t)
		if reads != 0 || changed != 0 {
			t.Errorf("reads=%d changed=%d after an aborted wait, want 0 and 0", reads, changed)
		}
		e := abortError(w, 2)
		t.Logf("host decode: %v", e)
		if !errors.Is(e, ErrBarrierTimeout) && !errors.Is(e, ErrSpinExhausted) {
			t.Errorf("cause %d (%v), want deadline or spin exhausted", e.Cause, e)
		}
		// A CTA that starts after the other raised the cause records
		// no epoch, so it may be listed missing at epoch 0.
		if e.Barrier != "attn_norm" || e.Layer != 3 || e.Epoch != 1 || e.Arrived != 0 {
			t.Errorf("decoded %+v, want attn_norm layer 3 epoch 1, 0 arrived", *e)
		}
		for _, m := range e.Missing {
			if m.Epoch != 0 {
				t.Errorf("missing CTA %d at epoch %d, want epoch 0", m.CTA, m.Epoch)
			}
		}
	})
}
