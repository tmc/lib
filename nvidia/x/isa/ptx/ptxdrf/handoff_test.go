package ptxdrf_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxdrf"
)

const (
	// P1: CTA gather + single-thread release atomic.
	prodP1 = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`

	// P2: CTA gather + single-thread release fence + relaxed atomic.
	prodP2 = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	fence.acq_rel.gpu;
	atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`

	// P2 with membar.gl + plain atom.global.add.
	prodP2Membar = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	membar.gl;
	atom.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`

	// P3: Per-lane fence.sc.gpu + CTA gather + thread-0 atomic (cudamega style).
	prodP3 = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	fence.sc.gpu;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`

	// P1 with st.release.gpu.global.u32 semaphore signal.
	prodStRelease = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	st.release.gpu.global.u32 [%rd2], 1;
L_done:
	ret;
}
`

	// Producer with .sys scope.
	prodSys = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.release.sys.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`

	// Producer persistent loop over tiles (back-edge must not trigger M5).
	prodPersistentLoop = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<6>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r3, 0;
L_tile:
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_next;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
L_next:
	add.u32 %r3, %r3, 1;
	setp.lt.u32 %p2, %r3, 4;
	@%p2 bra L_tile;
	ret;
}
`

	// Producer using TMA cp.async.bulk.tensor with fence.proxy.async.global.
	prodAsyncTensorValid = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(
	.param .u64 tmap,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<4>;
	.shared .align 16 .b8 smem[1024];
	ld.param.u64 %rd1, [tmap];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	mov.u32 %r3, 0;
	mov.u32 %r4, 0;
	cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r3, %r4}], [smem];
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	fence.proxy.async.global;
	bar.sync 0;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`

	// C1: Single-thread acquire spin + CTA broadcast + tile load.
	consC1 = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_after:
	bar.sync 0;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// C2: Single-thread relaxed spin + fence.acq_rel.gpu + CTA broadcast + tile load.
	consC2 = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.relaxed.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
	fence.acq_rel.gpu;
L_after:
	bar.sync 0;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// C2 with membar.gl.
	consC2Membar = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.relaxed.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
	membar.gl;
L_after:
	bar.sync 0;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// C3: All-thread acquire spin (no bar.sync required for visibility).
	consC3 = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// Consumer using atom.acquire.gpu.global.add.u32.
	consAtomAcquire = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	atom.acquire.gpu.global.add.u32 %r2, [%rd2], 0;
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// Consumer with .sys scope.
	consSys = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.acquire.sys.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_after:
	bar.sync 0;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// Rotated loop consumer: spin-wait block appears textually AFTER tile load,
	// as nvcc emits on sm_80/sm_90. CFG execution order is entry -> L_spin -> L_body.
	consRotatedLoop = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(
	.param .u64 data,
	.param .u64 sem
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_join;
	bra L_spin;
L_body:
	ld.global.f32 %f1, [%rd1];
	ret;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_join:
	bar.sync 0;
	bra L_body;
}
`
)

func TestCheckTileHandoffValid(t *testing.T) {
	mtOpt := ptxdrf.HandoffOptions{
		MultiThreadProducer: true,
		MultiThreadConsumer: true,
	}
	semOpt := mtOpt
	semOpt.SemParam, semOpt.DataParam = "sem", "data"
	cases := []struct {
		name string
		prod string
		cons string
		opt  ptxdrf.HandoffOptions
	}{
		{name: "P1_C1", prod: prodP1, cons: consC1, opt: mtOpt},
		{name: "P2_C2", prod: prodP2, cons: consC2, opt: mtOpt},
		{name: "P2_membar_C2_membar", prod: prodP2Membar, cons: consC2Membar, opt: mtOpt},
		// PTX 8.4.2: a volatile read is a relaxed read at system scope,
		// so a volatile poll followed by an acquire fence is an acquire
		// pattern (PTX 8.8).
		// An atom without .sem or .scope is .relaxed.gpu, a strong write,
		// and a volatile store is a relaxed system-scope one, so either
		// after the release fence is a release pattern (PTX 8.8).
		{name: "P2_default_atom_C2", prod: strings.Replace(prodP2, "atom.relaxed.gpu.global.add.u32", "atom.global.add.u32", 1), cons: consC2, opt: mtOpt},
		{name: "P2_volatile_store_C2", prod: strings.Replace(prodP2, "atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;", "st.volatile.global.u32 [%rd2], 1;", 1), cons: consC2, opt: semOpt},
		{name: "P2_C2_volatile_poll", prod: prodP2, cons: strings.Replace(consC2, "ld.relaxed.gpu.global.u32", "ld.volatile.global.u32", 1), opt: mtOpt},
		// fence.release before the signal and fence.acquire after the
		// poll make the same patterns as fence.acq_rel (PTX 8.8); fence
		// with no .sem is fence.acq_rel (9.7.15.4). The litmus tests
		// fences/mp-release-gpu-relaxed-poll-fence-acquire-gpu and
		// fences/mp-fence-release-gpu-relaxed-flag-acquire-poll
		// (Lachesis, program clean) use them.
		{name: "P2_release_fence_C2", prod: strings.Replace(prodP2, "fence.acq_rel.gpu;", "fence.release.gpu;", 1), cons: consC2, opt: mtOpt},
		{name: "P2_C2_acquire_fence", prod: prodP2, cons: strings.Replace(consC2, "fence.acq_rel.gpu;", "fence.acquire.gpu;", 1), opt: mtOpt},
		{name: "P2_default_fence_C2_default_fence", prod: strings.Replace(prodP2, "fence.acq_rel.gpu;", "fence.gpu;", 1),
			cons: strings.Replace(consC2, "fence.acq_rel.gpu;", "fence.gpu;", 1), opt: mtOpt},
		{name: "P3_cudamega_C1", prod: prodP3, cons: consC1, opt: mtOpt},
		{name: "P1_C3_all_thread_spin", prod: prodP1, cons: consC3, opt: mtOpt},
		{name: "P1_st_release_C1_atom_acquire", prod: prodStRelease, cons: consAtomAcquire, opt: mtOpt},
		{
			name: "sys_scope_under_sys_min",
			prod: prodSys,
			cons: consSys,
			opt: ptxdrf.HandoffOptions{
				MinScope:            ptxdrf.ScopeSys,
				MultiThreadProducer: true,
				MultiThreadConsumer: true,
			},
		},
		{name: "sys_scope_under_gpu_min", prod: prodSys, cons: consSys, opt: mtOpt},
		{name: "rotated_loop_consumer", prod: prodP1, cons: consRotatedLoop, opt: mtOpt},
		{name: "persistent_producer_loop", prod: prodPersistentLoop, cons: consC1, opt: mtOpt},
		{name: "async_tensor_with_proxy_fence", prod: prodAsyncTensorValid, cons: consC1, opt: mtOpt},
		{
			name: "explicit_param_names",
			prod: prodP1,
			cons: consC1,
			opt: ptxdrf.HandoffOptions{
				MultiThreadProducer: true,
				MultiThreadConsumer: true,
				SemParam:            "sem",
				DataParam:           "data",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := ptxdrf.CheckTileHandoff([]byte(tc.prod), []byte(tc.cons), tc.opt)
			if err != nil {
				t.Fatalf("CheckTileHandoff error: %v", err)
			}
			if rep.Verdict != ptxdrf.Proved {
				t.Fatalf("Verdict = %v, want %v; findings = %+v", rep.Verdict, ptxdrf.Proved, rep.Findings)
			}
			if rep.ProducerSignalLine == 0 || rep.ConsumerAcquireLine == 0 {
				t.Errorf("expected non-zero signal/acquire lines, got prod=%d cons=%d",
					rep.ProducerSignalLine, rep.ConsumerAcquireLine)
			}
		})
	}
}

func TestCheckTileHandoffMutations(t *testing.T) {
	mtOpt := ptxdrf.HandoffOptions{
		MultiThreadProducer: true,
		MultiThreadConsumer: true,
	}
	semOpt := mtOpt
	semOpt.SemParam, semOpt.DataParam = "sem", "data"

	// M1: missing release fence before relaxed/plain atomic increment.
	m1Relaxed := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`
	m1Plain := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	atom.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`
	m1BypassFence := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem, .param .u32 flag)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	ld.param.u32 %r3, [flag];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	setp.ne.u32 %p1, %r3, 0;
	@%p1 bra L_sig;
	fence.acq_rel.gpu;
L_sig:
	atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`

	// M2: under-scoped .cta or .cluster sync.
	m2ProdCTA := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	atom.release.cta.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`
	m2ProdClusterFence := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	fence.acq_rel.cluster;
	atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`
	m2ProdMembarCTA := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	membar.cta;
	atom.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`
	m2ConsCTA := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	ld.acquire.cta.global.u32 %r2, [%rd2];
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`
	m2ConsClusterFence := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	ld.relaxed.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	fence.acq_rel.cluster;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// M3: missing CTA gather (producer) or CTA broadcast (consumer).
	m3ProdNoGather := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`
	m3ConsNoBroadcast := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_after:
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// M4: volatile or relaxed consumer poll without acquire fence.
	m4Volatile := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	ld.volatile.global.u32 %r2, [%rd2];
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`
	m4RelaxedNoFence := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	ld.relaxed.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	// M5: reordered tile store after semaphore increment.
	m5StoreAfterSignal := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	bar.sync 0;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
	st.global.f32 [%rd1], %f1;
	ret;
}
`

	// M6: reordered tile load before semaphore acquire.
	m6LoadBeforeAcquire := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	ld.global.f32 %f1, [%rd1];
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p1, %r2, 1;
	@%p1 bra L_spin;
	ret;
}
`
	m6SingleLaneHoistedLoad := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	ld.global.f32 %f1, [%rd1];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_after:
	bar.sync 0;
	ret;
}
`

	// M7: cp.async.bulk.tensor global write without fence.proxy.async.global.
	m7MissingProxy := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 tmap, .param .u64 sem)
{
	.reg .b32 %r<6>;
	.reg .b64 %rd<4>;
	.shared .align 16 .b8 smem[1024];
	ld.param.u64 %rd1, [tmap];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r3, 0;
	mov.u32 %r4, 0;
	cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r3, %r4}], [smem];
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	bar.sync 0;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`
	m7SharedOnlyProxy := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 tmap, .param .u64 sem)
{
	.reg .b32 %r<6>;
	.reg .b64 %rd<4>;
	.shared .align 16 .b8 smem[1024];
	ld.param.u64 %rd1, [tmap];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r3, 0;
	mov.u32 %r4, 0;
	cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r3, %r4}], [smem];
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	fence.proxy.async.shared::cta;
	bar.sync 0;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
	ret;
}
`

	// M8: mismatched semaphore offset or parameter.
	m8ConsOffset4 := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2+4];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_after:
	bar.sync 0;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`

	cases := []struct {
		name     string
		prod     string
		cons     string
		opt      ptxdrf.HandoffOptions
		wantKind ptxdrf.HandoffFindingKind
	}{
		{name: "M1_relaxed_no_fence", prod: m1Relaxed, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingMissingRelease},
		{name: "M1_plain_atom_no_fence", prod: m1Plain, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingMissingRelease},
		{name: "M1_cfg_bypass_fence", prod: m1BypassFence, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingMissingRelease},
		{name: "M2_prod_cta_release", prod: m2ProdCTA, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync},
		{name: "M2_prod_cluster_fence", prod: m2ProdClusterFence, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync},
		{name: "M2_prod_membar_cta", prod: m2ProdMembarCTA, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync},
		{name: "M2_cons_cta_acquire", prod: prodP1, cons: m2ConsCTA, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync},
		{name: "M2_cons_cluster_fence", prod: prodP1, cons: m2ConsClusterFence, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync},
		{name: "M3_prod_missing_gather", prod: m3ProdNoGather, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingMissingGather},
		{name: "M3_cons_missing_broadcast", prod: prodP1, cons: m3ConsNoBroadcast, opt: mtOpt, wantKind: ptxdrf.FindingMissingBroadcast},
		{name: "M4_cons_volatile_poll", prod: prodP1, cons: m4Volatile, opt: mtOpt, wantKind: ptxdrf.FindingWeakConsumerPoll},
		{name: "M4_cons_relaxed_no_fence", prod: prodP1, cons: m4RelaxedNoFence, opt: mtOpt, wantKind: ptxdrf.FindingWeakConsumerPoll},
		// A fence makes a release or acquire pattern only with a strong
		// access to the semaphore, in a scope that includes the other
		// side (PTX 8.7, 8.8).
		{name: "M1_prod_weak_signal_fence", cons: consC2, opt: semOpt, wantKind: ptxdrf.FindingMissingRelease,
			prod: strings.Replace(prodP2, "atom.relaxed.gpu.global.add.u32 %r2, [%rd2], 1;", "st.global.u32 [%rd2], 1;", 1)},
		{name: "M2_prod_cta_signal_gpu_fence", cons: consC2, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync,
			prod: strings.Replace(prodP2, "atom.relaxed.gpu.global.add.u32", "atom.relaxed.cta.global.add.u32", 1)},
		{name: "M4_cons_weak_poll_fence", prod: prodP2, opt: semOpt, wantKind: ptxdrf.FindingWeakConsumerPoll,
			cons: strings.Replace(consC2, "ld.relaxed.gpu.global.u32", "ld.global.u32", 1)},
		{name: "M2_cons_cta_poll_gpu_fence", prod: prodP2, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync,
			cons: strings.Replace(consC2, "ld.relaxed.gpu.global.u32", "ld.relaxed.cta.global.u32", 1)},
		{name: "M4_cons_volatile_poll_cta_fence", prod: prodP2, opt: mtOpt, wantKind: ptxdrf.FindingUnderscopedSync,
			cons: strings.NewReplacer("ld.relaxed.gpu.global.u32", "ld.volatile.global.u32", "fence.acq_rel.gpu;", "fence.acq_rel.cta;").Replace(consC2)},
		// An acquire fence releases nothing, and a release fence
		// acquires nothing.
		{name: "M1_prod_acquire_fence", cons: consC2, opt: mtOpt, wantKind: ptxdrf.FindingMissingRelease,
			prod: strings.Replace(prodP2, "fence.acq_rel.gpu;", "fence.acquire.gpu;", 1)},
		{name: "M4_cons_release_fence", prod: prodP2, opt: mtOpt, wantKind: ptxdrf.FindingWeakConsumerPoll,
			cons: strings.Replace(consC2, "fence.acq_rel.gpu;", "fence.release.gpu;", 1)},
		{name: "M5_prod_store_after_signal", prod: m5StoreAfterSignal, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingStoreAfterSignal},
		{name: "M6_cons_load_before_acquire", prod: prodP1, cons: m6LoadBeforeAcquire, opt: mtOpt, wantKind: ptxdrf.FindingLoadBeforeAcquire},
		{name: "M6_cons_single_lane_hoisted_load", prod: prodP1, cons: m6SingleLaneHoistedLoad, opt: mtOpt, wantKind: ptxdrf.FindingLoadBeforeAcquire},
		{name: "M7_async_tensor_no_proxy_fence", prod: m7MissingProxy, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingMissingAsyncProxy},
		{name: "M7_async_tensor_shared_only_proxy", prod: m7SharedOnlyProxy, cons: consC1, opt: mtOpt, wantKind: ptxdrf.FindingMissingAsyncProxy},
		{name: "M8_semaphore_offset_mismatch", prod: prodP1, cons: m8ConsOffset4, opt: mtOpt, wantKind: ptxdrf.FindingSemaphoreMismatch},
		{
			name: "M8_semaphore_param_mismatch",
			prod: prodP1,
			cons: consC1,
			opt: ptxdrf.HandoffOptions{
				MultiThreadProducer: true,
				MultiThreadConsumer: true,
				SemParam:            "other_sem",
			},
			wantKind: ptxdrf.FindingSemaphoreMismatch,
		},
		{
			name: "M8_scope_mismatch_gpu_under_sys",
			prod: prodP1,
			cons: consSys,
			opt: ptxdrf.HandoffOptions{
				MinScope:            ptxdrf.ScopeSys,
				MultiThreadProducer: true,
				MultiThreadConsumer: true,
			},
			wantKind: ptxdrf.FindingUnderscopedSync,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := ptxdrf.CheckTileHandoff([]byte(tc.prod), []byte(tc.cons), tc.opt)
			if err != nil {
				t.Fatalf("CheckTileHandoff error: %v", err)
			}
			if rep.Verdict != ptxdrf.Racy {
				t.Fatalf("Verdict = %v, want %v (expected %s)", rep.Verdict, ptxdrf.Racy, tc.wantKind)
			}
			found := false
			for _, f := range rep.Findings {
				if f.Kind == tc.wantKind {
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("findings = %+v, want kind %q", rep.Findings, tc.wantKind)
			}
		})
	}
}

func TestCheckTileHandoffSingleModuleAndErrors(t *testing.T) {
	combined := `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .b32 %r<2>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	atom.release.gpu.global.add.u32 %r1, [%rd2], 1;
	ret;
}
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<2>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
L_spin:
	ld.acquire.gpu.global.u32 %r1, [%rd2];
	setp.lt.u32 %p1, %r1, 1;
	@%p1 bra L_spin;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`
	rep, err := ptxdrf.CheckTileHandoff([]byte(combined), nil, ptxdrf.HandoffOptions{
		MultiThreadProducer: true,
	})
	if err != nil {
		t.Fatalf("single-module CheckTileHandoff error: %v", err)
	}
	if rep.Verdict != ptxdrf.Proved {
		t.Fatalf("Verdict = %v, want %v; findings = %+v", rep.Verdict, ptxdrf.Proved, rep.Findings)
	}
	if rep.ProducerEntry != "prod" || rep.ConsumerEntry != "cons" {
		t.Errorf("entries = (%q, %q), want (prod, cons)", rep.ProducerEntry, rep.ConsumerEntry)
	}

	if _, err := ptxdrf.CheckTileHandoff([]byte("not valid ptx"), []byte(consC1), ptxdrf.HandoffOptions{}); err == nil {
		t.Error("expected parse error for invalid producer PTX")
	}
	if _, err := ptxdrf.CheckTileHandoff([]byte(prodP1), []byte(consC1), ptxdrf.HandoffOptions{ProducerEntry: "missing"}); err == nil {
		t.Error("expected error for missing producer entry")
	}
	if _, err := ptxdrf.CheckTileHandoff([]byte(prodP1), []byte(consC1), ptxdrf.HandoffOptions{ConsumerEntry: "missing"}); err == nil {
		t.Error("expected error for missing consumer entry")
	}

	// A side with no tile access has nothing to order: vacuous, not a
	// race and not a proof.
	noStore := strings.Replace(combined, "st.global.f32 [%rd1], %f1;", "", 1)
	rep, err = ptxdrf.CheckTileHandoff([]byte(noStore), nil, ptxdrf.HandoffOptions{MultiThreadProducer: true})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Verdict != ptxdrf.Vacuous {
		t.Errorf("no tile store: Verdict = %v, want %v; findings = %+v", rep.Verdict, ptxdrf.Vacuous, rep.Findings)
	}
	noStoreBadPoll := strings.Replace(noStore, "ld.acquire.gpu.global.u32", "ld.global.u32", 1)
	rep, err = ptxdrf.CheckTileHandoff([]byte(noStoreBadPoll), nil, ptxdrf.HandoffOptions{MultiThreadProducer: true, SemParam: "sem", DataParam: "data"})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Verdict != ptxdrf.Racy {
		t.Errorf("no tile store, weak poll: Verdict = %v, want %v; findings = %+v", rep.Verdict, ptxdrf.Racy, rep.Findings)
	}

	nilRep := ptxdrf.CheckTileHandoffFuncs(nil, nil, ptxdrf.HandoffOptions{})
	if nilRep.Verdict != ptxdrf.Unknown {
		t.Errorf("nil funcs Verdict = %v, want %v", nilRep.Verdict, ptxdrf.Unknown)
	}
}
