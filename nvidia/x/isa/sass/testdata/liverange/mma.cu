// mma.cu exercises the tensor-core and asynchronous-copy instructions of a
// TMA-fed mma.sync GEMM mainloop on sm_121a, for DefsUses' wide life-range
// witness: a tensor-map load into shared memory completed through an
// mbarrier, ldmatrix, mma.sync in BF16, TF32 and block-scaled FP4, and
// cp.async with an L2 prefetch hint. Nothing here is launched.
#include <cstdint>

__device__ static uint32_t smem_u32(const void *p) {
	return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

extern "C" __global__ void tma_mma(const __grid_constant__ uint64_t tmap[16], float *out, int k_tiles) {
	__shared__ alignas(1024) uint16_t tile[2][64 * 64];
	__shared__ alignas(8) uint64_t full[2];
	uint32_t lane = threadIdx.x % 32;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (threadIdx.x == 0) {
		asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
		for (int s = 0; s < 2; s++)
			asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&full[s])));
		asm volatile("fence.mbarrier_init.release.cluster;");
		asm volatile("fence.proxy.async.shared::cta;");
	}
	__syncthreads();
	float acc[4] = {0, 0, 0, 0};
	for (int kt = 0; kt < k_tiles; kt++) {
		int s = kt & 1;
		uint32_t bar = smem_u32(&full[s]);
		if (threadIdx.x == 0) {
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(64 * 64 * 2) : "memory");
			asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
				::"r"(smem_u32(tile[s])), "l"(tmap), "r"(kt * 64), "r"(blockIdx.y * 64), "r"(bar) : "memory");
			asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
				::"r"(smem_u32(tile[s]) + 4096), "l"(tmap), "r"(kt * 64), "r"(blockIdx.y * 64), "r"(blockIdx.z), "r"(bar) : "memory");
		}
		uint32_t done = 0;
		while (!done) {
			asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
				: "=r"(done) : "r"(bar), "r"((kt >> 1) & 1) : "memory");
		}
		// A polling wait with a sleep, as a consumer that backs off does.
		for (done = 0; !done; ) {
			asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
				: "=r"(done) : "r"(bar), "r"((kt >> 1) & 1) : "memory");
			if (!done) __nanosleep(30000);
		}
		uint32_t a[4], b[4];
		uint32_t addr = smem_u32(&tile[s][(lane % 16) * 64 + (lane / 16) * 8]);
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
			: "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
			: "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr + 2048));
		asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
		asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[0]), "r"(b[2]), "r"(b[3]));
		asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
			"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a[2]), "r"(a[3]), "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[3]), "r"(b[1]), "r"(b[2]));
		__syncthreads();
	}
	// cp.async with an L2 prefetch hint, as a multistage sm_80 mainloop does.
	asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(smem_u32(&tile[0][threadIdx.x * 8])), "l"(out + threadIdx.x * 4));
	asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 8;" ::"r"(smem_u32(&tile[1][threadIdx.x * 4])), "l"(out + threadIdx.x * 2));
	asm volatile("cp.async.wait_all;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;");
	__syncthreads();
	out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc[1] + acc[2] + acc[3] + tile[0][threadIdx.x];
}
