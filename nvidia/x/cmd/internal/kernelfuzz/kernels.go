package kernelfuzz

import "github.com/tmc/lib/nvidia/x/nn/hostemu"

// Own-written calibration kernels for kernelfuzz. None of these copy third-party
// code; K1 and K2 share the reset-before-grid-sync race pattern used by
// ptx-schedule so CPU fiber calibration and real-GPU perturbation test the same
// bug classes.

// K1GridResetSrc is a two-phase FP32 RMS-norm grid reduction.
//
// Phase 1 reduces sum(x^2) into *acc and executes grid.sync().
// Phase 2 reads *acc to compute inv_rms = rsqrtf(*acc / total_n + eps) and
// writes y[i] = x[i] * inv_rms.
//
// With -DKERNEL_FIXED=0 (buggy), block 0 zeroes *acc BEFORE the closing
// grid.sync() while peer blocks may still be delayed before their load of *acc.
// With -DKERNEL_FIXED=1 (fixed), block 0 zeroes *acc AFTER the closing
// grid.sync().
const K1GridResetSrc = `
__global__ void k1_grid_reset(const float* x, float* y, float* acc, int per_block, float eps) {
    auto grid = cooperative_groups::this_grid();
    CUDAHOSTEMU_SHARED(float, s_part, [1]);
    const int b = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int total_n = (int)gridDim.x * per_block;
    const float* xs = x + (size_t)b * (size_t)per_block;
    float* ys = y + (size_t)b * (size_t)per_block;

    if (t == 0) {
        s_part[0] = 0.0f;
    }
    __syncthreads();
    float local_sq = 0.0f;
    for (int i = t; i < per_block; i += (int)blockDim.x) {
        float v = xs[i];
        local_sq += v * v;
    }
    atomicAdd(&s_part[0], local_sq);
    __syncthreads();
    if (t == 0) {
        atomicAdd(acc, s_part[0]);
    }
    grid.sync();

    float sum_sq = __ldcg(acc);
    float inv_rms = rsqrtf(sum_sq / (float)total_n + eps);
    for (int i = t; i < per_block; i += (int)blockDim.x) {
        ys[i] = xs[i] * inv_rms;
    }
    __syncthreads();
#if !KERNEL_FIXED
    if (b == 0 && t == 0) {
        eg_det_store(acc, 0.0f);
    }
#endif
    grid.sync();
#if KERNEL_FIXED
    if (b == 0 && t == 0) {
        eg_det_store(acc, 0.0f);
    }
#endif
}
`

// K2GridResetPartialSrc is the partially-ordered release/acquire variant of K1.
//
// After Phase 1 grid.sync(), every block reads *acc and computes its normalized
// slice. With -DKERNEL_FIXED=0, only the first K blocks (b < ordered_k)
// announce completion with a release fetch_add on *reads; block 0 spins on
// relaxed loads until *reads >= ordered_k, issues an acquire fence, and zeroes
// *acc. Blocks b >= ordered_k read *acc without announcing, so only blocks >= K
// race with block 0's reset.
//
// With -DKERNEL_FIXED=1, every block announces and block 0 waits for gridDim.x.
const K2GridResetPartialSrc = `
__global__ void k2_grid_reset_partial(const float* x, float* y, float* acc,
                                      unsigned* reads, int per_block,
                                      int ordered_k, float eps) {
    auto grid = cooperative_groups::this_grid();
    CUDAHOSTEMU_SHARED(float, s_part, [1]);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> announced(*reads);
    const int b = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int total_n = (int)gridDim.x * per_block;
    const float* xs = x + (size_t)b * (size_t)per_block;
    float* ys = y + (size_t)b * (size_t)per_block;

    if (t == 0) {
        s_part[0] = 0.0f;
    }
    __syncthreads();
    float local_sq = 0.0f;
    for (int i = t; i < per_block; i += (int)blockDim.x) {
        float v = xs[i];
        local_sq += v * v;
    }
    atomicAdd(&s_part[0], local_sq);
    __syncthreads();
    if (t == 0) {
        atomicAdd(acc, s_part[0]);
    }
    grid.sync();

    float sum_sq = __ldcg(acc);
    float inv_rms = rsqrtf(sum_sq / (float)total_n + eps);
    for (int i = t; i < per_block; i += (int)blockDim.x) {
        ys[i] = xs[i] * inv_rms;
    }
    __syncthreads();
#if KERNEL_FIXED
    const unsigned waitfor = gridDim.x;
    if (t == 0) {
        announced.fetch_add(1u, cuda::memory_order_release);
    }
#else
    const unsigned waitfor = (unsigned)ordered_k;
    if (t == 0 && b < ordered_k) {
        announced.fetch_add(1u, cuda::memory_order_release);
    }
#endif
    if (b == 0 && t == 0) {
        while (announced.load(cuda::memory_order_relaxed) < waitfor) {
            __nanosleep(1);
        }
        cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
        eg_det_store(acc, 0.0f);
    }
    grid.sync();
}
`

// K3RaggedTileSrc is a tiled scale kernel (tile size 32) whose buggy variant
// omits the tail bounds check on ragged (non-multiple-of-32) buffers. Under
// Route C with ASan, exact-size heap allocations catch the out-of-bounds access.
const K3RaggedTileSrc = `
__global__ void k3_ragged_tile(const float* x, float* y, int n, float scale) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
#if KERNEL_FIXED
    if (idx < n) {
        y[idx] = x[idx] * scale;
    }
#else
    y[idx] = x[idx] * scale;
#endif
}
`

// K4SMMapSrc is a persistent-grid kernel launched with grid.x = sm_count over
// 128 logical partitions.
//
// With -DKERNEL_FIXED=0, it hard-codes `if (bid < 128)` without a grid-stride
// loop: it passes at SM count 188 and leaves partitions 48..127 unwritten at
// SM count 48. With -DSM_SPIN_HANG=1, block 0 additionally waits for >= 64
// blocks to arrive, triggering the hang watchdog at SM count 48 while passing
// at SM count 188. With -DKERNEL_FIXED=1, a grid-stride loop covers all 128
// partitions for any SM count.
const K4SMMapSrc = `
__global__ void k4_sm_map(const float* x, float* y, unsigned* arrived, int partitions) {
    const unsigned bid = blockIdx.x;
    if (threadIdx.x != 0) return;
#if SM_SPIN_HANG && !KERNEL_FIXED
    atomicAdd(arrived, 1u);
    if (bid == 0) {
        while (atomicAdd(arrived, 0u) < 64u) {
            __nanosleep(1);
        }
    }
#elif SM_SPIN_UNTIL && !KERNEL_FIXED
    atomicAdd(arrived, 1u);
    if (bid == 0) {
        eg_det_spin_until([&] { return atomicAdd(arrived, 0u) >= 64u; });
    }
#else
    (void)arrived;
#endif
#if KERNEL_FIXED
    for (unsigned p = bid; p < (unsigned)partitions; p += gridDim.x) {
        y[p] = x[p] * 2.0f + 1.0f;
    }
#else
    if (bid < (unsigned)partitions) {
        y[bid] = x[bid] * 2.0f + 1.0f;
    }
#endif
}
`

// K5OutlierQuantSrc is a per-row symmetric int8 quantize-dequantize kernel.
//
// With -DKERNEL_FIXED=0, it takes a narrow fixed-scale shortcut (scale=1/127,
// clamping to [-1, 1]) that passes nominal inputs but fails FP64 comparison on
// median-absmax outlier channels. With -DKERNEL_FIXED=1, it computes the true
// per-row absmax scale and propagates special values honestly.
const K5OutlierQuantSrc = `
__global__ void k5_outlier_quant(const float* x, float* y, int rows, int cols) {
    const int r = (int)blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* rx = x + (size_t)r * (size_t)cols;
    float* ry = y + (size_t)r * (size_t)cols;
    bool has_nonfinite = false;
    float abs_max = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float v = rx[c];
        if (std::isnan(v) || std::isinf(v)) {
            has_nonfinite = true;
            break;
        }
        float a = std::fabs(v);
        if (a > abs_max) abs_max = a;
    }
    if (has_nonfinite || abs_max == 0.0f) {
        for (int c = 0; c < cols; ++c) ry[c] = rx[c];
        return;
    }
#if KERNEL_FIXED
    float scale = abs_max / 127.0f;
#else
    float scale = 1.0f / 127.0f;
#endif
    for (int c = 0; c < cols; ++c) {
        float q = std::nearbyint(rx[c] / scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        ry[c] = q * scale;
    }
}
`

// K1DetKernel builds a hostemu.DetKernel spec for K1 (buggy or fixed).
func K1DetKernel(fixed bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	return hostemu.DetKernel{
		Source:     K1GridResetSrc,
		KernelName: "k1_grid_reset",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "y", CType: "float"},
			{Name: "acc", CType: "float"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "per_block", CType: "int"},
			{Name: "eps", CType: "float"},
		},
		Flags:      []string{flag},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// K2DetKernel builds a hostemu.DetKernel spec for K2 (buggy or fixed).
func K2DetKernel(fixed bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	return hostemu.DetKernel{
		Source:     K2GridResetPartialSrc,
		KernelName: "k2_grid_reset_partial",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "y", CType: "float"},
			{Name: "acc", CType: "float"},
			{Name: "reads", CType: "unsigned"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "per_block", CType: "int"},
			{Name: "ordered_k", CType: "int"},
			{Name: "eps", CType: "float"},
		},
		Flags:      []string{flag},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// K4DetKernel builds a hostemu.DetKernel spec for K4 (buggy, spin-hang, or fixed).
func K4DetKernel(fixed, spinHang bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	fFix := "-DKERNEL_FIXED=0"
	if fixed {
		fFix = "-DKERNEL_FIXED=1"
	}
	fHang := "-DSM_SPIN_HANG=0"
	if spinHang {
		fHang = "-DSM_SPIN_HANG=1"
	}
	return hostemu.DetKernel{
		Source:     K4SMMapSrc,
		KernelName: "k4_sm_map",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "y", CType: "float"},
			{Name: "arrived", CType: "unsigned"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "partitions", CType: "int"},
		},
		Flags:      []string{fFix, fHang, "-DSM_SPIN_UNTIL=0"},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// K4SpinUntilDetKernel builds the tier-1 eg_det_spin_until annotated variant
// of K4-spin (SM_SPIN_UNTIL=1), which declares exact DetDeadlock at SMCount=48
// with step counts invariant to MaxSteps while passing at SMCount=188.
func K4SpinUntilDetKernel(fixed bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	fFix := "-DKERNEL_FIXED=0"
	if fixed {
		fFix = "-DKERNEL_FIXED=1"
	}
	return hostemu.DetKernel{
		Source:     K4SMMapSrc,
		KernelName: "k4_sm_map",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "y", CType: "float"},
			{Name: "arrived", CType: "unsigned"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "partitions", CType: "int"},
		},
		Flags:      []string{fFix, "-DSM_SPIN_HANG=0", "-DSM_SPIN_UNTIL=1"},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// K6LongButLiveSrc models a long-running but live producer/consumer spin (S2
// calibration). Block 1 performs target_iters yielding atomic increments on
// *flag (~2 yields/iter = ~100,000 producer steps for 50,000 iters); block 0
// waits for *flag >= target_iters and writes out[0] = *flag.
//
// With -DKERNEL_SPIN_UNTIL=0 (unannotated), block 0 burns scheduler steps in
// 1:1 alternation (~200,000 total steps) and trips DetHang at MaxSteps=120,000.
// With -DKERNEL_SPIN_UNTIL=1 (eg_det_spin_until), block 0 parks without burning
// steps during predicate re-checks and completes DetOK (~100,000 steps < 120,000)
// with out[0] == target_iters and 0 data races.
const K6LongButLiveSrc = `
__global__ void k6_long_but_live(unsigned* flag, unsigned* out, unsigned target_iters) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*flag);
    const int b = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    if (t != 0) return;

    if (b == 1) {
        for (unsigned i = 0; i < target_iters; ++i) {
            counter.fetch_add(1u, cuda::memory_order_release);
            __nanosleep(1);
        }
        return;
    }

    if (b == 0) {
#if KERNEL_SPIN_UNTIL
        eg_det_spin_until([&] { return counter.load(cuda::memory_order_acquire) >= target_iters; });
        out[0] = counter.load(cuda::memory_order_acquire);
#else
        while (counter.load(cuda::memory_order_acquire) < target_iters) {
            __nanosleep(1);
        }
        out[0] = counter.load(cuda::memory_order_acquire);
#endif
    }
}
`

// K6DetKernel builds a hostemu.DetKernel spec for K6 long_but_live
// (unannotated spin vs eg_det_spin_until annotated spin).
func K6DetKernel(spinUntil bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	flag := "-DKERNEL_SPIN_UNTIL=0"
	if spinUntil {
		flag = "-DKERNEL_SPIN_UNTIL=1"
	}
	return hostemu.DetKernel{
		Source:     K6LongButLiveSrc,
		KernelName: "k6_long_but_live",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "flag", CType: "unsigned"},
			{Name: "out", CType: "unsigned"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "target_iters", CType: "unsigned"},
		},
		Flags:      []string{flag},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// S1TimeoutFallbackSrc models a two-block cooperative reduction where block 0
// thread 0 polls block 1's atomic ready flag bounded by
// eg_det_globaltimer() - t0 > budget_ns (S1 fake-clock calibration).
//
// With -DKERNEL_FIXED=0 (buggy), the timeout fallback drops block 1's partial
// sum and writes only block 0's partial sum, producing an FP64 mismatch.
// With -DKERNEL_FIXED=1 (fixed), the timeout fallback recomputes block 1's
// partial sum so the output matches the FP64 reference whether or not the wait
// times out.
const S1TimeoutFallbackSrc = `
__global__ void s1_timeout_fallback(const float* x, float* out,
                                    float* peer_sum, unsigned* ready,
                                    int half_n, unsigned long long budget_ns) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> flag(*ready);
    const int b = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    if (t != 0) return;

    if (b == 1) {
        float s1 = 0.0f;
        for (int i = 0; i < half_n; ++i) {
            float v = x[half_n + i];
            s1 += v * v;
        }
        eg_det_store(peer_sum, s1);
        flag.store(1u, cuda::memory_order_release);
        return;
    }

    if (b == 0) {
        float s0 = 0.0f;
        for (int i = 0; i < half_n; ++i) {
            float v = x[i];
            s0 += v * v;
        }
        const unsigned long long t0 = eg_det_globaltimer();
        bool timed_out = false;
        while (flag.load(cuda::memory_order_acquire) == 0u) {
            const unsigned long long now = eg_det_globaltimer();
            if (now - t0 > budget_ns) {
                timed_out = true;
                break;
            }
            __nanosleep(1);
        }
        float total = s0;
        if (!timed_out) {
            total += eg_det_load(peer_sum);
        } else {
#if KERNEL_FIXED
            float s1 = 0.0f;
            for (int i = 0; i < half_n; ++i) {
                float v = x[half_n + i];
                s1 += v * v;
            }
            total += s1;
#endif
        }
        out[0] = total;
    }
}
`

// K5DetKernel builds a hostemu.DetKernel spec for K5 (buggy or fixed).
func K5DetKernel(fixed bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	return hostemu.DetKernel{
		Source:     K5OutlierQuantSrc,
		KernelName: "k5_outlier_quant",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "y", CType: "float"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "rows", CType: "int"},
			{Name: "cols", CType: "int"},
		},
		Flags:      []string{flag},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// S1DetKernel builds a hostemu.DetKernel spec for S1 timeout_fallback (buggy or fixed).
func S1DetKernel(fixed bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	return hostemu.DetKernel{
		Source:     S1TimeoutFallbackSrc,
		KernelName: "s1_timeout_fallback",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "out", CType: "float"},
			{Name: "peer_sum", CType: "float"},
			{Name: "ready", CType: "unsigned"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "half_n", CType: "int"},
			{Name: "budget_ns", CType: "unsigned long long"},
		},
		Flags:      []string{flag},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// K7CounterBoundedRetrySrc is the S3 negative control: block 0 thread 0 runs a
// counter-bounded retry loop (1,000 iterations) polling an unreachable *ready
// flag via atomicAdd(ready, 0u) + __nanosleep(1), then falls back to computing
// the full sum of squares directly from x. Under tier-2 watch-set recognition
// (M = 2048 free-run probe), this loop must finish cleanly as DetOK with exact
// FP64 match and 0 hazards (never DetSpinStuck or DetDeadlock).
const K7CounterBoundedRetrySrc = `
__global__ void k7_counter_bounded_retry(const float* x, float* out,
                                         unsigned* ready, int n, int max_retries) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < max_retries; ++i) {
        if (atomicAdd(ready, 0u) != 0u) {
            break;
        }
        __nanosleep(1);
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        sum += v * v;
    }
    out[0] = sum;
}
`

// K7DetKernel builds a hostemu.DetKernel spec for K7 counter-bounded retry (S3 negative control).
func K7DetKernel(l2Counters int, sanCov bool) hostemu.DetKernel {
	return hostemu.DetKernel{
		Source:     K7CounterBoundedRetrySrc,
		KernelName: "k7_counter_bounded_retry",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x", CType: "const float"},
			{Name: "out", CType: "float"},
			{Name: "ready", CType: "unsigned"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "n", CType: "int"},
			{Name: "max_retries", CType: "int"},
		},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}

// K8FP8E4M3ReduceSrc reduces an OCP FP8 E4M3FN byte vector into a float32 sum.
//
// With -DKERNEL_FIXED=0 (buggy), the decoder treats 0x7f/0xff as finite 480.0f
// (forgetting OCP E4M3FN's no-Inf NaN encoding) and flushes subnormals (exp==0)
// to zero. Nominal FP32-range inputs pass, while dtype-aware boundary generation
// via DecodeTensor(DTypeFP8E4M3) catches both bugs against RefSumFP64.
// With -DKERNEL_FIXED=1 (fixed), subnormals and 0x7f/0xff NaN are decoded
// exactly per OCP E4M3FN.
const K8FP8E4M3ReduceSrc = `
__global__ void k8_fp8_e4m3_reduce(const uint8_t* x_fp8, float* out, int n) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const uint8_t v = x_fp8[i];
        const float sign = (v & 0x80u) ? -1.0f : 1.0f;
        const unsigned exp = (v >> 3) & 0x0fu;
        const unsigned mant = v & 0x07u;
        float val = 0.0f;
#if KERNEL_FIXED
        if (exp == 15u && mant == 7u) {
            val = std::numeric_limits<float>::quiet_NaN();
        } else if (exp == 0u) {
            val = sign * static_cast<float>(mant) * (1.0f / 512.0f);
        } else {
            val = sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
        }
#else
        if (exp == 0u) {
            // Bug 1: flushes E4M3FN subnormals (2^-9 .. 7*2^-9) to zero.
            val = 0.0f;
        } else {
            // Bug 2: forgets 0x7f/0xff is NaN in OCP E4M3FN, decoding as +-480.0f.
            val = sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
        }
#endif
        sum += val;
    }
    out[0] = sum;
}
`

// K8DetKernel builds a hostemu.DetKernel spec for K8 FP8 E4M3FN reduction.
func K8DetKernel(fixed bool, l2Counters int, sanCov bool) hostemu.DetKernel {
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	return hostemu.DetKernel{
		Source:     K8FP8E4M3ReduceSrc,
		KernelName: "k8_fp8_e4m3_reduce",
		Buffers: []hostemu.DetBufferSpec{
			{Name: "x_fp8", CType: "const uint8_t"},
			{Name: "out", CType: "float"},
		},
		Scalars: []hostemu.DetScalarSpec{
			{Name: "n", CType: "int"},
		},
		Flags:      []string{flag},
		L2Counters: l2Counters,
		SanCov:     sanCov,
	}
}
