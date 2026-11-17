package attn

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

const attnGroup = 16

// CUDALowerAttnGeom carries precomputed geometry for [CUDALowerPagedAttnOpts].
type CUDALowerAttnGeom struct {
	g, rows, mrows, mt, kw, hpb, rb int
	G                               int
}

func (g CUDALowerAttnGeom) qStride(qkfp8 bool) int {
	if qkfp8 {
		return 32*g.hpb + 8
	}
	return 64*g.hpb + 8
}

// CUDALowerPagedAttnOpts configures [CUDALowerPagedAttnOpts.CUDA].
type CUDALowerPagedAttnOpts struct {
	Name            string
	Hq, Hkv         int
	QLen            int
	Window          int
	Page            int
	Q, Out          CUDALowerDType
	QScale, SMScale float32
	Chunk           int
	KVHeadsPerBlock int
	DeviceSplits    bool
	Depth           int
	Stages          int
	TableAhead      int
	QKFP8           bool
	WGMMA           bool
	Swizzle         bool
	ClusterCombine  bool
	Gate            bool
	GateStride      int
	GateOffset      int
	GateEps         float32
	Geom            CUDALowerAttnGeom
	Params          []string
}

// CUDA returns the kernel source (without [Prelude]):
//
//	__global__ void Name(q, k_cache, v_cache, page_table, max_pages,
//	    seqlens, k_scale, v_scale, out, ws)
func (a CUDALowerPagedAttnOpts) CUDA() (string, error) {
	g := a.Geom
	if a.WGMMA {
		return a.cudaWGMMA(g), nil
	}
	var b strings.Builder
	if a.ClusterCombine {
		b.WriteString(mega.ClusterPrelude)
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "// %s: paged FP8 GQA attention, %d/%d heads, %d query tokens, window %d, page %d, %d-key splits, depth %d, %d stages.\n",
		a.Name, a.Hq, a.Hkv, a.QLen, a.Window, a.Page, a.Chunk, a.Depth, a.Stages)
	if a.ClusterCombine {
		fmt.Fprintf(&b, "__global__ void __cluster_dims__(%d, 1, 1) __launch_bounds__(128, 1) %s(\n    %s) {\n",
			mega.ClusterSize, a.Name, strings.Join(a.Params, ",\n    "))
	} else {
		fmt.Fprintf(&b, "__global__ void __launch_bounds__(128) %s(\n    %s) {\n", a.Name, strings.Join(a.Params, ",\n    "))
	}
	fmt.Fprintf(&b, "    constexpr int HQ = %d, HKV = %d, G = %d, L = %d, ROWS = %d, MROWS = %d, MT = %d, KW = %d;\n",
		a.Hq, a.Hkv, g.G, a.QLen, g.rows, g.mrows, g.mt, g.kw)
	fmt.Fprintf(&b, "    constexpr int HPB = %d, HKVB = HKV / HPB, ROWS1 = G * L, D = 64 * HPB, KP = D / 16; // KV heads per block, blocks per request, rows per KV head, K/V row bytes and pieces\n", g.hpb)
	fmt.Fprintf(&b, "    constexpr int WINDOW = %d, PAGE = %d, DEPTH = %d, STEP = 16 * KW * DEPTH, STAGES = %d;\n",
		a.Window, a.Page, a.Depth, a.Stages)
	if a.DeviceSplits {
		b.WriteString("    const int CHUNK = chunk;\n")
	} else {
		fmt.Fprintf(&b, "    constexpr int CHUNK = %d;\n", a.Chunk)
	}
	fmt.Fprintf(&b, "    constexpr int PIECES = STEP * KP, NP = (PIECES + 127) / 128, GROUP = %d, LDQ = %d, RB = %d;\n",
		attnGroup, g.qStride(a.QKFP8), g.rb)
	b.WriteString("    constexpr int STAGE_BYTES = 2 * STEP * RB, RING_BYTES = STAGES * STAGE_BYTES > KW * MROWS * 256 ? STAGES * STAGE_BYTES : KW * MROWS * 256;\n")
	if a.TableAhead >= 2 {
		fmt.Fprintf(&b, "    constexpr int TABLE_AHEAD = %d;\n", a.TableAhead)
	}
	fmt.Fprintf(&b, "    const float scale = %s * k_scale[0] * 1.4426950408889634f; // log2 domain\n",
		clFloatLiteral(a.QScale*a.SMScale))
	if a.ClusterCombine {
		b.WriteString(attnHeadCluster)
	} else {
		b.WriteString(attnHead)
	}
	qk := attnQKF16
	if a.Swizzle {
		qk = attnQKF16Swizzle
	}
	if a.QKFP8 {
		b.WriteString(attnQFP8)
		qk = attnQKFP8
		if a.Swizzle {
			qk = attnQKFP8Swizzle
		}
	} else {
		b.WriteString(attnQF16)
	}
	table := attnTableAhead1
	if a.TableAhead >= 2 {
		table = attnTableAheadN
	}
	issue := attnIssue
	vload := attnVLoad
	if a.Swizzle {
		issue = attnIssueSwizzle
		vload = attnVLoadSwizzle
	}
	nsteps := "    const int nsteps = (c1 - c0 + STEP - 1) / STEP;\n"
	tail := attnTail
	if a.ClusterCombine {
		nsteps = "    const int nsteps = c1 > c0 ? (c1 - c0 + STEP - 1) / STEP : 0;\n"
		tail = attnClusterTail
	}
	b.WriteString(strings.NewReplacer(
		"ISSUE_STAGE\n", issue,
		"NSTEPS_DECL\n", nsteps,
		"QK_LOAD\n", qk[0],
		"QK_TILE\n", qk[1],
		"V_LOAD\n", vload,
		"TABLE_PREFETCH\n", table[0],
		"TABLE_STEP\n", table[1],
		"LOOP_TAIL\n", tail,
	).Replace(attnLoop))
	if a.Out == clBF16 {
		b.WriteString("    auto put = [&](size_t i, float v) { out[i] = eg_f32_to_bf16(v); };\n")
	} else {
		b.WriteString("    auto put = [&](size_t i, float v) { out[i] = v; };\n")
	}
	if a.ClusterCombine {
		b.WriteString(attnClusterCombine)
	} else {
		b.WriteString(attnCombine)
	}
	if a.Gate {
		fmt.Fprintf(&b, "    constexpr int GATE_STRIDE = %d, GATE_OFFSET = %d;\n    constexpr float GATE_EPS = %s;\n",
			a.GateStride, a.GateOffset, clFloatLiteral(a.GateEps))
		b.WriteString(attnGateStore)
	} else {
		b.WriteString(attnStore)
	}
	if a.ClusterCombine {
		fmt.Fprintf(&b, "EG_REGISTER_CLUSTER(%s)\n", a.Name)
	}
	return b.String(), nil
}

// attnHead declares the block's coordinates. Partial row pr is query row
// j = pr % ROWS1 (token j / G, head (kvh0 + pr / ROWS1)·G + j % G); its tile
// row is pr, or with two KV heads per block j + 8·(pr / ROWS1).
const attnHead = `    const int split = blockIdx.x, kvb = blockIdx.y, kvh0 = kvb * HPB, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane / 4, c = lane % 4;
    const int mt = warp % MT, kw = warp / MT;
    const int seqlen = seqlens[b], p0 = seqlen - L;
    const int kbegin = WINDOW ? max(0, p0 - WINDOW + 1) : 0;
    const int nsplit = (seqlen - kbegin + CHUNK - 1) / CHUNK;
    if (split >= nsplit) return;
    const int c0 = kbegin + split * CHUNK, c1 = min(seqlen, c0 + CHUNK);
    const float NEG_INF = -__uint_as_float(0x7f800000u);
    auto trow = [](int pr) { return HPB == 1 ? pr : pr / ROWS1 * 8 + pr % ROWS1; };
    auto qrow = [&](int pr) { // [token, head] index of partial row pr
        const int j = pr % ROWS1;
        return (size_t)(b * L + j / G) * HQ + (kvh0 + pr / ROWS1) * G + j % G;
    };

    alignas(16) __shared__ uint16_t sq[MROWS * LDQ];
    __shared__ float red_m[KW * MROWS], red_l[KW * MROWS];
    __shared__ int last;
    // The cp.async ring: STAGES stages of STEP K rows then STEP V rows of RB
    // bytes; after the main loop, red_o.
    alignas(16) __shared__ unsigned char ring[RING_BYTES];
    float* const red_o = reinterpret_cast<float*>(ring);
`

const attnHeadCluster = `    const int split = blockIdx.x, kvb = blockIdx.y, kvh0 = kvb * HPB, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane / 4, c = lane % 4;
    const int mt = warp % MT, kw = warp / MT;
    const int seqlen = seqlens[b], p0 = seqlen - L;
    const int kbegin = WINDOW ? max(0, p0 - WINDOW + 1) : 0;
    const int nsplit = (seqlen - kbegin + CHUNK - 1) / CHUNK;
    const int rank = eg_cluster_rank(), cl = split / 8, ncl = (nsplit + 7) / 8;
    if (cl >= ncl) return;
    const int c0 = kbegin + split * CHUNK, c1 = min(seqlen, c0 + CHUNK);
    const float NEG_INF = -__uint_as_float(0x7f800000u);
    auto trow = [](int pr) { return HPB == 1 ? pr : pr / ROWS1 * 8 + pr % ROWS1; };
    auto qrow = [&](int pr) { // [token, head] index of partial row pr
        const int j = pr % ROWS1;
        return (size_t)(b * L + j / G) * HQ + (kvh0 + pr / ROWS1) * G + j % G;
    };

    EG_SHARED(uint16_t, sq, [MROWS * LDQ]);
    EG_SHARED(float, red_m, [KW * MROWS]);
    EG_SHARED(float, red_l, [KW * MROWS]);
    EG_SHARED(int, last, [1]);
    // The cp.async ring: STAGES stages of STEP K rows then STEP V rows of RB
    // bytes; after the main loop, red_o.
    EG_SHARED(unsigned char, ring, [RING_BYTES]);
    float* const red_o = reinterpret_cast<float*>(ring);
`

// attnQF16 and attnQFP8 stage the query rows in sq as F16 values or E4M3
// bytes: tile row r holds its head's 64 dimensions at 64·hp and zeros
// elsewhere, as do rows that hold no query.
const attnQF16 = `    for (int i = tid; i < MROWS * (D / 8); i += 128) {
        const int r = i / (D / 8), d = (i % (D / 8)) * 8, hp = HPB == 1 ? 0 : r / 8, j = HPB == 1 ? r : r % 8;
        eg_u32x4 w = {0, 0, 0, 0};
        if (j < ROWS1 && d / 64 == hp) {
            float f[8];
            eg_load<8>(q + qrow(hp * ROWS1 + j) * 64 + d % 64, f);
            w = eg_u32x4{eg_pack_f16x2(f[0], f[1]), eg_pack_f16x2(f[2], f[3]),
                         eg_pack_f16x2(f[4], f[5]), eg_pack_f16x2(f[6], f[7])};
        }
        *reinterpret_cast<eg_u32x4*>(&sq[r * LDQ + d]) = w;
    }
`

const attnQFP8 = `    for (int i = tid; i < MROWS * KP; i += 128) {
        const int r = i / KP, piece = i % KP, hp = HPB == 1 ? 0 : r / 8, j = HPB == 1 ? r : r % 8;
        eg_u32x4 w = {0, 0, 0, 0};
        if (j < ROWS1 && piece / 4 == hp) w = eg_ldg16(q + qrow(hp * ROWS1 + j) * 64 + piece % 4 * 16);
        *reinterpret_cast<eg_u32x4*>(&sq[r * LDQ + piece * 8]) = w;
    }
`

const attnIssue = `            unsigned char* const dk = kd + (piece / KP) * RB + (piece % KP) * 16;
`

const attnIssueSwizzle = `            unsigned char* const dk = kd + (piece / KP) * RB + ((piece % KP) ^ ((piece / KP) & (KP - 1))) * 16;
`

const attnVLoad = `        const unsigned char* const vr = vst + (kt0 + 2 * c) * RB + 64 * hb + 8 * g;
        const eg_u32x2 va = *reinterpret_cast<const eg_u32x2*>(vr), vb = *reinterpret_cast<const eg_u32x2*>(vr + RB);
        const eg_u32x2 vc = *reinterpret_cast<const eg_u32x2*>(vr + 8 * RB), vd = *reinterpret_cast<const eg_u32x2*>(vr + 9 * RB);
`

const attnVLoadSwizzle = `        const unsigned char* const vr0 = vst + (kt0 + 2 * c) * RB + ((4 * hb + (g >> 1)) ^ ((2 * c) & (KP - 1))) * 16 + (g & 1) * 8;
        const unsigned char* const vr1 = vst + (kt0 + 2 * c + 1) * RB + ((4 * hb + (g >> 1)) ^ ((2 * c + 1) & (KP - 1))) * 16 + (g & 1) * 8;
        const eg_u32x2 va = *reinterpret_cast<const eg_u32x2*>(vr0), vb = *reinterpret_cast<const eg_u32x2*>(vr1);
        const eg_u32x2 vc = *reinterpret_cast<const eg_u32x2*>(vr0 + 8 * RB), vd = *reinterpret_cast<const eg_u32x2*>(vr1 + 8 * RB);
`

// attnLoop is the main loop. Thread tid copies NP 16-byte pieces of K and
// of V per step (pieces NP·tid .. NP·tid + NP - 1, all of key fk) with
// cp.async into a STAGES-deep ring, reading the key's page-table entry a
// step before it issues the copy. One barrier per step frees the stage
// the step refills. Warp kw takes DEPTH 16-key tiles of each step; K is
// read raw by the QK tile (QK_TILE) and V widened to F16 in registers as
// the P·V B fragments: lane (g, c) loads bytes 8g..8g+7 of keys 2c, 2c+1,
// 2c+8 and 2c+9, so n-tile t's column g is dimension 8g + t and o[t][i]
// holds dimension 8(2c + i%2) + t.
const attnLoop = `    const int fk = tid * NP / KP;
    auto rowof = [&](int kb) -> long long {
        const int kp = kb + fk;
        if (tid * NP >= PIECES || kp >= c1) return -1;
        return (long long)page_table[(size_t)b * max_pages + kp / PAGE] * PAGE + kp % PAGE;
    };
    auto issue = [&](int st, long long row) {
        unsigned char* const kd = ring + st * STAGE_BYTES;
#pragma unroll
        for (int n = 0; n < NP; ++n) {
            const int piece = tid * NP + n;
            if (piece >= PIECES) break;
ISSUE_STAGE
            if (row >= 0) {
                const size_t at = ((size_t)row * HKV + kvh0) * 64 + (piece % KP) * 16;
                eg_cp_async16(dk, k_cache + at);
                eg_cp_async16(dk + STEP * RB, v_cache + at);
            } else {
                // Past the chunk's end P is 0, and 0·NaN is NaN: zero V.
                // K needs nothing; its logits are masked.
                *reinterpret_cast<eg_u32x4*>(dk + STEP * RB) = eg_u32x4{0, 0, 0, 0};
            }
        }
    };
NSTEPS_DECL
TABLE_PREFETCH
    __syncthreads();

QK_LOAD
    // This lane's two rows (g and g+8 of its tile): positions and first keys.
    int pos[2], lo[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = mt * 16 + g + 8 * h, j = HPB == 1 ? r : r % 8;
        pos[h] = p0 + min(j / G, L - 1);
        lo[h] = WINDOW ? max(0, pos[h] - WINDOW + 1) : 0;
    }
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f}, o[8][4] = {};

    for (int it = 0; it < nsteps; ++it) {
        eg_cp_async_wait<STAGES - 2>();
        __syncthreads();
TABLE_STEP
        eg_cp_async_commit();
        const int kb = c0 + it * STEP;
        const unsigned char* const kst = ring + (it % STAGES) * STAGE_BYTES;
        const unsigned char* const vst = kst + STEP * RB;
#pragma unroll
        for (int sub = 0; sub < DEPTH; ++sub) {
        const int kt0 = (kw * DEPTH + sub) * 16, key0 = kb + kt0;
        if (key0 >= c1) break;
        float s[2][4] = {};
QK_TILE
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = NEG_INF;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = key0 + nt * 8 + 2 * c + e;
                    float& x = s[nt][2 * h + e];
                    x = key < c1 && key >= lo[h] && key <= pos[h] ? x * scale : NEG_INF;
                    mx = fmaxf(mx, x);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m[h], mx), base = mnew == NEG_INF ? 0.0f : mnew;
            const float corr = exp2f(m[h] - base);
            m[h] = mnew;
            l[h] *= corr;
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[t][2 * h] *= corr; o[t][2 * h + 1] *= corr; }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& x = s[nt][2 * h + e];
                    x = exp2f(x - base);
                    l[h] += x;
                }
        }
        const uint32_t pa[4] = {eg_pack_f16x2(s[0][0], s[0][1]), eg_pack_f16x2(s[0][2], s[0][3]),
                                eg_pack_f16x2(s[1][0], s[1][1]), eg_pack_f16x2(s[1][2], s[1][3])};
        // With two KV heads, rows g (head kvh0) take V's first 64 bytes
        // and rows g + 8 the second: each mma keeps one row half and
        // discards the other.
#pragma unroll
        for (int hb = 0; hb < HPB; ++hb) {
V_LOAD
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t sel = (t % 4) | (4 + t % 4) << 4;
            const uint32_t vf[2] = {eg_e4m3x2_to_f16x2(t < 4 ? eg_prmt(va.x, vb.x, sel) : eg_prmt(va.y, vb.y, sel)),
                                    eg_e4m3x2_to_f16x2(t < 4 ? eg_prmt(vc.x, vd.x, sel) : eg_prmt(vc.y, vd.y, sel))};
            if (HPB == 1) {
                eg_mma_f16(o[t], pa, vf, o[t]);
            } else {
                float d[4];
                eg_mma_f16(d, pa, vf, o[t]);
                if (hb == 0) { o[t][0] = d[0]; o[t][1] = d[1]; } else { o[t][2] = d[2]; o[t][3] = d[3]; }
            }
        }
        }
        }
    }
    eg_cp_async_wait<0>();
    __syncthreads();

    // Combine the KW key groups of each row tile in shared memory.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
        const int r = mt * 16 + g + 8 * h;
        if (c == 0) { red_m[kw * MROWS + r] = m[h]; red_l[kw * MROWS + r] = l[h]; }
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                red_o[(kw * MROWS + r) * 64 + 8 * (2 * c + e) + t] = o[t][2 * h + e];
    }
    __syncthreads();
    const float vs = v_scale[0];
LOOP_TAIL
`

const attnTail = `    // Per (request, block of KV heads): 1 + NG counters, then gridDim.x
    // chunk partials and NG group partials of ROWS x (max, sum, 64 outputs).
    const int NG = (gridDim.x + GROUP - 1) / GROUP;
    int* const cnt = reinterpret_cast<int*>(ws) + ((size_t)b * HKVB + kvb) * (1 + NG);
    float* const all = reinterpret_cast<float*>(ws + 4 * (size_t)gridDim.z * HKVB * (1 + NG)) +
                       ((size_t)b * HKVB + kvb) * (gridDim.x + NG) * ROWS * 66;
    float* const mine = all + (size_t)split * ROWS * 66;
    for (int i = tid; i < ROWS * 64 && nsplit > 1; i += 128) {
        const int r = trow(i / 64), d = i % 64;
        float mx = NEG_INF;
#pragma unroll
        for (int k = 0; k < KW; ++k) mx = fmaxf(mx, red_m[k * MROWS + r]);
        const float base = mx == NEG_INF ? 0.0f : mx;
        float sum = 0.0f, acc = 0.0f;
#pragma unroll
        for (int k = 0; k < KW; ++k) {
            const float w = exp2f(red_m[k * MROWS + r] - base);
            sum += w * red_l[k * MROWS + r];
            acc += w * red_o[(k * MROWS + r) * 64 + d];
        }
        mine[i / 64 * 66 + 2 + d] = acc;
        if (d == 0) { mine[i / 64 * 66] = mx; mine[i / 64 * 66 + 1] = sum; }
    }
`

const attnClusterTail = `    for (int i = tid; i < ROWS * 64; i += 128) {
        const int r = trow(i / 64), d = i % 64;
        float mx = NEG_INF, acc = 0.0f;
        if (split < nsplit) {
#pragma unroll
            for (int k = 0; k < KW; ++k) mx = fmaxf(mx, red_m[k * MROWS + r]);
            const float base = mx == NEG_INF ? 0.0f : mx;
#pragma unroll
            for (int k = 0; k < KW; ++k)
                acc += exp2f(red_m[k * MROWS + r] - base) * red_o[(k * MROWS + r) * 64 + d];
        }
        red_o[r * 64 + d] = acc;
    }
    __syncthreads();
    if (tid < ROWS) {
        const int r = trow(tid);
        float mx = NEG_INF, sum = 0.0f;
        if (split < nsplit) {
#pragma unroll
            for (int k = 0; k < KW; ++k) mx = fmaxf(mx, red_m[k * MROWS + r]);
            const float base = mx == NEG_INF ? 0.0f : mx;
#pragma unroll
            for (int k = 0; k < KW; ++k)
                sum += exp2f(red_m[k * MROWS + r] - base) * red_l[k * MROWS + r];
        }
        red_m[r] = mx;
        red_l[r] = sum;
    }
    eg_cluster_sync();
`

// attnTableAhead1 and attnTableAheadN issue the prologue and per-step
// page-table lookups and cp.async copies for TableAhead == 1 and
// TableAhead >= 2. With TableAhead >= 2, pg[TABLE_AHEAD] holds the next
// TABLE_AHEAD steps' cache rows in registers.
var attnTableAhead1 = [2]string{`#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nsteps) issue(s, rowof(c0 + s * STEP));
        eg_cp_async_commit();
    }
    long long next = rowof(c0 + (STAGES - 1) * STEP);
`, `        if (it + STAGES - 1 < nsteps) {
            issue((it + STAGES - 1) % STAGES, next);
            next = rowof(c0 + (it + STAGES) * STEP);
        }
`}

var attnTableAheadN = [2]string{`    long long pg[TABLE_AHEAD];
#pragma unroll
    for (int s = 0; s < STAGES - 1 + TABLE_AHEAD; ++s) {
        const long long r = s < nsteps ? rowof(c0 + s * STEP) : -1;
        if (s < STAGES - 1) {
            if (s < nsteps) issue(s, r);
            eg_cp_async_commit();
        } else {
            pg[(s - (STAGES - 1)) % TABLE_AHEAD] = r;
        }
    }
`, `        if (it + STAGES - 1 < nsteps) {
            const int slot = it % TABLE_AHEAD;
            issue((it + STAGES - 1) % STAGES, pg[slot]);
            pg[slot] = it + STAGES - 1 + TABLE_AHEAD < nsteps ? rowof(c0 + (it + STAGES - 1 + TABLE_AHEAD) * STEP) : -1;
        }
`}

// attnQKF16 loads the F16 query fragments and computes a 16-key tile's
// logits over the D staged dimensions with m16n8k16 F16 tiles, K widened
// from the raw bytes: b0 of n-tile nt holds dimensions 16ks + 2c, +1 of
// key kt0 + 8nt + g.
var attnQKF16 = [2]string{`    uint32_t qa[KP][4];
#pragma unroll
    for (int ks = 0; ks < KP; ++ks) eg_ldmatrix_x4(qa[ks], &sq[(mt * 16 + lane % 16) * LDQ + ks * 16 + (lane / 16) * 8]);
`, `#pragma unroll
        for (int ks = 0; ks < KP; ++ks)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const unsigned char* const kr = kst + (kt0 + nt * 8 + g) * RB + ks * 16 + 2 * c;
                const uint32_t kf[2] = {eg_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(kr)),
                                        eg_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(kr + 8))};
                eg_mma_f16(s[nt], qa[ks], kf, s[nt]);
            }
`}

var attnQKF16Swizzle = [2]string{attnQKF16[0], `#pragma unroll
        for (int ks = 0; ks < KP; ++ks)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const unsigned char* const kr = kst + (kt0 + nt * 8 + g) * RB + (ks ^ (g & (KP - 1))) * 16 + 2 * c;
                const uint32_t kf[2] = {eg_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(kr)),
                                        eg_e4m3x2_to_f16x2(*reinterpret_cast<const uint16_t*>(kr + 8))};
                eg_mma_f16(s[nt], qa[ks], kf, s[nt]);
            }
`}

// attnQKFP8 multiplies the E4M3 bytes of Q and K with m16n8k32 tiles. In
// the b16 view the k32 fragments have the k16 layout, so ldmatrix
// addresses them as F16 rows of 32 elements.
var attnQKFP8 = [2]string{`    uint32_t qa[KP / 2][4];
#pragma unroll
    for (int ks = 0; ks < KP / 2; ++ks) eg_ldmatrix_x4(qa[ks], &sq[(mt * 16 + lane % 16) * LDQ + ks * 16 + (lane / 16) * 8]);
`, `        const uint16_t* const sk = reinterpret_cast<const uint16_t*>(kst);
#pragma unroll
        for (int ks = 0; ks < KP / 2; ++ks) {
            uint32_t kf[4];
            eg_ldmatrix_x4(kf, &sk[(kt0 + lane % 8 + 8 * (lane / 16)) * (RB / 2) + ks * 16 + 8 * ((lane / 8) % 2)]);
            eg_mma_e4m3(s[0], qa[ks], &kf[0], s[0]);
            eg_mma_e4m3(s[1], qa[ks], &kf[2], s[1]);
        }
`}

var attnQKFP8Swizzle = [2]string{attnQKFP8[0], `        const uint16_t* const sk = reinterpret_cast<const uint16_t*>(kst);
#pragma unroll
        for (int ks = 0; ks < KP / 2; ++ks) {
            uint32_t kf[4];
            eg_ldmatrix_x4(kf, &sk[(kt0 + lane % 8 + 8 * (lane / 16)) * (RB / 2) + ((2 * ks + (lane / 8) % 2) ^ (lane & (KP - 1))) * 8]);
            eg_mma_e4m3(s[0], qa[ks], &kf[0], s[0]);
            eg_mma_e4m3(s[1], qa[ks], &kf[2], s[1]);
        }
`}

// attnCombine finishes: direct store for one split, else the two-level
// merge of the chunk partials.
const attnCombine = `    // The finished rows go to fin (the first KW slot of red_o, which each
    // thread reads only at the index it then writes).
    float* const fin = red_o;
    if (nsplit == 1) {
        for (int i = tid; i < ROWS * 64; i += 128) {
            const int r = trow(i / 64), d = i % 64;
            float mx = NEG_INF;
#pragma unroll
            for (int k = 0; k < KW; ++k) mx = fmaxf(mx, red_m[k * MROWS + r]);
            float sum = 0.0f, acc = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) {
                const float w = exp2f(red_m[k * MROWS + r] - mx);
                sum += w * red_l[k * MROWS + r];
                acc += w * red_o[(k * MROWS + r) * 64 + d];
            }
            fin[i] = acc / sum * vs;
        }
    } else {
        // merge combines n partials at src in chunk order: into fin (scaled
        // by vs) when final, else into the partial at dst. Each thread owns
        // output pairs; for a batch of NB partials it issues every load of
        // (max, sum) and of the pair at once, then folds the batch into a
        // running max, sum and pair.
        constexpr int PAIRS = ROWS * 32, NB = 8;
        auto merge = [&](const float* src, int n, float* dst, bool final) {
#pragma unroll 1
            for (int i = tid; i < PAIRS; i += 128) {
                const int r = i / 32, d = 2 * (i % 32);
                float mx = NEG_INF, sum = 0.0f;
                float2 acc = {0.0f, 0.0f};
#pragma unroll 1
                for (int s0 = 0; s0 < n; s0 += NB) {
                    float2 ml[NB], v[NB];
#pragma unroll
                    for (int s = 0; s < NB; ++s) {
                        const float* p = src + (size_t)min(s0 + s, n - 1) * ROWS * 66 + r * 66;
                        ml[s] = eg_ld_cg2(p);
                        v[s] = eg_ld_cg2(p + 2 + d);
                    }
                    float bm = mx;
#pragma unroll
                    for (int s = 0; s < NB; ++s) bm = fmaxf(bm, ml[s].x);
                    const float base = bm == NEG_INF ? 0.0f : bm, c = exp2f(mx - base);
                    sum *= c;
                    acc.x *= c;
                    acc.y *= c;
#pragma unroll
                    for (int s = 0; s < NB; ++s) {
                        // Clamped loads past n repeat partial n-1: weigh them 0.
                        const float w = s0 + s < n ? exp2f(ml[s].x - base) : 0.0f;
                        sum += w * ml[s].y;
                        acc.x += w * v[s].x;
                        acc.y += w * v[s].y;
                    }
                    mx = bm;
                }
                if (final) {
                    fin[r * 64 + d] = acc.x / sum * vs;
                    fin[r * 64 + d + 1] = acc.y / sum * vs;
                } else {
                    dst[r * 66 + 2 + d] = acc.x;
                    dst[r * 66 + 3 + d] = acc.y;
                    if (d == 0) { dst[r * 66] = mx; dst[r * 66 + 1] = sum; }
                }
            }
        };
        const int ng = (nsplit + GROUP - 1) / GROUP, grp = split / GROUP;
        const int gn = min(GROUP, nsplit - grp * GROUP);
        __threadfence();
        __syncthreads();
        if (tid == 0) last = atomicAdd(cnt + 1 + grp, 1) == gn - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (tid == 0) cnt[1 + grp] = 0;
        float* const groups = all + (size_t)gridDim.x * ROWS * 66;
        if (ng == 1) {
            merge(all, nsplit, nullptr, true);
        } else {
            merge(all + (size_t)grp * GROUP * ROWS * 66, gn, groups + (size_t)grp * ROWS * 66, false);
            __threadfence();
            __syncthreads();
            if (tid == 0) last = atomicAdd(cnt, 1) == ng - 1;
            __syncthreads();
            if (!last) return;
            __threadfence();
            if (tid == 0) cnt[0] = 0;
            merge(groups, ng, nullptr, true);
        }
    }
    __syncthreads();
`

// attnClusterCombine folds the 8 peer partials in cluster DSMEM on rank 0
// into fin (when a single cluster covers the request) or into one cluster
// partial in global workspace, then runs the two-level global merge across
// cluster partials.
const attnClusterCombine = `    const int NPART = gridDim.x / 8, NG = (NPART + GROUP - 1) / GROUP;
    int* const cnt = reinterpret_cast<int*>(ws) + ((size_t)b * HKVB + kvb) * (1 + NG);
    float* const all = reinterpret_cast<float*>(ws + 4 * (size_t)gridDim.z * HKVB * (1 + NG)) +
                       ((size_t)b * HKVB + kvb) * (NPART + NG) * ROWS * 66;
    float* const mine = all + (size_t)cl * ROWS * 66;
    float* const fin = red_o;
    if (rank == 0) {
        for (int i = tid; i < ROWS * 64; i += 128) {
            const int r = trow(i / 64), d = i % 64;
            float mx = NEG_INF, ml[8], v[8];
#pragma unroll
            for (int rk = 0; rk < 8; ++rk) {
                const float rm = eg_map_shared_rank(red_m, rk)[r];
                ml[rk] = rm;
                mx = fmaxf(mx, rm);
                v[rk] = eg_map_shared_rank(red_o, rk)[r * 64 + d];
            }
            const float base = mx == NEG_INF ? 0.0f : mx;
            float sum = 0.0f, acc = 0.0f;
#pragma unroll
            for (int rk = 0; rk < 8; ++rk) {
                const float w = exp2f(ml[rk] - base);
                sum += w * eg_map_shared_rank(red_l, rk)[r];
                acc += w * v[rk];
            }
            if (ncl == 1) {
                fin[i] = acc / sum * vs;
            } else {
                mine[i / 64 * 66 + 2 + d] = acc;
                if (d == 0) { mine[i / 64 * 66] = mx; mine[i / 64 * 66 + 1] = sum; }
            }
        }
    }
    eg_cluster_sync();
    if (rank != 0) return;
    if (ncl > 1) {
        constexpr int PAIRS = ROWS * 32, NB = 8;
        auto merge = [&](const float* src, int n, float* dst, bool final) {
#pragma unroll 1
            for (int i = tid; i < PAIRS; i += 128) {
                const int r = i / 32, d = 2 * (i % 32);
                float mx = NEG_INF, sum = 0.0f;
                float2 acc = {0.0f, 0.0f};
#pragma unroll 1
                for (int s0 = 0; s0 < n; s0 += NB) {
                    float2 ml[NB], v[NB];
#pragma unroll
                    for (int s = 0; s < NB; ++s) {
                        const float* p = src + (size_t)min(s0 + s, n - 1) * ROWS * 66 + r * 66;
                        ml[s] = eg_ld_cg2(p);
                        v[s] = eg_ld_cg2(p + 2 + d);
                    }
                    float bm = mx;
#pragma unroll
                    for (int s = 0; s < NB; ++s) bm = fmaxf(bm, ml[s].x);
                    const float base = bm == NEG_INF ? 0.0f : bm, c = exp2f(mx - base);
                    sum *= c;
                    acc.x *= c;
                    acc.y *= c;
#pragma unroll
                    for (int s = 0; s < NB; ++s) {
                        const float w = s0 + s < n ? exp2f(ml[s].x - base) : 0.0f;
                        sum += w * ml[s].y;
                        acc.x += w * v[s].x;
                        acc.y += w * v[s].y;
                    }
                    mx = bm;
                }
                if (final) {
                    fin[r * 64 + d] = acc.x / sum * vs;
                    fin[r * 64 + d + 1] = acc.y / sum * vs;
                } else {
                    dst[r * 66 + 2 + d] = acc.x;
                    dst[r * 66 + 3 + d] = acc.y;
                    if (d == 0) { dst[r * 66] = mx; dst[r * 66 + 1] = sum; }
                }
            }
        };
        const int ng = (ncl + GROUP - 1) / GROUP, grp = cl / GROUP;
        const int gn = min(GROUP, ncl - grp * GROUP);
        __threadfence();
        __syncthreads();
        if (tid == 0) last[0] = atomicAdd(cnt + 1 + grp, 1) == gn - 1;
        __syncthreads();
        if (!last[0]) return;
        __threadfence();
        if (tid == 0) cnt[1 + grp] = 0;
        float* const groups = all + (size_t)NPART * ROWS * 66;
        if (ng == 1) {
            merge(all, ncl, nullptr, true);
        } else {
            merge(all + (size_t)grp * GROUP * ROWS * 66, gn, groups + (size_t)grp * ROWS * 66, false);
            __threadfence();
            __syncthreads();
            if (tid == 0) last[0] = atomicAdd(cnt, 1) == ng - 1;
            __syncthreads();
            if (!last[0]) return;
            __threadfence();
            if (tid == 0) cnt[0] = 0;
            merge(groups, ng, nullptr, true);
        }
    }
    __syncthreads();
`

// attnStore writes fin to out.
const attnStore = `    for (int i = tid; i < ROWS * 64; i += 128) {
        const int r = i / 64, d = i % 64;
        put(qrow(r) * 64 + d, fin[i]);
    }
}
`

// attnGateStore writes head_rms(fin) · sigmoid(gate) to out, one warp per
// query row (head).
const attnGateStore = `    for (int r = warp; r < ROWS; r += 4) {
        const float v0 = fin[r * 64 + lane], v1 = fin[r * 64 + lane + 32];
        const float inv = rsqrtf(eg_warp_sum(v0 * v0 + v1 * v1) * (1.0f / 64) + GATE_EPS);
        const size_t t = qrow(r) / HQ;
        const int h = qrow(r) % HQ;
        const uint16_t* const g = gate + t * GATE_STRIDE + GATE_OFFSET + h * 64;
        const size_t o = (t * HQ + h) * 64;
        put(o + lane, v0 * inv * eg_sigmoid(eg_bf16_to_f32(g[lane])));
        put(o + lane + 32, v1 * inv * eg_sigmoid(eg_bf16_to_f32(g[lane + 32])));
    }
}
`

// cudaWGMMA emits the native Hopper FP8 WGMMA form of a (normalized, a.WGMMA set).
//
// The 128-thread warpgroup (4 warps) maps the block's query rows (up to 64)
// across the 4 warps (16 rows per warp) and computes Q·Kᵀ over 64 keys per
// tile with two k=32 steps of wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3
// from shared-memory descriptors (unswizzled core-matrix layout or 128B XOR
// swizzle), followed by online softmax and P·V over all 64 keys.
func (a CUDALowerPagedAttnOpts) cudaWGMMA(g CUDALowerAttnGeom) string {
	var b strings.Builder
	if a.ClusterCombine {
		b.WriteString(mega.ClusterPrelude)
		b.WriteString("\n")
	}
	if a.Swizzle {
		b.WriteString(tcgen05.WGMMASwizzleHelpers)
	}
	wg := a.Name + "_wgmma"
	b.WriteString(tcgen05.WGMMAE4M3Func(wg, 64))
	fmt.Fprintf(&b, "// %s: paged FP8 GQA attention, %d/%d heads, %d query tokens, window %d, page %d, %d-key splits, depth %d, %d stages, wgmma.\n",
		a.Name, a.Hq, a.Hkv, a.QLen, a.Window, a.Page, a.Chunk, a.Depth, a.Stages)
	if a.ClusterCombine {
		fmt.Fprintf(&b, "__global__ void __cluster_dims__(%d, 1, 1) __launch_bounds__(128, 1) %s(\n    %s) {\n",
			mega.ClusterSize, a.Name, strings.Join(a.Params, ",\n    "))
	} else {
		fmt.Fprintf(&b, "__global__ void __launch_bounds__(128) %s(\n    %s) {\n", a.Name, strings.Join(a.Params, ",\n    "))
	}
	fmt.Fprintf(&b, "    constexpr int HQ = %d, HKV = %d, G = %d, L = %d, ROWS = %d, MROWS = 64, KW = 1;\n",
		a.Hq, a.Hkv, g.G, a.QLen, g.rows)
	b.WriteString("    constexpr int HPB = 1, HKVB = HKV, ROWS1 = ROWS, D = 64, KP = 4;\n")
	fmt.Fprintf(&b, "    constexpr int WINDOW = %d, PAGE = %d, DEPTH = %d, STEP = 64 * DEPTH, STAGES = %d;\n",
		a.Window, a.Page, a.Depth, a.Stages)
	if a.DeviceSplits {
		b.WriteString("    const int CHUNK = chunk;\n")
	} else {
		fmt.Fprintf(&b, "    constexpr int CHUNK = %d;\n", a.Chunk)
	}
	sqRB := 64
	if a.Swizzle {
		sqRB = 128
	}
	fmt.Fprintf(&b, "    constexpr int PIECES = STEP * KP, NP = (PIECES + 127) / 128, GROUP = %d, RB = 64, SQ_RB = %d;\n", attnGroup, sqRB)
	b.WriteString("    constexpr int STAGE_BYTES = 2 * STEP * RB, RING_BYTES = STAGES * STAGE_BYTES > MROWS * 256 ? STAGES * STAGE_BYTES : MROWS * 256;\n")
	if a.TableAhead >= 2 {
		fmt.Fprintf(&b, "    constexpr int TABLE_AHEAD = %d;\n", a.TableAhead)
	}
	fmt.Fprintf(&b, "    const float scale = %s * k_scale[0] * 1.4426950408889634f; // log2 domain\n",
		clFloatLiteral(a.QScale*a.SMScale))
	if a.ClusterCombine {
		b.WriteString(attnWGMMAHeadCluster)
	} else {
		b.WriteString(attnWGMMAHead)
	}
	table := attnTableAhead1
	if a.TableAhead >= 2 {
		table = attnTableAheadN
	}
	qload := attnWGMMAQ
	issue := attnWGMMAIssue
	vload := attnWGMMAVLoad
	qkTile := fmt.Sprintf(`        eg_wgmma_fence();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            %s(s, eg_wgmma_desc(sq + ks * 256, 128, 512), eg_wgmma_desc(kst + sub * 4096 + ks * 256, 128, 512));
        eg_wgmma_commit();
        eg_wgmma_wait<0>();
`, wg)
	if a.Swizzle {
		qload = attnWGMMAQSwizzle
		issue = attnWGMMAIssueSwizzle
		vload = attnWGMMAVLoadSwizzle
		qkTile = fmt.Sprintf(`        eg_wgmma_fence();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            %s(s, eg_wgmma_desc_128b(sq + ks * 32, 1024), eg_wgmma_desc_128b(kst + sub * 8192 + ks * 32, 1024));
        eg_wgmma_commit();
        eg_wgmma_wait<0>();
`, wg)
	}
	nsteps := "    const int nsteps = (c1 - c0 + STEP - 1) / STEP;\n"
	tail := attnTail
	if a.ClusterCombine {
		nsteps = "    const int nsteps = c1 > c0 ? (c1 - c0 + STEP - 1) / STEP : 0;\n"
		tail = attnClusterTail
	}
	b.WriteString(qload)
	b.WriteString(strings.NewReplacer(
		"ISSUE_STAGE\n", issue,
		"NSTEPS_DECL\n", nsteps,
		"QK_TILE\n", qkTile,
		"V_LOAD\n", vload,
		"TABLE_PREFETCH\n", table[0],
		"TABLE_STEP\n", table[1],
		"LOOP_TAIL\n", tail,
	).Replace(attnWGMMALoop))
	if a.Out == clBF16 {
		b.WriteString("    auto put = [&](size_t i, float v) { out[i] = eg_f32_to_bf16(v); };\n")
	} else {
		b.WriteString("    auto put = [&](size_t i, float v) { out[i] = v; };\n")
	}
	if a.ClusterCombine {
		b.WriteString(attnClusterCombine)
	} else {
		b.WriteString(attnCombine)
	}
	if a.Gate {
		fmt.Fprintf(&b, "    constexpr int GATE_STRIDE = %d, GATE_OFFSET = %d;\n    constexpr float GATE_EPS = %s;\n",
			a.GateStride, a.GateOffset, clFloatLiteral(a.GateEps))
		b.WriteString(attnGateStore)
	} else {
		b.WriteString(attnStore)
	}
	if a.ClusterCombine {
		fmt.Fprintf(&b, "EG_REGISTER_CLUSTER(%s)\n", a.Name)
	}
	return b.String()
}

const attnWGMMAHead = `    const int split = blockIdx.x, kvb = blockIdx.y, kvh0 = kvb, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane / 4, c = lane % 4;
    const int seqlen = seqlens[b], p0 = seqlen - L;
    const int kbegin = WINDOW ? max(0, p0 - WINDOW + 1) : 0;
    const int nsplit = (seqlen - kbegin + CHUNK - 1) / CHUNK;
    if (split >= nsplit) return;
    const int c0 = kbegin + split * CHUNK, c1 = min(seqlen, c0 + CHUNK);
    const float NEG_INF = -__uint_as_float(0x7f800000u);
    auto trow = [](int pr) { return pr; };
    auto qrow = [&](int pr) { // [token, head] index of partial row pr
        return (size_t)(b * L + pr / G) * HQ + kvh0 * G + pr % G;
    };

    EG_DYNAMIC_SMEM(unsigned char, dsmem);
    unsigned char* const sq = dsmem;
    __shared__ float red_m[MROWS], red_l[MROWS];
    __shared__ int last;
    // The cp.async ring: STAGES stages of STEP K rows then STEP V rows of RB
    // bytes; after the main loop, red_o.
    unsigned char* const ring = dsmem + MROWS * SQ_RB;
    float* const red_o = reinterpret_cast<float*>(ring);
`

const attnWGMMAHeadCluster = `    const int split = blockIdx.x, kvb = blockIdx.y, kvh0 = kvb, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane / 4, c = lane % 4;
    const int seqlen = seqlens[b], p0 = seqlen - L;
    const int kbegin = WINDOW ? max(0, p0 - WINDOW + 1) : 0;
    const int nsplit = (seqlen - kbegin + CHUNK - 1) / CHUNK;
    const int rank = eg_cluster_rank(), cl = split / 8, ncl = (nsplit + 7) / 8;
    if (cl >= ncl) return;
    const int c0 = kbegin + split * CHUNK, c1 = min(seqlen, c0 + CHUNK);
    const float NEG_INF = -__uint_as_float(0x7f800000u);
    auto trow = [](int pr) { return pr; };
    auto qrow = [&](int pr) { // [token, head] index of partial row pr
        return (size_t)(b * L + pr / G) * HQ + kvh0 * G + pr % G;
    };

    EG_DYNAMIC_SMEM(unsigned char, dsmem);
    unsigned char* const sq = dsmem;
    EG_SHARED(float, red_m, [MROWS]);
    EG_SHARED(float, red_l, [MROWS]);
    EG_SHARED(int, last, [1]);
    // The cp.async ring: STAGES stages of STEP K rows then STEP V rows of RB
    // bytes; after the main loop, red_o.
    unsigned char* const ring = dsmem + MROWS * SQ_RB;
    float* const red_o = reinterpret_cast<float*>(ring);
`

const attnWGMMAQ = `    auto kcore = [](int r, int ch) { return ((r / 8) * 4 + ch) * 128 + (r % 8) * 16; };
    for (int i = tid; i < MROWS * KP; i += 128) {
        const int r = i / KP, ch = i % KP;
        eg_u32x4 w = {0, 0, 0, 0};
        if (r < ROWS) w = eg_ldg16(q + qrow(r) * 64 + ch * 16);
        *reinterpret_cast<eg_u32x4*>(sq + kcore(r, ch)) = w;
    }
`

const attnWGMMAQSwizzle = `    auto kcore = [](int r, int ch) { return (int)eg_swizzle_128b((uint32_t)(r * 128 + ch * 16)); };
    auto vcore = [](int r, int ch) { return (int)eg_swizzle_128b((uint32_t)(r * 128 + 64 + ch * 16)); };
    for (int i = tid; i < MROWS * KP; i += 128) {
        const int r = i / KP, ch = i % KP;
        eg_u32x4 w = {0, 0, 0, 0};
        if (r < ROWS) w = eg_ldg16(q + qrow(r) * 64 + ch * 16);
        *reinterpret_cast<eg_u32x4*>(sq + kcore(r, ch)) = w;
    }
`

const attnWGMMAIssue = `            unsigned char* const dk = kd + kcore(piece / KP, piece % KP);
            unsigned char* const dv = kd + STEP * RB + (piece / KP) * RB + (piece % KP) * 16;
`

const attnWGMMAIssueSwizzle = `            unsigned char* const dk = kd + kcore(piece / KP, piece % KP);
            unsigned char* const dv = kd + vcore(piece / KP, piece % KP);
`

const attnWGMMAVLoad = `            const unsigned char* const vr = vst + (sub * 64 + ks * 16 + 2 * c) * RB + 8 * g;
            const eg_u32x2 va = *reinterpret_cast<const eg_u32x2*>(vr), vb = *reinterpret_cast<const eg_u32x2*>(vr + RB);
            const eg_u32x2 vc = *reinterpret_cast<const eg_u32x2*>(vr + 8 * RB), vd = *reinterpret_cast<const eg_u32x2*>(vr + 9 * RB);
`

const attnWGMMAVLoadSwizzle = `            const int k0 = sub * 64 + ks * 16 + 2 * c;
            const unsigned char* const vr0 = kst + vcore(k0, g >> 1) + (g & 1) * 8;
            const unsigned char* const vr1 = kst + vcore(k0 + 1, g >> 1) + (g & 1) * 8;
            const unsigned char* const vr2 = kst + vcore(k0 + 8, g >> 1) + (g & 1) * 8;
            const unsigned char* const vr3 = kst + vcore(k0 + 9, g >> 1) + (g & 1) * 8;
            const eg_u32x2 va = *reinterpret_cast<const eg_u32x2*>(vr0), vb = *reinterpret_cast<const eg_u32x2*>(vr1);
            const eg_u32x2 vc = *reinterpret_cast<const eg_u32x2*>(vr2), vd = *reinterpret_cast<const eg_u32x2*>(vr3);
`

const attnWGMMALoop = `    const int fk = tid * NP / KP;
    auto rowof = [&](int kb) -> long long {
        const int kp = kb + fk;
        if (tid * NP >= PIECES || kp >= c1) return -1;
        return (long long)page_table[(size_t)b * max_pages + kp / PAGE] * PAGE + kp % PAGE;
    };
    auto issue = [&](int st, long long row) {
        unsigned char* const kd = ring + st * STAGE_BYTES;
#pragma unroll
        for (int n = 0; n < NP; ++n) {
            const int piece = tid * NP + n;
            if (piece >= PIECES) break;
ISSUE_STAGE
            if (row >= 0) {
                const size_t at = ((size_t)row * HKV + kvh0) * 64 + (piece % KP) * 16;
                eg_cp_async16(dk, k_cache + at);
                eg_cp_async16(dv, v_cache + at);
            } else {
                // Past the chunk's end P is 0, and 0·NaN is NaN: zero K and V.
                *reinterpret_cast<eg_u32x4*>(dk) = eg_u32x4{0, 0, 0, 0};
                *reinterpret_cast<eg_u32x4*>(dv) = eg_u32x4{0, 0, 0, 0};
            }
        }
    };
NSTEPS_DECL
TABLE_PREFETCH
    eg_fence_proxy_async();
    __syncthreads();

    // This lane's two rows (warp*16 + g and +8): positions and first keys.
    int pos[2], lo[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = warp * 16 + g + 8 * h;
        pos[h] = p0 + min(r / G, L - 1);
        lo[h] = WINDOW ? max(0, pos[h] - WINDOW + 1) : 0;
    }
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f}, o[8][4] = {};

    for (int it = 0; it < nsteps; ++it) {
        eg_cp_async_wait<STAGES - 2>();
        eg_fence_proxy_async();
        __syncthreads();
TABLE_STEP
        eg_cp_async_commit();
        const int kb = c0 + it * STEP;
        const unsigned char* const kst = ring + (it % STAGES) * STAGE_BYTES;
        const unsigned char* const vst = kst + STEP * RB;
#pragma unroll
        for (int sub = 0; sub < DEPTH; ++sub) {
        const int key0 = kb + sub * 64;
        if (key0 >= c1) break;
        float s[32] = {};
QK_TILE
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = NEG_INF;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = key0 + nt * 8 + 2 * c + e;
                    float& x = s[nt * 4 + 2 * h + e];
                    x = key < c1 && key >= lo[h] && key <= pos[h] ? x * scale : NEG_INF;
                    mx = fmaxf(mx, x);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m[h], mx), base = mnew == NEG_INF ? 0.0f : mnew;
            const float corr = exp2f(m[h] - base);
            m[h] = mnew;
            l[h] *= corr;
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[t][2 * h] *= corr; o[t][2 * h + 1] *= corr; }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& x = s[nt * 4 + 2 * h + e];
                    x = exp2f(x - base);
                    l[h] += x;
                }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float* const sk = &s[ks * 8];
            const uint32_t pa[4] = {eg_pack_f16x2(sk[0], sk[1]), eg_pack_f16x2(sk[2], sk[3]),
                                    eg_pack_f16x2(sk[4], sk[5]), eg_pack_f16x2(sk[6], sk[7])};
V_LOAD
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t sel = (t % 4) | (4 + t % 4) << 4;
                const uint32_t vf[2] = {eg_e4m3x2_to_f16x2(t < 4 ? eg_prmt(va.x, vb.x, sel) : eg_prmt(va.y, vb.y, sel)),
                                        eg_e4m3x2_to_f16x2(t < 4 ? eg_prmt(vc.x, vd.x, sel) : eg_prmt(vc.y, vd.y, sel))};
                eg_mma_f16(o[t], pa, vf, o[t]);
            }
        }
        }
    }
    eg_cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
        const int r = warp * 16 + g + 8 * h;
        if (c == 0) { red_m[r] = m[h]; red_l[r] = l[h]; }
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                red_o[r * 64 + 8 * (2 * c + e) + t] = o[t][2 * h + e];
    }
    __syncthreads();
    const float vs = v_scale[0];
LOOP_TAIL
`

// NewCUDALowerAttnGeom constructs a [CUDALowerAttnGeom].
func NewCUDALowerAttnGeom(G, rows, mrows, mt, kw, hpb, rb int) CUDALowerAttnGeom {
	return CUDALowerAttnGeom{G: G, rows: rows, mrows: mrows, mt: mt, kw: kw, hpb: hpb, rb: rb}
}
