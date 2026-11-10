package cudalower

import (
	"fmt"
	"math"
	"strings"
)

// A DecodeAttention is grouped-query attention of one decode row per
// request over a paged BF16 KV cache in cudakv's layout: request b's token
// t is in slot block_table[b][t / PageSize]·PageSize + t % PageSize, and a
// slot holds KVHeads heads of HeadDim values. Request b attends its first
// seqlens[b] tokens, its own included.
//
// The kernel takes
//
//	q           BF16 [batch, NumHeads, HeadDim]
//	k_cache     BF16 [slots, KVHeads, HeadDim]
//	v_cache     BF16 [slots, KVHeads, HeadDim]
//	block_table int32 [batch, max_pages]
//	max_pages   int
//	seqlens     int32 [batch]
//	chunk       int, keys per split
//	out         BF16 [batch, NumHeads, HeadDim]
//	ws          workspace of [DecodeAttention.WorkspaceBytes]
//
// Each block of 128 threads owns one (request, KV head, split) and the
// KV head's NumHeads/KVHeads query heads. HeadDim/8 threads share a key,
// 8 dimensions each, so a block works on 1024/HeadDim keys at once; each
// keeps its own online softmax on CUDA cores, and the block merges them
// at the end. K and V stream through a two-stage cp.async ring.
//
// A request needing more than one split stores one (max, sum, output)
// partial per split in the workspace; the last block of the request to
// finish merges them in split order. [DecodeAttention.Plan] picks the
// split from a cost model.
type DecodeAttention struct {
	Name     string
	NumHeads int // query heads, at most 8 per KV head
	KVHeads  int
	HeadDim  int     // 64 or 128
	PageSize int     // tokens per cache block
	Scale    float32 // softmax scale; zero means 1/sqrt(HeadDim)

	// Variants are the variant paths compiled in. With any, the kernel
	// takes an eg_attn_variant after chunk, whose values pick each path's
	// behavior per launch: a zero window or softcap or a null sinks pointer
	// turns that path off. See [DecodeAttention.CheckVariant].
	Variants AttentionFeatures
}

// decodeAttnVariants are the variant paths DecodeAttention implements.
const decodeAttnVariants = AttnWindow | AttnSoftcap | AttnSinks

// CheckVariant reports whether a launch of a can serve a layer of variant
// v, naming each feature v needs that a was not compiled with.
func (a DecodeAttention) CheckVariant(v AttentionVariant) error {
	a, err := a.norm()
	if err != nil {
		return err
	}
	return checkAttentionVariant("decode attention "+a.Name, a.Variants, v, a.HeadDim)
}

func (a DecodeAttention) norm() (DecodeAttention, error) {
	if !cIdent(a.Name) {
		return a, fmt.Errorf("decode attention: bad name %q", a.Name)
	}
	if a.KVHeads < 1 || a.NumHeads < a.KVHeads || a.NumHeads%a.KVHeads != 0 || a.NumHeads/a.KVHeads > 8 {
		return a, fmt.Errorf("decode attention %s: %d query heads over %d KV heads, want at most 8 per KV head", a.Name, a.NumHeads, a.KVHeads)
	}
	if a.HeadDim != 64 && a.HeadDim != 128 {
		return a, fmt.Errorf("decode attention %s: head dim %d, want 64 or 128", a.Name, a.HeadDim)
	}
	if a.PageSize < 1 {
		return a, fmt.Errorf("decode attention %s: page size %d", a.Name, a.PageSize)
	}
	if bad := a.Variants &^ decodeAttnVariants; bad != 0 {
		return a, fmt.Errorf("decode attention %s: variant paths %s not implemented", a.Name, bad)
	}
	if a.Scale == 0 {
		a.Scale = float32(1 / math.Sqrt(float64(a.HeadDim)))
	}
	return a, nil
}

// stepKeys returns the keys a block stages per step: 8 KiB of K.
func (a DecodeAttention) stepKeys() int { return 4096 / a.HeadDim }

// keyLanes returns the keys a block works on at once.
func (a DecodeAttention) keyLanes() int { return 128 / (a.HeadDim / 8) }

// SharedBytes returns the kernel's static shared memory in bytes, or 0 if
// a is invalid.
func (a DecodeAttention) SharedBytes() int {
	a, err := a.norm()
	if err != nil {
		return 0
	}
	return a.ringBytes() + 4
}

// ringBytes returns the bytes of the two-stage K and V ring, which the
// merge of key lanes reuses.
func (a DecodeAttention) ringBytes() int {
	ring := 2 * 2 * a.stepKeys() * a.HeadDim * 2
	red := a.keyLanes() * a.NumHeads / a.KVHeads * (a.HeadDim + 2) * 4
	return max(ring, red)
}

// WorkspaceBytes returns the workspace size for batch requests split
// splits ways: batch·KVHeads int32 counters, padded to 16 bytes, then one
// (max, sum, HeadDim outputs) float partial per query head per split. The
// counters must be zero before the first launch; the kernel leaves them
// zero.
func (a DecodeAttention) WorkspaceBytes(batch, splits int) int {
	a, err := a.norm()
	if err != nil || batch < 1 || splits < 1 {
		return 0
	}
	return a.counterBytes(batch) + 4*batch*a.NumHeads*splits*(2+a.HeadDim)
}

func (a DecodeAttention) counterBytes(batch int) int { return (4*batch*a.KVHeads + 15) / 16 * 16 }

// Grid returns the launch shape for batch requests split splits ways.
func (a DecodeAttention) Grid(batch, splits int) (grid, block [3]int) {
	return [3]int{splits, a.KVHeads, batch}, [3]int{128, 1, 1}
}

// CUDA returns the kernel source, which needs [Prelude].
func (a DecodeAttention) CUDA() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	g := a.NumHeads / a.KVHeads
	param, lo, logit := "", "0", "acc"
	sink := func(indent, scale string) string { return "" }
	var b strings.Builder
	if a.Variants != 0 {
		b.WriteString(AttentionVariantCDecl)
		param = "    const eg_attn_variant av,\n"
	}
	if a.Variants&AttnWindow != 0 {
		lo = "av.window > 0 ? max(0, len - av.window) : 0"
	}
	if a.Variants&AttnSoftcap != 0 {
		// Logits are in log2 units; so is the cap.
		logit = "av.softcap > 0 ? av.softcap * 1.4426950408889634f * tanhf(acc / (av.softcap * 1.4426950408889634f)) : acc"
	}
	if a.Variants&AttnSinks != 0 {
		// The head's sink logit joins the denominator.
		sink = func(indent, scale string) string {
			return indent + "if (av.sinks) {\n" +
				indent + "    const float sl = av.sinks[kvh * G + h] * 1.4426950408889634f, nm = fmaxf(mx, sl), cr = exp2f(mx - nm);\n" +
				indent + "    sum = sum * cr + exp2f(sl - nm);\n" +
				indent + "    " + scale + "\n" +
				indent + "}\n"
		}
	}
	fmt.Fprintf(&b, `// %[1]s: paged BF16 decode attention, %[2]d query heads over %[3]d KV heads of %[4]d, split-KV.
__global__ void __launch_bounds__(128) %[1]s(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int max_pages,
    const int32_t* __restrict__ seqlens,
    int chunk,
%[10]s    uint16_t* __restrict__ out,
    unsigned char* __restrict__ ws) {
    constexpr int HQ = %[2]d, HKV = %[3]d, G = %[5]d, D = %[4]d, PAGE = %[6]d;
    constexpr int DC = D / 8, KL = 128 / DC, BK = %[7]d;
    constexpr float SCALE_LOG2 = %[8]v * 1.4426950408889634f;
    const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, c = tid %% DC, kl = tid / DC;
    // Keys lo .. len-1, chunk per split.
    const int len = seqlens[b], lo = %[11]s, nsplit = (len - lo + chunk - 1) / chunk;
    if (split >= nsplit) return;
    const int k0 = lo + split * chunk, k1 = min(len, k0 + chunk), nsteps = (k1 - k0 + BK - 1) / BK;
    alignas(16) __shared__ unsigned char smem[%[9]d];
    __shared__ int last;
    uint16_t* const sk = reinterpret_cast<uint16_t*>(smem);
    uint16_t* const sv = sk + 2 * BK * D;
    const int32_t* const table = block_table + (size_t)b * max_pages;

    // Query heads kvh·G .. kvh·G+G-1, this thread's 8 dimensions, in log2 units.
    float qf[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const eg_u32x4 w = eg_ldg16(q + ((size_t)b * HQ + kvh * G + h) * D + c * 8);
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            qf[h][2 * e] = eg_bf16_to_f32(u[e]) * SCALE_LOG2;
            qf[h][2 * e + 1] = eg_bf16_hi_to_f32(u[e]) * SCALE_LOG2;
        }
    }

    auto issue = [&](int stage, int step) {
        for (int i = tid; i < BK * DC; i += 128) {
            const int r = i / DC, cc = i %% DC, key = k0 + step * BK + r;
            if (key >= k1) continue;
            const size_t off = ((size_t)(table[key / PAGE] * PAGE + key %% PAGE) * HKV + kvh) * D + cc * 8;
            eg_cp_async16(&sk[(stage * BK + r) * D + cc * 8], k_cache + off);
            eg_cp_async16(&sv[(stage * BK + r) * D + cc * 8], v_cache + off);
        }
        eg_cp_async_commit();
    };

    const float NEG_INF = -__uint_as_float(0x7f800000u);
    float m[G], l[G], o[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        m[h] = NEG_INF, l[h] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[h][e] = 0.0f;
    }
    issue(0, 0);
    for (int it = 0; it < nsteps; ++it) {
        const int stage = it & 1;
        if (it + 1 < nsteps) issue(stage ^ 1, it + 1);
        else eg_cp_async_commit();
        eg_cp_async_wait<1>();
        __syncthreads();
#pragma unroll 1
        for (int r = kl; r < BK; r += KL) {
            const int key = k0 + it * BK + r;
            // Every thread shuffles; rows past k1 hold stale bytes, unused.
            const eg_u32x4 kw = *reinterpret_cast<const eg_u32x4*>(&sk[(stage * BK + r) * D + c * 8]);
            const uint32_t ku[4] = {kw.x, kw.y, kw.z, kw.w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) kf[2 * e] = eg_bf16_to_f32(ku[e]), kf[2 * e + 1] = eg_bf16_hi_to_f32(ku[e]);
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc += qf[h][e] * kf[e];
#pragma unroll
                for (int x = 1; x < DC; x <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, x);
                s[h] = %[12]s;
            }
            if (key >= k1) continue;
            const eg_u32x4 vw = *reinterpret_cast<const eg_u32x4*>(&sv[(stage * BK + r) * D + c * 8]);
            const uint32_t vu[4] = {vw.x, vw.y, vw.z, vw.w};
            float vf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) vf[2 * e] = eg_bf16_to_f32(vu[e]), vf[2 * e + 1] = eg_bf16_hi_to_f32(vu[e]);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float mn = fmaxf(m[h], s[h]), cr = exp2f(m[h] - mn), p = exp2f(s[h] - mn);
                m[h] = mn;
                l[h] = l[h] * cr + p;
#pragma unroll
                for (int e = 0; e < 8; ++e) o[h][e] = o[h][e] * cr + p * vf[e];
            }
        }
        __syncthreads();
    }
    eg_cp_async_wait<0>();

    // Merge the KL key lanes: red_o [KL][G][D], red_ml [KL][G][2].
    float* const red_o = reinterpret_cast<float*>(smem);
    float* const red_ml = red_o + KL * G * D;
#pragma unroll
    for (int h = 0; h < G; ++h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) red_o[(kl * G + h) * D + c * 8 + e] = o[h][e];
        if (c == 0) red_ml[(kl * G + h) * 2] = m[h], red_ml[(kl * G + h) * 2 + 1] = l[h];
    }
    __syncthreads();
    float* const all = reinterpret_cast<float*>(ws + (4 * (size_t)gridDim.z * HKV + 15) / 16 * 16) + ((size_t)b * HKV + kvh) * gridDim.x * G * (2 + D);
    for (int i = tid; i < G * D; i += 128) {
        const int h = i / D, d = i %% D;
        float mx = NEG_INF;
        for (int k = 0; k < KL; ++k) mx = fmaxf(mx, red_ml[(k * G + h) * 2]);
        const float base = mx == NEG_INF ? 0.0f : mx;
        float sum = 0.0f, acc = 0.0f;
        for (int k = 0; k < KL; ++k) {
            const float w = exp2f(red_ml[(k * G + h) * 2] - base);
            sum += w * red_ml[(k * G + h) * 2 + 1];
            acc += w * red_o[(k * G + h) * D + d];
        }
        if (nsplit == 1) {
%[13]s            out[((size_t)b * HQ + kvh * G + h) * D + d] = eg_pack_bf16x2(acc / sum, 0.0f) & 0xffffu;
        } else {
            float* const p = all + ((size_t)split * G + h) * (2 + D);
            p[2 + d] = acc;
            if (d == 0) p[0] = mx, p[1] = sum;
        }
    }
    if (nsplit == 1) return;

    // The last split of the request to finish merges the partials.
    int* const cnt = reinterpret_cast<int*>(ws) + (size_t)b * HKV + kvh;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt, 1) == nsplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) *cnt = 0;
    for (int i = tid; i < G * D / 2; i += 128) {
        const int h = i / (D / 2), d = 2 * (i %% (D / 2));
        float mx = NEG_INF;
        for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, eg_ld_cg2(all + ((size_t)s * G + h) * (2 + D)).x);
        float sum = 0.0f;
        float2 acc = {0.0f, 0.0f};
        for (int s = 0; s < nsplit; ++s) {
            const float* const p = all + ((size_t)s * G + h) * (2 + D);
            const float2 ml = eg_ld_cg2(p), v = eg_ld_cg2(p + 2 + d);
            const float w = exp2f(ml.x - mx);
            sum += w * ml.y;
            acc.x += w * v.x;
            acc.y += w * v.y;
        }
%[14]s        *reinterpret_cast<uint32_t*>(out + ((size_t)b * HQ + kvh * G + h) * D + d) = eg_pack_bf16x2(acc.x / sum, acc.y / sum);
    }
}
`, a.Name, a.NumHeads, a.KVHeads, a.HeadDim, g, a.PageSize, a.stepKeys(), a.Scale, a.ringBytes(),
		param, lo, logit, sink("            ", "acc *= cr;"), sink("        ", "acc.x *= cr, acc.y *= cr;"))
	return b.String(), nil
}

// Launcher returns
//
//	void Name_launch(int batch, int splits, <kernel params...>, cudaStream_t stream)
//
// which launches splits·KVHeads·batch blocks; chunk·splits must cover the
// longest request's attended keys (all of them, or Window for a windowed
// layer). The grid depends only on batch and splits, so a launch
// can be captured in a CUDA graph and replayed for shorter lengths.
func (a DecodeAttention) Launcher() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	param, arg := "", ""
	if a.Variants != 0 {
		param, arg = " eg_attn_variant av,", " av,"
	}
	return fmt.Sprintf(`inline void %[1]s_launch(int batch, int splits, const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* block_table, int max_pages, const int32_t* seqlens, int chunk,%[3]s uint16_t* out, unsigned char* ws, cudaStream_t stream) {
    const dim3 grid(splits, %[2]d, batch), block(128);
    if (batch > 0 && splits > 0) EG_LAUNCH(%[1]s, grid, block, 0, stream, q, k_cache, v_cache, block_table, max_pages, seqlens, chunk,%[4]s out, ws);
}
`, a.Name, a.KVHeads, param, arg), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (a DecodeAttention) Source() (string, error) {
	k, err := a.CUDA()
	if err != nil {
		return "", err
	}
	l, err := a.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + k + "\n" + l, nil
}

// Reference computes the attention output [batch, NumHeads, HeadDim] in
// float64 from q, k and v in the kernel's layouts, with blockTable holding
// maxPages entries per request, for a layer of variant av. sinks holds a
// logit per query head when av has Sinks.
func (a DecodeAttention) Reference(q, k, v []float32, blockTable []int32, maxPages int, seqlens []int32, av AttentionVariant, sinks []float32) ([]float64, error) {
	a, err := a.norm()
	if err != nil {
		return nil, err
	}
	if err := av.Validate(a.HeadDim); err != nil {
		return nil, fmt.Errorf("decode attention %s: %w", a.Name, err)
	}
	d, hq, hkv := a.HeadDim, a.NumHeads, a.KVHeads
	if len(q) != len(seqlens)*hq*d || len(blockTable) != len(seqlens)*maxPages {
		return nil, fmt.Errorf("decode attention %s: %d query values and %d table entries for %d requests", a.Name, len(q), len(blockTable), len(seqlens))
	}
	if av.Sinks && len(sinks) != hq {
		return nil, fmt.Errorf("decode attention %s: %d sinks for %d query heads", a.Name, len(sinks), hq)
	}
	out := make([]float64, len(q))
	for b, n := range seqlens {
		if n < 1 || int(n) > maxPages*a.PageSize {
			return nil, fmt.Errorf("decode attention %s: request %d has %d tokens", a.Name, b, n)
		}
		slot := func(t int) int { return int(blockTable[b*maxPages+t/a.PageSize])*a.PageSize + t%a.PageSize }
		for h := range hq {
			kvh := h / (hq / hkv)
			qv := q[(b*hq+h)*d:][:d]
			score := func(t int) float64 {
				kv := k[(slot(t)*hkv+kvh)*d:][:d]
				var s float64
				for j := range d {
					s += float64(qv[j]) * float64(kv[j])
				}
				return s * float64(a.Scale)
			}
			value := func(t, j int) float64 { return float64(v[(slot(t)*hkv+kvh)*d+j]) }
			var sink float64
			if av.Sinks {
				sink = float64(sinks[h])
			}
			av.attend(int(n)-1, score, value, sink, out[(b*hq+h)*d:][:d])
		}
	}
	return out, nil
}

// A DecodePlan is a launch of a [DecodeAttention]: its split and the cost
// model's estimate of the kernel's device time. A span of the launch
// records Signature as egraph.plan_signature and PredictedNs as
// egraph.predicted_ns, so the measured time can correct the model.
type DecodePlan struct {
	Splits      int     // grid x
	Chunk       int     // keys per split
	Blocks      int     // blocks with keys to attend
	Slots       int     // resident blocks the model assumes
	PredictedNs float64 // modeled, not measured

	Variants AttentionFeatures // the kernel's variant paths
}

// Signature returns the plan's name for kernel name: its split, and its
// variant paths when it has any.
func (p DecodePlan) Signature(name string) string {
	s := fmt.Sprintf("%s/splits=%d/chunk=%d", name, p.Splits, p.Chunk)
	if p.Variants != 0 {
		s += "/variants=" + p.Variants.String()
	}
	return s
}

// decodeCombineNs is the modeled cost of a split request's merge beyond
// its bytes: the ticket and the serial pass of one block. It is a round
// figure and has not been measured. It decides no split Plan picks for
// the Llama-3.2-1B layout on an L4 at batch 1 to 64 and 64 to 8192 keys:
// 0, 1500 and 3000 ns give the same picks there
// (TestDecodeAttentionPlanCombineCost).
const decodeCombineNs = 1500

// Plan picks the split for one decode step over requests of seqlens
// tokens on cfg's device, and returns it with its modeled device time.
// For a windowed layer, pass each request's attended keys,
// min(length, window).
//
// The model streams every request's K and V once at the device's memory
// bandwidth shared evenly by its resident blocks, so a block of chunk keys
// takes chunk·4·HeadDim bytes at bandwidth/slots, and the blocks run in
// waves of slots. A split adds the partials' bytes, written and read, and
// decodeCombineNs. Plan takes the cheapest split, the fewest on a tie.
func (a DecodeAttention) Plan(seqlens []int32, cfg CostConfig) (DecodePlan, error) {
	return a.plan(seqlens, cfg, decodeCombineNs)
}

// plan is Plan with combineNs in place of decodeCombineNs.
func (a DecodeAttention) plan(seqlens []int32, cfg CostConfig, combineNs float64) (DecodePlan, error) {
	a, err := a.norm()
	if err != nil {
		return DecodePlan{}, err
	}
	if len(seqlens) == 0 {
		return DecodePlan{}, fmt.Errorf("decode attention %s: no requests", a.Name)
	}
	cfg, err = cfg.norm()
	if err != nil {
		return DecodePlan{}, fmt.Errorf("decode attention %s: %w", a.Name, err)
	}
	if cfg.SMs <= 0 {
		return DecodePlan{}, fmt.Errorf("decode attention %s: no SM count for %s", a.Name, cfg.deviceName())
	}
	perSM := 16
	if p, ok := cfg.profile(); ok {
		if n := p.ThreadsPerSM.Value / 128; n > 0 {
			perSM = min(perSM, int(n))
		}
		if n := p.BlocksPerSM.Value; n > 0 {
			perSM = min(perSM, int(n))
		}
		if n := p.SharedPerSM.Value / int64(a.SharedBytes()); n > 0 {
			perSM = min(perSM, int(n))
		}
	}
	slots := cfg.SMs * perSM
	bw := cfg.Ceiling.PeakMemoryGBps // bytes per ns
	maxLen := 0
	for b, n := range seqlens {
		if n < 1 {
			return DecodePlan{}, fmt.Errorf("decode attention %s: request %d has %d tokens", a.Name, b, n)
		}
		maxLen = max(maxLen, int(n))
	}
	bk := a.stepKeys()
	keyBytes := float64(4 * a.HeadDim)
	partBytes := float64(4 * (a.NumHeads / a.KVHeads) * (2 + a.HeadDim))
	var best DecodePlan
	prev := 0
	for s := 1; s <= (maxLen+bk-1)/bk; s++ {
		chunk := ((maxLen+s-1)/s + bk - 1) / bk * bk
		p := DecodePlan{Splits: (maxLen + chunk - 1) / chunk, Chunk: chunk, Slots: slots, Variants: a.Variants}
		if p.Splits == prev {
			continue
		}
		prev = p.Splits
		parts := 0
		for _, n := range seqlens {
			parts += (int(n) + chunk - 1) / chunk
		}
		p.Blocks = parts * a.KVHeads
		waves := (p.Blocks + slots - 1) / slots
		p.PredictedNs = float64(waves) * float64(chunk) * keyBytes * float64(slots) / bw
		if p.Splits > 1 {
			p.PredictedNs += combineNs + 2*float64(p.Blocks)*partBytes/bw
		}
		if best.Splits == 0 || p.PredictedNs < best.PredictedNs {
			best = p
		}
	}
	return best, nil
}
