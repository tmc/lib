package kernelfuzz

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
)

// VerifyMode controls how [VerifyOrderMatch] compares tie-order outputs.
type VerifyMode string

const (
	// VerifyExact requires bit-for-bit ULP=0 reduction parity and exact index
	// ordering on all tie probes.
	VerifyExact VerifyMode = "exact"

	// VerifySetInvariant requires bit-for-bit ULP=0 reduction parity and allows
	// any permutation within an equal-score tie cluster, while still rejecting
	// wrong scores, duplicate indices, or indices from the wrong cluster.
	VerifySetInvariant VerifyMode = "set-invariant"
)

// ReductionProbe is a deterministic non-associative input vector crafted to
// separate floating-point reduction trees and accumulation precisions.
type ReductionProbe struct {
	Name        string    `json:"name"`
	DType       string    `json:"dtype"`
	Kind        string    `json:"kind"` // "sum", "rmsnorm", "topk_sum", "softmax"
	BlockSize   int       `json:"block_size,omitempty"`
	TopK        int       `json:"top_k,omitempty"`
	Eps         float32   `json:"eps,omitempty"`
	Values      []float32 `json:"values"`
	Description string    `json:"description,omitempty"`
}

// TieProbe is a deterministic score vector with exact ties crafted to separate
// tie-breaking policies (stable ascending, index descending, bitonicSort, and
// unstable set-only selection).
type TieProbe struct {
	Name        string    `json:"name"`
	Scores      []float32 `json:"scores"`
	K           int       `json:"k"`
	Clusters    [][]int   `json:"clusters"`
	Description string    `json:"description,omitempty"`
}

// ProbeSuite holds the reduction and tie probes used to fingerprint an op.
type ProbeSuite struct {
	ReductionProbes []ReductionProbe `json:"reduction_probes"`
	TieProbes       []TieProbe       `json:"tie_probes"`
}

// ReductionResult captures the exact bit-level output of one [ReductionProbe].
type ReductionResult struct {
	Probe  string    `json:"probe"`
	DType  string    `json:"dtype"`
	Kind   string    `json:"kind"`
	Values []float32 `json:"values"`
	Bits   []string  `json:"bits"`
	Digest string    `json:"digest"`
}

// TieResult captures the output index order of one [TieProbe].
type TieResult struct {
	Probe   string    `json:"probe"`
	K       int       `json:"k"`
	Indices []int     `json:"indices"`
	Scores  []float32 `json:"scores"`
	Digest  string    `json:"digest"`
}

// OrderFingerprint records the reduction-tree and tie-order behavior of an op
// across a [ProbeSuite].
type OrderFingerprint struct {
	OpName     string            `json:"op_name"`
	OrderClass string            `json:"order_class,omitempty"`
	Reductions []ReductionResult `json:"reductions,omitempty"`
	Ties       []TieResult       `json:"ties,omitempty"`
	Digest     string            `json:"digest"`
}

// VerifyOptions configures [VerifyOrderMatch].
type VerifyOptions struct {
	Mode   VerifyMode
	MaxULP uint32
}

// ReductionDiff pinpoints the first diverging element of a reduction probe.
type ReductionDiff struct {
	Probe     string  `json:"probe"`
	DType     string  `json:"dtype"`
	Kind      string  `json:"kind"`
	Index     int     `json:"index"`
	RefValue  float32 `json:"ref_value"`
	CandValue float32 `json:"cand_value"`
	RefBits   string  `json:"ref_bits"`
	CandBits  string  `json:"cand_bits"`
	ULP       uint32  `json:"ulp"`
	Reason    string  `json:"reason"`
}

// TieDiff pinpoints the first diverging position or tie cluster of a tie probe.
type TieDiff struct {
	Probe     string `json:"probe"`
	Position  int    `json:"position"`
	RefIndex  int    `json:"ref_index"`
	CandIndex int    `json:"cand_index"`
	Cluster   []int  `json:"cluster,omitempty"`
	Reason    string `json:"reason"`
}

// OrderDiff is the structured comparison returned by [VerifyOrderMatch].
type OrderDiff struct {
	Match          bool            `json:"match"`
	Mode           VerifyMode      `json:"mode"`
	RefOp          string          `json:"ref_op"`
	CandOp         string          `json:"cand_op"`
	RefDigest      string          `json:"ref_digest"`
	CandDigest     string          `json:"cand_digest"`
	MaxULP         uint32          `json:"max_ulp"`
	ReductionDiffs []ReductionDiff `json:"reduction_diffs,omitempty"`
	TieDiffs       []TieDiff       `json:"tie_diffs,omitempty"`
	Summary        string          `json:"summary"`
}

// ReductionFunc evaluates a [ReductionProbe] and returns its FP32 output slice.
type ReductionFunc func(probe ReductionProbe) []float32

// TieFunc evaluates a [TieProbe] and returns the selected/sorted indices.
type TieFunc func(probe TieProbe) []int

// DefaultOrderProbeSuite returns a deterministic host-runnable suite of
// non-associative FP32/BF16 reduction probes and exact-tie probes.
func DefaultOrderProbeSuite() ProbeSuite {
	return ProbeSuite{
		ReductionProbes: []ReductionProbe{
			probeCancelPair24F32(),
			probeCancelPair25F32(),
			probeULPLadderF32(),
			probeWarpXOR32F32(),
			probeBlock128StrideF32(),
			probeCancelBF16(),
			probeULPLadderBF16(),
			probeRMSNormFlashInferF32(),
			probeTopKSumF32(),
			probeSoftmaxBlock128F32(),
		},
		TieProbes: []TieProbe{
			probeUniformTie(8, 8),
			probeUniformTie(16, 8),
			probeMultiClusterTie16(),
			probeBitonicPower2Tie16(),
		},
	}
}

func probeCancelPair24F32() ReductionProbe {
	const big float32 = 1 << 24 // 16777216.0: +big+1 rounds to +big, -big+1 is -big+1
	return ReductionProbe{
		Name:        "cancel_pair_2p24_f32",
		DType:       DTypeF32.String(),
		Kind:        "sum",
		Values:      []float32{big, 1.0, -big, 1.0},
		Description: "classic [+2^24, 1.0, -2^24, 1.0] half-ULP cancellation probe",
	}
}

func probeCancelPair25F32() ReductionProbe {
	const big float32 = 1 << 25 // 33554432.0: ±big+1 both absorb 1.0
	return ReductionProbe{
		Name:        "cancel_pair_2p25_f32",
		DType:       DTypeF32.String(),
		Kind:        "sum",
		Values:      []float32{big, 1.0, -big, 1.0},
		Description: "[+2^25, 1.0, -2^25, 1.0] separates left-to-right (1), pairwise (0), and FP64 (2)",
	}
}

func probeULPLadderF32() ReductionProbe {
	vals := make([]float32, 64)
	const big float32 = 1 << 25
	vals[0] = big
	vals[1] = 1.0
	vals[2] = float32(math.Ldexp(1.0, -10))
	vals[3] = float32(math.Ldexp(1.0, -23))
	vals[4] = -big
	vals[5] = 1.0
	vals[6] = float32(math.Ldexp(3.0, -22))
	vals[7] = math.SmallestNonzeroFloat32
	for i := 8; i < len(vals); i++ {
		switch i % 8 {
		case 0:
			vals[i] = float32(math.Ldexp(1.0, 23-(i%5)))
		case 1:
			vals[i] = float32(math.Ldexp(1.0, -(i % 20)))
		case 2:
			vals[i] = -float32(math.Ldexp(1.0, 23-((i-2)%5)))
		case 3:
			vals[i] = float32(math.Ldexp(1.5, -(i % 15)))
		case 4:
			vals[i] = float32(i) * 0.125
		case 5:
			vals[i] = -float32(i-1) * 0.125
		case 6:
			vals[i] = float32(math.Ldexp(1.0, -22))
		case 7:
			vals[i] = float32(math.Ldexp(1.0, -12))
		}
	}
	return ReductionProbe{
		Name:        "ulp_ladder_f32",
		DType:       DTypeF32.String(),
		Kind:        "sum",
		Values:      vals,
		Description: "64-element FP32 exponent/ULP ladder with subnormal and cancellation terms",
	}
}

func probeWarpXOR32F32() ReductionProbe {
	vals := make([]float32, 64)
	const big float32 = 1 << 25
	// Lane 0 (indices 0, 32): cancels +big and -big locally in warp-strided accumulation.
	vals[0] = big
	vals[32] = -big
	// Lane 1 (indices 1, 33): accumulates 1.0 + 1.0 = 2.0 before XOR butterfly.
	vals[1] = 1.0
	vals[33] = 1.0
	// Lane 16 (indices 16, 48) and Lane 17 (indices 17, 49): asymmetric across ^=16 vs ^=1.
	vals[16] = big
	vals[48] = 1.0
	vals[17] = -big
	vals[49] = 1.0
	// Small ULP-sensitive terms on remaining lanes.
	for lane := 2; lane < 32; lane++ {
		if lane == 16 || lane == 17 {
			continue
		}
		vals[lane] = float32(math.Ldexp(1.0, -(lane % 12)))
		vals[lane+32] = float32(math.Ldexp(1.25, -((lane + 3) % 12)))
	}
	return ReductionProbe{
		Name:        "warp_xor32_f32",
		DType:       DTypeF32.String(),
		Kind:        "sum",
		BlockSize:   32,
		Values:      vals,
		Description: "64-element stride-32 probe separating warp XOR butterfly from pairwise and sequential",
	}
}

func probeBlock128StrideF32() ReductionProbe {
	vals := make([]float32, 256)
	const big float32 = 1 << 25
	// Block 0 [0..127]: +big at 0, ones in [1..63], -big at 127.
	vals[0] = big
	for i := 1; i < 64; i++ {
		vals[i] = 1.0
	}
	vals[64] = float32(math.Ldexp(1.0, -10))
	for i := 65; i < 127; i++ {
		vals[i] = float32(math.Ldexp(1.0, -(i % 14)))
	}
	vals[127] = -big

	// Block 1 [128..255]: +big at 128, ones in [129..191], -big at 192, small tail.
	vals[128] = big
	for i := 129; i < 192; i++ {
		vals[i] = 1.0
	}
	vals[192] = -big
	for i := 193; i < 256; i++ {
		vals[i] = float32(math.Ldexp(1.5, -(i % 16)))
	}
	return ReductionProbe{
		Name:        "block128_stride_f32",
		DType:       DTypeF32.String(),
		Kind:        "sum",
		BlockSize:   128,
		Values:      vals,
		Description: "256-element block_n=128 probe separating 128-wide block reduction from warp-32 and pairwise",
	}
}

func probeCancelBF16() ReductionProbe {
	// In BF16 (7 mantissa bits), 512.0 + 1.0 == 512.0 and -512.0 + 1.0 == -512.0.
	raw := []float32{512.0, 1.0, -512.0, 1.0, 256.0, 0.5, -256.0, 0.5}
	vals := make([]float32, len(raw))
	for i, v := range raw {
		vals[i] = BF16ToFloat32(Float32ToBF16(v))
	}
	return ReductionProbe{
		Name:        "cancel_bf16",
		DType:       DTypeBF16.String(),
		Kind:        "sum",
		Values:      vals,
		Description: "BF16 cancellation probe [512, 1, -512, 1, ...] separating BF16 vs FP32 accumulation and tree shapes",
	}
}

func probeULPLadderBF16() ReductionProbe {
	vals := make([]float32, 32)
	vals[0] = 512.0
	vals[1] = 1.0
	vals[2] = -512.0
	vals[3] = 1.0
	for i := 4; i < len(vals); i++ {
		v := float32(math.Ldexp(1.0+float64(i%4)*0.25, (i%9)-4))
		if i%3 == 0 {
			v = -v
		}
		vals[i] = BF16ToFloat32(Float32ToBF16(v))
	}
	return ReductionProbe{
		Name:        "ulp_ladder_bf16",
		DType:       DTypeBF16.String(),
		Kind:        "sum",
		Values:      vals,
		Description: "32-element BF16 exponent ladder probe",
	}
}

func probeRMSNormFlashInferF32() ReductionProbe {
	// Values crafted so x[i]^2 spans ~2^26 down to 2^-2 across float4 lanes and
	// warp boundaries, making sum(x^2) sensitive to FlashInfer's 4-wide lane +
	// warp-XOR reduction order vs naive sequential sum vs FP64.
	vals := make([]float32, 256)
	vals[0] = 8192.0 // x^2 = 2^26
	vals[1] = 1.0
	vals[2] = 0.5
	vals[3] = 1.0
	vals[4] = 1.0
	vals[5] = 8192.0
	vals[6] = 1.0
	vals[7] = 0.5
	for i := 8; i < len(vals); i++ {
		switch i % 4 {
		case 0:
			vals[i] = 1.0 + float32(i%7)*0.125
		case 1:
			vals[i] = 0.5 + float32(i%5)*0.0625
		case 2:
			vals[i] = 2.0 + float32(i%3)*0.25
		case 3:
			vals[i] = 0.25 + float32(i%11)*0.03125
		}
	}
	return ReductionProbe{
		Name:        "rmsnorm_flashinfer_f32",
		DType:       DTypeF32.String(),
		Kind:        "rmsnorm",
		BlockSize:   128,
		Eps:         1e-6,
		Values:      vals,
		Description: "256-element RMSNorm probe separating FlashInfer float4+warp-XOR reduction from naive and FP64",
	}
}

func probeTopKSumF32() ReductionProbe {
	// 64 elements with K=16. The top-16 values include large and small positive
	// values placed in unsorted order so summing in descending top-k order
	// differs from original-index left-to-right order and pairwise tree order.
	vals := make([]float32, 64)
	for i := range vals {
		vals[i] = -float32(i+1) * 0.25
	}
	// Plant 16 top values at scattered indices.
	topIdx := []int{3, 19, 7, 42, 0, 55, 11, 28, 63, 14, 37, 2, 48, 21, 9, 60}
	topVal := []float32{
		1.0,
		float32(1 << 25),
		1.0,
		1.0,
		1.0,
		float32(1 << 24),
		1.0,
		0.5,
		1.0,
		1.0,
		0.5,
		1.0,
		float32(math.Ldexp(1.0, -5)),
		1.0,
		1.0,
		0.5,
	}
	for i, idx := range topIdx {
		vals[idx] = topVal[i]
	}
	return ReductionProbe{
		Name:        "topk_sum_f32",
		DType:       DTypeF32.String(),
		Kind:        "topk_sum",
		TopK:        16,
		Values:      vals,
		Description: "64-element top-16 sum probe separating torch.topk descending-order sum from index-order and pairwise",
	}
}

func probeSoftmaxBlock128F32() ReductionProbe {
	// 1024 elements (8 tiles of block_n=128) from a fixed LCG. Each tile's
	// maximum rises, forcing FA4's online rescaling exp(m_old - m_new) at every
	// 128-element tile boundary so the denominator rounds differently from a
	// two-pass sequential sum.
	vals := make([]float32, 1024)
	state := uint32(12345)
	for i := range vals {
		state = state*1664525 + 1013904223
		u := float32(state>>8) / float32(1<<24) // [0, 1)
		vals[i] = u*6.0 - 3.0 + float32(i/128)*0.75
	}
	return ReductionProbe{
		Name:        "softmax_block128_f32",
		DType:       DTypeF32.String(),
		Kind:        "softmax",
		BlockSize:   128,
		Values:      vals,
		Description: "1024-element softmax probe separating FA4 block_n=128 online rescaling from block_n=64, naive, and FP64",
	}
}

func probeUniformTie(n, k int) TieProbe {
	scores := make([]float32, n)
	cluster := make([]int, n)
	for i := range n {
		scores[i] = 1.0
		cluster[i] = i
	}
	return TieProbe{
		Name:        fmt.Sprintf("uniform_tie_%d_k%d", n, k),
		Scores:      scores,
		K:           k,
		Clusters:    [][]int{cluster},
		Description: fmt.Sprintf("%d-element all-equal score vector (top-%d)", n, k),
	}
}

func probeMultiClusterTie16() TieProbe {
	// 4 distinct score levels, 4 tied elements each, interleaved across indices 0..15.
	scores := []float32{
		2.0, 4.0, 1.0, 3.0,
		4.0, 1.0, 3.0, 2.0,
		3.0, 2.0, 4.0, 1.0,
		1.0, 3.0, 2.0, 4.0,
	}
	return TieProbe{
		Name:   "multi_cluster_tie_16",
		Scores: scores,
		K:      8,
		Clusters: [][]int{
			{1, 4, 10, 15}, // score 4.0
			{3, 6, 8, 13},  // score 3.0
			{0, 7, 9, 14},  // score 2.0
			{2, 5, 11, 12}, // score 1.0
		},
		Description: "16-element interleaved 4-cluster tie vector (top-8)",
	}
}

func probeBitonicPower2Tie16() TieProbe {
	// Specifically arranged so a 16-element descending bitonicSort network
	// permutes tied indices differently from both stable-ascending and index-descending.
	scores := []float32{
		1.0, 3.0, 2.0, 3.0,
		2.0, 1.0, 3.0, 2.0,
		3.0, 2.0, 1.0, 3.0,
		2.0, 3.0, 1.0, 2.0,
	}
	return TieProbe{
		Name:   "bitonic_power2_tie_16",
		Scores: scores,
		K:      16,
		Clusters: [][]int{
			{1, 3, 6, 8, 11, 13}, // score 3.0
			{2, 4, 7, 9, 12, 15}, // score 2.0
			{0, 5, 10, 14},       // score 1.0
		},
		Description: "16-element power-of-2 tie vector separating bitonicSort tie-order from stable-asc and index-desc",
	}
}

// FingerprintOrder runs suite against reduceFn and tieFn and returns a
// deterministic [OrderFingerprint]. Either function may be nil to fingerprint
// only reductions or only ties.
func FingerprintOrder(opName, orderClass string, suite ProbeSuite, reduceFn ReductionFunc, tieFn TieFunc) OrderFingerprint {
	fp := OrderFingerprint{
		OpName:     opName,
		OrderClass: orderClass,
	}
	if reduceFn != nil {
		fp.Reductions = make([]ReductionResult, 0, len(suite.ReductionProbes))
		for _, p := range suite.ReductionProbes {
			out := reduceFn(p)
			bits := make([]string, len(out))
			for i, v := range out {
				bits[i] = fmt.Sprintf("0x%08x", math.Float32bits(v))
			}
			fp.Reductions = append(fp.Reductions, ReductionResult{
				Probe:  p.Name,
				DType:  p.DType,
				Kind:   p.Kind,
				Values: slices.Clone(out),
				Bits:   bits,
				Digest: hashFloat32Slice(out),
			})
		}
	}
	if tieFn != nil {
		fp.Ties = make([]TieResult, 0, len(suite.TieProbes))
		for _, p := range suite.TieProbes {
			idx := tieFn(p)
			scores := make([]float32, len(idx))
			for i, pos := range idx {
				if pos >= 0 && pos < len(p.Scores) {
					scores[i] = p.Scores[pos]
				} else {
					scores[i] = float32(math.NaN())
				}
			}
			fp.Ties = append(fp.Ties, TieResult{
				Probe:   p.Name,
				K:       p.K,
				Indices: slices.Clone(idx),
				Scores:  scores,
				Digest:  hashIntSlice(idx),
			})
		}
	}
	fp.Digest = hashFingerprint(fp)
	return fp
}

// ULPDiffFloat32 returns the IEEE-754 ULP distance between a and b, and
// whether both values are comparable (false if either is NaN or if one is Inf
// and the other is finite or opposite-sign Inf).
func ULPDiffFloat32(a, b float32) (uint32, bool) {
	ab := math.Float32bits(a)
	bb := math.Float32bits(b)
	if ab == bb {
		return 0, true
	}
	if math.IsNaN(float64(a)) || math.IsNaN(float64(b)) {
		return math.MaxUint32, false
	}
	if math.IsInf(float64(a), 0) || math.IsInf(float64(b), 0) {
		return math.MaxUint32, false
	}
	// Map IEEE-754 float32 bits to a monotonically ordered uint32 space.
	oa := float32OrderKey(ab)
	ob := float32OrderKey(bb)
	if oa > ob {
		return oa - ob, true
	}
	return ob - oa, true
}

func float32OrderKey(bits uint32) uint32 {
	if bits&0x80000000 != 0 {
		return ^bits
	}
	return bits | 0x80000000
}

// VerifyOrderMatch compares candidate cand against reference ref under opts.
// In [VerifyExact] mode (the default), every reduction output must match within
// opts.MaxULP (0 = exact bit-for-bit including -0.0 sign) and every tie probe
// must produce the exact same index sequence. In [VerifySetInvariant] mode,
// tie probes allow any permutation within an equal-score tie cluster.
func VerifyOrderMatch(ref, cand OrderFingerprint, opts VerifyOptions) OrderDiff {
	mode := opts.Mode
	if mode == "" {
		mode = VerifyExact
	}
	diff := OrderDiff{
		Match:      true,
		Mode:       mode,
		RefOp:      ref.OpName,
		CandOp:     cand.OpName,
		RefDigest:  ref.Digest,
		CandDigest: cand.Digest,
		MaxULP:     opts.MaxULP,
	}

	candRed := make(map[string]ReductionResult, len(cand.Reductions))
	for _, r := range cand.Reductions {
		candRed[r.Probe] = r
	}
	for _, rr := range ref.Reductions {
		cr, ok := candRed[rr.Probe]
		if !ok {
			diff.Match = false
			diff.ReductionDiffs = append(diff.ReductionDiffs, ReductionDiff{
				Probe:  rr.Probe,
				DType:  rr.DType,
				Kind:   rr.Kind,
				Index:  -1,
				Reason: "missing reduction probe in candidate fingerprint",
			})
			continue
		}
		if len(rr.Values) != len(cr.Values) {
			diff.Match = false
			diff.ReductionDiffs = append(diff.ReductionDiffs, ReductionDiff{
				Probe:  rr.Probe,
				DType:  rr.DType,
				Kind:   rr.Kind,
				Index:  -1,
				Reason: fmt.Sprintf("output length mismatch: ref=%d cand=%d", len(rr.Values), len(cr.Values)),
			})
			continue
		}
		for i := range rr.Values {
			rb := math.Float32bits(rr.Values[i])
			cb := math.Float32bits(cr.Values[i])
			if rb == cb {
				continue
			}
			ulp, comparable := ULPDiffFloat32(rr.Values[i], cr.Values[i])
			if opts.MaxULP == 0 || !comparable || ulp > opts.MaxULP {
				diff.Match = false
				reason := fmt.Sprintf("reduction order diverged at index %d: ulp=%d > max_ulp=%d", i, ulp, opts.MaxULP)
				if !comparable {
					reason = fmt.Sprintf("non-finite mismatch at index %d", i)
				} else if rb != cb && ulp == 1 && rr.Values[i] == 0 && cr.Values[i] == 0 {
					reason = fmt.Sprintf("zero sign mismatch at index %d", i)
				}
				diff.ReductionDiffs = append(diff.ReductionDiffs, ReductionDiff{
					Probe:     rr.Probe,
					DType:     rr.DType,
					Kind:      rr.Kind,
					Index:     i,
					RefValue:  rr.Values[i],
					CandValue: cr.Values[i],
					RefBits:   fmt.Sprintf("0x%08x", rb),
					CandBits:  fmt.Sprintf("0x%08x", cb),
					ULP:       ulp,
					Reason:    reason,
				})
				break
			}
		}
	}

	candTie := make(map[string]TieResult, len(cand.Ties))
	for _, t := range cand.Ties {
		candTie[t.Probe] = t
	}
	for _, rt := range ref.Ties {
		ct, ok := candTie[rt.Probe]
		if !ok {
			diff.Match = false
			diff.TieDiffs = append(diff.TieDiffs, TieDiff{
				Probe:     rt.Probe,
				Position:  -1,
				RefIndex:  -1,
				CandIndex: -1,
				Reason:    "missing tie probe in candidate fingerprint",
			})
			continue
		}
		if len(rt.Indices) != len(ct.Indices) {
			diff.Match = false
			diff.TieDiffs = append(diff.TieDiffs, TieDiff{
				Probe:     rt.Probe,
				Position:  -1,
				RefIndex:  len(rt.Indices),
				CandIndex: len(ct.Indices),
				Reason:    fmt.Sprintf("tie output length mismatch: ref=%d cand=%d", len(rt.Indices), len(ct.Indices)),
			})
			continue
		}
		if mode == VerifySetInvariant {
			if td, bad := verifyTieSetInvariant(rt, ct); bad {
				diff.Match = false
				diff.TieDiffs = append(diff.TieDiffs, td)
			}
			continue
		}
		for pos := range rt.Indices {
			if rt.Indices[pos] != ct.Indices[pos] {
				diff.Match = false
				diff.TieDiffs = append(diff.TieDiffs, TieDiff{
					Probe:     rt.Probe,
					Position:  pos,
					RefIndex:  rt.Indices[pos],
					CandIndex: ct.Indices[pos],
					Cluster:   tieClusterAt(rt, pos),
					Reason:    fmt.Sprintf("tie-breaker diverged at position %d: ref index %d != cand index %d", pos, rt.Indices[pos], ct.Indices[pos]),
				})
				break
			}
		}
	}

	if diff.Match {
		diff.Summary = fmt.Sprintf("PASS (%s): %s matches %s (%d reduction probes, %d tie probes)",
			diff.Mode, cand.OpName, ref.OpName, len(ref.Reductions), len(ref.Ties))
	} else {
		diff.Summary = fmt.Sprintf("FAIL (%s): %s diverged from %s (%d reduction diffs, %d tie diffs)",
			diff.Mode, cand.OpName, ref.OpName, len(diff.ReductionDiffs), len(diff.TieDiffs))
	}
	return diff
}

func verifyTieSetInvariant(ref, cand TieResult) (TieDiff, bool) {
	seen := make(map[int]bool, len(cand.Indices))
	for pos, idx := range cand.Indices {
		if seen[idx] {
			return TieDiff{
				Probe:     ref.Probe,
				Position:  pos,
				RefIndex:  ref.Indices[pos],
				CandIndex: idx,
				Reason:    fmt.Sprintf("duplicate index %d at position %d", idx, pos),
			}, true
		}
		seen[idx] = true
	}
	if len(ref.Scores) != len(cand.Scores) {
		return TieDiff{
			Probe:     ref.Probe,
			Position:  -1,
			RefIndex:  -1,
			CandIndex: -1,
			Reason:    "tie score slice length mismatch",
		}, true
	}
	// Scores at each position must match bit-for-bit (monotonic score order).
	for pos := range ref.Scores {
		if math.Float32bits(ref.Scores[pos]) != math.Float32bits(cand.Scores[pos]) {
			return TieDiff{
				Probe:     ref.Probe,
				Position:  pos,
				RefIndex:  ref.Indices[pos],
				CandIndex: cand.Indices[pos],
				Cluster:   tieClusterAt(ref, pos),
				Reason:    fmt.Sprintf("score mismatch at position %d: ref=%g cand=%g", pos, ref.Scores[pos], cand.Scores[pos]),
			}, true
		}
	}
	return TieDiff{}, false
}

func tieClusterAt(tr TieResult, pos int) []int {
	if pos < 0 || pos >= len(tr.Scores) {
		return nil
	}
	target := math.Float32bits(tr.Scores[pos])
	var cluster []int
	for i, s := range tr.Scores {
		if math.Float32bits(s) == target {
			cluster = append(cluster, tr.Indices[i])
		}
	}
	slices.Sort(cluster)
	return cluster
}

func hashFloat32Slice(vs []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, v := range vs {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hashIntSlice(vs []int) string {
	h := sha256.New()
	var buf [8]byte
	for _, v := range vs {
		binary.LittleEndian.PutUint64(buf[:], uint64(v))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hashFingerprint(fp OrderFingerprint) string {
	h := sha256.New()
	for _, r := range fp.Reductions {
		fmt.Fprintf(h, "R:%s:%s\n", r.Probe, r.Digest)
	}
	for _, t := range fp.Ties {
		fmt.Fprintf(h, "T:%s:%s\n", t.Probe, t.Digest)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// --- Reference reduction-tree and tie-order implementations ---

// ReduceLeftToRight sums xs sequentially in FP32 (or BF16 when dtype is bf16).
func ReduceLeftToRight(xs []float32, dtype string) float32 {
	var acc float32
	if dtype == DTypeBF16.String() {
		for _, v := range xs {
			acc = BF16ToFloat32(Float32ToBF16(acc + v))
		}
		return acc
	}
	for _, v := range xs {
		acc += v
	}
	return acc
}

// ReducePairwise sums xs with a binary pairwise reduction tree.
func ReducePairwise(xs []float32, dtype string) float32 {
	if len(xs) == 0 {
		return 0
	}
	cur := slices.Clone(xs)
	isBF16 := dtype == DTypeBF16.String()
	for len(cur) > 1 {
		next := make([]float32, 0, (len(cur)+1)/2)
		for i := 0; i < len(cur); i += 2 {
			if i+1 < len(cur) {
				s := cur[i] + cur[i+1]
				if isBF16 {
					s = BF16ToFloat32(Float32ToBF16(s))
				}
				next = append(next, s)
			} else {
				next = append(next, cur[i])
			}
		}
		cur = next
	}
	return cur[0]
}

// ReduceWarpXOR32 simulates a 32-lane GPU warp reduction: each lane accumulates
// stride-32 elements, followed by a butterfly XOR shuffle (offset 16, 8, 4, 2, 1).
func ReduceWarpXOR32(xs []float32, dtype string) float32 {
	var lanes [32]float32
	isBF16 := dtype == DTypeBF16.String()
	for i, v := range xs {
		lane := i & 31
		s := lanes[lane] + v
		if isBF16 {
			s = BF16ToFloat32(Float32ToBF16(s))
		}
		lanes[lane] = s
	}
	for offset := 16; offset >= 1; offset >>= 1 {
		var next [32]float32
		for lane := range 32 {
			s := lanes[lane] + lanes[lane^offset]
			if isBF16 {
				s = BF16ToFloat32(Float32ToBF16(s))
			}
			next[lane] = s
		}
		lanes = next
	}
	return lanes[0]
}

// ReduceBlockStrided128 reduces xs in 128-element blocks (each block reduced
// via 4 warps of 32 lanes with XOR butterfly, then warp sums combined in order)
// and accumulates block results sequentially.
func ReduceBlockStrided128(xs []float32, dtype string) float32 {
	const blockN = 128
	isBF16 := dtype == DTypeBF16.String()
	var total float32
	for start := 0; start < len(xs); start += blockN {
		end := min(start+blockN, len(xs))
		var warpSums [4]float32
		for w := range 4 {
			var lanes [32]float32
			for lane := range 32 {
				idx := start + w*32 + lane
				if idx < end {
					lanes[lane] = xs[idx]
				}
			}
			for offset := 16; offset >= 1; offset >>= 1 {
				var next [32]float32
				for lane := range 32 {
					s := lanes[lane] + lanes[lane^offset]
					if isBF16 {
						s = BF16ToFloat32(Float32ToBF16(s))
					}
					next[lane] = s
				}
				lanes = next
			}
			warpSums[w] = lanes[0]
		}
		var blockSum float32
		for w := range 4 {
			blockSum += warpSums[w]
			if isBF16 {
				blockSum = BF16ToFloat32(Float32ToBF16(blockSum))
			}
		}
		total += blockSum
		if isBF16 {
			total = BF16ToFloat32(Float32ToBF16(total))
		}
	}
	return total
}

// ReduceKahan sums xs using Kahan compensated summation in FP32.
func ReduceKahan(xs []float32) float32 {
	var sum, c float32
	for _, x := range xs {
		y := x - c
		t := sum + y
		c = (t - sum) - y
		sum = t
	}
	return sum
}

// ReduceFP64 sums xs in FP64 and rounds once to FP32.
func ReduceFP64(xs []float32) float32 {
	var sum float64
	for _, x := range xs {
		sum += float64(x)
	}
	return float32(sum)
}

// RMSNormFlashInfer computes RMSNorm using FlashInfer's reduction order:
// float4-strided per-thread accumulation across a 32-lane warp, XOR butterfly
// shuffle across lanes, then FP32 rsqrt scaling.
func RMSNormFlashInfer(x []float32, eps float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	var lanes [32]float32
	for i := 0; i < len(x); i += 4 {
		lane := (i / 4) & 31
		var v4 float32
		for k := range 4 {
			if i+k < len(x) {
				v := x[i+k]
				v4 += v * v
			}
		}
		lanes[lane] += v4
	}
	for offset := 16; offset >= 1; offset >>= 1 {
		var next [32]float32
		for lane := range 32 {
			next[lane] = lanes[lane] + lanes[lane^offset]
		}
		lanes = next
	}
	mean := lanes[0] / float32(len(x))
	inv := float32(1.0 / math.Sqrt(float64(mean+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv
	}
	return out
}

// RMSNormNaive computes RMSNorm with left-to-right sequential FP32 accumulation.
func RMSNormNaive(x []float32, eps float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	var sumSq float32
	for _, v := range x {
		sumSq += v * v
	}
	mean := sumSq / float32(len(x))
	inv := float32(1.0 / math.Sqrt(float64(mean+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv
	}
	return out
}

// RMSNormFP64 computes RMSNorm accumulating sum-of-squares in FP64.
func RMSNormFP64(x []float32, eps float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	var sumSq float64
	for _, v := range x {
		d := float64(v)
		sumSq += d * d
	}
	inv := float32(1.0 / math.Sqrt(sumSq/float64(len(x))+float64(eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv
	}
	return out
}

// TopKSumTorchOrder selects the top-k elements (stable descending) and sums
// them in sorted-descending value order (matching torch.topk(...).values.sum()).
func TopKSumTorchOrder(x []float32, k int) float32 {
	idx := TieOrderStableAsc(x, k)
	var sum float32
	for _, i := range idx {
		sum += x[i]
	}
	return sum
}

// TopKSumIndexOrder selects the top-k elements and sums them in original
// ascending index order.
func TopKSumIndexOrder(x []float32, k int) float32 {
	idx := TieOrderStableAsc(x, k)
	slices.Sort(idx)
	var sum float32
	for _, i := range idx {
		sum += x[i]
	}
	return sum
}

// TopKSumPairwise selects the top-k elements (descending) and sums them with a
// pairwise binary tree.
func TopKSumPairwise(x []float32, k int) float32 {
	idx := TieOrderStableAsc(x, k)
	vals := make([]float32, len(idx))
	for i, pos := range idx {
		vals[i] = x[pos]
	}
	return ReducePairwise(vals, DTypeF32.String())
}

// SoftmaxOnlineBlocked computes online softmax with tile size blockN (e.g.,
// blockN=128 for FA4), rescaling running denominators at each tile boundary in FP32.
func SoftmaxOnlineBlocked(x []float32, blockN int) []float32 {
	if len(x) == 0 {
		return nil
	}
	if blockN <= 0 {
		blockN = len(x)
	}
	m := float32(math.Inf(-1))
	var l float32
	for start := 0; start < len(x); start += blockN {
		end := min(start+blockN, len(x))
		mTile := float32(math.Inf(-1))
		for i := start; i < end; i++ {
			if x[i] > mTile {
				mTile = x[i]
			}
		}
		var lTile float32
		for i := start; i < end; i++ {
			lTile += float32(math.Exp(float64(x[i] - mTile)))
		}
		mNew := m
		if mTile > mNew {
			mNew = mTile
		}
		l = l*float32(math.Exp(float64(m-mNew))) + lTile*float32(math.Exp(float64(mTile-mNew)))
		m = mNew
	}
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v-m))) / l
	}
	return out
}

// SoftmaxNaive computes two-pass sequential FP32 softmax.
func SoftmaxNaive(x []float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	m := x[0]
	for _, v := range x[1:] {
		if v > m {
			m = v
		}
	}
	var sum float32
	for _, v := range x {
		sum += float32(math.Exp(float64(v - m)))
	}
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v-m))) / sum
	}
	return out
}

// SoftmaxFP64 computes exact FP64 softmax rounded once to FP32.
func SoftmaxFP64(x []float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	m := float64(x[0])
	for _, v := range x[1:] {
		if float64(v) > m {
			m = float64(v)
		}
	}
	var sum float64
	for _, v := range x {
		sum += math.Exp(float64(v) - m)
	}
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v)-m) / sum)
	}
	return out
}

// TieOrderStableAsc returns the top-k indices sorted by descending score,
// breaking ties by ascending original index.
func TieOrderStableAsc(scores []float32, k int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool {
		return scores[idx[i]] > scores[idx[j]]
	})
	if k < len(idx) {
		idx = idx[:k]
	}
	return idx
}

// TieOrderIndexDesc returns the top-k indices sorted by descending score,
// breaking ties by descending original index.
func TieOrderIndexDesc(scores []float32, k int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		if scores[idx[i]] != scores[idx[j]] {
			return scores[idx[i]] > scores[idx[j]]
		}
		return idx[i] > idx[j]
	})
	if k < len(idx) {
		idx = idx[:k]
	}
	return idx
}

// TieOrderBitonic returns the top-k indices produced by a power-of-2 descending
// GPU bitonicSort network that compares only scores (not original indices).
func TieOrderBitonic(scores []float32, k int) []int {
	n := 1
	for n < len(scores) {
		n <<= 1
	}
	type pair struct {
		score float32
		idx   int
	}
	arr := make([]pair, n)
	for i := range n {
		if i < len(scores) {
			arr[i] = pair{score: scores[i], idx: i}
		} else {
			arr[i] = pair{score: float32(math.Inf(-1)), idx: -1}
		}
	}
	for size := 2; size <= n; size <<= 1 {
		for stride := size >> 1; stride > 0; stride >>= 1 {
			for i := 0; i < n; i++ {
				ixj := i ^ stride
				if ixj <= i {
					continue
				}
				// Descending overall sort: sub-blocks with (i & size) == 0 sort descending,
				// sub-blocks with (i & size) != 0 sort ascending.
				descending := (i & size) == 0
				if descending {
					if arr[i].score < arr[ixj].score {
						arr[i], arr[ixj] = arr[ixj], arr[i]
					}
				} else {
					if arr[i].score > arr[ixj].score {
						arr[i], arr[ixj] = arr[ixj], arr[i]
					}
				}
			}
		}
	}
	out := make([]int, 0, min(k, len(scores)))
	for _, p := range arr {
		if p.idx >= 0 {
			out = append(out, p.idx)
			if len(out) == k {
				break
			}
		}
	}
	return out
}

// OrderProfile pairs a named built-in reduction/tie implementation with its
// description for CLI and test fingerprinting.
type OrderProfile struct {
	Name        string
	OrderClass  string
	Description string
	Reduce      ReductionFunc
	Tie         TieFunc
}

var builtinOrderProfiles = []OrderProfile{
	{
		Name:        "left_to_right",
		OrderClass:  "left_to_right",
		Description: "sequential left-to-right FP32/BF16 reduction + stable ascending ties",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormNaive(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumIndexOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReduceLeftToRight(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "pairwise",
		OrderClass:  "pairwise_tree",
		Description: "binary pairwise tree reduction + stable ascending ties",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormNaive(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumPairwise(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReducePairwise(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "warp_xor32",
		OrderClass:  "warp_xor_shuffle_32",
		Description: "32-lane warp XOR butterfly reduction + stable ascending ties",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormFlashInfer(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumPairwise(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReduceWarpXOR32(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "block128",
		OrderClass:  "block_strided_128",
		Description: "block_n=128 warp-tree block-strided reduction + stable ascending ties",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormFlashInfer(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumTorchOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxOnlineBlocked(p.Values, 128)
			default:
				return []float32{ReduceBlockStrided128(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "kahan",
		OrderClass:  "kahan_compensated",
		Description: "Kahan compensated FP32 reduction + stable ascending ties",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormFP64(p.Values, p.Eps)
			case "topk_sum":
				idx := TieOrderStableAsc(p.Values, p.TopK)
				vals := make([]float32, len(idx))
				for i, pos := range idx {
					vals[i] = p.Values[pos]
				}
				return []float32{ReduceKahan(vals)}
			case "softmax":
				return SoftmaxFP64(p.Values)
			default:
				return []float32{ReduceKahan(p.Values)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "fp64",
		OrderClass:  "fp64_accumulated",
		Description: "FP64-accumulated reduction + stable ascending ties",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormFP64(p.Values, p.Eps)
			case "topk_sum":
				idx := TieOrderStableAsc(p.Values, p.TopK)
				vals := make([]float32, len(idx))
				for i, pos := range idx {
					vals[i] = p.Values[pos]
				}
				return []float32{ReduceFP64(vals)}
			case "softmax":
				return SoftmaxFP64(p.Values)
			default:
				return []float32{ReduceFP64(p.Values)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	// The 4 exact4 reference order classes:
	{
		Name:        "flashinfer_rmsnorm",
		OrderClass:  "exact4_flashinfer_rmsnorm",
		Description: "exact4 class 1: FlashInfer float4+warp-XOR RMSNorm reduction order",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormFlashInfer(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumIndexOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReduceWarpXOR32(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "torch_topk_sum",
		OrderClass:  "exact4_torch_topk_sum",
		Description: "exact4 class 2: torch.topk descending-order sum reduction",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormNaive(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumTorchOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReduceLeftToRight(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "bitonic_tie",
		OrderClass:  "exact4_bitonic_tie",
		Description: "exact4 class 3: GPU bitonicSort score-only tie-breaking order",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormNaive(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumIndexOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReduceLeftToRight(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderBitonic(p.Scores, p.K) },
	},
	{
		Name:        "fa4_block128_softmax",
		OrderClass:  "exact4_fa4_block128_softmax",
		Description: "exact4 class 4: FA4 block_n=128 online softmax reduction order",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormNaive(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumIndexOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxOnlineBlocked(p.Values, 128)
			default:
				return []float32{ReduceBlockStrided128(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderStableAsc(p.Scores, p.K) },
	},
	{
		Name:        "index_desc_tie",
		OrderClass:  "index_desc",
		Description: "index-descending tie-breaking order",
		Reduce: func(p ReductionProbe) []float32 {
			switch p.Kind {
			case "rmsnorm":
				return RMSNormNaive(p.Values, p.Eps)
			case "topk_sum":
				return []float32{TopKSumIndexOrder(p.Values, p.TopK)}
			case "softmax":
				return SoftmaxNaive(p.Values)
			default:
				return []float32{ReduceLeftToRight(p.Values, p.DType)}
			}
		},
		Tie: func(p TieProbe) []int { return TieOrderIndexDesc(p.Scores, p.K) },
	},
}

// BuiltinOrderProfile returns the named built-in profile, if it exists.
func BuiltinOrderProfile(name string) (OrderProfile, bool) {
	key := strings.TrimSpace(strings.ToLower(name))
	for _, p := range builtinOrderProfiles {
		if p.Name == key {
			return p, true
		}
	}
	return OrderProfile{}, false
}

// BuiltinOrderProfiles returns a copy of all built-in order profiles.
func BuiltinOrderProfiles() []OrderProfile {
	return slices.Clone(builtinOrderProfiles)
}
