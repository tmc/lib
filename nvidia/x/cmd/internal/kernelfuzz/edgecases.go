package kernelfuzz

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/fuzztape"
)

// EdgeCaseKind classifies adversarial numerical and structural edge cases
// designed to catch subtle GPU kernel bugs that uniform random fuzzing misses.
type EdgeCaseKind string

const (
	// EdgeRouterExactTies tests exact FP32 and BF16 score ties across the top-k
	// boundary (k-1, k, k+1), large tie clusters (20+ tied experts), and signed
	// zero (-0.0 vs +0.0) ties.
	EdgeRouterExactTies EdgeCaseKind = "router_exact_ties"

	// EdgeSoftmaxExtremeRescale tests online/tiled softmax rescaling under
	// max-logit jumps across block_n=128 tile transitions, -Inf masked prefixes,
	// all-masked rows, and single-spike + flat-tail subnormal exp underflow.
	EdgeSoftmaxExtremeRescale EdgeCaseKind = "softmax_extreme_rescale"

	// EdgePageBoundaries tests paged KV-cache indexing across page sizes
	// {16, 64, 128} and boundary sequence lengths {1, P-1, P, P+1, 2P-1, 2P+1}
	// with non-contiguous page tables and poisoned tail slots.
	EdgePageBoundaries EdgeCaseKind = "page_boundaries"

	// EdgePaddedGraphSlots tests CUDA-graph bucket padding where active rows
	// M < bucket (e.g. 1, 3, 7 in bucket 8/32) and padded lanes M..bucket-1 are
	// poisoned with NaN, ±Inf, and 1e30.
	EdgePaddedGraphSlots EdgeCaseKind = "padded_graph_slots"

	// EdgeShortSplitKV tests split-KV attention when splits > active_tiles,
	// specifically including splits=16 on 1 and 2 active tiles to catch
	// empty-split LSE (-Inf vs 0) merge bugs.
	EdgeShortSplitKV EdgeCaseKind = "short_split_kv"
)

// AllEdgeCaseKinds returns all five adversarial edge-case classes in canonical order.
func AllEdgeCaseKinds() []EdgeCaseKind {
	return slices.Clone([]EdgeCaseKind{
		EdgeRouterExactTies,
		EdgeSoftmaxExtremeRescale,
		EdgePageBoundaries,
		EdgePaddedGraphSlots,
		EdgeShortSplitKV,
	})
}

// Valid reports whether k is one of the five recognized [EdgeCaseKind] values.
func (k EdgeCaseKind) Valid() bool {
	switch k {
	case EdgeRouterExactTies,
		EdgeSoftmaxExtremeRescale,
		EdgePageBoundaries,
		EdgePaddedGraphSlots,
		EdgeShortSplitKV:
		return true
	default:
		return false
	}
}

// BitFloat32Slice is a []float32 that marshals to and from JSON as canonical
// 8-digit lowercase hex IEEE-754 bit patterns ("0x3f800000"), preserving exact
// NaN payloads, ±Inf, subnormals, and -0.0 across JSON round-trips.
type BitFloat32Slice []float32

// MarshalJSON encodes each float32 element as its exact IEEE-754 hex bit pattern.
func (s BitFloat32Slice) MarshalJSON() ([]byte, error) {
	if s == nil {
		return []byte("null"), nil
	}
	hexes := make([]string, len(s))
	for i, v := range s {
		hexes[i] = fmt.Sprintf("0x%08x", math.Float32bits(v))
	}
	return json.Marshal(hexes)
}

// UnmarshalJSON decodes hex IEEE-754 bit patterns back into exact float32 values.
func (s *BitFloat32Slice) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*s = nil
		return nil
	}
	var hexes []string
	if err := json.Unmarshal(data, &hexes); err != nil {
		return fmt.Errorf("bitfloat32: %w", err)
	}
	out := make(BitFloat32Slice, len(hexes))
	for i, h := range hexes {
		trimmed := strings.TrimPrefix(h, "0x")
		if len(trimmed) == len(h) {
			return fmt.Errorf("bitfloat32[%d]: missing 0x prefix in %q", i, h)
		}
		bits, err := strconv.ParseUint(trimmed, 16, 32)
		if err != nil {
			return fmt.Errorf("bitfloat32[%d]: parse %q: %w", i, h, err)
		}
		out[i] = math.Float32frombits(uint32(bits))
	}
	*s = out
	return nil
}

// BitFloat32 is a float32 that marshals to and from JSON as an exact
// IEEE-754 hex bit pattern, so ±Inf and NaN survive round-trips.
type BitFloat32 float32

// MarshalJSON encodes v as its hex bit pattern.
func (v BitFloat32) MarshalJSON() ([]byte, error) {
	return json.Marshal(fmt.Sprintf("0x%08x", math.Float32bits(float32(v))))
}

// UnmarshalJSON decodes a hex bit pattern.
func (v *BitFloat32) UnmarshalJSON(data []byte) error {
	var s BitFloat32Slice
	if err := json.Unmarshal([]byte("["+string(data)+"]"), &s); err != nil || len(s) != 1 {
		return fmt.Errorf("bitfloat32: invalid value %s", data)
	}
	*v = BitFloat32(s[0])
	return nil
}

// RouterParams describes an [EdgeRouterExactTies] test case.
type RouterParams struct {
	NumExperts     int  `json:"num_experts"`
	TopK           int  `json:"top_k"`
	TieClusterSize int  `json:"tie_cluster_size"`
	HasSignedZero  bool `json:"has_signed_zero"`
	BF16Quantized  bool `json:"bf16_quantized"`
}

// SoftmaxParams describes an [EdgeSoftmaxExtremeRescale] test case.
type SoftmaxParams struct {
	BlockN     int        `json:"block_n"`
	MaskPrefix int        `json:"mask_prefix"`
	SpikeIndex int        `json:"spike_index"`
	SpikeValue BitFloat32 `json:"spike_value"`
	TailValue  BitFloat32 `json:"tail_value"`
	AllMasked  bool       `json:"all_masked"`
}

// PageParams describes an [EdgePageBoundaries] test case.
type PageParams struct {
	PageSize         int             `json:"page_size"`
	SeqLen           int             `json:"seq_len"`
	HeadDim          int             `json:"head_dim"`
	NumPhysicalPages int             `json:"num_physical_pages"`
	PageTable        []int           `json:"page_table"`
	Query            BitFloat32Slice `json:"query"`
}

// PaddedParams describes an [EdgePaddedGraphSlots] test case.
type PaddedParams struct {
	ActiveRows int    `json:"active_rows"`
	BucketSize int    `json:"bucket_size"`
	PoisonKind string `json:"poison_kind"`
}

// SplitKVParams describes an [EdgeShortSplitKV] test case.
type SplitKVParams struct {
	Splits      int             `json:"splits"`
	TileSize    int             `json:"tile_size"`
	ActiveTiles int             `json:"active_tiles"`
	SeqLen      int             `json:"seq_len"`
	HeadDim     int             `json:"head_dim"`
	Query       BitFloat32Slice `json:"query"`
	Keys        BitFloat32Slice `json:"keys"`
	Values      BitFloat32Slice `json:"values"`
}

// EdgeCase is a single deterministic, tape-derived adversarial test case.
type EdgeCase struct {
	ID          string          `json:"id"`
	Kind        EdgeCaseKind    `json:"kind"`
	Description string          `json:"description,omitempty"`
	Seed        []byte          `json:"seed"`
	DType       DType           `json:"dtype"`
	Rows        int             `json:"rows"`
	Cols        int             `json:"cols"`
	Inputs      BitFloat32Slice `json:"inputs,omitempty"`

	Router  *RouterParams  `json:"router,omitempty"`
	Softmax *SoftmaxParams `json:"softmax,omitempty"`
	Page    *PageParams    `json:"page,omitempty"`
	Padded  *PaddedParams  `json:"padded,omitempty"`
	SplitKV *SplitKVParams `json:"split_kv,omitempty"`
}

// EdgeCaseSuiteVersion is the canonical JSON schema version for [EdgeCaseSuite].
const EdgeCaseSuiteVersion = 1

// EdgeCaseSuite is a serializable collection of adversarial [EdgeCase] inputs.
type EdgeCaseSuite struct {
	Version int        `json:"version"`
	Seed    int64      `json:"seed"`
	Cases   []EdgeCase `json:"cases"`
}

// deriveCaseSeed derives a deterministic 32-byte fuzztape seed from suiteSeed,
// kind, and ordinal index idx.
func deriveCaseSeed(suiteSeed int64, kind EdgeCaseKind, idx int) []byte {
	h := sha256.New()
	var buf [16]byte
	binary.LittleEndian.PutUint64(buf[0:8], uint64(suiteSeed))
	binary.LittleEndian.PutUint64(buf[8:16], uint64(idx))
	h.Write(buf[:])
	h.Write([]byte(kind))
	return h.Sum(nil)
}

// GenerateEdgeCaseSuite builds a deterministic, seedable adversarial corpus
// covering all five [EdgeCaseKind] classes. If casesPerKind <= 0, a default of
// 6 cases per kind is used so all mandatory sub-scenarios are covered.
func GenerateEdgeCaseSuite(seed int64, casesPerKind int) EdgeCaseSuite {
	if casesPerKind <= 0 {
		casesPerKind = 6
	}
	kinds := AllEdgeCaseKinds()
	suite := EdgeCaseSuite{
		Version: EdgeCaseSuiteVersion,
		Seed:    seed,
		Cases:   make([]EdgeCase, 0, len(kinds)*casesPerKind),
	}
	for _, kind := range kinds {
		for i := range casesPerKind {
			caseSeed := deriveCaseSeed(seed, kind, i)
			ec := buildEdgeCase(fuzztape.New(caseSeed), kind, i, caseSeed)
			suite.Cases = append(suite.Cases, ec)
		}
	}
	return suite
}

// GenerateRouterExactTies generates count deterministic [EdgeRouterExactTies]
// cases from t.
func GenerateRouterExactTies(t *fuzztape.Tape, count int) []EdgeCase {
	return generateKind(t, EdgeRouterExactTies, count)
}

// GenerateSoftmaxExtremeRescale generates count deterministic
// [EdgeSoftmaxExtremeRescale] cases from t.
func GenerateSoftmaxExtremeRescale(t *fuzztape.Tape, count int) []EdgeCase {
	return generateKind(t, EdgeSoftmaxExtremeRescale, count)
}

// GeneratePageBoundaries generates count deterministic [EdgePageBoundaries]
// cases from t.
func GeneratePageBoundaries(t *fuzztape.Tape, count int) []EdgeCase {
	return generateKind(t, EdgePageBoundaries, count)
}

// GeneratePaddedGraphSlots generates count deterministic
// [EdgePaddedGraphSlots] cases from t.
func GeneratePaddedGraphSlots(t *fuzztape.Tape, count int) []EdgeCase {
	return generateKind(t, EdgePaddedGraphSlots, count)
}

// GenerateShortSplitKV generates count deterministic [EdgeShortSplitKV] cases
// from t.
func GenerateShortSplitKV(t *fuzztape.Tape, count int) []EdgeCase {
	return generateKind(t, EdgeShortSplitKV, count)
}

func generateKind(t *fuzztape.Tape, kind EdgeCaseKind, count int) []EdgeCase {
	if count <= 0 {
		return nil
	}
	out := make([]EdgeCase, 0, count)
	for i := range count {
		seed := make([]byte, 32)
		for j := range seed {
			seed[j] = t.Byte()
		}
		out = append(out, buildEdgeCase(fuzztape.New(seed), kind, i, seed))
	}
	return out
}

// DecodeEdgeCase decodes a single adversarial [EdgeCase] of the given kind
// directly from raw fuzztape bytes. It is intended for use inside Go fuzz
// targets such as FuzzEdgeCases.
func DecodeEdgeCase(data []byte, kind EdgeCaseKind) EdgeCase {
	if !kind.Valid() {
		kinds := AllEdgeCaseKinds()
		idx := 0
		if len(data) > 0 {
			idx = int(data[0]) % len(kinds)
		}
		kind = kinds[idx]
	}
	seed := slices.Clone(data)
	t := fuzztape.New(seed)
	variant := int(t.Byte())
	return buildEdgeCase(t, kind, variant, seed)
}

func buildEdgeCase(t *fuzztape.Tape, kind EdgeCaseKind, variant int, seed []byte) EdgeCase {
	switch kind {
	case EdgeRouterExactTies:
		return buildRouterExactTies(t, variant, seed)
	case EdgeSoftmaxExtremeRescale:
		return buildSoftmaxExtremeRescale(t, variant, seed)
	case EdgePageBoundaries:
		return buildPageBoundaries(t, variant, seed)
	case EdgePaddedGraphSlots:
		return buildPaddedGraphSlots(t, variant, seed)
	case EdgeShortSplitKV:
		return buildShortSplitKV(t, variant, seed)
	default:
		return buildRouterExactTies(t, variant, seed)
	}
}

func buildRouterExactTies(t *fuzztape.Tape, variant int, seed []byte) EdgeCase {
	topKOpts := []int{2, 4, 6, 8}
	topK := topKOpts[variant%len(topKOpts)]
	numExperts := 32 + 16*t.IntN(5) // 32, 48, 64, 80, 96
	rows := 1 + t.IntN(4)

	mode := variant % 4
	dtype := DTypeF32
	bf16Quant := false
	hasSignedZero := false
	tieCluster := 20 + t.IntN(13) // 20..32 tied experts
	if tieCluster > numExperts-2 {
		tieCluster = numExperts - 2
	}

	var desc string
	switch mode {
	case 0:
		// 20+ BF16 tie cluster straddling k-1, k, k+1.
		dtype = DTypeBF16
		bf16Quant = true
		desc = fmt.Sprintf("bf16 %d-way tie cluster across top-%d boundary", tieCluster, topK)
	case 1:
		// Exact FP32 tie straddling k-1, k, k+1.
		tieCluster = max(3, topK+2)
		desc = fmt.Sprintf("fp32 exact tie straddling k-1/k/k+1 (k=%d)", topK)
	case 2:
		// Signed zero (-0.0 / +0.0) ties at the top-k boundary.
		hasSignedZero = true
		tieCluster = max(20, topK+4)
		if tieCluster > numExperts {
			tieCluster = numExperts
		}
		desc = fmt.Sprintf("signed zero -0.0/+0.0 %d-way tie across top-%d", tieCluster, topK)
	default:
		// BF16 collision + signed zero mix.
		dtype = DTypeBF16
		bf16Quant = true
		hasSignedZero = true
		desc = fmt.Sprintf("bf16 %d-way tie cluster with signed zeros (k=%d)", tieCluster, topK)
	}

	inputs := make(BitFloat32Slice, rows*numExperts)
	negZero := math.Float32frombits(0x80000000)
	posZero := float32(0.0)

	for r := range rows {
		base := r * numExperts
		// Initialize all experts with low distinct background scores.
		for e := range numExperts {
			v := -2.0 - float32(e)*0.03125 - float32(t.Byte()%7)*0.0078125
			if bf16Quant {
				v = BF16ToFloat32(Float32ToBF16(v))
			}
			inputs[base+e] = v
		}

		// Place strict winners strictly above the tie threshold (leaving k-1
		// or fewer strict winners so the tie cluster straddles k-1, k, k+1).
		strictWinners := max(0, topK-1-(variant%2))
		tieVal := float32(0.5)
		if hasSignedZero {
			tieVal = posZero
		} else if bf16Quant {
			// Pick a clean BF16 tie value.
			tieVal = BF16ToFloat32(Float32ToBF16(0.25 + float32(t.Byte()%8)*0.125))
		}

		// Permute indices deterministically from tape so ties are scattered,
		// exposing non-positional tie breakers.
		perm := make([]int, numExperts)
		for i := range perm {
			perm[i] = i
		}
		for i := numExperts - 1; i > 0; i-- {
			j := t.IntN(i + 1)
			perm[i], perm[j] = perm[j], perm[i]
		}

		pos := 0
		for w := range strictWinners {
			idx := perm[pos]
			pos++
			v := tieVal + 1.0 + float32(strictWinners-w)*0.25
			if bf16Quant {
				v = BF16ToFloat32(Float32ToBF16(v))
			}
			inputs[base+idx] = v
		}
		for c := range tieCluster {
			if pos >= numExperts {
				break
			}
			idx := perm[pos]
			pos++
			if hasSignedZero {
				if (c+r)%2 == 0 {
					inputs[base+idx] = negZero
				} else {
					inputs[base+idx] = posZero
				}
			} else {
				inputs[base+idx] = tieVal
			}
		}
	}

	return EdgeCase{
		ID:          fmt.Sprintf("%s/%02d", EdgeRouterExactTies, variant),
		Kind:        EdgeRouterExactTies,
		Description: desc,
		Seed:        slices.Clone(seed),
		DType:       dtype,
		Rows:        rows,
		Cols:        numExperts,
		Inputs:      inputs,
		Router: &RouterParams{
			NumExperts:     numExperts,
			TopK:           topK,
			TieClusterSize: tieCluster,
			HasSignedZero:  hasSignedZero,
			BF16Quantized:  bf16Quant,
		},
	}
}

func buildSoftmaxExtremeRescale(t *fuzztape.Tape, variant int, seed []byte) EdgeCase {
	const blockN = 128
	mode := variant % 5
	rows := 1 + t.IntN(3)
	cols := 2*blockN + 1 + t.IntN(blockN) // spans at least 2..3 block_n=128 tiles
	negInf := float32(math.Inf(-1))

	var (
		maskPrefix int
		spikeIdx   int
		spikeVal   float32
		tailVal    float32
		allMasked  bool
		desc       string
	)

	switch mode {
	case 0:
		// Max-logit jump across block_n=128 tile boundary: early tiles are
		// moderate, then a later tile jumps to +100 (exp(100) overflows FP32!).
		spikeIdx = blockN + (t.IntN(cols - blockN))
		spikeVal = 100.0 + float32(t.Byte()%40)
		tailVal = -10.0
		desc = fmt.Sprintf("max-logit jump across block_n=%d transition (spike=%g at %d)", blockN, spikeVal, spikeIdx)
	case 1:
		// -Inf masked prefix spanning past the first tile boundary.
		maskPrefix = blockN + 1 + t.IntN(min(32, cols-blockN-1))
		spikeIdx = maskPrefix + t.IntN(cols-maskPrefix)
		spikeVal = 92.0
		tailVal = 88.0
		desc = fmt.Sprintf("-inf masked prefix (%d cols) into high-magnitude tile", maskPrefix)
	case 2:
		// All-masked -Inf row (must produce 0, never NaN).
		maskPrefix = cols
		allMasked = true
		spikeIdx = -1
		spikeVal = negInf
		tailVal = negInf
		desc = "all-masked -inf row"
	case 3:
		// Single-spike + flat-tail with subnormal exp underflow (delta ~ -95..-103).
		spikeIdx = blockN - 1 // right at tile boundary
		spikeVal = 40.0
		tailVal = -58.0 // exp(-98) is FP32 subnormal (~2.75e-43)
		desc = fmt.Sprintf("single-spike (%g) + flat-tail (%g) subnormal exp underflow", spikeVal, tailVal)
	default:
		// Near-underflow all-negative logits where naive exp(x) underflows to 0/0=NaN.
		spikeIdx = blockN + 17
		spikeVal = -110.0
		tailVal = -112.0
		desc = "all-underflow negative logits (-110..-112) where naive exp underflows to 0/0"
	}

	inputs := make(BitFloat32Slice, rows*cols)
	for r := range rows {
		base := r * cols
		for c := range cols {
			if allMasked || c < maskPrefix {
				inputs[base+c] = negInf
				continue
			}
			// Slight deterministic variation in the tail.
			jitter := float32((int(t.Byte())%5)-2) * 0.125
			inputs[base+c] = tailVal + jitter
		}
		if !allMasked && spikeIdx >= 0 && spikeIdx < cols {
			inputs[base+spikeIdx] = spikeVal
			// On mode 0, also place a secondary near-spike in a later tile to
			// stress multi-tile online rescale.
			if mode == 0 && spikeIdx+1 < cols {
				inputs[base+spikeIdx+1] = spikeVal - 0.5
			}
		}
	}

	return EdgeCase{
		ID:          fmt.Sprintf("%s/%02d", EdgeSoftmaxExtremeRescale, variant),
		Kind:        EdgeSoftmaxExtremeRescale,
		Description: desc,
		Seed:        slices.Clone(seed),
		DType:       DTypeF32,
		Rows:        rows,
		Cols:        cols,
		Inputs:      inputs,
		Softmax: &SoftmaxParams{
			BlockN:     blockN,
			MaskPrefix: maskPrefix,
			SpikeIndex: spikeIdx,
			SpikeValue: BitFloat32(spikeVal),
			TailValue:  BitFloat32(tailVal),
			AllMasked:  allMasked,
		},
	}
}

func buildPageBoundaries(t *fuzztape.Tape, variant int, seed []byte) EdgeCase {
	pageSizes := []int{16, 64, 128}
	pageSize := pageSizes[(variant/6)%len(pageSizes)]
	seqLens := []int{1, pageSize - 1, pageSize, pageSize + 1, 2*pageSize - 1, 2*pageSize + 1}
	seqLen := seqLens[variant%len(seqLens)]
	headDim := 4 * (1 + t.IntN(2)) // 4 or 8

	logicalPages := (seqLen + pageSize - 1) / pageSize
	// Allocate extra physical pages and permute the page table so linear
	// physical addressing fails.
	numPhysPages := logicalPages + 2
	perm := make([]int, numPhysPages)
	for i := range perm {
		perm[i] = i
	}
	for i := numPhysPages - 1; i > 0; i-- {
		j := t.IntN(i + 1)
		perm[i], perm[j] = perm[j], perm[i]
	}
	pageTable := slices.Clone(perm[:logicalPages])

	// Fill entire physical KV buffer with poison NaN so any read of an unmapped
	// physical page or an out-of-bounds tail slot in the last partial page
	// immediately poisons the result.
	totalElems := numPhysPages * pageSize * headDim
	inputs := make(BitFloat32Slice, totalElems)
	poisonNaN := float32(math.NaN())
	for i := range inputs {
		inputs[i] = poisonNaN
	}

	// Populate only valid logical tokens [0, seqLen).
	for tok := range seqLen {
		lp := tok / pageSize
		slot := tok % pageSize
		pp := pageTable[lp]
		off := (pp*pageSize + slot) * headDim
		for d := range headDim {
			// Compact deterministic values in [-1.0, 1.0].
			raw := float32((int(t.Byte())+tok*13+d*7)%17-8) / 8.0
			inputs[off+d] = raw
		}
	}

	query := make(BitFloat32Slice, headDim)
	for d := range headDim {
		query[d] = float32((int(t.Byte())%11)-5) / 4.0
		if query[d] == 0 {
			query[d] = 0.5
		}
	}

	return EdgeCase{
		ID:          fmt.Sprintf("%s/%02d", EdgePageBoundaries, variant),
		Kind:        EdgePageBoundaries,
		Description: fmt.Sprintf("page_size=%d seq_len=%d logical_pages=%d", pageSize, seqLen, logicalPages),
		Seed:        slices.Clone(seed),
		DType:       DTypeF32,
		Rows:        numPhysPages * pageSize,
		Cols:        headDim,
		Inputs:      inputs,
		Page: &PageParams{
			PageSize:         pageSize,
			SeqLen:           seqLen,
			HeadDim:          headDim,
			NumPhysicalPages: numPhysPages,
			PageTable:        pageTable,
			Query:            query,
		},
	}
}

func buildPaddedGraphSlots(t *fuzztape.Tape, variant int, seed []byte) EdgeCase {
	type bucketCase struct {
		active int
		bucket int
	}
	configs := []bucketCase{
		{1, 8},
		{3, 8},
		{7, 8},
		{1, 32},
		{3, 32},
		{7, 32},
		{15, 32},
		{31, 64},
	}
	cfg := configs[variant%len(configs)]
	cols := 8 + 8*t.IntN(4) // 8, 16, 24, 32

	poisonKinds := []string{"nan", "inf", "large_1e30", "mixed"}
	poisonKind := poisonKinds[variant%len(poisonKinds)]

	inputs := make(BitFloat32Slice, cfg.bucket*cols)
	// Fill active rows [0, active) with clean finite values.
	for r := range cfg.active {
		for c := range cols {
			inputs[r*cols+c] = float32((int(t.Byte())%19)-9) / 8.0
		}
	}
	// Poison padded slots [active, bucket).
	qNaN := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	huge := float32(1e30)
	for r := cfg.active; r < cfg.bucket; r++ {
		for c := range cols {
			var p float32
			switch poisonKind {
			case "nan":
				p = qNaN
			case "inf":
				if (r+c)%2 == 0 {
					p = posInf
				} else {
					p = negInf
				}
			case "large_1e30":
				p = huge
			default:
				switch (r + c) % 4 {
				case 0:
					p = qNaN
				case 1:
					p = posInf
				case 2:
					p = negInf
				default:
					p = huge
				}
			}
			inputs[r*cols+c] = p
		}
	}

	return EdgeCase{
		ID:          fmt.Sprintf("%s/%02d", EdgePaddedGraphSlots, variant),
		Kind:        EdgePaddedGraphSlots,
		Description: fmt.Sprintf("active=%d bucket=%d poison=%s", cfg.active, cfg.bucket, poisonKind),
		Seed:        slices.Clone(seed),
		DType:       DTypeF32,
		Rows:        cfg.bucket,
		Cols:        cols,
		Inputs:      inputs,
		Padded: &PaddedParams{
			ActiveRows: cfg.active,
			BucketSize: cfg.bucket,
			PoisonKind: poisonKind,
		},
	}
}

func buildShortSplitKV(t *fuzztape.Tape, variant int, seed []byte) EdgeCase {
	type splitCfg struct {
		splits      int
		activeTiles int
		tileSize    int
		partialTail int
	}
	// Explicitly include splits=16 on 1 and 2 tiles first so every suite hits
	// the exact empty-split LSE merge failure mode.
	configs := []splitCfg{
		{splits: 16, activeTiles: 2, tileSize: 16, partialTail: 0},
		{splits: 16, activeTiles: 1, tileSize: 16, partialTail: 0},
		{splits: 16, activeTiles: 2, tileSize: 16, partialTail: 5},
		{splits: 16, activeTiles: 1, tileSize: 16, partialTail: 9},
		{splits: 8, activeTiles: 1, tileSize: 32, partialTail: 3},
		{splits: 32, activeTiles: 2, tileSize: 16, partialTail: 1},
	}
	cfg := configs[variant%len(configs)]
	seqLen := cfg.activeTiles*cfg.tileSize - cfg.partialTail
	if seqLen < 1 {
		seqLen = 1
	}
	headDim := 4 * (1 + t.IntN(2)) // 4 or 8

	query := make(BitFloat32Slice, headDim)
	for d := range headDim {
		query[d] = float32((int(t.Byte())%11)-5) / 4.0
		if query[d] == 0 {
			query[d] = 0.75
		}
	}

	keys := make(BitFloat32Slice, seqLen*headDim)
	vals := make(BitFloat32Slice, seqLen*headDim)
	for tok := range seqLen {
		for d := range headDim {
			keys[tok*headDim+d] = float32((int(t.Byte())%15)-7) / 6.0
			// Bias values away from zero so dilution by empty splits is unmistakable.
			v := 1.0 + float32((int(t.Byte())%9))/8.0
			if (tok+d)%3 == 0 {
				v = -v
			}
			vals[tok*headDim+d] = v
		}
	}

	return EdgeCase{
		ID:          fmt.Sprintf("%s/%02d", EdgeShortSplitKV, variant),
		Kind:        EdgeShortSplitKV,
		Description: fmt.Sprintf("splits=%d active_tiles=%d tile=%d seq_len=%d", cfg.splits, cfg.activeTiles, cfg.tileSize, seqLen),
		Seed:        slices.Clone(seed),
		DType:       DTypeF32,
		Rows:        seqLen,
		Cols:        headDim,
		SplitKV: &SplitKVParams{
			Splits:      cfg.splits,
			TileSize:    cfg.tileSize,
			ActiveTiles: cfg.activeTiles,
			SeqLen:      seqLen,
			HeadDim:     headDim,
			Query:       query,
			Keys:        keys,
			Values:      vals,
		},
	}
}

// MarshalSuiteJSON serializes suite into canonical indented JSON with exact
// IEEE-754 bit patterns for all float32 tensors.
func MarshalSuiteJSON(suite EdgeCaseSuite) ([]byte, error) {
	if suite.Version == 0 {
		suite.Version = EdgeCaseSuiteVersion
	}
	if suite.Version != EdgeCaseSuiteVersion {
		return nil, fmt.Errorf("edgecase suite: unsupported version %d", suite.Version)
	}
	b, err := json.MarshalIndent(suite, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("edgecase suite: marshal: %w", err)
	}
	return append(b, '\n'), nil
}

// UnmarshalSuiteJSON decodes and validates a canonical JSON [EdgeCaseSuite].
func UnmarshalSuiteJSON(data []byte) (EdgeCaseSuite, error) {
	var suite EdgeCaseSuite
	if err := json.Unmarshal(data, &suite); err != nil {
		return EdgeCaseSuite{}, fmt.Errorf("edgecase suite: unmarshal: %w", err)
	}
	if suite.Version != EdgeCaseSuiteVersion {
		return EdgeCaseSuite{}, fmt.Errorf("edgecase suite: unsupported version %d (want %d)", suite.Version, EdgeCaseSuiteVersion)
	}
	for i, c := range suite.Cases {
		if c.ID == "" {
			return EdgeCaseSuite{}, fmt.Errorf("edgecase suite: case %d has empty id", i)
		}
		if !c.Kind.Valid() {
			return EdgeCaseSuite{}, fmt.Errorf("edgecase suite: case %q has invalid kind %q", c.ID, c.Kind)
		}
	}
	return suite, nil
}

// EdgeOutput holds numerical and/or discrete-index outputs returned by an [EdgeOp].
type EdgeOutput struct {
	Values  []float32
	Indices []int
}

// EdgeOp evaluates a single [EdgeCase] and returns its output.
type EdgeOp func(ec EdgeCase) (EdgeOutput, error)

// CheckOptions configures numerical tolerance for [CheckSuite].
type CheckOptions struct {
	MaxULP       uint32
	Atol         float64
	Rtol         float64
	CheckNegZero bool
}

// CheckFailure describes a single failing case detected by [CheckSuite].
type CheckFailure struct {
	CaseID      string
	Kind        EdgeCaseKind
	Seed        []byte
	MaxULP      uint32
	MaxAbsDiff  float64
	WorstIndex  int
	TieMismatch string
	Err         error
	Detail      string
}

// CheckReport aggregates pass/fail results from [CheckSuite].
type CheckReport struct {
	Total    int
	Passed   int
	Failed   int
	Failures []CheckFailure
}

// OK reports whether every case in the suite passed.
func (r CheckReport) OK() bool {
	return r.Failed == 0
}

// Float32ULPDiff returns the IEEE-754 ULP distance between two finite float32
// values. Signed zeros (-0.0 and +0.0) have ULP distance 0. If either argument
// is NaN or Inf, Float32ULPDiff returns math.MaxUint32.
func Float32ULPDiff(a, b float32) uint32 {
	if math.IsNaN(float64(a)) || math.IsNaN(float64(b)) || math.IsInf(float64(a), 0) || math.IsInf(float64(b), 0) {
		return math.MaxUint32
	}
	if a == 0 && b == 0 {
		return 0
	}
	ia := orderedFloat32Bits(a)
	ib := orderedFloat32Bits(b)
	if ia >= ib {
		return ia - ib
	}
	return ib - ia
}

func orderedFloat32Bits(f float32) uint32 {
	bits := math.Float32bits(f)
	if bits&0x80000000 != 0 {
		return ^bits
	}
	return bits ^ 0x80000000
}

// CheckSuite runs ref and cand on every case in suite in deterministic order
// and reports any numerical ULP/tolerance, NaN/Inf, or discrete tie-break
// mismatch along with the exact case ID and seed.
func CheckSuite(suite EdgeCaseSuite, ref, cand EdgeOp, opts CheckOptions) CheckReport {
	report := CheckReport{
		Total: len(suite.Cases),
	}
	for _, ec := range suite.Cases {
		refOut, refErr := ref(ec)
		if refErr != nil {
			report.Failed++
			report.Failures = append(report.Failures, CheckFailure{
				CaseID:     ec.ID,
				Kind:       ec.Kind,
				Seed:       slices.Clone(ec.Seed),
				WorstIndex: -1,
				Err:        fmt.Errorf("reference op error: %w", refErr),
				Detail:     fmt.Sprintf("reference op error: %v", refErr),
			})
			continue
		}
		candOut, candErr := cand(ec)
		if candErr != nil {
			report.Failed++
			report.Failures = append(report.Failures, CheckFailure{
				CaseID:     ec.ID,
				Kind:       ec.Kind,
				Seed:       slices.Clone(ec.Seed),
				WorstIndex: -1,
				Err:        fmt.Errorf("candidate op error: %w", candErr),
				Detail:     fmt.Sprintf("candidate op error: %v", candErr),
			})
			continue
		}

		fail, ok := compareEdgeOutputs(ec, refOut, candOut, opts)
		if !ok {
			report.Failed++
			report.Failures = append(report.Failures, fail)
		} else {
			report.Passed++
		}
	}
	return report
}

func compareEdgeOutputs(ec EdgeCase, want, got EdgeOutput, opts CheckOptions) (CheckFailure, bool) {
	fail := CheckFailure{
		CaseID:     ec.ID,
		Kind:       ec.Kind,
		Seed:       slices.Clone(ec.Seed),
		WorstIndex: -1,
	}

	// 1. Check discrete index outputs (e.g. top-k router tie-breaking).
	if len(got.Indices) != len(want.Indices) {
		fail.TieMismatch = fmt.Sprintf("index length mismatch: got %d want %d", len(got.Indices), len(want.Indices))
		fail.Err = errors.New(fail.TieMismatch)
		fail.Detail = fail.TieMismatch
		return fail, false
	}
	for i := range want.Indices {
		if got.Indices[i] != want.Indices[i] {
			fail.WorstIndex = i
			fail.TieMismatch = fmt.Sprintf("pos %d: got index %d want index %d", i, got.Indices[i], want.Indices[i])
			fail.Err = errors.New(fail.TieMismatch)
			fail.Detail = fail.TieMismatch
			return fail, false
		}
	}

	// 2. Check numerical outputs.
	if len(got.Values) != len(want.Values) {
		fail.Err = fmt.Errorf("value length mismatch: got %d want %d", len(got.Values), len(want.Values))
		fail.Detail = fail.Err.Error()
		return fail, false
	}

	failed := false
	for i := range want.Values {
		w := want.Values[i]
		g := got.Values[i]
		w64 := float64(w)
		g64 := float64(g)

		if math.IsNaN(w64) {
			if !math.IsNaN(g64) {
				fail.WorstIndex = i
				fail.MaxULP = math.MaxUint32
				fail.Err = fmt.Errorf("idx %d: got %g, want NaN", i, g)
				fail.Detail = fail.Err.Error()
				return fail, false
			}
			continue
		}
		if math.IsNaN(g64) {
			fail.WorstIndex = i
			fail.MaxULP = math.MaxUint32
			fail.Err = fmt.Errorf("idx %d: got NaN, want %g", i, w)
			fail.Detail = fail.Err.Error()
			return fail, false
		}
		if math.IsInf(w64, 0) || math.IsInf(g64, 0) {
			if (math.IsInf(w64, 1) && math.IsInf(g64, 1)) || (math.IsInf(w64, -1) && math.IsInf(g64, -1)) {
				continue
			}
			fail.WorstIndex = i
			fail.MaxULP = math.MaxUint32
			fail.Err = fmt.Errorf("idx %d: got %g, want %g", i, g, w)
			fail.Detail = fail.Err.Error()
			return fail, false
		}
		if opts.CheckNegZero && w == 0 && g == 0 && math.Signbit(w64) != math.Signbit(g64) {
			fail.WorstIndex = i
			fail.Err = fmt.Errorf("idx %d: sign of zero mismatch (got %v, want %v)", i, math.Signbit(g64), math.Signbit(w64))
			fail.Detail = fail.Err.Error()
			return fail, false
		}

		ulp := Float32ULPDiff(g, w)
		absDiff := math.Abs(g64 - w64)
		if ulp > fail.MaxULP || (ulp == fail.MaxULP && absDiff > fail.MaxAbsDiff) {
			fail.MaxULP = ulp
			fail.MaxAbsDiff = absDiff
			fail.WorstIndex = i
		}
		withinULP := ulp <= opts.MaxULP
		withinTol := (opts.Atol > 0 || opts.Rtol > 0) && absDiff <= opts.Atol+opts.Rtol*math.Abs(w64)
		if !withinULP && !withinTol {
			failed = true
		}
	}
	if failed {
		fail.Detail = fmt.Sprintf("idx %d: max_ulp=%d (limit %d) max_abs_diff=%g (got %g want %g)",
			fail.WorstIndex, fail.MaxULP, opts.MaxULP, fail.MaxAbsDiff,
			got.Values[fail.WorstIndex], want.Values[fail.WorstIndex])
		fail.Err = errors.New(fail.Detail)
		return fail, false
	}
	return fail, true
}

// RefEdgeOp dispatches ec to the clean FP64 reference implementation for its
// [EdgeCaseKind].
func RefEdgeOp(ec EdgeCase) (EdgeOutput, error) {
	switch ec.Kind {
	case EdgeRouterExactTies:
		return RefRouterTopK(ec)
	case EdgeSoftmaxExtremeRescale:
		return RefSoftmax(ec)
	case EdgePageBoundaries:
		return RefPagedAttention(ec)
	case EdgePaddedGraphSlots:
		return RefPaddedReduce(ec)
	case EdgeShortSplitKV:
		return RefSplitKVAttention(ec)
	default:
		return EdgeOutput{}, fmt.Errorf("unknown edge case kind %q", ec.Kind)
	}
}

// RefRouterTopK computes deterministic top-k expert selection per row, breaking
// exact ties (including -0.0 == +0.0) by lowest expert index first.
func RefRouterTopK(ec EdgeCase) (EdgeOutput, error) {
	if ec.Router == nil {
		return EdgeOutput{}, errors.New("router params missing")
	}
	n := ec.Router.NumExperts
	k := ec.Router.TopK
	if k <= 0 || k > n || len(ec.Inputs) < ec.Rows*n {
		return EdgeOutput{}, fmt.Errorf("invalid router shape rows=%d experts=%d k=%d", ec.Rows, n, k)
	}
	indices := make([]int, 0, ec.Rows*k)
	values := make([]float32, 0, ec.Rows*k)
	order := make([]int, n)
	for r := range ec.Rows {
		row := ec.Inputs[r*n : (r+1)*n]
		for i := range n {
			order[i] = i
		}
		slices.SortFunc(order, func(a, b int) int {
			va, vb := row[a], row[b]
			if va > vb {
				return -1
			}
			if va < vb {
				return 1
			}
			// Exact tie (including -0.0 == +0.0): lowest index wins.
			if a < b {
				return -1
			}
			if a > b {
				return 1
			}
			return 0
		})
		for i := range k {
			idx := order[i]
			indices = append(indices, idx)
			values = append(values, row[idx])
		}
	}
	return EdgeOutput{Values: values, Indices: indices}, nil
}

// RefSoftmax computes numerically stable FP64 row-wise softmax. Rows whose
// entries are all -Inf produce 0.0 without NaN.
func RefSoftmax(ec EdgeCase) (EdgeOutput, error) {
	if ec.Rows <= 0 || ec.Cols <= 0 || len(ec.Inputs) < ec.Rows*ec.Cols {
		return EdgeOutput{}, fmt.Errorf("invalid softmax shape rows=%d cols=%d", ec.Rows, ec.Cols)
	}
	out := make([]float32, ec.Rows*ec.Cols)
	for r := range ec.Rows {
		base := r * ec.Cols
		row := ec.Inputs[base : base+ec.Cols]
		maxV := math.Inf(-1)
		for _, v := range row {
			if f := float64(v); f > maxV {
				maxV = f
			}
		}
		if math.IsInf(maxV, -1) {
			// All-masked row: deterministic zero output.
			continue
		}
		var sum float64
		exps := make([]float64, ec.Cols)
		for c, v := range row {
			e := math.Exp(float64(v) - maxV)
			exps[c] = e
			sum += e
		}
		for c := range ec.Cols {
			out[base+c] = float32(exps[c] / sum)
		}
	}
	return EdgeOutput{Values: out}, nil
}

// RefPagedAttention computes FP64 scaled dot-product attention over a paged KV
// buffer, strictly bounding token reads to [0, SeqLen) through PageTable.
func RefPagedAttention(ec EdgeCase) (EdgeOutput, error) {
	if ec.Page == nil {
		return EdgeOutput{}, errors.New("page params missing")
	}
	p := ec.Page
	if p.PageSize <= 0 || p.SeqLen <= 0 || p.HeadDim <= 0 || len(p.Query) != p.HeadDim {
		return EdgeOutput{}, errors.New("invalid page params")
	}
	scale := 1.0 / math.Sqrt(float64(p.HeadDim))
	scores := make([]float64, p.SeqLen)
	maxScore := math.Inf(-1)
	for tok := range p.SeqLen {
		lp := tok / p.PageSize
		slot := tok % p.PageSize
		pp := p.PageTable[lp]
		off := (pp*p.PageSize + slot) * p.HeadDim
		var dot float64
		for d := range p.HeadDim {
			dot += float64(p.Query[d]) * float64(ec.Inputs[off+d])
		}
		s := dot * scale
		scores[tok] = s
		if s > maxScore {
			maxScore = s
		}
	}
	var sumExp float64
	for tok := range p.SeqLen {
		scores[tok] = math.Exp(scores[tok] - maxScore)
		sumExp += scores[tok]
	}
	out := make([]float32, p.HeadDim)
	acc := make([]float64, p.HeadDim)
	for tok := range p.SeqLen {
		w := scores[tok] / sumExp
		lp := tok / p.PageSize
		slot := tok % p.PageSize
		pp := p.PageTable[lp]
		off := (pp*p.PageSize + slot) * p.HeadDim
		for d := range p.HeadDim {
			acc[d] += w * float64(ec.Inputs[off+d])
		}
	}
	for d := range p.HeadDim {
		out[d] = float32(acc[d])
	}
	return EdgeOutput{Values: out}, nil
}

// RefPaddedReduce computes the column-wise mean across strictly active rows
// [0, ActiveRows), never reading padded CUDA-graph slots [ActiveRows, BucketSize).
func RefPaddedReduce(ec EdgeCase) (EdgeOutput, error) {
	if ec.Padded == nil {
		return EdgeOutput{}, errors.New("padded params missing")
	}
	m := ec.Padded.ActiveRows
	if m <= 0 || m > ec.Padded.BucketSize || ec.Cols <= 0 || len(ec.Inputs) < ec.Padded.BucketSize*ec.Cols {
		return EdgeOutput{}, errors.New("invalid padded shape")
	}
	out := make([]float32, ec.Cols)
	for c := range ec.Cols {
		var sum float64
		for r := range m {
			sum += float64(ec.Inputs[r*ec.Cols+c])
		}
		out[c] = float32(sum / float64(m))
	}
	return EdgeOutput{Values: out}, nil
}

// RefSplitKVAttention computes FP64 split-KV attention with exact -Inf LSE
// handling for empty splits (when Splits > ActiveTiles).
func RefSplitKVAttention(ec EdgeCase) (EdgeOutput, error) {
	if ec.SplitKV == nil {
		return EdgeOutput{}, errors.New("split_kv params missing")
	}
	s := ec.SplitKV
	if s.Splits <= 0 || s.TileSize <= 0 || s.SeqLen <= 0 || s.HeadDim <= 0 {
		return EdgeOutput{}, errors.New("invalid split_kv params")
	}
	scale := 1.0 / math.Sqrt(float64(s.HeadDim))

	// Partition active tiles across splits; splits >= activeTiles are empty.
	splitLSE := make([]float64, s.Splits)
	splitOut := make([][]float64, s.Splits)
	for sp := range s.Splits {
		splitLSE[sp] = math.Inf(-1)
		splitOut[sp] = make([]float64, s.HeadDim)
	}

	tilesPerSplit := (s.ActiveTiles + s.Splits - 1) / s.Splits
	if tilesPerSplit < 1 {
		tilesPerSplit = 1
	}

	for sp := range s.Splits {
		tileStart := sp * tilesPerSplit
		if tileStart >= s.ActiveTiles {
			// Empty split: LSE stays -Inf, output stays 0.
			continue
		}
		tileEnd := min(tileStart+tilesPerSplit, s.ActiveTiles)
		tokStart := tileStart * s.TileSize
		tokEnd := min(tileEnd*s.TileSize, s.SeqLen)
		if tokStart >= tokEnd {
			continue
		}

		scores := make([]float64, tokEnd-tokStart)
		maxScore := math.Inf(-1)
		for tok := tokStart; tok < tokEnd; tok++ {
			var dot float64
			for d := range s.HeadDim {
				dot += float64(s.Query[d]) * float64(s.Keys[tok*s.HeadDim+d])
			}
			sc := dot * scale
			scores[tok-tokStart] = sc
			if sc > maxScore {
				maxScore = sc
			}
		}
		var sumExp float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - maxScore)
			sumExp += scores[i]
		}
		splitLSE[sp] = maxScore + math.Log(sumExp)
		for tok := tokStart; tok < tokEnd; tok++ {
			w := scores[tok-tokStart] / sumExp
			for d := range s.HeadDim {
				splitOut[sp][d] += w * float64(s.Values[tok*s.HeadDim+d])
			}
		}
	}

	// Merge splits via log-sum-exp, skipping empty splits (-Inf LSE).
	maxLSE := math.Inf(-1)
	for _, lse := range splitLSE {
		if lse > maxLSE {
			maxLSE = lse
		}
	}
	var denom float64
	weights := make([]float64, s.Splits)
	for sp, lse := range splitLSE {
		if math.IsInf(lse, -1) {
			continue
		}
		w := math.Exp(lse - maxLSE)
		weights[sp] = w
		denom += w
	}
	out := make([]float32, s.HeadDim)
	for d := range s.HeadDim {
		var acc float64
		for sp := range s.Splits {
			if weights[sp] == 0 {
				continue
			}
			acc += (weights[sp] / denom) * splitOut[sp][d]
		}
		out[d] = float32(acc)
	}
	return EdgeOutput{Values: out}, nil
}
