package kernelfuzz

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/tmc/fuzztape"
)

func TestGenerateEdgeCaseSuiteDeterministicAndValid(t *testing.T) {
	s1 := GenerateEdgeCaseSuite(20261128, 6)
	s2 := GenerateEdgeCaseSuite(20261128, 6)

	b1, err := MarshalSuiteJSON(s1)
	if err != nil {
		t.Fatalf("MarshalSuiteJSON(s1): %v", err)
	}
	b2, err := MarshalSuiteJSON(s2)
	if err != nil {
		t.Fatalf("MarshalSuiteJSON(s2): %v", err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatalf("GenerateEdgeCaseSuite is not deterministic across identical seeds")
	}

	// Verify JSON round-trip preserves exact IEEE-754 bits (including NaN, -Inf, -0.0).
	decoded, err := UnmarshalSuiteJSON(b1)
	if err != nil {
		t.Fatalf("UnmarshalSuiteJSON: %v", err)
	}
	b3, err := MarshalSuiteJSON(decoded)
	if err != nil {
		t.Fatalf("MarshalSuiteJSON(decoded): %v", err)
	}
	if !bytes.Equal(b1, b3) {
		t.Fatalf("JSON round-trip altered canonical encoding")
	}

	// Verify all 5 kinds are represented and non-trivial.
	counts := make(map[EdgeCaseKind]int)
	var (
		sawBF16Tie20       bool
		sawSignedZeroTie   bool
		sawAllMaskedRow    bool
		sawBlockN128       bool
		sawPageSizes       = make(map[int]bool)
		sawShortSplit16on1 bool
		sawShortSplit16on2 bool
		sawPoisonNaN       bool
		sawPoison1e30      bool
	)

	// Also generate a larger page-boundary sweep to verify all page sizes {16, 64, 128}.
	bigSuite := GenerateEdgeCaseSuite(20261128, 18)
	for _, c := range bigSuite.Cases {
		counts[c.Kind]++
		if c.ID == "" || len(c.Seed) == 0 {
			t.Fatalf("case missing ID or Seed: %+v", c)
		}
		switch c.Kind {
		case EdgeRouterExactTies:
			if c.Router == nil {
				t.Fatalf("%s: nil RouterParams", c.ID)
			}
			if c.Router.BF16Quantized && c.Router.TieClusterSize >= 20 {
				sawBF16Tie20 = true
			}
			if c.Router.HasSignedZero {
				sawSignedZeroTie = true
			}
		case EdgeSoftmaxExtremeRescale:
			if c.Softmax == nil {
				t.Fatalf("%s: nil SoftmaxParams", c.ID)
			}
			if c.Softmax.BlockN == 128 {
				sawBlockN128 = true
			}
			if c.Softmax.AllMasked {
				sawAllMaskedRow = true
			}
		case EdgePageBoundaries:
			if c.Page == nil {
				t.Fatalf("%s: nil PageParams", c.ID)
			}
			sawPageSizes[c.Page.PageSize] = true
		case EdgePaddedGraphSlots:
			if c.Padded == nil {
				t.Fatalf("%s: nil PaddedParams", c.ID)
			}
			if c.Padded.ActiveRows >= c.Padded.BucketSize {
				t.Fatalf("%s: ActiveRows=%d >= BucketSize=%d", c.ID, c.Padded.ActiveRows, c.Padded.BucketSize)
			}
			if c.Padded.PoisonKind == "nan" {
				sawPoisonNaN = true
			}
			if c.Padded.PoisonKind == "large_1e30" {
				sawPoison1e30 = true
			}
		case EdgeShortSplitKV:
			if c.SplitKV == nil {
				t.Fatalf("%s: nil SplitKVParams", c.ID)
			}
			if c.SplitKV.Splits <= c.SplitKV.ActiveTiles {
				t.Fatalf("%s: Splits=%d <= ActiveTiles=%d", c.ID, c.SplitKV.Splits, c.SplitKV.ActiveTiles)
			}
			if c.SplitKV.Splits == 16 && c.SplitKV.ActiveTiles == 1 {
				sawShortSplit16on1 = true
			}
			if c.SplitKV.Splits == 16 && c.SplitKV.ActiveTiles == 2 {
				sawShortSplit16on2 = true
			}
		}
	}

	for _, k := range AllEdgeCaseKinds() {
		if counts[k] != 18 {
			t.Errorf("kind %s: got %d cases, want 18", k, counts[k])
		}
	}
	if !sawBF16Tie20 {
		t.Error("expected at least one BF16 20+ tie cluster router case")
	}
	if !sawSignedZeroTie {
		t.Error("expected at least one signed-zero (-0.0/+0.0) router tie case")
	}
	if !sawAllMaskedRow || !sawBlockN128 {
		t.Errorf("softmax coverage incomplete: allMasked=%v blockN128=%v", sawAllMaskedRow, sawBlockN128)
	}
	for _, ps := range []int{16, 64, 128} {
		if !sawPageSizes[ps] {
			t.Errorf("missing page_size=%d in EdgePageBoundaries corpus", ps)
		}
	}
	if !sawPoisonNaN || !sawPoison1e30 {
		t.Errorf("padded graph slots missing poison kinds: nan=%v 1e30=%v", sawPoisonNaN, sawPoison1e30)
	}
	if !sawShortSplit16on1 || !sawShortSplit16on2 {
		t.Errorf("short split-KV missing mandatory splits=16 cases: on1=%v on2=%v", sawShortSplit16on1, sawShortSplit16on2)
	}
}

func TestIndividualKindGenerators(t *testing.T) {
	seed := []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	check := func(name string, got []EdgeCase, wantKind EdgeCaseKind) {
		t.Helper()
		if len(got) != 4 {
			t.Fatalf("%s: got %d cases, want 4", name, len(got))
		}
		for _, c := range got {
			if c.Kind != wantKind {
				t.Errorf("%s: got kind %q, want %q", name, c.Kind, wantKind)
			}
		}
	}
	check("Router", GenerateRouterExactTies(fuzztape.New(seed), 4), EdgeRouterExactTies)
	check("Softmax", GenerateSoftmaxExtremeRescale(fuzztape.New(seed), 4), EdgeSoftmaxExtremeRescale)
	check("Page", GeneratePageBoundaries(fuzztape.New(seed), 4), EdgePageBoundaries)
	check("Padded", GeneratePaddedGraphSlots(fuzztape.New(seed), 4), EdgePaddedGraphSlots)
	check("SplitKV", GenerateShortSplitKV(fuzztape.New(seed), 4), EdgeShortSplitKV)
}

func TestCleanReferencePassesSuite(t *testing.T) {
	suite := GenerateEdgeCaseSuite(42, 12)
	report := CheckSuite(suite, RefEdgeOp, RefEdgeOp, CheckOptions{
		MaxULP:       0,
		CheckNegZero: true,
	})
	if !report.OK() {
		t.Fatalf("clean reference failed CheckSuite: %d/%d failed; first: %+v",
			report.Failed, report.Total, report.Failures[0])
	}
	if report.Passed != suite.CasesCount() {
		t.Fatalf("passed=%d want %d", report.Passed, suite.CasesCount())
	}
}

func (s EdgeCaseSuite) CasesCount() int { return len(s.Cases) }

// TestPlantedBugsCaught proves that all 5 real-world bug classes are caught
// immediately by CheckSuite while the clean reference passes.
func TestPlantedBugsCaught(t *testing.T) {
	suite := GenerateEdgeCaseSuite(1337, 6)
	opts := CheckOptions{MaxULP: 4, Atol: 1e-6}

	tests := []struct {
		name        string
		kind        EdgeCaseKind
		buggyOp     EdgeOp
		wantTieErr  bool
		wantHighULP bool
	}{
		{
			name:       "router_unstable_tie_break",
			kind:       EdgeRouterExactTies,
			buggyOp:    buggyRouterReverseTieBreak,
			wantTieErr: true,
		},
		{
			name:        "softmax_naive_no_rescale",
			kind:        EdgeSoftmaxExtremeRescale,
			buggyOp:     buggySoftmaxNaiveNoRescale,
			wantHighULP: true,
		},
		{
			name:        "page_boundary_off_by_one",
			kind:        EdgePageBoundaries,
			buggyOp:     buggyPagedAttentionOffByOne,
			wantHighULP: true,
		},
		{
			name:        "padded_graph_slot_poison_leak",
			kind:        EdgePaddedGraphSlots,
			buggyOp:     buggyPaddedReduceIncludesBucket,
			wantHighULP: true,
		},
		{
			name:        "short_split_kv_empty_lse_zero",
			kind:        EdgeShortSplitKV,
			buggyOp:     buggySplitKVEmptyLSEZero,
			wantHighULP: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sub := filterSuiteByKind(suite, tc.kind)
			if len(sub.Cases) == 0 {
				t.Fatalf("empty sub-suite for %s", tc.kind)
			}
			// Clean reference must pass this sub-suite.
			cleanReport := CheckSuite(sub, RefEdgeOp, RefEdgeOp, opts)
			if !cleanReport.OK() {
				t.Fatalf("clean reference failed %s: %+v", tc.kind, cleanReport.Failures[0])
			}

			// Planted bug must be caught immediately.
			bugReport := CheckSuite(sub, RefEdgeOp, tc.buggyOp, opts)
			if bugReport.OK() {
				t.Fatalf("planted bug %s escaped CheckSuite (%d cases)", tc.name, bugReport.Total)
			}
			first := bugReport.Failures[0]
			if first.CaseID == "" || len(first.Seed) == 0 {
				t.Errorf("failure missing CaseID or Seed: %+v", first)
			}
			if tc.wantTieErr && first.TieMismatch == "" {
				t.Errorf("expected TieMismatch detail, got: %+v", first)
			}
			if tc.wantHighULP && first.MaxULP == 0 {
				t.Errorf("expected non-zero MaxULP on numerical failure, got: %+v", first)
			}
		})
	}
}

func filterSuiteByKind(s EdgeCaseSuite, kind EdgeCaseKind) EdgeCaseSuite {
	out := EdgeCaseSuite{Version: s.Version, Seed: s.Seed}
	for _, c := range s.Cases {
		if c.Kind == kind {
			out.Cases = append(out.Cases, c)
		}
	}
	return out
}

// --- Planted buggy implementations for the 5 bug classes ---

// buggyRouterReverseTieBreak breaks exact ties by highest expert index instead
// of lowest index (simulating an unstable / non-positional comparator).
func buggyRouterReverseTieBreak(ec EdgeCase) (EdgeOutput, error) {
	n := ec.Router.NumExperts
	k := ec.Router.TopK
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
			// BUG: breaks ties in reverse index order.
			if a > b {
				return -1
			}
			if a < b {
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

// buggySoftmaxNaiveNoRescale computes exp(x)/sum(exp(x)) directly in float32
// without subtracting the row max (overflows on spikes > 88.7, underflows to
// 0/0=NaN on negative tails < -104, NaN on all-masked -Inf rows).
func buggySoftmaxNaiveNoRescale(ec EdgeCase) (EdgeOutput, error) {
	out := make([]float32, ec.Rows*ec.Cols)
	for r := range ec.Rows {
		base := r * ec.Cols
		var sum float32
		for c := range ec.Cols {
			e := float32(math.Exp(float64(ec.Inputs[base+c])))
			out[base+c] = e
			sum += e
		}
		for c := range ec.Cols {
			out[base+c] /= sum
		}
	}
	return EdgeOutput{Values: out}, nil
}

// buggyPagedAttentionOffByOne reads one extra token past SeqLen into the
// poisoned tail of the last partial page (or wraps off-by-one at page_size).
func buggyPagedAttentionOffByOne(ec EdgeCase) (EdgeOutput, error) {
	p := ec.Page
	scale := 1.0 / math.Sqrt(float64(p.HeadDim))
	// BUG: iterates up to SeqLen+1 when the last page has spare slots, or
	// drops the last token when SeqLen is an exact multiple of PageSize.
	bugLen := p.SeqLen + 1
	if p.SeqLen%p.PageSize == 0 {
		bugLen = p.SeqLen - 1
	}
	if bugLen < 1 {
		bugLen = 1
	}
	scores := make([]float64, bugLen)
	maxScore := math.Inf(-1)
	for tok := range bugLen {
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
	for tok := range bugLen {
		scores[tok] = math.Exp(scores[tok] - maxScore)
		sumExp += scores[tok]
	}
	out := make([]float32, p.HeadDim)
	acc := make([]float64, p.HeadDim)
	for tok := range bugLen {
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

// buggyPaddedReduceIncludesBucket reduces over all BucketSize rows instead of
// ActiveRows, leaking NaN/Inf/1e30 poison from padded CUDA-graph slots.
func buggyPaddedReduceIncludesBucket(ec EdgeCase) (EdgeOutput, error) {
	b := ec.Padded.BucketSize
	out := make([]float32, ec.Cols)
	for c := range ec.Cols {
		var sum float64
		for r := range b {
			sum += float64(ec.Inputs[r*ec.Cols+c])
		}
		out[c] = float32(sum / float64(ec.Padded.ActiveRows))
	}
	return EdgeOutput{Values: out}, nil
}

// buggySplitKVEmptyLSEZero initializes empty splits with LSE=0.0 instead of
// -Inf, diluting the merged attention output when Splits > ActiveTiles (such
// as SPLITS=16 on 2 tiles).
func buggySplitKVEmptyLSEZero(ec EdgeCase) (EdgeOutput, error) {
	s := ec.SplitKV
	scale := 1.0 / math.Sqrt(float64(s.HeadDim))

	splitLSE := make([]float64, s.Splits)
	splitOut := make([][]float64, s.Splits)
	for sp := range s.Splits {
		// BUG: empty splits default to LSE=0.0 instead of -Inf!
		splitLSE[sp] = 0.0
		splitOut[sp] = make([]float64, s.HeadDim)
	}

	tilesPerSplit := (s.ActiveTiles + s.Splits - 1) / s.Splits
	if tilesPerSplit < 1 {
		tilesPerSplit = 1
	}

	for sp := range s.Splits {
		tileStart := sp * tilesPerSplit
		if tileStart >= s.ActiveTiles {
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

	maxLSE := math.Inf(-1)
	for _, lse := range splitLSE {
		if lse > maxLSE {
			maxLSE = lse
		}
	}
	var denom float64
	weights := make([]float64, s.Splits)
	for sp, lse := range splitLSE {
		w := math.Exp(lse - maxLSE)
		weights[sp] = w
		denom += w
	}
	out := make([]float32, s.HeadDim)
	for d := range s.HeadDim {
		var acc float64
		for sp := range s.Splits {
			acc += (weights[sp] / denom) * splitOut[sp][d]
		}
		out[d] = float32(acc)
	}
	return EdgeOutput{Values: out}, nil
}

// FuzzEdgeCases exercises tape-driven edge-case decoding, canonical JSON
// round-tripping, and reference self-consistency across all five edge-case
// classes.
func FuzzEdgeCases(f *testing.F) {
	kinds := AllEdgeCaseKinds()
	for i := range kinds {
		seed := make([]byte, 24)
		seed[0] = byte(i)
		seed[1] = byte(i * 3)
		for j := 2; j < len(seed); j++ {
			seed[j] = byte(i*17 + j*31)
		}
		f.Add(seed)
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		var kind EdgeCaseKind
		if len(data) > 0 {
			kind = kinds[int(data[0])%len(kinds)]
		} else {
			kind = EdgeRouterExactTies
		}
		ec := DecodeEdgeCase(data, kind)
		if !ec.Kind.Valid() {
			t.Fatalf("DecodeEdgeCase produced invalid kind %q", ec.Kind)
		}

		// Canonical JSON round-trip must preserve exact bit patterns.
		suite := EdgeCaseSuite{
			Version: EdgeCaseSuiteVersion,
			Seed:    0,
			Cases:   []EdgeCase{ec},
		}
		raw, err := MarshalSuiteJSON(suite)
		if err != nil {
			t.Fatalf("MarshalSuiteJSON: %v", err)
		}
		roundTripped, err := UnmarshalSuiteJSON(raw)
		if err != nil {
			t.Fatalf("UnmarshalSuiteJSON: %v", err)
		}

		// Reference op on original vs round-tripped suite must match bit-for-bit.
		report := CheckSuite(roundTripped, RefEdgeOp, RefEdgeOp, CheckOptions{
			MaxULP:       0,
			CheckNegZero: true,
		})
		if !report.OK() {
			t.Fatalf("reference self-check failed on %s: %+v", ec.ID, report.Failures[0])
		}
	})
}
