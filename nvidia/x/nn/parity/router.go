package parity

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// MismatchClass classifies a per-layer top-k router comparison.
type MismatchClass string

const (
	RouterExactMatch  MismatchClass = "exact_match"
	RouterWeightOnly  MismatchClass = "weight_only"
	RouterOrderOnly   MismatchClass = "order_only"
	RouterSetMismatch MismatchClass = "set_mismatch"
)

// RouterLayer holds one layer's selected experts, gate weights, and optional scores.
type RouterLayer struct {
	Layer   int       `json:"layer"`
	Mode    string    `json:"mode"` // "score" or "hash"
	IDs     []int     `json:"ids"`
	Weights []float64 `json:"weights"`
	Scores  []float32 `json:"scores,omitempty"`
	Probs   []float32 `json:"probs,omitempty"`
	Bias    []float32 `json:"bias,omitempty"`
}

// RouterOpts configures router validation, comparison, and optional residual bisection.
type RouterOpts struct {
	NumExperts       int     // default 384
	TopK             int     // default 6
	ExpectedLayers   int     // if > 0, enforces exact 0..ExpectedLayers-1 coverage
	NearTieThreshold float64 // default 1e-3 (<=0 uses 1e-3 unless Negative)
	WeightAtol       float64 // default 1e-5
	BisectCutoff     float64 // default 0.98
	Position         int     // token position for residual row extraction (default 42)
	ResidualWidth    int     // float32 elements per residual row (default 20480)
	StrictRankOrder  bool    // require dumped IDs to appear in canonical rank order
}

// DefaultRouterOpts returns DeepSeek V4.1 router defaults (384 experts, top-6).
func DefaultRouterOpts() RouterOpts {
	return RouterOpts{
		NumExperts:       384,
		TopK:             6,
		NearTieThreshold: 1e-3,
		WeightAtol:       1e-5,
		BisectCutoff:     0.98,
		Position:         42,
		ResidualWidth:    20480,
	}
}

func (o RouterOpts) withDefaults() RouterOpts {
	if o.NumExperts <= 0 {
		o.NumExperts = 384
	}
	if o.TopK <= 0 {
		o.TopK = 6
	}
	if o.NearTieThreshold == 0 {
		o.NearTieThreshold = 1e-3
	}
	if o.WeightAtol <= 0 {
		o.WeightAtol = 1e-5
	}
	if o.BisectCutoff <= 0 {
		o.BisectCutoff = 0.98
	}
	if o.ResidualWidth <= 0 {
		o.ResidualWidth = 20480
	}
	return o
}

// RouterBoundary reports the k-th vs (k+1)-th post-bias selection margin.
type RouterBoundary struct {
	Applicable       bool     `json:"applicable"`
	Reason           string   `json:"reason,omitempty"`
	KthID            int      `json:"kth_id,omitempty"`
	KthScore         float64  `json:"kth_score,omitempty"`
	KthGateWeight    float64  `json:"kth_gate_weight,omitempty"`
	NextID           int      `json:"next_id,omitempty"`
	NextScore        float64  `json:"next_score,omitempty"`
	ScoreMargin      float64  `json:"score_margin"`
	ExactTie         bool     `json:"exact_tie"`
	NearTie          bool     `json:"near_tie"`
	UnbiasedProbDiff *float64 `json:"unbiased_prob_diff_at_boundary,omitempty"`
}

// RouterLayerDiff captures the comparison outcome for one MoE layer.
type RouterLayerDiff struct {
	Layer               int            `json:"layer"`
	Mode                string         `json:"mode"`
	Classification      MismatchClass  `json:"classification"`
	RefIDs              []int          `json:"ref_ids"`
	CandIDs             []int          `json:"cand_ids"`
	RefWeights          []float64      `json:"ref_weights"`
	CandWeights         []float64      `json:"cand_weights"`
	SymmetricDiff       []int          `json:"symmetric_difference"`
	RefOnlyIDs          []int          `json:"ref_only_ids"`
	CandOnlyIDs         []int          `json:"cand_only_ids"`
	MaxSharedWeightDiff float64        `json:"max_shared_weight_diff"`
	MaxSlotWeightDiff   float64        `json:"max_slot_weight_diff"`
	RefBoundary         RouterBoundary `json:"ref_boundary"`
	CandBoundary        RouterBoundary `json:"cand_boundary"`
	FlipInvolvesNext    *bool          `json:"flip_involves_next,omitempty"`
}

// ResidualLayerEntry reports direct cosine and relative RMSE at one layer.
type ResidualLayerEntry struct {
	Layer       int     `json:"layer"`
	Position    int     `json:"position"`
	CosineSim   float64 `json:"cosine_sim"`
	RelRMSE     float64 `json:"rel_rmse"`
	BelowCutoff bool    `json:"below_cutoff"`
}

// ResidualBisectReport reports the first layer where residual cosine drops strictly below Cutoff.
type ResidualBisectReport struct {
	Position                int                  `json:"position"`
	Cutoff                  float64              `json:"cutoff"`
	BisectLayers            []int                `json:"bisect_layers"`
	FirstDropInBisectRange  int                  `json:"first_drop_in_bisect_range"`
	FallbackLayer           *ResidualLayerEntry  `json:"fallback_layer,omitempty"`
	EffectiveFirstDropLayer int                  `json:"effective_first_drop_layer"`
	AllAboveCutoff          bool                 `json:"all_above_cutoff"`
	Layers                  []ResidualLayerEntry `json:"layers"`
}

// RouterReport summarizes router parity across all layers and optional residual bisection.
type RouterReport struct {
	Passed                   bool                  `json:"passed"`
	Verdict                  string                `json:"verdict"`
	NumLayers                int                   `json:"num_layers"`
	NumExperts               int                   `json:"num_experts"`
	TopK                     int                   `json:"top_k"`
	WeightAtol               float64               `json:"weight_atol"`
	NearTieThreshold         float64               `json:"near_tie_threshold"`
	ScoreLayers              []int                 `json:"score_layers"`
	HashLayers               []int                 `json:"hash_layers"`
	AllExactMatch            bool                  `json:"all_exact_match"`
	AllExpertSetsAgree       bool                  `json:"all_expert_sets_agree"`
	FirstDifferingLayer      int                   `json:"first_differing_layer"`
	FirstSetMismatchLayer    int                   `json:"first_set_mismatch_layer"`
	FirstOrderMismatchLayer  int                   `json:"first_order_mismatch_layer"`
	FirstWeightMismatchLayer int                   `json:"first_weight_mismatch_layer"`
	NearTieLayers            []int                 `json:"near_tie_layers"`
	ExactTieLayers           []int                 `json:"exact_tie_layers"`
	MinScoreMargin           float64               `json:"min_score_margin"`
	Counts                   map[string]int        `json:"counts"`
	Layers                   []RouterLayerDiff     `json:"layers"`
	ResidualBisection        *ResidualBisectReport `json:"residual_bisection,omitempty"`
}

// CanonicalExpertRank returns expert indices [0..len(scores)-1] sorted by descending
// float32 score and ascending expert ID on exact ties (treating +0.0 == -0.0).
func CanonicalExpertRank(scores []float32) ([]int, error) {
	if len(scores) == 0 {
		return nil, fmt.Errorf("parity: empty router scores")
	}
	rank := make([]int, len(scores))
	for i, s := range scores {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return nil, fmt.Errorf("parity: non-finite router score at expert %d", i)
		}
		rank[i] = i
	}
	sort.Slice(rank, func(a, b int) bool {
		ia, ib := rank[a], rank[b]
		sa, sb := scores[ia], scores[ib]
		if sa == sb {
			return ia < ib
		}
		return sa > sb
	})
	return rank, nil
}

// ValidateRouterLayer checks contract invariants and ascending-ID tie-breaking on rec.
func ValidateRouterLayer(rec RouterLayer, opts RouterOpts) ([]int, error) {
	o := opts.withDefaults()
	mode := rec.Mode
	if mode == "" {
		mode = "score"
	}
	if mode != "score" && mode != "hash" {
		return nil, fmt.Errorf("parity: layer %d: unknown routing mode %q", rec.Layer, mode)
	}
	if rec.Layer < 0 {
		return nil, fmt.Errorf("parity: negative layer index %d", rec.Layer)
	}
	if len(rec.IDs) != o.TopK {
		return nil, fmt.Errorf("parity: layer %d: got %d expert IDs, want %d", rec.Layer, len(rec.IDs), o.TopK)
	}
	if len(rec.Weights) != o.TopK {
		return nil, fmt.Errorf("parity: layer %d: got %d weights, want %d", rec.Layer, len(rec.Weights), o.TopK)
	}
	if o.TopK > o.NumExperts {
		return nil, fmt.Errorf("parity: top_k %d exceeds num_experts %d", o.TopK, o.NumExperts)
	}
	seen := make(map[int]bool, o.TopK)
	for _, eid := range rec.IDs {
		if eid < 0 || eid >= o.NumExperts {
			return nil, fmt.Errorf("parity: layer %d: expert ID %d out of range [0, %d)", rec.Layer, eid, o.NumExperts)
		}
		if seen[eid] {
			return nil, fmt.Errorf("parity: layer %d: duplicate expert ID %d", rec.Layer, eid)
		}
		seen[eid] = true
	}
	for i, w := range rec.Weights {
		if !isFinite(w) {
			return nil, fmt.Errorf("parity: layer %d: non-finite gate weight at slot %d", rec.Layer, i)
		}
		if w < 0 {
			return nil, fmt.Errorf("parity: layer %d: negative gate weight %g at slot %d", rec.Layer, w, i)
		}
	}
	if mode == "hash" {
		return nil, nil
	}
	if len(rec.Scores) != o.NumExperts {
		return nil, fmt.Errorf("parity: layer %d: score-mode record has %d scores, want %d", rec.Layer, len(rec.Scores), o.NumExperts)
	}
	rank, err := CanonicalExpertRank(rec.Scores)
	if err != nil {
		return nil, fmt.Errorf("layer %d: %w", rec.Layer, err)
	}
	wantTop := rank[:o.TopK]
	for _, eid := range wantTop {
		if !seen[eid] {
			return nil, fmt.Errorf("parity: layer %d: selected IDs %v violate canonical top-%d of scores %v", rec.Layer, rec.IDs, o.TopK, wantTop)
		}
	}
	if o.StrictRankOrder && !slices.Equal(rec.IDs, wantTop) {
		return nil, fmt.Errorf("parity: layer %d: selected ID order %v differs from canonical rank %v", rec.Layer, rec.IDs, wantTop)
	}
	if len(rec.Probs) > 0 {
		if len(rec.Probs) != o.NumExperts {
			return nil, fmt.Errorf("parity: layer %d: probs length %d != %d", rec.Layer, len(rec.Probs), o.NumExperts)
		}
		for i, p := range rec.Probs {
			if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) {
				return nil, fmt.Errorf("parity: layer %d: non-finite prob at expert %d", rec.Layer, i)
			}
		}
	}
	return rank, nil
}

// ParseRouteLog parses native ROUTE and ROUTE_HASH lines into validated RouterLayer records.
func ParseRouteLog(text string, opts RouterOpts) ([]RouterLayer, error) {
	o := opts.withDefaults()
	wantScoreFields := 2 + 2*o.TopK + o.NumExperts
	wantHashFields := 2 + 2*o.TopK
	var recs []RouterLayer
	seenLayers := make(map[int]bool)

	for lineNo, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		var mode string
		var fields []string
		switch {
		case strings.HasPrefix(line, "ROUTE "):
			mode = "score"
			fields = strings.Fields(line)
			if len(fields) != wantScoreFields {
				return nil, fmt.Errorf("parity: line %d: ROUTE has %d fields, want %d", lineNo+1, len(fields), wantScoreFields)
			}
		case strings.HasPrefix(line, "ROUTE_HASH "):
			mode = "hash"
			fields = strings.Fields(line)
			if len(fields) != wantHashFields {
				return nil, fmt.Errorf("parity: line %d: ROUTE_HASH has %d fields, want %d", lineNo+1, len(fields), wantHashFields)
			}
		default:
			continue
		}

		layer, err := strconv.Atoi(fields[1])
		if err != nil {
			return nil, fmt.Errorf("parity: line %d: parse layer %q: %w", lineNo+1, fields[1], err)
		}
		if seenLayers[layer] {
			return nil, fmt.Errorf("parity: line %d: duplicate layer %d", lineNo+1, layer)
		}
		seenLayers[layer] = true

		ids := make([]int, o.TopK)
		for i := 0; i < o.TopK; i++ {
			v, err := strconv.Atoi(fields[2+i])
			if err != nil {
				return nil, fmt.Errorf("parity: line %d: parse expert id %q: %w", lineNo+1, fields[2+i], err)
			}
			ids[i] = v
		}
		weights := make([]float64, o.TopK)
		for i := 0; i < o.TopK; i++ {
			v, err := strconv.ParseFloat(fields[2+o.TopK+i], 64)
			if err != nil {
				return nil, fmt.Errorf("parity: line %d: parse weight %q: %w", lineNo+1, fields[2+o.TopK+i], err)
			}
			weights[i] = v
		}
		var scores []float32
		if mode == "score" {
			scores = make([]float32, o.NumExperts)
			base := 2 + 2*o.TopK
			for i := 0; i < o.NumExperts; i++ {
				v, err := strconv.ParseFloat(fields[base+i], 32)
				if err != nil {
					return nil, fmt.Errorf("parity: line %d: parse score %q: %w", lineNo+1, fields[base+i], err)
				}
				scores[i] = float32(v)
			}
		}
		rec := RouterLayer{Layer: layer, Mode: mode, IDs: ids, Weights: weights, Scores: scores}
		if _, err := ValidateRouterLayer(rec, o); err != nil {
			return nil, err
		}
		recs = append(recs, rec)
	}
	return finalizeRouterLayers(recs, o.ExpectedLayers)
}

// ParseRouteJSON parses structured JSON router dumps (`{"layers":[...]}` or `[...]`).
func ParseRouteJSON(raw []byte, opts RouterOpts) ([]RouterLayer, error) {
	o := opts.withDefaults()
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("parity: empty router JSON")
	}
	type jsonLayer struct {
		Layer   *int      `json:"layer"`
		Mode    string    `json:"mode"`
		IDs     []int     `json:"ids"`
		Weights []float64 `json:"weights"`
		Scores  []float32 `json:"scores"`
		Probs   []float32 `json:"probs"`
		Bias    []float32 `json:"bias"`
	}
	var items []jsonLayer
	if trimmed[0] == '{' {
		var wrapper struct {
			Layers []jsonLayer `json:"layers"`
		}
		if err := json.Unmarshal(trimmed, &wrapper); err != nil {
			return nil, fmt.Errorf("parity: parse router JSON object: %w", err)
		}
		if wrapper.Layers == nil {
			return nil, fmt.Errorf("parity: router JSON object missing \"layers\" array")
		}
		items = wrapper.Layers
	} else if trimmed[0] == '[' {
		if err := json.Unmarshal(trimmed, &items); err != nil {
			return nil, fmt.Errorf("parity: parse router JSON array: %w", err)
		}
	} else {
		return nil, fmt.Errorf("parity: router JSON must be an object or array")
	}

	var recs []RouterLayer
	seenLayers := make(map[int]bool, len(items))
	for idx, it := range items {
		if it.Layer == nil {
			return nil, fmt.Errorf("parity: entry %d: missing \"layer\" field", idx)
		}
		if it.IDs == nil || it.Weights == nil {
			return nil, fmt.Errorf("parity: entry %d: missing \"ids\" or \"weights\"", idx)
		}
		layer := *it.Layer
		if seenLayers[layer] {
			return nil, fmt.Errorf("parity: duplicate layer %d", layer)
		}
		seenLayers[layer] = true
		mode := it.Mode
		if mode == "" {
			mode = "score"
		}
		scores := it.Scores
		if len(scores) == 0 {
			if len(it.Probs) > 0 && len(it.Bias) > 0 {
				if len(it.Probs) != len(it.Bias) {
					return nil, fmt.Errorf("parity: layer %d: probs length %d != bias length %d", layer, len(it.Probs), len(it.Bias))
				}
				scores = make([]float32, len(it.Probs))
				for i := range it.Probs {
					scores[i] = it.Probs[i] + it.Bias[i]
				}
			} else if len(it.Probs) > 0 && mode == "score" {
				scores = slices.Clone(it.Probs)
			}
		}
		rec := RouterLayer{
			Layer:   layer,
			Mode:    mode,
			IDs:     it.IDs,
			Weights: it.Weights,
			Scores:  scores,
			Probs:   it.Probs,
			Bias:    it.Bias,
		}
		if _, err := ValidateRouterLayer(rec, o); err != nil {
			return nil, err
		}
		recs = append(recs, rec)
	}
	return finalizeRouterLayers(recs, o.ExpectedLayers)
}

func finalizeRouterLayers(recs []RouterLayer, expectedLayers int) ([]RouterLayer, error) {
	sort.Slice(recs, func(i, j int) bool { return recs[i].Layer < recs[j].Layer })
	if expectedLayers > 0 {
		if len(recs) != expectedLayers {
			return nil, fmt.Errorf("parity: layer coverage mismatch: got %d layers, want 0..%d", len(recs), expectedLayers-1)
		}
		for i, r := range recs {
			if r.Layer != i {
				return nil, fmt.Errorf("parity: layer coverage mismatch at slot %d: got layer %d, want %d", i, r.Layer, i)
			}
		}
	} else if len(recs) == 0 {
		return nil, fmt.Errorf("parity: no router records found")
	}
	return recs, nil
}

// LoadRouteFile loads a native ROUTE log or structured JSON router dump from path.
func LoadRouteFile(path string, opts RouterOpts) ([]RouterLayer, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) > 0 && (trimmed[0] == '{' || trimmed[0] == '[') {
		recs, err := ParseRouteJSON(trimmed, opts)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		return recs, nil
	}
	recs, err := ParseRouteLog(string(raw), opts)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return recs, nil
}

// CompareRouters compares ref and cand layer-by-layer and computes 6th/7th margins.
func CompareRouters(ref, cand []RouterLayer, opts RouterOpts) (*RouterReport, error) {
	o := opts.withDefaults()
	if len(ref) == 0 || len(cand) == 0 {
		return nil, fmt.Errorf("parity: cannot compare empty router layer slices (ref=%d, cand=%d)", len(ref), len(cand))
	}
	refByLayer := make(map[int]RouterLayer, len(ref))
	for _, r := range ref {
		if _, dup := refByLayer[r.Layer]; dup {
			return nil, fmt.Errorf("parity: duplicate layer %d in ref", r.Layer)
		}
		refByLayer[r.Layer] = r
	}
	candByLayer := make(map[int]RouterLayer, len(cand))
	for _, c := range cand {
		if _, dup := candByLayer[c.Layer]; dup {
			return nil, fmt.Errorf("parity: duplicate layer %d in cand", c.Layer)
		}
		candByLayer[c.Layer] = c
	}
	if len(refByLayer) != len(candByLayer) {
		return nil, fmt.Errorf("parity: layer count mismatch ref=%d vs cand=%d", len(refByLayer), len(candByLayer))
	}
	layers := make([]int, 0, len(refByLayer))
	for l := range refByLayer {
		if _, ok := candByLayer[l]; !ok {
			return nil, fmt.Errorf("parity: layer %d present in ref but missing in cand", l)
		}
		layers = append(layers, l)
	}
	slices.Sort(layers)

	rep := &RouterReport{
		Passed:                   true,
		Verdict:                  string(RouterExactMatch),
		NumLayers:                len(layers),
		NumExperts:               o.NumExperts,
		TopK:                     o.TopK,
		WeightAtol:               o.WeightAtol,
		NearTieThreshold:         o.NearTieThreshold,
		AllExactMatch:            true,
		AllExpertSetsAgree:       true,
		FirstDifferingLayer:      -1,
		FirstSetMismatchLayer:    -1,
		FirstOrderMismatchLayer:  -1,
		FirstWeightMismatchLayer: -1,
		MinScoreMargin:           math.Inf(1),
		Counts: map[string]int{
			string(RouterExactMatch):  0,
			string(RouterWeightOnly):  0,
			string(RouterOrderOnly):   0,
			string(RouterSetMismatch): 0,
		},
	}

	for _, l := range layers {
		r := refByLayer[l]
		c := candByLayer[l]
		if r.Mode == "" {
			r.Mode = "score"
		}
		if c.Mode == "" {
			c.Mode = "score"
		}
		rRank, err := ValidateRouterLayer(r, o)
		if err != nil {
			return nil, fmt.Errorf("ref: %w", err)
		}
		cRank, err := ValidateRouterLayer(c, o)
		if err != nil {
			return nil, fmt.Errorf("cand: %w", err)
		}
		if r.Mode != c.Mode {
			return nil, fmt.Errorf("parity: layer %d: routing mode mismatch ref=%q vs cand=%q", l, r.Mode, c.Mode)
		}
		if r.Mode == "hash" {
			rep.HashLayers = append(rep.HashLayers, l)
		} else {
			rep.ScoreLayers = append(rep.ScoreLayers, l)
		}

		rMap := make(map[int]float64, o.TopK)
		for i, eid := range r.IDs {
			rMap[eid] = r.Weights[i]
		}
		cMap := make(map[int]float64, o.TopK)
		for i, eid := range c.IDs {
			cMap[eid] = c.Weights[i]
		}

		var refOnly, candOnly, symDiff []int
		var maxSharedDiff float64
		sharedCount := 0
		for _, eid := range r.IDs {
			if cw, ok := cMap[eid]; ok {
				sharedCount++
				if d := math.Abs(rMap[eid] - cw); d > maxSharedDiff {
					maxSharedDiff = d
				}
			} else {
				refOnly = append(refOnly, eid)
				symDiff = append(symDiff, eid)
			}
		}
		for _, eid := range c.IDs {
			if _, ok := rMap[eid]; !ok {
				candOnly = append(candOnly, eid)
				symDiff = append(symDiff, eid)
			}
		}
		slices.Sort(refOnly)
		slices.Sort(candOnly)
		slices.Sort(symDiff)
		if sharedCount == 0 {
			maxSharedDiff = 0
		}

		var maxSlotDiff float64
		for i := 0; i < o.TopK; i++ {
			if d := math.Abs(r.Weights[i] - c.Weights[i]); d > maxSlotDiff {
				maxSlotDiff = d
			}
		}

		var cls MismatchClass
		switch {
		case len(symDiff) > 0:
			cls = RouterSetMismatch
			rep.AllExpertSetsAgree = false
			if rep.FirstSetMismatchLayer < 0 {
				rep.FirstSetMismatchLayer = l
			}
		case !slices.Equal(r.IDs, c.IDs):
			cls = RouterOrderOnly
			if rep.FirstOrderMismatchLayer < 0 {
				rep.FirstOrderMismatchLayer = l
			}
		case maxSlotDiff > o.WeightAtol:
			cls = RouterWeightOnly
			if rep.FirstWeightMismatchLayer < 0 {
				rep.FirstWeightMismatchLayer = l
			}
		default:
			cls = RouterExactMatch
		}
		rep.Counts[string(cls)]++
		if cls != RouterExactMatch {
			rep.AllExactMatch = false
			rep.Passed = false
			if rep.FirstDifferingLayer < 0 {
				rep.FirstDifferingLayer = l
			}
		}

		rb := computeBoundary(r, rRank, o.TopK, o.NearTieThreshold)
		cb := computeBoundary(c, cRank, o.TopK, o.NearTieThreshold)
		if rb.Applicable {
			rep.MinScoreMargin = min(rep.MinScoreMargin, rb.ScoreMargin)
		}
		if cb.Applicable {
			rep.MinScoreMargin = min(rep.MinScoreMargin, cb.ScoreMargin)
		}
		if rb.NearTie || cb.NearTie {
			rep.NearTieLayers = append(rep.NearTieLayers, l)
		}
		if rb.ExactTie || cb.ExactTie {
			rep.ExactTieLayers = append(rep.ExactTieLayers, l)
		}

		var flipNext *bool
		if cls == RouterSetMismatch && r.Mode == "score" && rb.Applicable && cb.Applicable {
			v := slices.Contains(candOnly, rb.NextID) || slices.Contains(refOnly, cb.NextID)
			flipNext = &v
		}

		rep.Layers = append(rep.Layers, RouterLayerDiff{
			Layer:               l,
			Mode:                r.Mode,
			Classification:      cls,
			RefIDs:              slices.Clone(r.IDs),
			CandIDs:             slices.Clone(c.IDs),
			RefWeights:          slices.Clone(r.Weights),
			CandWeights:         slices.Clone(c.Weights),
			SymmetricDiff:       symDiff,
			RefOnlyIDs:          refOnly,
			CandOnlyIDs:         candOnly,
			MaxSharedWeightDiff: maxSharedDiff,
			MaxSlotWeightDiff:   maxSlotDiff,
			RefBoundary:         rb,
			CandBoundary:        cb,
			FlipInvolvesNext:    flipNext,
		})
	}
	if math.IsInf(rep.MinScoreMargin, 1) {
		rep.MinScoreMargin = 0
	}
	switch {
	case !rep.AllExpertSetsAgree:
		rep.Verdict = "expert_set_mismatch"
	case !rep.AllExactMatch:
		rep.Verdict = "weight_or_order_mismatch"
	default:
		rep.Verdict = string(RouterExactMatch)
	}
	return rep, nil
}

func computeBoundary(rec RouterLayer, rank []int, topK int, nearTie float64) RouterBoundary {
	if rec.Mode == "hash" || len(rank) == 0 || topK >= len(rank) {
		reason := "hash_routing"
		if rec.Mode != "hash" && topK >= len(rank) {
			reason = "topk_covers_all_experts"
		}
		return RouterBoundary{Applicable: false, Reason: reason}
	}
	kthID := rank[topK-1]
	nextID := rank[topK]
	kthScore := float64(rec.Scores[kthID])
	nextScore := float64(rec.Scores[nextID])
	margin := kthScore - nextScore

	var kthWeight float64
	for i, eid := range rec.IDs {
		if eid == kthID {
			kthWeight = rec.Weights[i]
			break
		}
	}
	b := RouterBoundary{
		Applicable:    true,
		KthID:         kthID,
		KthScore:      kthScore,
		KthGateWeight: kthWeight,
		NextID:        nextID,
		NextScore:     nextScore,
		ScoreMargin:   margin,
		ExactTie:      margin == 0,
		NearTie:       margin <= nearTie,
	}
	if len(rec.Probs) == len(rec.Scores) {
		diff := float64(rec.Probs[kthID]) - float64(rec.Probs[nextID])
		b.UnbiasedProbDiff = &diff
	}
	return b
}

// CheckResidualCutoff evaluates per-layer residual vectors when expert sets agree,
// reporting the first layer whose cosine similarity drops strictly below cutoff.
// If bisectLayers is empty, all sorted keys of refResiduals are checked; if fallbackLayer >= 0
// is present in both maps and not in bisectLayers, it is checked as a fallback when bisectLayers
// all remain >= cutoff.
func CheckResidualCutoff(refResiduals, candResiduals map[int][]float64, bisectLayers []int, fallbackLayer int, cutoff float64, position int) (*ResidualBisectReport, error) {
	if cutoff <= 0 {
		cutoff = 0.98
	}
	layers := slices.Clone(bisectLayers)
	if len(layers) == 0 {
		for l := range refResiduals {
			if l != fallbackLayer {
				layers = append(layers, l)
			}
		}
		slices.Sort(layers)
	}
	if len(layers) == 0 && fallbackLayer < 0 {
		return nil, fmt.Errorf("parity: no residual layers provided for cutoff bisection")
	}
	for _, l := range layers {
		if _, ok := refResiduals[l]; !ok {
			return nil, fmt.Errorf("parity: missing ref residual for layer %d", l)
		}
		if _, ok := candResiduals[l]; !ok {
			return nil, fmt.Errorf("parity: missing cand residual for layer %d", l)
		}
	}

	rep := &ResidualBisectReport{
		Position:                position,
		Cutoff:                  cutoff,
		BisectLayers:            layers,
		FirstDropInBisectRange:  -1,
		EffectiveFirstDropLayer: -1,
		AllAboveCutoff:          true,
	}

	for _, l := range layers {
		cos, rel, err := residualCosineAndRelRMSE(refResiduals[l], candResiduals[l])
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", l, err)
		}
		below := cos < cutoff
		if below && rep.FirstDropInBisectRange < 0 {
			rep.FirstDropInBisectRange = l
			rep.EffectiveFirstDropLayer = l
			rep.AllAboveCutoff = false
		}
		rep.Layers = append(rep.Layers, ResidualLayerEntry{
			Layer:       l,
			Position:    position,
			CosineSim:   cos,
			RelRMSE:     rel,
			BelowCutoff: below,
		})
	}

	if fallbackLayer >= 0 {
		rVec, okR := refResiduals[fallbackLayer]
		cVec, okC := candResiduals[fallbackLayer]
		if okR && okC && !slices.Contains(layers, fallbackLayer) {
			cos, rel, err := residualCosineAndRelRMSE(rVec, cVec)
			if err != nil {
				return nil, fmt.Errorf("layer %d: %w", fallbackLayer, err)
			}
			below := cos < cutoff
			entry := ResidualLayerEntry{
				Layer:       fallbackLayer,
				Position:    position,
				CosineSim:   cos,
				RelRMSE:     rel,
				BelowCutoff: below,
			}
			rep.FallbackLayer = &entry
			if rep.EffectiveFirstDropLayer < 0 && below {
				rep.EffectiveFirstDropLayer = fallbackLayer
				rep.AllAboveCutoff = false
			}
		}
	}
	return rep, nil
}

// AttachResidualBisection attaches a residual-cutoff check to rep when rep.AllExpertSetsAgree is true.
func AttachResidualBisection(rep *RouterReport, refResiduals, candResiduals map[int][]float64, bisectLayers []int, fallbackLayer int, cutoff float64, position int) error {
	if rep == nil || !rep.AllExpertSetsAgree {
		return nil
	}
	rb, err := CheckResidualCutoff(refResiduals, candResiduals, bisectLayers, fallbackLayer, cutoff, position)
	if err != nil {
		return err
	}
	rep.ResidualBisection = rb
	if !rb.AllAboveCutoff {
		rep.Verdict = "experts_agree_residual_drop"
		rep.Passed = false
	} else if rep.AllExactMatch {
		rep.Verdict = "experts_agree_all_cosines_above_cutoff"
		rep.Passed = true
	}
	return nil
}

func residualCosineAndRelRMSE(refVec, candVec []float64) (float64, float64, error) {
	if len(refVec) == 0 || len(refVec) != len(candVec) {
		return 0, 0, fmt.Errorf("parity: residual length mismatch ref=%d cand=%d", len(refVec), len(candVec))
	}
	var rSq, cSq, dSq, dot float64
	for i := range refVec {
		r, c := refVec[i], candVec[i]
		if !isFinite(r) || !isFinite(c) {
			return 0, 0, fmt.Errorf("parity: non-finite value in residual vector at index %d", i)
		}
		d := c - r
		rSq += r * r
		cSq += c * c
		dSq += d * d
		dot += r * c
	}
	if rSq == 0 || cSq == 0 {
		return 0, 0, fmt.Errorf("parity: zero-norm residual vector; cosine is undefined")
	}
	cos := dot / (math.Sqrt(rSq) * math.Sqrt(cSq))
	rel := math.Sqrt(dSq / rSq)
	return cos, rel, nil
}

// LoadResidualsDir loads L<layer>.f32 (or L<layer>.bf16) files from dir, extracting
// either the single width-element row or row `position` from a multi-token matrix.
func LoadResidualsDir(dir string, width, position int) (map[int][]float64, []int, int, error) {
	if width <= 0 {
		width = 20480
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, -1, err
	}
	out := make(map[int][]float64)
	for _, e := range entries {
		if e.IsDir() || !strings.HasPrefix(e.Name(), "L") {
			continue
		}
		ext := filepath.Ext(e.Name())
		var elemBytes int
		var dt DType
		switch strings.ToLower(ext) {
		case ".f32":
			elemBytes = 4
			dt = DTypeF32
		case ".bf16":
			elemBytes = 2
			dt = DTypeBF16
		default:
			continue
		}
		numStr := strings.TrimSuffix(e.Name()[1:], ext)
		layer, err := strconv.Atoi(numStr)
		if err != nil || layer < 0 {
			continue
		}
		p := filepath.Join(dir, e.Name())
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, nil, -1, err
		}
		rowBytes := width * elemBytes
		if len(raw) == 0 || len(raw)%rowBytes != 0 {
			return nil, nil, -1, fmt.Errorf("%s: byte size %d is not a positive multiple of row width %d (%d bytes)", p, len(raw), width, rowBytes)
		}
		totalRows := len(raw) / rowBytes
		var rowSlice []byte
		if totalRows == 1 {
			rowSlice = raw
		} else {
			if position < 0 || position >= totalRows {
				return nil, nil, -1, fmt.Errorf("%s: position %d out of range for %d rows", p, position, totalRows)
			}
			rowSlice = raw[position*rowBytes : (position+1)*rowBytes]
		}
		vec := make([]float64, width)
		for i := 0; i < width; i++ {
			var v float64
			if dt == DTypeF32 {
				v = float64(math.Float32frombits(binary.LittleEndian.Uint32(rowSlice[i*4 : i*4+4])))
			} else {
				v = float64(bf16FromBits(binary.LittleEndian.Uint16(rowSlice[i*2 : i*2+2])))
			}
			if !isFinite(v) {
				return nil, nil, -1, fmt.Errorf("%s: non-finite residual value at index %d", p, i)
			}
			vec[i] = v
		}
		out[layer] = vec
	}
	if len(out) == 0 {
		return nil, nil, -1, fmt.Errorf("parity: no L<layer>.f32/.bf16 residual files in %s", dir)
	}

	// Default V4.1 Step C schedule: if layers 21..38 are all present, bisect 21..38 with fallback 39.
	has21To38 := true
	for l := 21; l <= 38; l++ {
		if _, ok := out[l]; !ok {
			has21To38 = false
			break
		}
	}
	if has21To38 {
		bisect := make([]int, 0, 18)
		for l := 21; l <= 38; l++ {
			bisect = append(bisect, l)
		}
		fallback := -1
		if _, ok := out[39]; ok {
			fallback = 39
		}
		return out, bisect, fallback, nil
	}

	bisect := make([]int, 0, len(out))
	for l := range out {
		bisect = append(bisect, l)
	}
	slices.Sort(bisect)
	return out, bisect, -1, nil
}
