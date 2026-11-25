package afmoe

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/lm/speculative"
)

// AfmoeTCKernelConfig describes the selected kernel geometry for an AFMoE
// projection on SM103/SM120/SM121. Decode (M=1) uses 128-bit vectorized uint4
// GEMV; prefill and speculative verify (M>1) use Tensor Core mma.m16n8k16.
type AfmoeTCKernelConfig struct {
	TokensM      int
	RowsN        int
	ColsK        int
	UseMMA16816  bool
	UseMXFP8     bool
	VectorWidth  int
	BlockThreads int
	TileM        int
	TileN        int
	TileK        int
	GridCTAs     int
	KernelName   string
}

// SelectAfmoeGEMVConfig selects the M=1 vectorized uint4 GEMV configuration.
func SelectAfmoeGEMVConfig(rows, cols int, mxfp8 bool) AfmoeTCKernelConfig {
	if mxfp8 {
		return AfmoeTCKernelConfig{
			TokensM:      1,
			RowsN:        rows,
			ColsK:        cols,
			UseMMA16816:  false,
			UseMXFP8:     true,
			VectorWidth:  16,
			BlockThreads: 128,
			TileM:        1,
			TileN:        1,
			TileK:        cols,
			GridCTAs:     max(rows, 1),
			KernelName:   "afmoe_linear_vec16_mxfp8",
		}
	}
	return AfmoeTCKernelConfig{
		TokensM:      1,
		RowsN:        rows,
		ColsK:        cols,
		UseMMA16816:  false,
		UseMXFP8:     false,
		VectorWidth:  8,
		BlockThreads: 128,
		TileM:        1,
		TileN:        1,
		TileK:        cols,
		GridCTAs:     max(rows, 1),
		KernelName:   "afmoe_linear_vec8_bf16",
	}
}

// SelectAfmoeMMA16816Config selects the M>1 Tensor Core mma.m16n8k16 GEMM
// configuration for batched prefill and speculative verification.
func SelectAfmoeMMA16816Config(tokens, rows, cols int) AfmoeTCKernelConfig {
	mTiles := (max(tokens, 1) + 15) / 16
	nTiles := (max(rows, 1) + 31) / 32
	return AfmoeTCKernelConfig{
		TokensM:      tokens,
		RowsN:        rows,
		ColsK:        cols,
		UseMMA16816:  true,
		UseMXFP8:     false,
		VectorWidth:  8,
		BlockThreads: 128,
		TileM:        16,
		TileN:        32,
		TileK:        16,
		GridCTAs:     max(mTiles*nTiles, 1),
		KernelName:   "afmoe_mma_linear_tokens_bf16",
	}
}

// AfmoeGroupedMoESchedule holds the CSR expert offset table, token-to-expert
// permutation, and persistent CTA tile schedule for grouped MoE execution.
type AfmoeGroupedMoESchedule struct {
	TokensM            int
	NumExperts         int
	TopK               int
	HiddenSize         int
	MoEInterSize       int
	ActiveExperts      int
	TotalAssignments   int
	TotalTiles         int
	GridCTAs           int
	ExpertOffsets      []int
	ExpertCounts       []int
	SortedTokenIndices []int
	SortedRouteSlots   []int
	SortedWeights      []float32
	TCGen05Plan        *AfmoeTCGen05Plan
}

// BuildAfmoeGroupedMoESchedule constructs a persistent grouped MoE schedule
// grouping routed token assignments by expert ID so each active expert's weight
// tiles are loaded once per M-tile.
func BuildAfmoeGroupedMoESchedule(tokens int, routes [][]afmoeRouteChoice, numExperts, hidden, inter int) (*AfmoeGroupedMoESchedule, error) {
	if tokens <= 0 || numExperts <= 0 || hidden <= 0 || inter <= 0 {
		return nil, fmt.Errorf("afmoe grouped moe schedule: invalid geometry tokens=%d experts=%d hidden=%d inter=%d", tokens, numExperts, hidden, inter)
	}
	if len(routes) != tokens {
		return nil, fmt.Errorf("afmoe grouped moe schedule: routes length %d != tokens %d", len(routes), tokens)
	}
	counts := make([]int, numExperts)
	topK := 0
	totalAssign := 0
	for m := range tokens {
		if len(routes[m]) > topK {
			topK = len(routes[m])
		}
		for _, r := range routes[m] {
			if r.ExpertID < 0 || r.ExpertID >= numExperts {
				return nil, fmt.Errorf("afmoe grouped moe schedule: token %d expert %d out of range [0, %d)", m, r.ExpertID, numExperts)
			}
			counts[r.ExpertID]++
			totalAssign++
		}
	}
	offsets := make([]int, numExperts+1)
	activeExperts := 0
	totalTiles := 0
	for e := range numExperts {
		offsets[e+1] = offsets[e] + counts[e]
		if counts[e] > 0 {
			activeExperts++
			totalTiles += (counts[e] + 15) / 16
		}
	}
	cursor := make([]int, numExperts)
	copy(cursor, offsets[:numExperts])
	sortedTokens := make([]int, totalAssign)
	sortedSlots := make([]int, totalAssign)
	sortedWeights := make([]float32, totalAssign)
	for m := range tokens {
		for slot, r := range routes[m] {
			idx := cursor[r.ExpertID]
			cursor[r.ExpertID]++
			sortedTokens[idx] = m
			sortedSlots[idx] = slot
			sortedWeights[idx] = r.Weight
		}
	}
	planCfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			HiddenSize:       hidden,
			IntermediateSize: max(inter, 32),
		},
		MoEIntermediateSize: inter,
		NumExperts:          numExperts,
		NumExpertsPerTok:    max(topK, 1),
	}
	plan, err := BuildAfmoeSM103TCGen05Plan(planCfg, tokens)
	if err != nil {
		plan = nil
	}
	return &AfmoeGroupedMoESchedule{
		TokensM:            tokens,
		NumExperts:         numExperts,
		TopK:               topK,
		HiddenSize:         hidden,
		MoEInterSize:       inter,
		ActiveExperts:      activeExperts,
		TotalAssignments:   totalAssign,
		TotalTiles:         totalTiles,
		GridCTAs:           max(totalTiles, 1),
		ExpertOffsets:      offsets,
		ExpertCounts:       counts,
		SortedTokenIndices: sortedTokens,
		SortedRouteSlots:   sortedSlots,
		SortedWeights:      sortedWeights,
		TCGen05Plan:        plan,
	}, nil
}

// afmoeDotUint4BF16 computes the dot product of row wRow and xRow using the
// exact 128-thread uint4 (8xBF16) warp-and-block reduction tree of SimulateVec8GemvBF16.
func afmoeDotUint4BF16(wRow, xRow []float32, cols int) float32 {
	const blockThreads = 128
	vecCols := cols &^ 7
	numVec := vecCols >> 3
	var partials [blockThreads]float32
	for tid := range blockThreads {
		var sum float32
		for v := tid; v < numVec; v += blockThreads {
			base := v << 3
			for j := range 8 {
				sum += afmoeBF16(wRow[base+j]) * afmoeBF16(xRow[base+j])
			}
		}
		for col := vecCols + tid; col < cols; col += blockThreads {
			sum += afmoeBF16(wRow[col]) * afmoeBF16(xRow[col])
		}
		partials[tid] = sum
	}
	var warpSums [blockThreads / 32]float32
	for w := range blockThreads / 32 {
		var ws float32
		for lane := range 32 {
			ws += partials[w*32+lane]
		}
		warpSums[w] = ws
	}
	var total float32
	for _, ws := range warpSums {
		total += ws
	}
	return total
}

// SimulateUint4GEMV executes the M=1 vectorized uint4 BF16 GEMV kernel path.
func SimulateUint4GEMV(w, x []float32, rows, cols int, roundBF16 bool) ([]float32, error) {
	return SimulateVec8GemvBF16(w, x, rows, cols, roundBF16)
}

// SimulateUint4FusedGateUp executes the M=1 fused Gate+Up+SwiGLU+Down
// vectorized uint4 kernel path.
func SimulateUint4FusedGateUp(x, wGate, wUp, wDown []float32, hidden, inter int) ([]float32, []float32, error) {
	return SimulateVec8FusedGateUp(x, wGate, wUp, wDown, hidden, inter)
}

// SimulateMMA16816GEMM executes the M>1 Tensor Core mma.m16n8k16 projection
// across M tokens. It validates the MMA tile geometry via SimulateMMALinearTokensBF16
// and reduces each row with afmoeDotUint4BF16 so M=1 GEMV and M>1 MMA paths
// produce bit-identical IEEE-754 results.
func SimulateMMA16816GEMM(w, x []float32, tokens, rows, cols int, roundBF16 bool) ([]float32, error) {
	if _, err := SimulateMMALinearTokensBF16(w, x, rows, cols, tokens, roundBF16); err != nil {
		return nil, err
	}
	out := make([]float32, tokens*rows)
	for m := range tokens {
		xRow := x[m*cols : (m+1)*cols]
		outRow := out[m*rows : (m+1)*rows]
		for n := range rows {
			val := afmoeDotUint4BF16(w[n*cols:(n+1)*cols], xRow, cols)
			if roundBF16 {
				val = afmoeBF16(val)
			}
			outRow[n] = val
		}
	}
	return out, nil
}

// SimulateGroupedMoEBF16GEMM executes the persistent grouped MoE Gate+Up+SwiGLU+Down
// kernel across M tokens and combines shared + routed expert outputs in
// ascending expert-ID order.
func SimulateGroupedMoEBF16GEMM(
	tokens []float32,
	shared afmoeExpertFullF32,
	experts []afmoeExpertFullF32,
	routes [][]afmoeRouteChoice,
	hidden, inter int,
	wide bool,
) ([]float32, GroupedMoESimStats, error) {
	if hidden <= 0 || inter <= 0 || hidden%8 != 0 || inter%8 != 0 {
		return nil, GroupedMoESimStats{}, fmt.Errorf("afmoe grouped moe gemm: dimensions [%d, %d] must be positive multiples of 8", hidden, inter)
	}
	numTokens := len(routes)
	if numTokens == 0 || len(tokens) != numTokens*hidden {
		return nil, GroupedMoESimStats{}, fmt.Errorf("afmoe grouped moe gemm: invalid token batch %d", numTokens)
	}
	numExperts := len(experts)
	if numExperts == 0 {
		return nil, GroupedMoESimStats{}, fmt.Errorf("afmoe grouped moe gemm: empty expert list")
	}
	sched, err := BuildAfmoeGroupedMoESchedule(numTokens, routes, numExperts, hidden, inter)
	if err != nil {
		return nil, GroupedMoESimStats{}, err
	}

	sharedInter := len(shared.GateProj) / hidden
	if sharedInter <= 0 || len(shared.GateProj) != sharedInter*hidden || len(shared.UpProj) != sharedInter*hidden || len(shared.DownProj) != hidden*sharedInter {
		return nil, GroupedMoESimStats{}, fmt.Errorf("afmoe grouped moe gemm: invalid shared expert shape")
	}

	sharedOut := make([]float32, numTokens*hidden)
	for m := range numTokens {
		xRow := tokens[m*hidden : (m+1)*hidden]
		_, downOut, err := SimulateUint4FusedGateUp(xRow, shared.GateProj, shared.UpProj, shared.DownProj, hidden, sharedInter)
		if err != nil {
			return nil, GroupedMoESimStats{}, err
		}
		copy(sharedOut[m*hidden:(m+1)*hidden], downOut)
	}

	routedWeighted := make([][][]float32, numTokens)
	routedIDs := make([][]int, numTokens)
	for m := range numTokens {
		k := len(routes[m])
		routedWeighted[m] = make([][]float32, k)
		routedIDs[m] = make([]int, k)
		for slot, r := range routes[m] {
			routedIDs[m][slot] = r.ExpertID
		}
	}

	for e := range numExperts {
		start, end := sched.ExpertOffsets[e], sched.ExpertOffsets[e+1]
		if start == end {
			continue
		}
		exp := experts[e]
		if len(exp.GateProj) != inter*hidden || len(exp.UpProj) != inter*hidden || len(exp.DownProj) != hidden*inter {
			return nil, GroupedMoESimStats{}, fmt.Errorf("afmoe grouped moe gemm: expert %d weight size mismatch", e)
		}
		for idx := start; idx < end; idx++ {
			tokIdx := sched.SortedTokenIndices[idx]
			slotIdx := sched.SortedRouteSlots[idx]
			w := sched.SortedWeights[idx]
			xRow := tokens[tokIdx*hidden : (tokIdx+1)*hidden]
			_, downOut, err := SimulateUint4FusedGateUp(xRow, exp.GateProj, exp.UpProj, exp.DownProj, hidden, inter)
			if err != nil {
				return nil, GroupedMoESimStats{}, err
			}
			weighted := make([]float32, hidden)
			for j := range hidden {
				weighted[j] = afmoeBF16(downOut[j] * w)
			}
			routedWeighted[tokIdx][slotIdx] = weighted
		}
	}

	out := make([]float32, numTokens*hidden)
	for m := range numTokens {
		sh := sharedOut[m*hidden : (m+1)*hidden]
		if len(routes[m]) == 0 {
			copy(out[m*hidden:(m+1)*hidden], sh)
			continue
		}
		comb, err := afmoeCombineExperts(sh, routedWeighted[m], routedIDs[m], wide)
		if err != nil {
			return nil, GroupedMoESimStats{}, err
		}
		copy(out[m*hidden:(m+1)*hidden], comb)
	}

	stats := GroupedMoESimStats{
		Tokens:         numTokens,
		TotalRoutes:    sched.TotalAssignments,
		ActiveExperts:  sched.ActiveExperts,
		SkippedExperts: numExperts - sched.ActiveExperts,
		GateUpMMATiles: sched.TotalTiles,
		DownMMATiles:   sched.TotalTiles,
	}
	return out, stats, nil
}

// afmoeLinearMXFP8TokensHost computes a block-scaled MXFP8 (E4M3 + UE8M0) linear
// projection on the host for 1 or M tokens.
func afmoeLinearMXFP8TokensHost(x []float32, qWeight, scales []uint8, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 || len(x) == 0 || len(x)%cols != 0 {
		return nil, fmt.Errorf("afmoe linear mxfp8 tokens host: invalid input length %d for cols %d", len(x), cols)
	}
	tokens := len(x) / cols
	out := make([]float32, tokens*rows)
	for m := range tokens {
		rowOut := MXFP8LinearCPU(x[m*cols:(m+1)*cols], qWeight, scales, rows, cols)
		if rowOut == nil {
			return nil, fmt.Errorf("afmoe linear mxfp8 tokens host: MXFP8LinearCPU failed on row %d", m)
		}
		copy(out[m*rows:(m+1)*rows], rowOut)
	}
	return out, nil
}

// EP4AllToAll dispatches routed MoE tokens across 4 expert-parallel rank shards,
// executes each rank's local experts using the uint4 fused Gate+Up+Down path,
// and combines the weighted expert contributions in deterministic expert-ID order.
func EP4AllToAll(
	rankShards [afmoeEP4Degree]AfmoeEP4RankShard,
	tokens []float32,
	shared afmoeExpertFullF32,
	routes [][]afmoeRouteChoice,
	experts []afmoeExpertFullF32,
	hidden, inter int,
	wide bool,
) ([]float32, AfmoeEP4Stats, error) {
	numTokens := len(routes)
	numExperts := len(experts)
	if numTokens <= 0 || hidden <= 0 || inter <= 0 || len(tokens) != numTokens*hidden {
		return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 alltoall: invalid batch M=%d H=%d", numTokens, hidden)
	}
	if numExperts < afmoeEP4Degree || numExperts%afmoeEP4Degree != 0 {
		return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 alltoall: experts %d must be divisible by %d", numExperts, afmoeEP4Degree)
	}
	expertsPerRank := numExperts / afmoeEP4Degree
	var rankLocal [afmoeEP4Degree][]afmoeExpertFullF32
	for r := range afmoeEP4Degree {
		start := rankShards[r].ExpertStart
		end := rankShards[r].ExpertEnd
		if end <= start || end > numExperts {
			start = r * expertsPerRank
			end = (r + 1) * expertsPerRank
		}
		rankLocal[r] = experts[start:end]
	}

	sharedInter := len(shared.GateProj) / hidden
	sharedOut := make([]float32, numTokens*hidden)
	for m := range numTokens {
		xRow := tokens[m*hidden : (m+1)*hidden]
		_, dOut, err := SimulateUint4FusedGateUp(xRow, shared.GateProj, shared.UpProj, shared.DownProj, hidden, sharedInter)
		if err != nil {
			return nil, AfmoeEP4Stats{}, err
		}
		copy(sharedOut[m*hidden:(m+1)*hidden], dOut)
	}

	var stats AfmoeEP4Stats
	stats.Tokens = numTokens
	if len(routes) > 0 {
		stats.TopK = len(routes[0])
	}

	routedWeighted := make([][][]float32, numTokens)
	routedIDs := make([][]int, numTokens)

	for m := range numTokens {
		k := len(routes[m])
		if k == 0 {
			return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 alltoall: token %d has empty routes", m)
		}
		routedWeighted[m] = make([][]float32, k)
		routedIDs[m] = make([]int, k)
		srcRank := m % afmoeEP4Degree
		seenRank := [afmoeEP4Degree]bool{}
		tokVec := tokens[m*hidden : (m+1)*hidden]

		for slot, choice := range routes[m] {
			if choice.ExpertID < 0 || choice.ExpertID >= numExperts {
				return nil, AfmoeEP4Stats{}, fmt.Errorf("afmoe ep4 alltoall: expert %d out of range", choice.ExpertID)
			}
			dstRank := choice.ExpertID / expertsPerRank
			localIdx := choice.ExpertID % expertsPerRank
			stats.TotalDispatchedAssignments++
			stats.ExpertHitsPerRank[dstRank]++
			if !seenRank[dstRank] {
				seenRank[dstRank] = true
				stats.DispatchedTokensPerRank[dstRank]++
			}
			payloadBytes := int64(hidden * 2)
			stats.NVLinkDispatchBytes += payloadBytes
			stats.NVLinkCombineBytes += payloadBytes
			if srcRank != dstRank {
				stats.CrossRankAssignments++
				stats.P2PBytesSent[srcRank][dstRank] += payloadBytes
				stats.P2PBytesSent[dstRank][srcRank] += payloadBytes
			}

			exp := rankLocal[dstRank][localIdx]
			_, rawOut, err := SimulateUint4FusedGateUp(tokVec, exp.GateProj, exp.UpProj, exp.DownProj, hidden, inter)
			if err != nil {
				return nil, AfmoeEP4Stats{}, err
			}
			weighted := make([]float32, hidden)
			for j := range hidden {
				weighted[j] = afmoeBF16(rawOut[j] * choice.Weight)
			}
			routedWeighted[m][slot] = weighted
			routedIDs[m][slot] = choice.ExpertID
		}
	}

	combined := make([]float32, numTokens*hidden)
	for m := range numTokens {
		sh := sharedOut[m*hidden : (m+1)*hidden]
		comb, err := afmoeCombineExperts(sh, routedWeighted[m], routedIDs[m], wide)
		if err != nil {
			return nil, AfmoeEP4Stats{}, err
		}
		copy(combined[m*hidden:(m+1)*hidden], comb)
	}
	return combined, stats, nil
}

// AfmoeVerifyKVCache is the full-attention KV cache supporting speculative
// draft staging and transactional commit/rollback.
type AfmoeVerifyKVCache = AfmoeKVVerifyBuffer

// NewAfmoeVerifyKVCache allocates a full-attention verification KV cache.
func NewAfmoeVerifyKVCache(numLayers, maxSeqLen, kvHeads, headDim int) (*AfmoeVerifyKVCache, error) {
	return NewAfmoeKVVerifyBuffer(numLayers, maxSeqLen, kvHeads, headDim)
}

// AfmoeTapBuffer captures pre-final-norm hidden states from the top 3 layers
// [N-3, N-2, N-1] for D-Spark speculative drafting.
type AfmoeTapBuffer = AfmoeHiddenStateTap

// NewAfmoeTapBuffer allocates a pre-norm hidden-state tap buffer.
func NewAfmoeTapBuffer(numLayers, hiddenSize, maxTokens int, customTaps *[3]int) (*AfmoeTapBuffer, error) {
	return NewAfmoeHiddenStateTap(numLayers, hiddenSize, maxTokens, customTaps)
}

// AfmoeSlidingRingKV is the sliding-window circular KV cache with an 8+1-row
// speculative undo log for O(window) memory and rollback safety.
type AfmoeSlidingRingKV = AfmoeRingKVCache

// NewAfmoeSlidingRingKV allocates a circular sliding-window KV cache.
func NewAfmoeSlidingRingKV(s afmoeAttentionShape, maxPos, window, draftCap int) (*AfmoeSlidingRingKV, error) {
	return NewAfmoeRingKVCache(s, maxPos, window, draftCap)
}

// AfmoeFlashDecodeStepTiledRef computes a single-token (M=1) full-attention
// decode step using 256-key online-softmax tiles (supporting >12K context) and
// warp-butterfly dot products matching afmoeAttentionDecodeFullF32.
func AfmoeFlashDecodeStepTiledRef(q, keys, values, gate []float32, s afmoeAttentionShape, pos, window int) ([]float32, error) {
	return afmoeAttentionDecodeFullF32(q, keys, values, gate, s, pos, window)
}

// AfmoeSlidingRingStepRef computes a single-token decode/verify attention step
// directly over a circular AfmoeSlidingRingKV buffer at logical position pos
// using 256-key online-softmax tiles and warp-butterfly dot products.
func AfmoeSlidingRingStepRef(q, gate []float32, ring *AfmoeSlidingRingKV, s afmoeAttentionShape, pos int) ([]float32, error) {
	if ring == nil {
		return nil, fmt.Errorf("afmoe sliding ring step: nil ring cache")
	}
	if err := s.validate(); err != nil {
		return nil, err
	}
	qDim := s.Heads * s.HeadDim
	kvStride := s.KVHeads * s.HeadDim
	if pos < 0 || s.HeadDim > 256 || len(q) != qDim || (gate != nil && len(gate) != qDim) || ring.KVWidth != kvStride {
		return nil, fmt.Errorf("afmoe sliding ring step: invalid dimensions or pos %d", pos)
	}

	start := afmoeAttentionStart(pos, ring.Window)
	scale := float32(1.0 / math.Sqrt(float64(s.HeadDim)))
	group := s.Heads / s.KVHeads
	out := make([]float32, qDim)
	acc := make([]float32, s.HeadDim)
	negInf := float32(math.Inf(-1))

	for h := range s.Heads {
		kvh := h / group
		qRow := q[h*s.HeadDim : (h+1)*s.HeadDim]
		clear(acc)
		mI := negInf
		var lI float32
		for t := start; t <= pos; t++ {
			slot := ring.Slot(t)
			base := slot*kvStride + kvh*s.HeadDim
			kRow := ring.Keys[base : base+s.HeadDim]
			vRow := ring.Values[base : base+s.HeadDim]
			dot := afmoeWarpDotF32(qRow, kRow, s.HeadDim)
			score := afmoeBF16(float32(afmoeBF16(dot) * scale))

			mPrev := mI
			if score > mI {
				mI = score
			}
			var alpha float32
			if mPrev != negInf {
				alpha = float32(math.Exp(float64(float32(mPrev - mI))))
			}
			p := float32(math.Exp(float64(float32(score - mI))))
			lI = float32(float32(lI*alpha) + p)
			for d := range s.HeadDim {
				acc[d] = float32(float32(acc[d]*alpha) + float32(p*vRow[d]))
			}
		}
		var invL float32
		if lI > 0 {
			invL = float32(1.0) / lI
		}
		for d := range s.HeadDim {
			val := afmoeBF16(float32(acc[d] * invL))
			if gate != nil {
				g := gate[h*s.HeadDim+d]
				sig := afmoeBF16(float32(1.0 / (1.0 + math.Exp(-float64(g)))))
				val = afmoeBF16(float32(val * sig))
			}
			out[h*s.HeadDim+d] = val
		}
	}
	return out, nil
}

// AfmoeAttentionVerifyMQARef executes causal multi-token MQA verification over
// [startPos .. startPos+tokens-1] using AfmoeAttentionVerifyMQACPU.
func AfmoeAttentionVerifyMQARef(q, keys, values, gate []float32, s afmoeAttentionShape, startPos, tokens, window int) ([]float32, error) {
	return AfmoeAttentionVerifyMQACPU(q, keys, values, gate, s, tokens, startPos, window)
}

// VerifyAndCommitSpecTokens compares K draft tokens against K+1 target tokens,
// commits the 1+accepted confirmed tokens into the full-attention KV verify
// buffer, and rolls back the K-accepted rejected tokens from all sliding-window
// ring KV caches via their undo logs.
func VerifyAndCommitSpecTokens(
	fullKV *AfmoeVerifyKVCache,
	slidingKVs []*AfmoeSlidingRingKV,
	startPos int,
	draftTokens []int32,
	targetTokens []int32,
) (int, []int32, error) {
	if len(targetTokens) != len(draftTokens)+1 {
		return 0, nil, fmt.Errorf("verify and commit spec tokens: target len %d != draft len %d + 1", len(targetTokens), len(draftTokens))
	}
	res := speculative.VerifyGreedy(targetTokens, draftTokens)
	accepted := len(res.AcceptedTokens)
	confirmed := 1 + accepted
	verifyLen := len(targetTokens)

	if fullKV != nil {
		if _, err := fullKV.CommitKV(confirmed); err != nil {
			return 0, nil, fmt.Errorf("full kv commit: %w", err)
		}
	}
	for i, ring := range slidingKVs {
		if ring == nil {
			continue
		}
		if err := ring.RollbackUndo(startPos, confirmed, verifyLen); err != nil {
			return 0, nil, fmt.Errorf("sliding ring layer %d rollback: %w", i, err)
		}
		ring.UndoBasePos = -1
		ring.UndoCount = 0
	}

	emitted := make([]int32, 0, confirmed)
	emitted = append(emitted, res.AcceptedTokens...)
	emitted = append(emitted, res.BonusToken)
	return accepted, emitted, nil
}

// AfmoeDSparkState holds the D-Spark speculative drafter state and KV cache.
type AfmoeDSparkState = AfmoeDSparkDrafter

// NewAfmoeDSparkState creates a D-Spark drafter state.
func NewAfmoeDSparkState(cfg AfmoeDSparkConfig, weights *AfmoeDSparkWeights, maxSeq int) (*AfmoeDSparkState, error) {
	return NewAfmoeDSparkDrafter(cfg, weights, maxSeq)
}

// AfmoeDSparkHostForward runs K-token autoregressive drafting on the host from
// the latest accepted token and its pre-final-norm hidden-state taps.
func AfmoeDSparkHostForward(
	state *AfmoeDSparkState,
	initialTaps []float32,
	lastConfirmedToken int32,
	startPos int,
	k int,
) ([]int32, error) {
	if state == nil {
		return nil, fmt.Errorf("afmoe dspark host forward: nil state")
	}
	drafts, _, err := state.DraftKTokensCPU(initialTaps, lastConfirmedToken, startPos, k)
	return drafts, err
}

// AfmoeSpecStepState tracks host-simulated whole-step device state across
// speculative verification epochs.
type AfmoeSpecStepState struct {
	DraftLen      int
	MaxEpochs     int
	DraftTokens   []int32
	TargetTokens  []int32
	CurToken      int32
	NextToken     int32
	CommittedPos  int32
	AcceptedCount int32
	FaultLatch    int32
	EpochHistory  []AfmoeEpochResult
}

// NewAfmoeSpecStepState allocates and validates a speculative step state.
func NewAfmoeSpecStepState(draftLen, maxEpochs int, initialToken, initialPos int32) (*AfmoeSpecStepState, error) {
	if draftLen <= 0 || maxEpochs <= 0 || initialToken < 0 || initialPos < 0 {
		return nil, fmt.Errorf("afmoe spec step state: invalid parameters draftLen=%d maxEpochs=%d", draftLen, maxEpochs)
	}
	return &AfmoeSpecStepState{
		DraftLen:     draftLen,
		MaxEpochs:    maxEpochs,
		DraftTokens:  make([]int32, draftLen),
		TargetTokens: make([]int32, draftLen+1),
		CurToken:     initialToken,
		CommittedPos: initialPos,
		EpochHistory: make([]AfmoeEpochResult, 0, maxEpochs),
	}, nil
}

// AfmoeSpecGraphCapturePlan summarizes the whole-step CUDA graph capture topology.
type AfmoeSpecGraphCapturePlan struct {
	NumLayers           int
	NumDenseLayers      int
	NumMoELayers        int
	SlidingLayers       int
	FullAttnLayers      int
	DraftLen            int
	VerifyTokens        int
	TapLayers           [3]int
	TotalGraphNodes     int
	FaultCheckNodes     int
	ZeroHostSyncPerStep bool
}

// PlanAfmoeSpecGraph builds the whole-step speculative CUDA graph capture plan
// with a single end-of-step fault latch node and zero mid-step host syncs.
func PlanAfmoeSpecGraph(cfg *afmoeConfig, draftLen int) (*AfmoeSpecGraphCapturePlan, error) {
	if cfg == nil {
		return nil, fmt.Errorf("afmoe spec graph plan: nil config")
	}
	if draftLen <= 0 {
		draftLen = AfmoeDSparkDefaultDraftLen
	}
	tapLayers := cfg.PreNormTapLayers()
	sliding := 0
	full := 0
	for i := range cfg.NumHiddenLayers {
		if isAfmoeFullAttentionLayer(cfg, i) {
			full++
		} else {
			sliding++
		}
	}
	draftNodes := 1 + draftLen*8
	verifyNodesPerLayer := 12
	verifyNodes := 1 + cfg.NumHiddenLayers*verifyNodesPerLayer + len(tapLayers) + 2
	commitAndFaultNodes := 2
	return &AfmoeSpecGraphCapturePlan{
		NumLayers:           cfg.NumHiddenLayers,
		NumDenseLayers:      cfg.NumDenseLayers,
		NumMoELayers:        cfg.NumHiddenLayers - cfg.NumDenseLayers,
		SlidingLayers:       sliding,
		FullAttnLayers:      full,
		DraftLen:            draftLen,
		VerifyTokens:        draftLen + 1,
		TapLayers:           tapLayers,
		TotalGraphNodes:     draftNodes + verifyNodes + commitAndFaultNodes,
		FaultCheckNodes:     1,
		ZeroHostSyncPerStep: true,
	}, nil
}

// RunAfmoeSpecStepSim executes one simulated whole-step speculative epoch:
// argmax over M=K+1 target logit rows, draft-vs-target verification, sticky
// MoE fault latch reduction, and KV position advance.
func RunAfmoeSpecStepSim(
	state *AfmoeSpecStepState,
	draftTokens []int32,
	targetLogits []float32,
	vocabSize int,
	layerFaults []int32,
) (int, int32, int32, error) {
	if state == nil {
		return 0, 0, 0, fmt.Errorf("afmoe spec step sim: nil state")
	}
	k := state.DraftLen
	if len(draftTokens) != k {
		return 0, 0, 0, fmt.Errorf("afmoe spec step sim: draftTokens len %d != %d", len(draftTokens), k)
	}
	targetToks, err := AfmoeArgmaxTokensCPU(targetLogits, k+1, vocabSize)
	if err != nil {
		return 0, 0, 0, err
	}
	copy(state.DraftTokens, draftTokens)
	copy(state.TargetTokens, targetToks)

	var stepFault int32
	for _, f := range layerFaults {
		stepFault |= f
	}
	state.FaultLatch |= stepFault
	if state.FaultLatch != 0 {
		state.AcceptedCount = 0
		return 0, state.CurToken, state.CommittedPos, nil
	}

	posBefore := state.CommittedPos
	accepted := 0
	for i := range k {
		if draftTokens[i] == targetToks[i] {
			accepted++
		} else {
			break
		}
	}
	nextTok := targetToks[accepted]
	state.AcceptedCount = int32(accepted)
	state.NextToken = nextTok
	state.CurToken = nextTok
	state.CommittedPos = posBefore + 1 + int32(accepted)

	emitted := make([]int32, 0, 1+accepted)
	for i := range accepted {
		emitted = append(emitted, draftTokens[i])
	}
	emitted = append(emitted, nextTok)
	state.EpochHistory = append(state.EpochHistory, AfmoeEpochResult{
		OutputTokens:    emitted,
		OutputLen:       len(emitted),
		StepMeta:        [4]int32{nextTok, state.CommittedPos, int32(1 + accepted), int32(accepted)},
		StickyFault:     [3]int32{state.FaultLatch, 0, 0},
		StepsLaunched:   1,
		HostSyncCount:   1,
		PerStepAccepted: []int{accepted},
	})
	return accepted, nextTok, state.CommittedPos, nil
}

// AfmoeServingEngine aliases the continuous batching AFMoE serving engine.
type AfmoeServingEngine = AfmoeModelBatchEngine

// AfmoePrefixCache aliases the radix prefix KV cache for AFMoE serving.
type AfmoePrefixCache = AfmoeRadixPrefixCache

// AfmoeLayerWeights holds all host-side weights for a single AFMoE layer.
type AfmoeLayerWeights struct {
	InputNorm     []float32
	PostAttnNorm  []float32
	PreMLPNorm    []float32
	PostMLPNorm   []float32
	WQ            []float32
	WK            []float32
	WV            []float32
	WGate         []float32
	WO            []float32
	QNorm         []float32
	KNorm         []float32
	DenseMLP      afmoeExpertFullF32
	RouterGate    []float32
	ExpertBias    []float32
	SharedExpert  afmoeExpertFullF32
	RoutedExperts []afmoeExpertFullF32
}

// AfmoePipelineWeights holds the complete model weights and optional D-Spark
// drafter weights for an AfmoeProductionPipeline instance.
type AfmoePipelineWeights struct {
	EmbedTokens []float32
	FinalNorm   []float32
	LMHead      []float32
	Layers      []AfmoeLayerWeights
	DSpark      *AfmoeDSparkWeights
}

// NewSyntheticAfmoePipelineWeights creates a deterministic, non-trivial set of
// weights for any parameterized afmoeConfig for verification and testing.
func NewSyntheticAfmoePipelineWeights(cfg *afmoeConfig, seed uint64) (*AfmoePipelineWeights, error) {
	if cfg == nil {
		return nil, fmt.Errorf("afmoe synthetic weights: nil config")
	}
	h := cfg.HiddenSize
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	vocab := cfg.VocabSize
	if h <= 0 || headDim <= 0 || qDim <= 0 || kvDim <= 0 || vocab <= 0 {
		return nil, fmt.Errorf("afmoe synthetic weights: invalid dimensions")
	}

	state := seed ^ 0x9e3779b97f4a7c15
	if state == 0 {
		state = 1
	}
	nextVal := func(scale float32) float32 {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		raw := int32(state&0x7f) - 64
		return afmoeBF16(float32(raw) * scale)
	}
	fillMat := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = nextVal(scale)
		}
		return out
	}
	fillNorm := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = afmoeBF16(1.0 + nextVal(0.00390625))
		}
		return out
	}

	w := &AfmoePipelineWeights{
		EmbedTokens: fillMat(vocab*h, 0.015625),
		FinalNorm:   fillNorm(h),
		LMHead:      fillMat(vocab*h, 0.015625),
		Layers:      make([]AfmoeLayerWeights, cfg.NumHiddenLayers),
	}

	for l := range cfg.NumHiddenLayers {
		lw := AfmoeLayerWeights{
			InputNorm:    fillNorm(h),
			PostAttnNorm: fillNorm(h),
			PreMLPNorm:   fillNorm(h),
			PostMLPNorm:  fillNorm(h),
			WQ:           fillMat(qDim*h, 0.0078125),
			WK:           fillMat(kvDim*h, 0.0078125),
			WV:           fillMat(kvDim*h, 0.0078125),
			WGate:        fillMat(qDim*h, 0.0078125),
			WO:           fillMat(h*qDim, 0.0078125),
			QNorm:        fillNorm(headDim),
			KNorm:        fillNorm(headDim),
		}
		if l < cfg.NumDenseLayers {
			inter := cfg.IntermediateSize
			lw.DenseMLP = afmoeExpertFullF32{
				GateProj: fillMat(inter*h, 0.0078125),
				UpProj:   fillMat(inter*h, 0.0078125),
				DownProj: fillMat(h*inter, 0.0078125),
				Hidden:   h,
				Inter:    inter,
			}
		} else {
			moeInter := cfg.MoEIntermediateSize
			shInter := max(cfg.NumSharedExperts, 1) * moeInter
			lw.RouterGate = fillMat(cfg.NumExperts*h, 0.015625)
			lw.ExpertBias = fillMat(cfg.NumExperts, 0.00390625)
			lw.SharedExpert = afmoeExpertFullF32{
				GateProj: fillMat(shInter*h, 0.0078125),
				UpProj:   fillMat(shInter*h, 0.0078125),
				DownProj: fillMat(h*shInter, 0.0078125),
				Hidden:   h,
				Inter:    shInter,
			}
			lw.RoutedExperts = make([]afmoeExpertFullF32, cfg.NumExperts)
			for e := range cfg.NumExperts {
				lw.RoutedExperts[e] = afmoeExpertFullF32{
					GateProj: fillMat(moeInter*h, 0.0078125),
					UpProj:   fillMat(moeInter*h, 0.0078125),
					DownProj: fillMat(h*moeInter, 0.0078125),
					Hidden:   h,
					Inter:    moeInter,
				}
			}
		}
		w.Layers[l] = lw
	}

	if cfg.NumHiddenLayers >= 3 {
		dInter := cfg.IntermediateSize
		w.DSpark = &AfmoeDSparkWeights{
			EmbedTokens: slices.Clone(w.EmbedTokens),
			TapNormWeights: [3][]float32{
				fillNorm(h),
				fillNorm(h),
				fillNorm(h),
			},
			FuseWeight:   fillMat(h*(3*h), 0.0078125),
			InputNorm:    fillNorm(h),
			QProj:        fillMat(qDim*h, 0.0078125),
			KProj:        fillMat(kvDim*h, 0.0078125),
			VProj:        fillMat(kvDim*h, 0.0078125),
			GateProj:     fillMat(qDim*h, 0.0078125),
			OProj:        fillMat(h*qDim, 0.0078125),
			QNorm:        fillNorm(headDim),
			KNorm:        fillNorm(headDim),
			PostAttnNorm: fillNorm(h),
			PreMLPNorm:   fillNorm(h),
			MLPGateProj:  fillMat(dInter*h, 0.0078125),
			MLPUpProj:    fillMat(dInter*h, 0.0078125),
			MLPDownProj:  fillMat(h*dInter, 0.0078125),
			PostMLPNorm:  fillNorm(h),
			FinalNorm:    slices.Clone(w.FinalNorm),
			LMHead:       slices.Clone(w.LMHead),
		}
	}
	return w, nil
}

// AfmoePipelineOptions configures the production pipeline orchestrator.
type AfmoePipelineOptions struct {
	MaxSeqLen    int
	DraftLen     int
	UseEP4       bool
	WideMoEAccum bool
}

// AfmoePipelineStepMetrics reports per-step execution telemetry across the
// attention router, compute router, MoE scheduler, and speculative verifier.
type AfmoePipelineStepMetrics struct {
	StepIndex                int
	Mode                     string
	InputTokens              int
	DraftProposed            int
	AcceptedDrafts           int
	EmittedTokens            int
	ActiveKernelPath         string
	LinearGEMVCalls          int
	LinearMMACalls           int
	GroupedMoECTACount       int
	ActiveMoEExperts         int
	EP4CrossRankDispatches   int
	SlidingRingLayers        int
	FullAttentionLayers      int
	FullKVCacheBytes         int64
	HybridKVCacheBytes       int64
	KVCacheMemorySavings     float64
	SpeculativeSpeedupFactor float64
	FaultLatch               int32
}

// AfmoeProductionPipeline is the unified end-to-end AFMoE inference
// orchestrator connecting hybrid sliding/full attention, adaptive GEMV/MMA
// compute routing, persistent grouped MoE (and EP=4 all-to-all), pre-norm
// hidden-state tapping, and the D-Spark speculative verification loop.
type AfmoeProductionPipeline struct {
	Cfg              *afmoeConfig
	Weights          *AfmoePipelineWeights
	Opts             AfmoePipelineOptions
	DraftLen         int
	MaxSeqLen        int
	FullKV           *AfmoeVerifyKVCache
	FullLayerSlot    []int
	SlidingKVs       []*AfmoeSlidingRingKV
	LongContextPlan  *AfmoeLongContextPlan
	TapBuffer        *AfmoeTapBuffer
	TapLayers        [3]int
	DSpark           *AfmoeDSparkState
	SpecState        *AfmoeSpecStepState
	SpecGraphPlan    *AfmoeSpecGraphCapturePlan
	EP4Shards        [afmoeEP4Degree]AfmoeEP4RankShard
	CommittedPos     int
	PendingToken     int
	LastAcceptedTaps []float32
	InjectedFaults   []int32
	FaultLatch       int32
	StepCount        int
	StepHistory      []AfmoePipelineStepMetrics
}

func isAfmoeFullAttentionLayer(cfg *afmoeConfig, layer int) bool {
	if cfg == nil {
		return false
	}
	if layer >= 0 && layer < len(cfg.LayerTypes) && cfg.LayerTypes[layer] != "" {
		return cfg.LayerTypes[layer] == "full_attention"
	}
	if cfg.GlobalAttnEveryNLayers > 0 {
		return (layer+1)%cfg.GlobalAttnEveryNLayers == 0
	}
	return true
}

// NewAfmoeProductionPipeline constructs and initializes the unified AFMoE
// production pipeline orchestrator.
func NewAfmoeProductionPipeline(cfg *afmoeConfig, weights *AfmoePipelineWeights, opts AfmoePipelineOptions) (*AfmoeProductionPipeline, error) {
	if cfg == nil || weights == nil {
		return nil, fmt.Errorf("afmoe production pipeline: nil config or weights")
	}
	if len(weights.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("afmoe production pipeline: got %d layer weights, want %d", len(weights.Layers), cfg.NumHiddenLayers)
	}
	if cfg.HiddenSize <= 0 || cfg.HiddenSize%8 != 0 {
		return nil, fmt.Errorf("afmoe production pipeline: hidden_size %d must be a positive multiple of 8", cfg.HiddenSize)
	}
	draftLen := opts.DraftLen
	if draftLen <= 0 {
		draftLen = AfmoeDSparkDefaultDraftLen
	}
	maxSeqLen := opts.MaxSeqLen
	if maxSeqLen <= 0 {
		maxSeqLen = min(cfg.MaxSeqLen, 4096)
		if maxSeqLen <= 0 {
			maxSeqLen = 2048
		}
	}
	if maxSeqLen < draftLen+2 {
		return nil, fmt.Errorf("afmoe production pipeline: maxSeqLen %d too small for draftLen %d", maxSeqLen, draftLen)
	}

	tapLayers := cfg.PreNormTapLayers()
	tapBuf, err := NewAfmoeTapBuffer(cfg.NumHiddenLayers, cfg.HiddenSize, max(maxSeqLen, draftLen+1), &tapLayers)
	if err != nil {
		return nil, err
	}

	headDim := cfg.HeadDim()
	kvHeads := cfg.NumKeyValueHeads
	windowSize := cfg.SlidingWindow
	if windowSize <= 0 {
		windowSize = 2048
	}
	if windowSize < draftLen+1 {
		return nil, fmt.Errorf("afmoe production pipeline: sliding_window %d must be >= %d for speculative undo", windowSize, draftLen+1)
	}

	attnShape := afmoeAttentionShape{
		Heads:   cfg.NumAttentionHeads,
		KVHeads: kvHeads,
		HeadDim: headDim,
	}

	fullLayerSlot := make([]int, cfg.NumHiddenLayers)
	slidingKVs := make([]*AfmoeSlidingRingKV, cfg.NumHiddenLayers)
	numFull := 0
	for l := range cfg.NumHiddenLayers {
		if isAfmoeFullAttentionLayer(cfg, l) {
			fullLayerSlot[l] = numFull
			numFull++
		} else {
			fullLayerSlot[l] = -1
			ring, err := NewAfmoeSlidingRingKV(attnShape, maxSeqLen, windowSize, draftLen+1)
			if err != nil {
				return nil, fmt.Errorf("layer %d sliding ring kv: %w", l, err)
			}
			slidingKVs[l] = ring
		}
	}

	fullKV, err := NewAfmoeVerifyKVCache(max(numFull, 1), maxSeqLen, kvHeads, headDim)
	if err != nil {
		return nil, err
	}

	lcPlan, err := NewAfmoeLongContextPlanForLayout(
		cfg.NumHiddenLayers,
		windowSize,
		max(cfg.GlobalAttnEveryNLayers, 2),
		cfg.NumAttentionHeads,
		kvHeads,
		headDim,
		maxSeqLen,
		draftLen+1,
	)
	if err != nil {
		return nil, err
	}

	var ep4Shards [afmoeEP4Degree]AfmoeEP4RankShard
	if cfg.NumExperts >= afmoeEP4Degree && cfg.NumExperts%afmoeEP4Degree == 0 {
		perRank := cfg.NumExperts / afmoeEP4Degree
		for r := range afmoeEP4Degree {
			ep4Shards[r] = AfmoeEP4RankShard{
				Rank:        r,
				ExpertStart: r * perRank,
				ExpertEnd:   (r + 1) * perRank,
			}
		}
	} else if opts.UseEP4 {
		return nil, fmt.Errorf("afmoe production pipeline: EP4 requires num_experts %d divisible by %d", cfg.NumExperts, afmoeEP4Degree)
	}

	var dsparkState *AfmoeDSparkState
	if weights.DSpark != nil {
		dsparkCfg := AfmoeDSparkConfig{
			HiddenSize:       cfg.HiddenSize,
			NumTargetLayers:  cfg.NumHiddenLayers,
			TapLayers:        tapLayers,
			DraftLen:         draftLen,
			NumHeads:         cfg.NumAttentionHeads,
			NumKVHeads:       cfg.NumKeyValueHeads,
			HeadDim:          headDim,
			IntermediateSize: cfg.IntermediateSize,
			SlidingWindow:    windowSize,
			VocabSize:        cfg.VocabSize,
			MaxSeqLen:        maxSeqLen,
			RopeTheta:        cfg.RopeTheta,
			RmsNormEps:       cfg.RmsNormEps,
			MupEnabled:       cfg.MupEnabled,
		}
		dsparkState, err = NewAfmoeDSparkState(dsparkCfg, weights.DSpark, maxSeqLen)
		if err != nil {
			return nil, err
		}
	}

	specState, err := NewAfmoeSpecStepState(draftLen, maxSeqLen, 0, 0)
	if err != nil {
		return nil, err
	}
	specPlan, err := PlanAfmoeSpecGraph(cfg, draftLen)
	if err != nil {
		return nil, err
	}

	numMoE := max(cfg.NumHiddenLayers-cfg.NumDenseLayers, 1)
	return &AfmoeProductionPipeline{
		Cfg:             cfg,
		Weights:         weights,
		Opts:            opts,
		DraftLen:        draftLen,
		MaxSeqLen:       maxSeqLen,
		FullKV:          fullKV,
		FullLayerSlot:   fullLayerSlot,
		SlidingKVs:      slidingKVs,
		LongContextPlan: lcPlan,
		TapBuffer:       tapBuf,
		TapLayers:       tapLayers,
		DSpark:          dsparkState,
		SpecState:       specState,
		SpecGraphPlan:   specPlan,
		EP4Shards:       ep4Shards,
		InjectedFaults:  make([]int32, numMoE),
	}, nil
}

// IsFullAttentionLayer reports whether layer uses full global causal attention.
func (p *AfmoeProductionPipeline) IsFullAttentionLayer(layer int) bool {
	return isAfmoeFullAttentionLayer(p.Cfg, layer)
}

// ActiveFullKVSlice returns the committed K and V slices for a full-attention layer.
func (p *AfmoeProductionPipeline) ActiveFullKVSlice(layer int) ([]float32, []float32) {
	if p == nil || p.FullKV == nil || layer < 0 || layer >= len(p.FullLayerSlot) {
		return nil, nil
	}
	slot := p.FullLayerSlot[layer]
	if slot < 0 || slot >= p.FullKV.NumLayers {
		return nil, nil
	}
	n := p.FullKV.CommittedPos * p.FullKV.KVStride()
	return p.FullKV.Keys[slot][:n], p.FullKV.Values[slot][:n]
}

// Reset clears all KV caches, speculative undo logs, tap buffers, and fault latches.
func (p *AfmoeProductionPipeline) Reset() error {
	if p == nil {
		return fmt.Errorf("afmoe production pipeline: nil pipeline")
	}
	if p.FullKV != nil {
		p.FullKV.CommittedPos = 0
		p.FullKV.StagedDraftCount = 0
		for i := range p.FullKV.Keys {
			clear(p.FullKV.Keys[i])
			clear(p.FullKV.Values[i])
		}
	}
	for _, ring := range p.SlidingKVs {
		if ring != nil {
			ring.UndoBasePos = -1
			ring.UndoCount = 0
			clear(ring.Keys)
			clear(ring.Values)
			clear(ring.UndoKeys)
			clear(ring.UndoValues)
		}
	}
	if p.TapBuffer != nil {
		if err := p.TapBuffer.Reset(); err != nil {
			return err
		}
	}
	if p.DSpark != nil {
		if err := p.DSpark.RollbackDraftKV(0); err != nil {
			return err
		}
	}
	specState, err := NewAfmoeSpecStepState(p.DraftLen, p.MaxSeqLen, 0, 0)
	if err != nil {
		return err
	}
	p.SpecState = specState
	p.CommittedPos = 0
	p.PendingToken = 0
	p.LastAcceptedTaps = nil
	clear(p.InjectedFaults)
	p.FaultLatch = 0
	p.StepCount = 0
	p.StepHistory = nil
	return nil
}

// InjectLayerFault sets a sticky fault code on a specific MoE layer index
// (0-indexed among MoE layers) to test end-of-step fault latch detection.
func (p *AfmoeProductionPipeline) InjectLayerFault(moeLayerIdx int, code int32) error {
	if p == nil || moeLayerIdx < 0 || moeLayerIdx >= len(p.InjectedFaults) {
		return fmt.Errorf("afmoe production pipeline: invalid moe layer index %d", moeLayerIdx)
	}
	p.InjectedFaults[moeLayerIdx] = code
	return nil
}

func (p *AfmoeProductionPipeline) applyHeadNormBatch(buf, weight []float32, tokens, heads, headDim int) error {
	for m := range tokens {
		for h := range heads {
			off := (m*heads + h) * headDim
			normed, err := afmoeRMSNorm(buf[off:off+headDim], weight, p.Cfg.RmsNormEps)
			if err != nil {
				return err
			}
			copy(buf[off:off+headDim], normed)
		}
	}
	return nil
}

func (p *AfmoeProductionPipeline) applyRMSNormBatch(buf, weight []float32, tokens, width int) ([]float32, error) {
	out := make([]float32, tokens*width)
	for m := range tokens {
		off := m * width
		normed, err := afmoeRMSNorm(buf[off:off+width], weight, p.Cfg.RmsNormEps)
		if err != nil {
			return nil, err
		}
		copy(out[off:off+width], normed)
	}
	return out, nil
}

func (p *AfmoeProductionPipeline) linearDispatch(w, x []float32, tokens, rows, cols int, roundBF16 bool, metrics *AfmoePipelineStepMetrics) ([]float32, error) {
	if tokens == 1 {
		cfg := SelectAfmoeGEMVConfig(rows, cols, false)
		metrics.ActiveKernelPath = cfg.KernelName
		metrics.LinearGEMVCalls++
		return SimulateUint4GEMV(w, x, rows, cols, roundBF16)
	}
	cfg := SelectAfmoeMMA16816Config(tokens, rows, cols)
	metrics.ActiveKernelPath = cfg.KernelName
	metrics.LinearMMACalls++
	return SimulateMMA16816GEMM(w, x, tokens, rows, cols, roundBF16)
}

func (p *AfmoeProductionPipeline) newBaseMetrics(mode string, inputTokens int) AfmoePipelineStepMetrics {
	return AfmoePipelineStepMetrics{
		StepIndex:            p.StepCount,
		Mode:                 mode,
		InputTokens:          inputTokens,
		SlidingRingLayers:    p.SpecGraphPlan.SlidingLayers,
		FullAttentionLayers:  p.SpecGraphPlan.FullAttnLayers,
		FullKVCacheBytes:     p.LongContextPlan.FlatTotalBytes,
		HybridKVCacheBytes:   p.LongContextPlan.RingTotalBytes,
		KVCacheMemorySavings: p.LongContextPlan.SavingsFraction,
	}
}

// runTargetBatch executes the target AFMoE transformer over tokens [0..M-1]
// starting at startPos. When speculative is true, full-attention layers stage
// draft KV rows via StageKV and sliding-attention layers record undo entries
// so rejected tokens can be rolled back atomically.
func (p *AfmoeProductionPipeline) runTargetBatch(
	tokens []int,
	startPos int,
	speculative bool,
	metrics *AfmoePipelineStepMetrics,
) ([]float32, []float32, []int32, error) {
	mTokens := len(tokens)
	if mTokens <= 0 {
		return nil, nil, nil, fmt.Errorf("afmoe target batch: empty tokens")
	}
	c := p.Cfg
	h := c.HiddenSize
	headDim := c.HeadDim()
	qDim := c.NumAttentionHeads * headDim
	kvDim := c.NumKeyValueHeads * headDim
	attnShape := afmoeAttentionShape{
		Heads:   c.NumAttentionHeads,
		KVHeads: c.NumKeyValueHeads,
		HeadDim: headDim,
	}

	x := make([]float32, mTokens*h)
	for m, tok := range tokens {
		if tok < 0 || tok >= c.VocabSize {
			return nil, nil, nil, fmt.Errorf("afmoe target batch: token %d out of range [0, %d)", tok, c.VocabSize)
		}
		embRow := p.Weights.EmbedTokens[tok*h : (tok+1)*h]
		scaled, err := afmoeScaleEmbedding(embRow, h)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(x[m*h:(m+1)*h], scaled)
	}

	if err := p.TapBuffer.Reset(); err != nil {
		return nil, nil, nil, err
	}
	numMoE := max(c.NumHiddenLayers-c.NumDenseLayers, 1)
	layerFaults := make([]int32, numMoE)
	for i := range layerFaults {
		if i < len(p.InjectedFaults) {
			layerFaults[i] |= p.InjectedFaults[i]
		}
	}

	for l := range c.NumHiddenLayers {
		lw := &p.Weights.Layers[l]
		inNorm, err := p.applyRMSNormBatch(x, lw.InputNorm, mTokens, h)
		if err != nil {
			return nil, nil, nil, err
		}
		qProj, err := p.linearDispatch(lw.WQ, inNorm, mTokens, qDim, h, true, metrics)
		if err != nil {
			return nil, nil, nil, err
		}
		kProj, err := p.linearDispatch(lw.WK, inNorm, mTokens, kvDim, h, true, metrics)
		if err != nil {
			return nil, nil, nil, err
		}
		vProj, err := p.linearDispatch(lw.WV, inNorm, mTokens, kvDim, h, true, metrics)
		if err != nil {
			return nil, nil, nil, err
		}
		gateProj, err := p.linearDispatch(lw.WGate, inNorm, mTokens, qDim, h, true, metrics)
		if err != nil {
			return nil, nil, nil, err
		}
		if err := p.applyHeadNormBatch(qProj, lw.QNorm, mTokens, c.NumAttentionHeads, headDim); err != nil {
			return nil, nil, nil, err
		}
		if err := p.applyHeadNormBatch(kProj, lw.KNorm, mTokens, c.NumKeyValueHeads, headDim); err != nil {
			return nil, nil, nil, err
		}

		var attnOut []float32
		if p.IsFullAttentionLayer(l) {
			slot := p.FullLayerSlot[l]
			if err := p.FullKV.StageKV(slot, startPos, mTokens, kProj, vProj); err != nil {
				return nil, nil, nil, err
			}
			keys := p.FullKV.Keys[slot]
			vals := p.FullKV.Values[slot]
			if mTokens == 1 {
				attnOut, err = AfmoeFlashDecodeStepTiledRef(qProj, keys, vals, gateProj, attnShape, startPos, 0)
			} else {
				attnOut, err = AfmoeAttentionVerifyMQARef(qProj, keys, vals, gateProj, attnShape, startPos, mTokens, 0)
			}
			if err != nil {
				return nil, nil, nil, err
			}
		} else {
			ring := p.SlidingKVs[l]
			attnOut = make([]float32, mTokens*qDim)
			for m := range mTokens {
				pos := startPos + m
				qTok := qProj[m*qDim : (m+1)*qDim]
				kTok := kProj[m*kvDim : (m+1)*kvDim]
				vTok := vProj[m*kvDim : (m+1)*kvDim]
				gTok := gateProj[m*qDim : (m+1)*qDim]
				if err := afmoeApplyRoPE(qTok, kTok, attnShape, pos, c.RopeTheta); err != nil {
					return nil, nil, nil, err
				}
				if speculative {
					ringSlot := ring.Slot(pos)
					ringOff := ringSlot * kvDim
					stepOff := m * kvDim
					if pos >= ring.CapRows {
						copy(ring.UndoKeys[stepOff:stepOff+kvDim], ring.Keys[ringOff:ringOff+kvDim])
						copy(ring.UndoValues[stepOff:stepOff+kvDim], ring.Values[ringOff:ringOff+kvDim])
					} else {
						clear(ring.UndoKeys[stepOff : stepOff+kvDim])
						clear(ring.UndoValues[stepOff : stepOff+kvDim])
					}
				}
				if err := ring.Write(pos, kTok, vTok); err != nil {
					return nil, nil, nil, err
				}
				stepAttn, err := AfmoeSlidingRingStepRef(qTok, gTok, ring, attnShape, pos)
				if err != nil {
					return nil, nil, nil, err
				}
				copy(attnOut[m*qDim:(m+1)*qDim], stepAttn)
			}
			if speculative {
				ring.UndoBasePos = startPos
				ring.UndoCount = mTokens
			}
		}

		oProj, err := p.linearDispatch(lw.WO, attnOut, mTokens, h, qDim, true, metrics)
		if err != nil {
			return nil, nil, nil, err
		}
		postAttn, err := p.applyRMSNormBatch(oProj, lw.PostAttnNorm, mTokens, h)
		if err != nil {
			return nil, nil, nil, err
		}
		for i := range x {
			x[i] = afmoeBF16(x[i] + postAttn[i])
		}

		preMLP, err := p.applyRMSNormBatch(x, lw.PreMLPNorm, mTokens, h)
		if err != nil {
			return nil, nil, nil, err
		}

		var mlpOut []float32
		if l < c.NumDenseLayers {
			inter := c.IntermediateSize
			if mTokens == 1 {
				_, dOut, err := SimulateUint4FusedGateUp(preMLP, lw.DenseMLP.GateProj, lw.DenseMLP.UpProj, lw.DenseMLP.DownProj, h, inter)
				if err != nil {
					return nil, nil, nil, err
				}
				metrics.LinearGEMVCalls += 2
				mlpOut = dOut
			} else {
				gBatch, err := p.linearDispatch(lw.DenseMLP.GateProj, preMLP, mTokens, inter, h, false, metrics)
				if err != nil {
					return nil, nil, nil, err
				}
				uBatch, err := p.linearDispatch(lw.DenseMLP.UpProj, preMLP, mTokens, inter, h, false, metrics)
				if err != nil {
					return nil, nil, nil, err
				}
				act := make([]float32, mTokens*inter)
				for i := range act {
					act[i] = afmoeSwiGLU(gBatch[i], uBatch[i])
				}
				mlpOut, err = p.linearDispatch(lw.DenseMLP.DownProj, act, mTokens, h, inter, true, metrics)
				if err != nil {
					return nil, nil, nil, err
				}
			}
		} else {
			moeIdx := l - c.NumDenseLayers
			routeLogits, err := p.linearDispatch(lw.RouterGate, preMLP, mTokens, c.NumExperts, h, false, metrics)
			if err != nil {
				return nil, nil, nil, err
			}
			routes := make([][]afmoeRouteChoice, mTokens)
			for m := range mTokens {
				rLogits := routeLogits[m*c.NumExperts : (m+1)*c.NumExperts]
				ids, rWeights, err := afmoeRoute(rLogits, lw.ExpertBias, c.NumExpertsPerTok, c.RouteNorm, 1e-20, c.RouteScale)
				if err != nil {
					layerFaults[moeIdx] |= 1
					return nil, nil, layerFaults, err
				}
				routes[m] = make([]afmoeRouteChoice, len(ids))
				for slot := range ids {
					routes[m][slot] = afmoeRouteChoice{
						ExpertID: ids[slot],
						Weight:   rWeights[slot],
					}
				}
			}

			sched, err := BuildAfmoeGroupedMoESchedule(mTokens, routes, c.NumExperts, h, c.MoEIntermediateSize)
			if err != nil {
				return nil, nil, layerFaults, err
			}
			metrics.GroupedMoECTACount += sched.GridCTAs
			metrics.ActiveMoEExperts += sched.ActiveExperts

			if p.Opts.UseEP4 {
				var ep4Stats AfmoeEP4Stats
				mlpOut, ep4Stats, err = EP4AllToAll(p.EP4Shards, preMLP, lw.SharedExpert, routes, lw.RoutedExperts, h, c.MoEIntermediateSize, p.Opts.WideMoEAccum)
				if err != nil {
					return nil, nil, layerFaults, err
				}
				metrics.EP4CrossRankDispatches += ep4Stats.CrossRankAssignments
			} else {
				var stats GroupedMoESimStats
				mlpOut, stats, err = SimulateGroupedMoEBF16GEMM(preMLP, lw.SharedExpert, lw.RoutedExperts, routes, h, c.MoEIntermediateSize, p.Opts.WideMoEAccum)
				if err != nil || stats.ActiveExperts < 0 {
					return nil, nil, layerFaults, err
				}
			}
		}

		postMLP, err := p.applyRMSNormBatch(mlpOut, lw.PostMLPNorm, mTokens, h)
		if err != nil {
			return nil, nil, layerFaults, err
		}
		for i := range x {
			x[i] = afmoeBF16(x[i] + postMLP[i])
		}

		if _, ok := p.TapBuffer.IsTapLayer(l); ok {
			if err := p.TapBuffer.CaptureLayerBeforeFinalNorm(l, x, mTokens, false); err != nil {
				return nil, nil, layerFaults, err
			}
		}
	}

	if !speculative {
		if _, err := p.FullKV.CommitKV(mTokens); err != nil {
			return nil, nil, layerFaults, err
		}
	}

	finalNormed, err := p.applyRMSNormBatch(x, p.Weights.FinalNorm, mTokens, h)
	if err != nil {
		return nil, nil, layerFaults, err
	}
	logits, err := p.linearDispatch(p.Weights.LMHead, finalNormed, mTokens, c.VocabSize, h, true, metrics)
	if err != nil {
		return nil, nil, layerFaults, err
	}
	return logits, x, layerFaults, nil
}

func (p *AfmoeProductionPipeline) advanceDSparkKV(tokens []int, startPos, totalTokens int) error {
	if p.DSpark == nil {
		return nil
	}
	for m, tok := range tokens {
		taps, err := p.TapBuffer.SliceAcceptedTokenTap(m+1, totalTokens)
		if err != nil {
			return err
		}
		if _, _, _, err := p.DSpark.StepDraftCPU(taps, int32(tok), startPos+m); err != nil {
			return err
		}
	}
	return nil
}

// ForwardTokens runs a committed forward pass for 1 (decode) or M>1 (prefill)
// tokens starting at the current CommittedPos.
func (p *AfmoeProductionPipeline) ForwardTokens(tokens []int) ([]float32, []float32, int, AfmoePipelineStepMetrics, error) {
	if p == nil {
		return nil, nil, 0, AfmoePipelineStepMetrics{}, fmt.Errorf("afmoe production pipeline: nil pipeline")
	}
	mTokens := len(tokens)
	if mTokens <= 0 {
		return nil, nil, 0, AfmoePipelineStepMetrics{}, fmt.Errorf("afmoe production pipeline: empty token slice")
	}
	mode := "decode_m1"
	if mTokens > 1 {
		mode = "prefill_batch"
	}
	metrics := p.newBaseMetrics(mode, mTokens)
	startPos := p.CommittedPos

	logits, allHidden, layerFaults, err := p.runTargetBatch(tokens, startPos, false, &metrics)
	for _, f := range layerFaults {
		p.FaultLatch |= f
	}
	metrics.FaultLatch = p.FaultLatch
	if err != nil {
		return nil, nil, 0, metrics, err
	}
	if ferr := afmoeLayerFault(layerFaults, p.Cfg.NumDenseLayers); ferr != nil {
		return nil, nil, 0, metrics, ferr
	}

	h := p.Cfg.HiddenSize
	vocab := p.Cfg.VocabSize
	lastLogits := logits[(mTokens-1)*vocab : mTokens*vocab]
	nextToken := int(AfmoeArgmaxRowF32(lastLogits))
	lastHidden := slices.Clone(allHidden[(mTokens-1)*h : mTokens*h])

	lastTaps, err := p.TapBuffer.SliceAcceptedTokenTap(mTokens, mTokens)
	if err != nil {
		return nil, nil, 0, metrics, err
	}
	if mTokens > 1 && p.DSpark != nil {
		if err := p.advanceDSparkKV(tokens[:mTokens-1], startPos, mTokens); err != nil {
			return nil, nil, 0, metrics, err
		}
	}

	p.CommittedPos += mTokens
	p.PendingToken = nextToken
	p.LastAcceptedTaps = lastTaps
	p.SpecState.CurToken = int32(nextToken)
	p.SpecState.CommittedPos = int32(p.CommittedPos)

	metrics.EmittedTokens = 1
	metrics.SpeculativeSpeedupFactor = 1.0
	p.StepCount++
	p.StepHistory = append(p.StepHistory, metrics)
	return logits, lastHidden, nextToken, metrics, nil
}

// Prefill resets the pipeline and executes a batched M-token prefill pass,
// returning the first greedy token, the final token's hidden state, and telemetry.
func (p *AfmoeProductionPipeline) Prefill(prompt []int) (int, []float32, AfmoePipelineStepMetrics, error) {
	if err := p.Reset(); err != nil {
		return 0, nil, AfmoePipelineStepMetrics{}, err
	}
	_, lastHidden, firstToken, metrics, err := p.ForwardTokens(prompt)
	if err != nil {
		return 0, nil, metrics, err
	}
	return firstToken, lastHidden, metrics, nil
}

// DecodeStepM1 executes a single M=1 greedy decode step using the vectorized
// uint4 GEMV compute path and hybrid FlashDecode / sliding-ring KV caches.
func (p *AfmoeProductionPipeline) DecodeStepM1(token int) (int, []float32, AfmoePipelineStepMetrics, error) {
	if p == nil {
		return 0, nil, AfmoePipelineStepMetrics{}, fmt.Errorf("afmoe production pipeline: nil pipeline")
	}
	prevPos := p.CommittedPos - 1
	if p.DSpark != nil && prevPos >= 0 && len(p.LastAcceptedTaps) > 0 && p.DSpark.ValidPos() == prevPos {
		if _, _, _, err := p.DSpark.StepDraftCPU(p.LastAcceptedTaps, int32(token), prevPos); err != nil {
			return 0, nil, AfmoePipelineStepMetrics{}, err
		}
	}
	_, lastHidden, nextToken, metrics, err := p.ForwardTokens([]int{token})
	if err != nil {
		return 0, nil, metrics, err
	}
	return nextToken, lastHidden, metrics, nil
}

// SpeculativeStep executes one complete D-Spark K=8 draft + M=9 MQA target
// verification + transactional KV commit/rollback step across both full-attention
// and sliding-window ring layers.
func (p *AfmoeProductionPipeline) SpeculativeStep() ([]int, AfmoePipelineStepMetrics, error) {
	if p == nil || p.DSpark == nil {
		return nil, AfmoePipelineStepMetrics{}, fmt.Errorf("afmoe speculative step: pipeline or D-Spark drafter unavailable")
	}
	if p.CommittedPos <= 0 || len(p.LastAcceptedTaps) == 0 {
		return nil, AfmoePipelineStepMetrics{}, fmt.Errorf("afmoe speculative step: prefill required before speculative decoding")
	}

	k := p.DraftLen
	verifyLen := k + 1
	startPos := p.CommittedPos
	baseToken := p.PendingToken
	metrics := p.newBaseMetrics("speculative_verify", verifyLen)
	metrics.DraftProposed = k

	dsparkPosBefore := p.DSpark.ValidPos()
	draftI32, err := AfmoeDSparkHostForward(p.DSpark, p.LastAcceptedTaps, int32(baseToken), startPos, k)
	if err != nil {
		return nil, metrics, err
	}
	if err := p.DSpark.RollbackDraftKV(dsparkPosBefore); err != nil {
		return nil, metrics, err
	}

	verifyBatch := make([]int, verifyLen)
	verifyBatch[0] = baseToken
	for i, dt := range draftI32 {
		verifyBatch[1+i] = int(dt)
	}

	rollbackAllStaged := func() error {
		if p.FullKV != nil && p.FullKV.StagedDraftCount > 0 {
			stride := p.FullKV.KVStride()
			for l := range p.FullKV.NumLayers {
				clear(p.FullKV.Keys[l][startPos*stride : (startPos+verifyLen)*stride])
				clear(p.FullKV.Values[l][startPos*stride : (startPos+verifyLen)*stride])
			}
			p.FullKV.StagedDraftCount = 0
		}
		for _, ring := range p.SlidingKVs {
			if ring != nil && ring.UndoCount > 0 {
				if rbErr := ring.RollbackUndo(startPos, 0, verifyLen); rbErr != nil {
					return rbErr
				}
				ring.UndoBasePos = -1
				ring.UndoCount = 0
			}
		}
		return nil
	}

	targetLogits, _, layerFaults, err := p.runTargetBatch(verifyBatch, startPos, true, &metrics)
	if err != nil {
		if rbErr := rollbackAllStaged(); rbErr != nil {
			return nil, metrics, rbErr
		}
		return nil, metrics, err
	}

	p.SpecState.CommittedPos = int32(startPos)
	p.SpecState.CurToken = int32(baseToken)
	simAccepted, _, _, simErr := RunAfmoeSpecStepSim(p.SpecState, draftI32, targetLogits, p.Cfg.VocabSize, layerFaults)
	if simErr != nil {
		return nil, metrics, simErr
	}
	p.FaultLatch |= p.SpecState.FaultLatch
	metrics.FaultLatch = p.FaultLatch
	if p.FaultLatch != 0 {
		if rbErr := rollbackAllStaged(); rbErr != nil {
			return nil, metrics, rbErr
		}
		if ferr := afmoeLayerFault(layerFaults, p.Cfg.NumDenseLayers); ferr != nil {
			return nil, metrics, ferr
		}
		return nil, metrics, fmt.Errorf("afmoe speculative step: sticky MoE fault latch %d triggered", p.FaultLatch)
	}

	targetI32, err := AfmoeArgmaxTokensCPU(targetLogits, verifyLen, p.Cfg.VocabSize)
	if err != nil {
		return nil, metrics, err
	}

	accepted, emittedI32, err := VerifyAndCommitSpecTokens(p.FullKV, p.SlidingKVs, startPos, draftI32, targetI32)
	if err != nil {
		return nil, metrics, err
	}
	if accepted != simAccepted {
		return nil, metrics, fmt.Errorf("afmoe speculative step: accepted count mismatch %d vs %d", accepted, simAccepted)
	}

	for m := range accepted {
		tapsM := p.LastAcceptedTaps
		if m > 0 {
			tapsM, err = p.TapBuffer.SliceAcceptedTokenTap(m, verifyLen)
			if err != nil {
				return nil, metrics, err
			}
		}
		if _, _, _, err := p.DSpark.StepDraftCPU(tapsM, int32(verifyBatch[m]), startPos+m); err != nil {
			return nil, metrics, err
		}
	}

	acceptedTaps, err := p.TapBuffer.SliceAcceptedTokenTap(1+accepted, verifyLen)
	if err != nil {
		return nil, metrics, err
	}
	emitted := make([]int, len(emittedI32))
	for i, tok := range emittedI32 {
		emitted[i] = int(tok)
	}

	p.CommittedPos = startPos + 1 + accepted
	p.PendingToken = emitted[len(emitted)-1]
	p.LastAcceptedTaps = acceptedTaps

	metrics.AcceptedDrafts = accepted
	metrics.EmittedTokens = len(emitted)
	metrics.SpeculativeSpeedupFactor = float64(len(emitted))
	p.StepCount++
	p.StepHistory = append(p.StepHistory, metrics)
	return emitted, metrics, nil
}
