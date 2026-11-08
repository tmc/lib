package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
)

// FusionDimension classifies the kernel-fusion boundary across the decoder
// RMSNorm + Gate/Up projection + SwiGLU activation subgraph.
type FusionDimension string

const (
	// SearchFusionUnfused executes 3 separate kernel launches:
	// mk_cand_gate_proj, mk_cand_up_proj, and mk_cand_swiglu_mul.
	// It reads norm_x twice from global memory and materializes intermediate
	// gate and up vectors to global memory.
	SearchFusionUnfused FusionDimension = "unfused"

	// SearchFusionGateUpSwiGLU fuses gate projection, up projection, and SwiGLU
	// into a single kernel launch (mk_cand_fused_gate_up_swiglu) that reads
	// norm_x once per CTA/row and computes silu(gate)*up in registers.
	SearchFusionGateUpSwiGLU FusionDimension = "fused_gate_up_swiglu"

	// SearchFusionRMSNormGateUpSwiGLU fuses cooperative CTA RMSNorm(x, gamma)
	// in shared memory with fused Gate+Up+SwiGLU in a single kernel launch
	// (mk_cand_fused_rmsnorm_gate_up_swiglu).
	SearchFusionRMSNormGateUpSwiGLU FusionDimension = "fused_rmsnorm_gate_up_swiglu"
)

// Valid reports whether f is a recognized FusionDimension.
func (f FusionDimension) Valid() bool {
	switch f {
	case SearchFusionUnfused, SearchFusionGateUpSwiGLU, SearchFusionRMSNormGateUpSwiGLU:
		return true
	default:
		return false
	}
}

// EntrySymbol returns the primary CUDA C++ kernel entrypoint name for f.
func (f FusionDimension) EntrySymbol() string {
	switch f {
	case SearchFusionUnfused:
		return "mk_cand_gate_proj"
	case SearchFusionGateUpSwiGLU:
		return "mk_cand_fused_gate_up_swiglu"
	case SearchFusionRMSNormGateUpSwiGLU:
		return "mk_cand_fused_rmsnorm_gate_up_swiglu"
	default:
		return ""
	}
}

// KernelSymbols returns all CUDA kernel symbols launched per step for f.
func (f FusionDimension) KernelSymbols() []string {
	switch f {
	case SearchFusionUnfused:
		return []string{"mk_cand_gate_proj", "mk_cand_up_proj", "mk_cand_swiglu_mul"}
	case SearchFusionGateUpSwiGLU:
		return []string{"mk_cand_fused_gate_up_swiglu"}
	case SearchFusionRMSNormGateUpSwiGLU:
		return []string{"mk_cand_fused_rmsnorm_gate_up_swiglu"}
	default:
		return nil
	}
}

// LaunchesPerStep returns the number of kernel launches required for the
// gated-MLP activation stage under fusion mode f.
func (f FusionDimension) LaunchesPerStep() int {
	switch f {
	case SearchFusionUnfused:
		return 3
	case SearchFusionGateUpSwiGLU, SearchFusionRMSNormGateUpSwiGLU:
		return 1
	default:
		return 0
	}
}

// TilingDimension specifies the per-thread memory vectorization width,
// shared-memory input staging, and number of output rows computed per CTA.
type TilingDimension string

const (
	// SearchTileScalar1Row uses 16-bit scalar (uint16) loads with 1 output row per CTA.
	SearchTileScalar1Row TilingDimension = "scalar_1row"

	// SearchTileVec4BF16_1Row uses 64-bit uint2 (4xBF16) loads with 1 output row per CTA.
	SearchTileVec4BF16_1Row TilingDimension = "vec4_bf16_1row"

	// SearchTileVec8BF16_1Row uses 128-bit uint4 (8xBF16) loads, stages x into
	// shared memory, and computes 1 output row per CTA.
	SearchTileVec8BF16_1Row TilingDimension = "vec8_bf16_1row"

	// SearchTileVec8BF16_2Row uses 128-bit uint4 (8xBF16) loads and reuses staged
	// shared-memory x across 2 output rows per CTA.
	SearchTileVec8BF16_2Row TilingDimension = "vec8_bf16_2row"

	// SearchTileVec8BF16_4Row uses 128-bit uint4 (8xBF16) loads and reuses staged
	// shared-memory x across 4 output rows per CTA.
	SearchTileVec8BF16_4Row TilingDimension = "vec8_bf16_4row"
)

// Valid reports whether t is a recognized TilingDimension.
func (t TilingDimension) Valid() bool {
	switch t {
	case SearchTileScalar1Row, SearchTileVec4BF16_1Row, SearchTileVec8BF16_1Row, SearchTileVec8BF16_2Row, SearchTileVec8BF16_4Row:
		return true
	default:
		return false
	}
}

// VectorWidthElements returns the number of BF16 elements loaded per memory instruction.
func (t TilingDimension) VectorWidthElements() int {
	switch t {
	case SearchTileScalar1Row:
		return 1
	case SearchTileVec4BF16_1Row:
		return 4
	case SearchTileVec8BF16_1Row, SearchTileVec8BF16_2Row, SearchTileVec8BF16_4Row:
		return 8
	default:
		return 1
	}
}

// VectorWidthBytes returns the byte width of each vectorized load (2, 8, or 16 bytes).
func (t TilingDimension) VectorWidthBytes() int {
	return t.VectorWidthElements() * 2
}

// RowsPerCTA returns the number of output rows computed cooperatively by each CTA.
func (t TilingDimension) RowsPerCTA() int {
	switch t {
	case SearchTileVec8BF16_2Row:
		return 2
	case SearchTileVec8BF16_4Row:
		return 4
	default:
		return 1
	}
}

// UsesSharedXStaging reports whether the tiling mode stages input vector x
// into CTA shared memory for reuse across projections and multi-row tiles.
func (t TilingDimension) UsesSharedXStaging() bool {
	switch t {
	case SearchTileVec8BF16_1Row, SearchTileVec8BF16_2Row, SearchTileVec8BF16_4Row:
		return true
	default:
		return false
	}
}

// CUDAVectorType returns the C/CUDA vector load type name for t.
func (t TilingDimension) CUDAVectorType() string {
	switch t {
	case SearchTileScalar1Row:
		return "unsigned short"
	case SearchTileVec4BF16_1Row:
		return "uint2"
	case SearchTileVec8BF16_1Row, SearchTileVec8BF16_2Row, SearchTileVec8BF16_4Row:
		return "uint4"
	default:
		return "unsigned short"
	}
}

// LaunchDimension specifies the CTA thread-block size (64, 128, or 256 threads).
type LaunchDimension struct {
	BlockThreads int `json:"block_threads"`
}

// WarpsPerCTA returns the number of 32-thread warps per CTA.
func (l LaunchDimension) WarpsPerCTA() int {
	if l.BlockThreads <= 0 {
		return 0
	}
	return l.BlockThreads / 32
}

// Valid reports whether BlockThreads is one of the supported CTA sizes {64, 128, 256}.
func (l LaunchDimension) Valid() bool {
	return l.BlockThreads == 64 || l.BlockThreads == 128 || l.BlockThreads == 256
}

// CandidateMutantKind classifies deliberate bug injections used to verify that
// the search harness catches numerical and mutable-state contract violations.
type CandidateMutantKind string

const (
	// MutantNone indicates a valid, unmutated candidate kernel.
	MutantNone CandidateMutantKind = "none"

	// MutantWrongColumnStride perturbs the weight row stride by -8 elements in
	// generated CUDA C++ and host simulation; it compiles cleanly to PTX but
	// fails NumericalContract.
	MutantWrongColumnStride CandidateMutantKind = "wrong_column_stride"

	// MutantDropWarpReduction skips the cross-warp shared-memory reduction in
	// generated CUDA C++ and host simulation; it compiles cleanly to PTX but
	// fails NumericalContract.
	MutantDropWarpReduction CandidateMutantKind = "drop_warp_reduction"

	// MutantCorruptReadOnlyInput writes into the read-only input buffer x and
	// latches d_fault = 1; it is caught by MutableStateSandbox and NumericalContract.
	MutantCorruptReadOnlyInput CandidateMutantKind = "corrupt_read_only_input"
)

// Valid reports whether m is a recognized CandidateMutantKind.
func (m CandidateMutantKind) Valid() bool {
	switch m {
	case MutantNone, MutantWrongColumnStride, MutantDropWarpReduction, MutantCorruptReadOnlyInput:
		return true
	default:
		return false
	}
}

// SyntheticSearchWorkload holds deterministic BF16-rounded weights, inputs,
// and golden reference outputs for the model-agnostic gated-MLP + residual block:
//
//	y = r + W_down * (SiLU(W_gate * RMSNorm(x, gamma)) * (W_up * RMSNorm(x, gamma)))
type SyntheticSearchWorkload struct {
	HiddenSize int     `json:"hidden_size"`
	InterSize  int     `json:"inter_size"`
	Seed       uint64  `json:"seed"`
	RMSEps     float32 `json:"rms_eps"`

	// BF16-rounded float32 weights and inputs.
	WGate     []float32 `json:"-"`
	WUp       []float32 `json:"-"`
	WDown     []float32 `json:"-"`
	NormGamma []float32 `json:"-"`
	X         []float32 `json:"-"`
	R         []float32 `json:"-"`

	// Golden reference intermediate and final outputs.
	NormX     []float32 `json:"-"`
	GateSub   []float32 `json:"-"`
	UpSub     []float32 `json:"-"`
	SwiGLUSub []float32 `json:"-"`
	FinalY    []float32 `json:"-"`

	// Packed BF16 (uint16) representations matching device memory layout.
	WGateBF16     []uint16 `json:"-"`
	WUpBF16       []uint16 `json:"-"`
	WDownBF16     []uint16 `json:"-"`
	NormGammaBF16 []uint16 `json:"-"`
	XBF16         []uint16 `json:"-"`
	RBF16         []uint16 `json:"-"`
	NormXBF16     []uint16 `json:"-"`
	GateSubBF16   []uint16 `json:"-"`
	UpSubBF16     []uint16 `json:"-"`
	SwiGLUSubBF16 []uint16 `json:"-"`
	FinalYBF16    []uint16 `json:"-"`

	// AuthoritativeContract is the pre-search numerical, effect, and buffered
	// lifetime contract governing candidate evaluation on this workload.
	AuthoritativeContract *AuthoritativeWorkloadContract `json:"authoritative_contract,omitempty"`
}

type splitMix64 struct {
	state uint64
}

func newSplitMix64(seed uint64) splitMix64 {
	if seed == 0 {
		seed = 0x9E3779B97F4A7C15
	}
	return splitMix64{state: seed}
}

func (r *splitMix64) nextUint64() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *splitMix64) nextSignedFloat32(scale float32) float32 {
	u := r.nextUint64()
	// Map top 24 bits into [-1.0, 1.0].
	unit := (float32(u>>40)/float32(1<<23) - 1.0)
	return unit * scale
}

// NewSyntheticGatedMLPWorkload constructs a deterministic BF16-rounded synthetic
// gated-MLP + residual workload parameterized by (hiddenSize, interSize, seed).
func NewSyntheticGatedMLPWorkload(hiddenSize, interSize int, seed uint64) (*SyntheticSearchWorkload, error) {
	if hiddenSize <= 0 || hiddenSize%8 != 0 {
		return nil, fmt.Errorf("synthetic workload: hiddenSize (%d) must be a positive multiple of 8", hiddenSize)
	}
	if interSize <= 0 || interSize%4 != 0 {
		return nil, fmt.Errorf("synthetic workload: interSize (%d) must be a positive multiple of 4", interSize)
	}

	rng := newSplitMix64(seed)
	const rmsEps = float32(1e-5)

	genBF16Slice := func(n int, scale, offset float32) ([]float32, []uint16) {
		f32 := make([]float32, n)
		bf16 := make([]uint16, n)
		for i := 0; i < n; i++ {
			v := rng.nextSignedFloat32(scale) + offset
			u := EncodeBF16(v)
			bf16[i] = u
			f32[i] = DecodeBF16(u)
		}
		return f32, bf16
	}

	wGate, wGateBF16 := genBF16Slice(interSize*hiddenSize, 0.125, 0)
	wUp, wUpBF16 := genBF16Slice(interSize*hiddenSize, 0.125, 0)
	wDown, wDownBF16 := genBF16Slice(hiddenSize*interSize, 0.125, 0)
	normGamma, normGammaBF16 := genBF16Slice(hiddenSize, 0.25, 1.0)
	x, xBF16 := genBF16Slice(hiddenSize, 0.75, 0)
	resIn, resInBF16 := genBF16Slice(hiddenSize, 0.5, 0)

	// 1. Golden RMSNorm(x, gamma) rounded to BF16.
	var sumSq float64
	for i := 0; i < hiddenSize; i++ {
		v := float64(x[i])
		sumSq += v * v
	}
	invRMS := float32(1.0 / math.Sqrt(sumSq/float64(hiddenSize)+float64(rmsEps)))

	normX := make([]float32, hiddenSize)
	normXBF16 := make([]uint16, hiddenSize)
	for i := 0; i < hiddenSize; i++ {
		u := EncodeBF16(x[i] * invRMS * normGamma[i])
		normXBF16[i] = u
		normX[i] = DecodeBF16(u)
	}

	// 2. Golden GateSub, UpSub, and SwiGLUSub = SiLU(GateSub) * UpSub.
	gateSub := make([]float32, interSize)
	gateSubBF16 := make([]uint16, interSize)
	upSub := make([]float32, interSize)
	upSubBF16 := make([]uint16, interSize)
	swigluSub := make([]float32, interSize)
	swigluSubBF16 := make([]uint16, interSize)

	for row := 0; row < interSize; row++ {
		rowOff := row * hiddenSize
		var gAcc, uAcc float32
		for k := 0; k < hiddenSize; k++ {
			nx := normX[k]
			gAcc = float32(math.FMA(float64(wGate[rowOff+k]), float64(nx), float64(gAcc)))
			uAcc = float32(math.FMA(float64(wUp[rowOff+k]), float64(nx), float64(uAcc)))
		}
		gu := EncodeBF16(gAcc)
		uu := EncodeBF16(uAcc)
		gateSubBF16[row] = gu
		upSubBF16[row] = uu
		gateSub[row] = DecodeBF16(gu)
		upSub[row] = DecodeBF16(uu)

		silu := gAcc / float32(1.0+math.Exp(float64(-gAcc)))
		su := EncodeBF16(silu * uAcc)
		swigluSubBF16[row] = su
		swigluSub[row] = DecodeBF16(su)
	}

	// 3. Golden FinalY = R + W_down * SwiGLUSub.
	finalY := make([]float32, hiddenSize)
	finalYBF16 := make([]uint16, hiddenSize)
	for h := 0; h < hiddenSize; h++ {
		rowOff := h * interSize
		var dAcc float32
		for c := 0; c < interSize; c++ {
			dAcc = float32(math.FMA(float64(wDown[rowOff+c]), float64(swigluSub[c]), float64(dAcc)))
		}
		yu := EncodeBF16(resIn[h] + dAcc)
		finalYBF16[h] = yu
		finalY[h] = DecodeBF16(yu)
	}

	w := &SyntheticSearchWorkload{
		HiddenSize:    hiddenSize,
		InterSize:     interSize,
		Seed:          seed,
		RMSEps:        rmsEps,
		WGate:         wGate,
		WUp:           wUp,
		WDown:         wDown,
		NormGamma:     normGamma,
		X:             x,
		R:             resIn,
		NormX:         normX,
		GateSub:       gateSub,
		UpSub:         upSub,
		SwiGLUSub:     swigluSub,
		FinalY:        finalY,
		WGateBF16:     wGateBF16,
		WUpBF16:       wUpBF16,
		WDownBF16:     wDownBF16,
		NormGammaBF16: normGammaBF16,
		XBF16:         xBF16,
		RBF16:         resInBF16,
		NormXBF16:     normXBF16,
		GateSubBF16:   gateSubBF16,
		UpSubBF16:     upSubBF16,
		SwiGLUSubBF16: swigluSubBF16,
		FinalYBF16:    finalYBF16,
	}
	authContract := DefaultAuthoritativeWorkloadContract(w)
	w.AuthoritativeContract = &authContract
	return w, nil
}

// NewSyntheticSearchWorkload constructs a deterministic BF16-rounded synthetic
// workload with its pre-search DefaultAuthoritativeWorkloadContract populated.
func NewSyntheticSearchWorkload(hiddenSize, interSize int, seed uint64) (*SyntheticSearchWorkload, error) {
	return NewSyntheticGatedMLPWorkload(hiddenSize, interSize, seed)
}

// EffectiveAuthoritativeContract returns w.AuthoritativeContract if non-nil,
// or DefaultAuthoritativeWorkloadContract(w).
func (w *SyntheticSearchWorkload) EffectiveAuthoritativeContract() AuthoritativeWorkloadContract {
	if w != nil && w.AuthoritativeContract != nil {
		return *w.AuthoritativeContract
	}
	return DefaultAuthoritativeWorkloadContract(w)
}

// EnclosingArgmaxTokenID computes the deterministic enclosing-boundary greedy
// token ID (argmax index over finalY with lowest-ID tie-breaking on exact ties).
// It returns -1 if finalY is empty or contains any non-finite value.
func (w *SyntheticSearchWorkload) EnclosingArgmaxTokenID(finalY []float32) int32 {
	if len(finalY) == 0 {
		return -1
	}
	policy := TieBreakLowestID
	if w != nil && w.AuthoritativeContract != nil && w.AuthoritativeContract.TieBreaking.Valid() {
		policy = w.AuthoritativeContract.TieBreaking
	}
	ids, err := DeterministicTopKTieBreak(finalY, 1, policy)
	if err != nil || len(ids) == 0 {
		return -1
	}
	return ids[0]
}

// DefaultSyntheticGatedMLPWorkload returns the standard (HiddenSize=256, InterSize=512)
// synthetic workload used by the megakernel search loop.
func DefaultSyntheticGatedMLPWorkload() (*SyntheticSearchWorkload, error) {
	return NewSyntheticGatedMLPWorkload(256, 512, 0x20261101)
}

func uint16SliceToLEBytes(src []uint16) []byte {
	out := make([]byte, len(src)*2)
	for i, v := range src {
		binary.LittleEndian.PutUint16(out[i*2:(i+1)*2], v)
	}
	return out
}

// NewWorkloadStateSandbox creates a MutableStateSandbox populated with the
// workload's RoleReadOnly buffers (x, norm_gamma, w_gate, w_up, w_down),
// RoleWriteOnly buffers (y_swiglu, y_final), and RoleReadWriteTransactional
// buffers (residual, kv_cache, d_pos, d_fault).
func NewWorkloadStateSandbox(w *SyntheticSearchWorkload) *MutableStateSandbox {
	sb := NewMutableStateSandbox()
	if w == nil {
		return sb
	}
	sb.RegisterBuffer("x", RoleReadOnly, uint16SliceToLEBytes(w.XBF16))
	sb.RegisterBuffer("norm_gamma", RoleReadOnly, uint16SliceToLEBytes(w.NormGammaBF16))
	sb.RegisterBuffer("w_gate", RoleReadOnly, uint16SliceToLEBytes(w.WGateBF16))
	sb.RegisterBuffer("w_up", RoleReadOnly, uint16SliceToLEBytes(w.WUpBF16))
	sb.RegisterBuffer("w_down", RoleReadOnly, uint16SliceToLEBytes(w.WDownBF16))

	sb.RegisterBuffer("y_swiglu", RoleWriteOnly, make([]byte, w.InterSize*2))
	sb.RegisterBuffer("y_final", RoleWriteOnly, make([]byte, w.HiddenSize*2))

	sb.RegisterBuffer("residual", RoleReadWriteTransactional, uint16SliceToLEBytes(w.RBF16))
	kvState := make([]byte, 64)
	for i := range kvState {
		kvState[i] = byte(i + 1)
	}
	sb.RegisterBuffer("kv_cache", RoleReadWriteTransactional, kvState)
	dPos := make([]byte, 4)
	binary.LittleEndian.PutUint32(dPos, 17)
	sb.RegisterBuffer("d_pos", RoleReadWriteTransactional, dPos)
	dFault := make([]byte, 4)
	sb.RegisterBuffer("d_fault", RoleReadWriteTransactional, dFault)
	return sb
}

// SearchCandidate represents a single point in the megakernel optimization
// search space (FusionDimension x TilingDimension x LaunchDimension x CandidateMutantKind)
// together with its generated CUDA C++ source and provenance.
type SearchCandidate struct {
	ID               string               `json:"id"`
	Description      string               `json:"description"`
	Fusion           FusionDimension      `json:"fusion"`
	Tiling           TilingDimension      `json:"tiling"`
	Launch           LaunchDimension      `json:"launch"`
	Mutant           CandidateMutantKind  `json:"mutant"`
	EntrySymbol      string               `json:"entry_symbol"`
	AuxiliarySymbols []string             `json:"auxiliary_symbols,omitempty"`
	AccumOrder       AccumulationOrder    `json:"accum_order"`
	Geometry         LaunchGeometry       `json:"geometry"`
	Provenance       ExecutableProvenance `json:"provenance"`
	QualState        QualificationState   `json:"qual_state"`
}

// EstimateCandidateTraffic computes the analytical global-memory byte traffic
// and per-CTA shared-memory footprint for candidate cand executing on workload w.
func EstimateCandidateTraffic(cand *SearchCandidate, w *SyntheticSearchWorkload) (globalBytes int64, sharedBytes int) {
	if cand == nil || w == nil {
		return 0, 0
	}
	h := int64(w.HiddenSize)
	inter := int64(w.InterSize)
	rowsPerCTA := int64(cand.Tiling.RowsPerCTA())
	if rowsPerCTA <= 0 {
		rowsPerCTA = 1
	}
	numCTAs := (inter + rowsPerCTA - 1) / rowsPerCTA
	warps := cand.Launch.WarpsPerCTA()
	if warps <= 0 {
		warps = 4
	}

	// Base weight reads: W_gate [Inter, H] + W_up [Inter, H] in BF16 (2 bytes/elem).
	weightBytes := 2 * inter * h * 2

	// Shared memory reduction scratch (2 floats per warp for gate & up).
	redSmem := warps * 2 * 4
	stageSmem := 0
	if cand.Tiling.UsesSharedXStaging() || cand.Fusion == SearchFusionRMSNormGateUpSwiGLU {
		stageSmem = int(h) * 2
	}
	sharedBytes = redSmem + stageSmem

	switch cand.Fusion {
	case SearchFusionUnfused:
		// 3 launches:
		//  1. gate_proj reads norm_x (per-CTA if staged, else per-row) + writes gate_out (2*I).
		//  2. up_proj reads norm_x (per-CTA if staged, else per-row) + writes up_out (2*I).
		//  3. swiglu_mul reads gate_out (2*I) + up_out (2*I) + writes y_out (2*I).
		// Plus prior standalone RMSNorm read x (2*H) + gamma (2*H) + write norm_x (2*H).
		normTraffic := 3 * (h * 2)
		var xReads int64
		if cand.Tiling.UsesSharedXStaging() {
			xReads = 2 * numCTAs * (h * 2)
		} else {
			xReads = 2 * inter * (h * 2)
		}
		interTraffic := 5 * (inter * 2)
		globalBytes = weightBytes + normTraffic + xReads + interTraffic

	case SearchFusionGateUpSwiGLU:
		// 1 fused launch after standalone RMSNorm:
		// Standalone RMSNorm moves 3*(2*H) bytes.
		// Fused Gate+Up+SwiGLU reads norm_x once per CTA when staged (reused across
		// gate, up, and rowsPerCTA rows) or once per row when unstaged, and writes y_out (2*I).
		normTraffic := 3 * (h * 2)
		var xReads int64
		if cand.Tiling.UsesSharedXStaging() {
			xReads = numCTAs * (h * 2)
		} else {
			xReads = inter * (h * 2) * 2
		}
		outWrites := inter * 2
		globalBytes = weightBytes + normTraffic + xReads + outWrites

	case SearchFusionRMSNormGateUpSwiGLU:
		// 1 fused launch: each CTA reads x (2*H) and norm_gamma (2*H) once, stages
		// normalized BF16 x in shared memory, reuses it across gate, up, and rowsPerCTA
		// rows, and writes y_out (2*I). Eliminates global norm_x write+read and
		// amortizes x/gamma reads over rowsPerCTA.
		xAndGammaReads := numCTAs * 2 * (h * 2)
		outWrites := inter * 2
		globalBytes = weightBytes + xAndGammaReads + outWrites
	}

	return globalBytes, sharedBytes
}

// EnumerateSearchSpace returns the canonical 15-candidate megakernel search space
// spanning FusionDimension x TilingDimension x LaunchDimension plus the 3
// injected CandidateMutantKind controls.
func EnumerateSearchSpace(w *SyntheticSearchWorkload) []SearchCandidate {
	if w == nil {
		defaultW, err := DefaultSyntheticGatedMLPWorkload()
		if err == nil {
			w = defaultW
		} else {
			w = &SyntheticSearchWorkload{HiddenSize: 256, InterSize: 512, RMSEps: 1e-5}
		}
	}

	specs := []struct {
		id      string
		desc    string
		fusion  FusionDimension
		tiling  TilingDimension
		threads int
		mutant  CandidateMutantKind
	}{
		{
			id:      "cand_01_unfused_scalar_1row_t64",
			desc:    "Unfused 3-launch baseline, scalar uint16 loads, 1 row/CTA, 64 threads",
			fusion:  SearchFusionUnfused,
			tiling:  SearchTileScalar1Row,
			threads: 64,
			mutant:  MutantNone,
		},
		{
			id:      "cand_02_unfused_vec4_1row_t128",
			desc:    "Unfused 3-launch, uint2 (4xBF16) loads, 1 row/CTA, 128 threads",
			fusion:  SearchFusionUnfused,
			tiling:  SearchTileVec4BF16_1Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_03_unfused_vec8_1row_t128",
			desc:    "Unfused 3-launch, uint4 (8xBF16) loads + shared x staging, 1 row/CTA, 128 threads",
			fusion:  SearchFusionUnfused,
			tiling:  SearchTileVec8BF16_1Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_04_unfused_vec8_2row_t256",
			desc:    "Unfused 3-launch, uint4 (8xBF16) loads + shared x staging, 2 rows/CTA, 256 threads",
			fusion:  SearchFusionUnfused,
			tiling:  SearchTileVec8BF16_2Row,
			threads: 256,
			mutant:  MutantNone,
		},
		{
			id:      "cand_05_fused_gu_scalar_1row_t64",
			desc:    "Fused Gate+Up+SwiGLU, scalar uint16 loads, 1 row/CTA, 64 threads",
			fusion:  SearchFusionGateUpSwiGLU,
			tiling:  SearchTileScalar1Row,
			threads: 64,
			mutant:  MutantNone,
		},
		{
			id:      "cand_06_fused_gu_vec4_1row_t128",
			desc:    "Fused Gate+Up+SwiGLU, uint2 (4xBF16) loads, 1 row/CTA, 128 threads",
			fusion:  SearchFusionGateUpSwiGLU,
			tiling:  SearchTileVec4BF16_1Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_07_fused_gu_vec8_1row_t128",
			desc:    "Fused Gate+Up+SwiGLU, uint4 (8xBF16) loads + shared x staging, 1 row/CTA, 128 threads",
			fusion:  SearchFusionGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_1Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_08_fused_gu_vec8_2row_t128",
			desc:    "Fused Gate+Up+SwiGLU, uint4 (8xBF16) loads + shared x reuse, 2 rows/CTA, 128 threads",
			fusion:  SearchFusionGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_2Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_09_fused_gu_vec8_4row_t256",
			desc:    "Fused Gate+Up+SwiGLU, uint4 (8xBF16) loads + shared x reuse, 4 rows/CTA, 256 threads",
			fusion:  SearchFusionGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_4Row,
			threads: 256,
			mutant:  MutantNone,
		},
		{
			id:      "cand_10_fused_norm_gu_vec8_1row_t64",
			desc:    "Fused RMSNorm+Gate+Up+SwiGLU in shared memory, uint4 (8xBF16), 1 row/CTA, 64 threads",
			fusion:  SearchFusionRMSNormGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_1Row,
			threads: 64,
			mutant:  MutantNone,
		},
		{
			id:      "cand_11_fused_norm_gu_vec8_2row_t128",
			desc:    "Fused RMSNorm+Gate+Up+SwiGLU in shared memory, uint4 (8xBF16), 2 rows/CTA, 128 threads",
			fusion:  SearchFusionRMSNormGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_2Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_12_fused_norm_gu_vec8_4row_t128",
			desc:    "Fused RMSNorm+Gate+Up+SwiGLU in shared memory, uint4 (8xBF16), 4 rows/CTA, 128 threads",
			fusion:  SearchFusionRMSNormGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_4Row,
			threads: 128,
			mutant:  MutantNone,
		},
		{
			id:      "cand_13_mutant_wrong_col_stride",
			desc:    "Injected mutant: perturbs weight column stride by -8 (compiles cleanly, fails NumericalContract)",
			fusion:  SearchFusionGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_1Row,
			threads: 128,
			mutant:  MutantWrongColumnStride,
		},
		{
			id:      "cand_14_mutant_drop_warp_reduction",
			desc:    "Injected mutant: skips cross-warp shared-memory reduction (compiles cleanly, fails NumericalContract)",
			fusion:  SearchFusionRMSNormGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_2Row,
			threads: 128,
			mutant:  MutantDropWarpReduction,
		},
		{
			id:      "cand_15_mutant_corrupt_readonly_x",
			desc:    "Injected mutant: scribbles over read-only input buffer x and latches d_fault=1 (caught by MutableStateSandbox)",
			fusion:  SearchFusionRMSNormGateUpSwiGLU,
			tiling:  SearchTileVec8BF16_4Row,
			threads: 128,
			mutant:  MutantCorruptReadOnlyInput,
		},
	}

	candidates := make([]SearchCandidate, 0, len(specs))
	for _, sp := range specs {
		syms := sp.fusion.KernelSymbols()
		var aux []string
		if len(syms) > 1 {
			aux = syms[1:]
		}
		cand := SearchCandidate{
			ID:               sp.id,
			Description:      sp.desc,
			Fusion:           sp.fusion,
			Tiling:           sp.tiling,
			Launch:           LaunchDimension{BlockThreads: sp.threads},
			Mutant:           sp.mutant,
			EntrySymbol:      sp.fusion.EntrySymbol(),
			AuxiliarySymbols: aux,
			AccumOrder:       AccumBlockTree,
			QualState:        QualStateHardwarePending,
		}
		src, geom, err := GenerateCandidateCUDASource(&cand, w)
		if err == nil {
			cand.Geometry = geom
			cand.Provenance.SourceCode = src
			cand.Provenance.SourceSHA256 = ComputeStringSHA256Hex(src)
		}
		candidates = append(candidates, cand)
	}
	return candidates
}

// GenerateCandidateCUDASource generates a standalone, nvcc/nvrtc-compilable
// CUDA C++ source file specialized for cand's fusion boundary, vector load
// type (unsigned short, uint2, uint4), rows-per-CTA (1, 2, 4), blockDim.x
// (64, 128, 256), shared-memory staging buffer size, and mutant injection.
func GenerateCandidateCUDASource(cand *SearchCandidate, w *SyntheticSearchWorkload) (string, LaunchGeometry, error) {
	if cand == nil {
		return "", LaunchGeometry{}, errors.New("generate candidate cuda source: nil candidate")
	}
	if !cand.Fusion.Valid() {
		return "", LaunchGeometry{}, fmt.Errorf("generate candidate cuda source: invalid fusion dimension %q", cand.Fusion)
	}
	if !cand.Tiling.Valid() {
		return "", LaunchGeometry{}, fmt.Errorf("generate candidate cuda source: invalid tiling dimension %q", cand.Tiling)
	}
	if !cand.Launch.Valid() {
		return "", LaunchGeometry{}, fmt.Errorf("generate candidate cuda source: invalid launch BlockThreads %d (want 64, 128, or 256)", cand.Launch.BlockThreads)
	}
	if !cand.Mutant.Valid() {
		return "", LaunchGeometry{}, fmt.Errorf("generate candidate cuda source: invalid mutant kind %q", cand.Mutant)
	}
	if w == nil || w.HiddenSize <= 0 || w.InterSize <= 0 {
		return "", LaunchGeometry{}, errors.New("generate candidate cuda source: invalid or nil workload")
	}

	rowsPerCTA := cand.Tiling.RowsPerCTA()
	gridX := uint32((w.InterSize + rowsPerCTA - 1) / rowsPerCTA)
	blockX := uint32(cand.Launch.BlockThreads)
	warpsPerCTA := cand.Launch.WarpsPerCTA()
	vecElems := cand.Tiling.VectorWidthElements()
	stageX := 0
	if cand.Tiling.UsesSharedXStaging() || cand.Fusion == SearchFusionRMSNormGateUpSwiGLU {
		stageX = 1
	}

	strideDelta := 0
	if cand.Mutant == MutantWrongColumnStride {
		strideDelta = -8
	}
	dropWarpRed := 0
	if cand.Mutant == MutantDropWarpReduction {
		dropWarpRed = 1
	}
	corruptRO := 0
	if cand.Mutant == MutantCorruptReadOnlyInput {
		corruptRO = 1
	}

	geom := LaunchGeometry{
		GridX:            gridX,
		GridY:            1,
		GridZ:            1,
		BlockX:           blockX,
		BlockY:           1,
		BlockZ:           1,
		DynamicSMEMBytes: 0,
		LaunchesPerStep:  cand.Fusion.LaunchesPerStep(),
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "// Auto-generated model-agnostic CUDA C++ megakernel search candidate.\n")
	fmt.Fprintf(&sb, "// Candidate ID : %s\n", cand.ID)
	fmt.Fprintf(&sb, "// Fusion       : %s (entry: %s, launches: %d)\n", cand.Fusion, cand.Fusion.EntrySymbol(), geom.LaunchesPerStep)
	fmt.Fprintf(&sb, "// Tiling       : %s (vec_type: %s, vec_elems: %d, rows_per_cta: %d)\n",
		cand.Tiling, cand.Tiling.CUDAVectorType(), vecElems, rowsPerCTA)
	fmt.Fprintf(&sb, "// Launch       : grid=(%d,1,1) block=(%d,1,1) warps=%d\n", geom.GridX, geom.BlockX, warpsPerCTA)
	fmt.Fprintf(&sb, "// Mutant       : %s\n\n", cand.Mutant)

	sb.WriteString(`#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

struct __align__(2) __nv_bfloat16 {
    unsigned short __x;
};

struct __align__(4) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
};

__device__ __forceinline__ float __bfloat162float(__nv_bfloat16 a) {
    return __uint_as_float(static_cast<unsigned int>(a.__x) << 16);
}

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
    unsigned int bits = __float_as_uint(f);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        __nv_bfloat16 nan_val = {0x7fffU};
        return nan_val;
    }
    unsigned int rounding_bias = 0x00007fffU + ((bits >> 16) & 1U);
    __nv_bfloat16 res = {static_cast<unsigned short>((bits + rounding_bias) >> 16)};
    return res;
}

__device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 a) {
    float2 res;
    res.x = __bfloat162float(a.x);
    res.y = __bfloat162float(a.y);
    return res;
}
#else
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#endif

`)

	fmt.Fprintf(&sb, "#define MK_CAND_BLOCK_THREADS %d\n", cand.Launch.BlockThreads)
	fmt.Fprintf(&sb, "#define MK_CAND_WARPS_PER_CTA %d\n", warpsPerCTA)
	fmt.Fprintf(&sb, "#define MK_CAND_ROWS_PER_CTA %d\n", rowsPerCTA)
	fmt.Fprintf(&sb, "#define MK_CAND_VEC_ELEMS %d\n", vecElems)
	fmt.Fprintf(&sb, "#define MK_CAND_STAGE_X %d\n", stageX)
	fmt.Fprintf(&sb, "#define MK_CAND_HIDDEN_SIZE %d\n", w.HiddenSize)
	fmt.Fprintf(&sb, "#define MK_CAND_INTER_SIZE %d\n", w.InterSize)
	fmt.Fprintf(&sb, "#define MK_CAND_STRIDE_DELTA (%d)\n", strideDelta)
	fmt.Fprintf(&sb, "#define MK_CAND_DROP_WARP_RED %d\n", dropWarpRed)
	fmt.Fprintf(&sb, "#define MK_CAND_CORRUPT_RO_INPUT %d\n\n", corruptRO)

	sb.WriteString(`namespace mk_cand_device {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float cta_reduce_sum(float val, float* smem_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem_red[warp] = val;
    }
    __syncthreads();
#if MK_CAND_DROP_WARP_RED
    return smem_red[0];
#else
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < MK_CAND_WARPS_PER_CTA) ? smem_red[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem_red[0] = total;
        }
    }
    __syncthreads();
    return smem_red[0];
#endif
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dot1_bf16_u16(unsigned short w_bits, unsigned short x_bits) {
    __nv_bfloat16 wb = *reinterpret_cast<const __nv_bfloat16*>(&w_bits);
    __nv_bfloat16 xb = *reinterpret_cast<const __nv_bfloat16*>(&x_bits);
    return __bfloat162float(wb) * __bfloat162float(xb);
}

__device__ __forceinline__ float dot4_bf16_uint2(uint2 w_vec, uint2 x_vec) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 wf = __bfloat1622float2(w2[i]);
        float2 xf = __bfloat1622float2(x2[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot8_bf16_uint4(uint4 w_vec, uint4 x_vec) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(w2[i]);
        float2 xf = __bfloat1622float2(x2[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float thread_partial_dot(
    const __nv_bfloat16* __restrict__ w_row,
    const __nv_bfloat16* __restrict__ x_vec,
    int k_cols
) {
    float acc = 0.0f;
#if MK_CAND_VEC_ELEMS == 8
    int k_vec = k_cols >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_vec);
    for (int idx = threadIdx.x; idx < k_vec; idx += MK_CAND_BLOCK_THREADS) {
        acc += dot8_bf16_uint4(w4[idx], x4[idx]);
    }
#elif MK_CAND_VEC_ELEMS == 4
    int k_vec = k_cols >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(w_row);
    const uint2* x2 = reinterpret_cast<const uint2*>(x_vec);
    for (int idx = threadIdx.x; idx < k_vec; idx += MK_CAND_BLOCK_THREADS) {
        acc += dot4_bf16_uint2(w2[idx], x2[idx]);
    }
#else
    for (int idx = threadIdx.x; idx < k_cols; idx += MK_CAND_BLOCK_THREADS) {
        acc = fmaf(__bfloat162float(w_row[idx]), __bfloat162float(x_vec[idx]), acc);
    }
#endif
    return acc;
}

} // namespace mk_cand_device

`)

	switch cand.Fusion {
	case SearchFusionUnfused:
		sb.WriteString(`extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_gate_proj(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ norm_x,
    __nv_bfloat16* __restrict__ gate_out,
    int inter_dim,
    int k_cols,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
#if MK_CAND_CORRUPT_RO_INPUT
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const_cast<__nv_bfloat16*>(norm_x)[0] = __float2bfloat16_rn(-999.0f);
        if (d_fault != nullptr) {
            *d_fault = 1;
        }
    }
#endif
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
#if MK_CAND_STAGE_X
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        smem_x[k] = norm_x[k];
    }
    __syncthreads();
    const __nv_bfloat16* x_src = smem_x;
#else
    const __nv_bfloat16* x_src = norm_x;
#endif

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* w_row = w_gate + static_cast<size_t>(row) * eff_stride;
            float partial = mk_cand_device::thread_partial_dot(w_row, x_src, k_cols);
            float total = mk_cand_device::cta_reduce_sum(partial, smem_red);
            if (threadIdx.x == 0) {
                gate_out[row] = __float2bfloat16_rn(total);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_up_proj(
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ norm_x,
    __nv_bfloat16* __restrict__ up_out,
    int inter_dim,
    int k_cols,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
#if MK_CAND_STAGE_X
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        smem_x[k] = norm_x[k];
    }
    __syncthreads();
    const __nv_bfloat16* x_src = smem_x;
#else
    const __nv_bfloat16* x_src = norm_x;
#endif

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* w_row = w_up + static_cast<size_t>(row) * eff_stride;
            float partial = mk_cand_device::thread_partial_dot(w_row, x_src, k_cols);
            float total = mk_cand_device::cta_reduce_sum(partial, smem_red);
            if (threadIdx.x == 0) {
                up_out[row] = __float2bfloat16_rn(total);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_swiglu_mul(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    __nv_bfloat16* __restrict__ y_out,
    int inter_dim,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    for (int i = idx; i < inter_dim; i += static_cast<int>(gridDim.x * blockDim.x)) {
        float g = __bfloat162float(gate_in[i]);
        float u = __bfloat162float(up_in[i]);
        y_out[i] = __float2bfloat16_rn(mk_cand_device::silu_f32(g) * u);
    }
}
`)

	case SearchFusionGateUpSwiGLU:
		sb.WriteString(`extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_fused_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ norm_x,
    __nv_bfloat16* __restrict__ y_out,
    int inter_dim,
    int k_cols,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
#if MK_CAND_CORRUPT_RO_INPUT
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const_cast<__nv_bfloat16*>(norm_x)[0] = __float2bfloat16_rn(-999.0f);
        if (d_fault != nullptr) {
            *d_fault = 1;
        }
    }
#endif
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
#if MK_CAND_STAGE_X
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        smem_x[k] = norm_x[k];
    }
    __syncthreads();
    const __nv_bfloat16* x_src = smem_x;
#else
    const __nv_bfloat16* x_src = norm_x;
#endif

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* wg_row = w_gate + static_cast<size_t>(row) * eff_stride;
            const __nv_bfloat16* wu_row = w_up + static_cast<size_t>(row) * eff_stride;
            float g_partial = mk_cand_device::thread_partial_dot(wg_row, x_src, k_cols);
            float u_partial = mk_cand_device::thread_partial_dot(wu_row, x_src, k_cols);
            float g_tot = mk_cand_device::cta_reduce_sum(g_partial, smem_red);
            float u_tot = mk_cand_device::cta_reduce_sum(u_partial, smem_red);
            if (threadIdx.x == 0) {
                float act = mk_cand_device::silu_f32(g_tot) * u_tot;
                y_out[row] = __float2bfloat16_rn(act);
            }
        }
    }
}
`)

	case SearchFusionRMSNormGateUpSwiGLU:
		sb.WriteString(`extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_fused_rmsnorm_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_gamma,
    __nv_bfloat16* __restrict__ y_out,
    int inter_dim,
    int k_cols,
    float rms_eps,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
#if MK_CAND_CORRUPT_RO_INPUT
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const_cast<__nv_bfloat16*>(x)[0] = __float2bfloat16_rn(-999.0f);
        if (d_fault != nullptr) {
            *d_fault = 1;
        }
    }
#endif
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];

    // Cooperative RMSNorm(x, norm_gamma) staged directly into shared memory smem_x.
    float sq_sum = 0.0f;
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        float xv = __bfloat162float(x[k]);
        sq_sum = fmaf(xv, xv, sq_sum);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq_sum = mk_cand_device::warp_reduce_sum(sq_sum);
    if (lane == 0) {
        smem_red[warp] = sq_sum;
    }
    __syncthreads();
    if (warp == 0) {
        float tot_sq = (lane < MK_CAND_WARPS_PER_CTA) ? smem_red[lane] : 0.0f;
        tot_sq = mk_cand_device::warp_reduce_sum(tot_sq);
        if (lane == 0) {
            smem_red[0] = rsqrtf(tot_sq / static_cast<float>(k_cols) + rms_eps);
        }
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        float xv = __bfloat162float(x[k]);
        float gv = __bfloat162float(norm_gamma[k]);
        smem_x[k] = __float2bfloat16_rn(xv * inv_rms * gv);
    }
    __syncthreads();

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* wg_row = w_gate + static_cast<size_t>(row) * eff_stride;
            const __nv_bfloat16* wu_row = w_up + static_cast<size_t>(row) * eff_stride;
            float g_partial = mk_cand_device::thread_partial_dot(wg_row, smem_x, k_cols);
            float u_partial = mk_cand_device::thread_partial_dot(wu_row, smem_x, k_cols);
            float g_tot = mk_cand_device::cta_reduce_sum(g_partial, smem_red);
            float u_tot = mk_cand_device::cta_reduce_sum(u_partial, smem_red);
            if (threadIdx.x == 0) {
                float act = mk_cand_device::silu_f32(g_tot) * u_tot;
                y_out[row] = __float2bfloat16_rn(act);
            }
        }
    }
}
`)
	}

	// Include the companion down-projection + residual epilogue kernel so every
	// candidate module can also execute the full gated-MLP + residual block on GPU.
	sb.WriteString(`
extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_down_residual(
    const __nv_bfloat16* __restrict__ w_down,
    const __nv_bfloat16* __restrict__ swiglu_in,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ y_final,
    int hidden_dim,
    int inter_dim,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = static_cast<int>(blockIdx.x);
    if (row >= hidden_dim) {
        return;
    }
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
    const __nv_bfloat16* wd_row = w_down + static_cast<size_t>(row) * inter_dim;
    float partial = mk_cand_device::thread_partial_dot(wd_row, swiglu_in, inter_dim);
    float dot = mk_cand_device::cta_reduce_sum(partial, smem_red);
    if (threadIdx.x == 0) {
        float r = __bfloat162float(residual_in[row]);
        y_final[row] = __float2bfloat16_rn(r + dot);
    }
}
`)

	src := sb.String()
	srcHash := ComputeStringSHA256Hex(src)
	globalBytes, sharedBytes := EstimateCandidateTraffic(cand, w)

	cand.EntrySymbol = cand.Fusion.EntrySymbol()
	cand.Geometry = geom
	cand.Provenance = ExecutableProvenance{
		CandidateID:      cand.ID,
		EntrySymbol:      cand.EntrySymbol,
		CUDAArch:         "sm_90a",
		SourceCode:       src,
		SourceSHA256:     srcHash,
		Geometry:         geom,
		GlobalBytesMoved: globalBytes,
		SharedBytesUsed:  sharedBytes,
		VectorWidthBytes: cand.Tiling.VectorWidthBytes(),
	}

	return src, geom, nil
}

// simulateCTARowDot computes a single row's dot product using the candidate's
// exact vectorization width, thread count, column stride perturbation, and
// warp/CTA reduction tree.
func simulateCTARowDot(wSlice []float32, xSlice []float32, row, cols int, cand *SearchCandidate) float32 {
	if cand == nil || cand.Mutant == MutantNone {
		rowBase := row * cols
		var acc float32
		for k := 0; k < cols; k++ {
			wIdx := rowBase + k
			var wf float32
			if wIdx >= 0 && wIdx < len(wSlice) {
				wf = wSlice[wIdx]
			}
			acc = float32(math.FMA(float64(wf), float64(xSlice[k]), float64(acc)))
		}
		return acc
	}

	threads := cand.Launch.BlockThreads
	if threads <= 0 {
		threads = 128
	}
	numWarps := threads / 32
	vecElems := cand.Tiling.VectorWidthElements()

	stride := cols
	if cand.Mutant == MutantWrongColumnStride && cols > 8 {
		stride = cols - 8
	}
	rowBase := row * stride

	threadSums := make([]float32, threads)
	numVecs := cols / vecElems
	for idx := 0; idx < numVecs; idx++ {
		tid := idx % threads
		base := idx * vecElems
		var vecAcc float32
		for v := 0; v < vecElems; v++ {
			wIdx := rowBase + base + v
			var wf float32
			if wIdx >= 0 && wIdx < len(wSlice) {
				wf = wSlice[wIdx]
			}
			xf := xSlice[base+v]
			vecAcc = float32(math.FMA(float64(wf), float64(xf), float64(vecAcc)))
		}
		threadSums[tid] += vecAcc
	}

	var smemRed [32]float32
	for w := 0; w < numWarps; w++ {
		var lanes [32]float32
		for l := 0; l < 32; l++ {
			lanes[l] = threadSums[w*32+l]
		}
		for offset := 16; offset > 0; offset >>= 1 {
			for l := 0; l < offset; l++ {
				lanes[l] += lanes[l+offset]
			}
		}
		smemRed[w] = lanes[0]
	}

	if cand.Mutant == MutantDropWarpReduction {
		return smemRed[0]
	}

	var warp0 [32]float32
	for l := 0; l < numWarps; l++ {
		warp0[l] = smemRed[l]
	}
	for offset := 16; offset > 0; offset >>= 1 {
		for l := 0; l < offset; l++ {
			warp0[l] += warp0[l+offset]
		}
	}
	return warp0[0]
}

// ExecuteCandidateHost executes a bit-accurate host simulation of cand on
// workload w, interacting with sandbox (if non-nil) to test mutable-state
// protection and transactional rollback.
func ExecuteCandidateHost(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	sandbox *MutableStateSandbox,
) (swigluOut []float32, finalYOut []float32, faultWord int32, err error) {
	if cand == nil {
		return nil, nil, 1, errors.New("execute candidate host: nil candidate")
	}
	if w == nil {
		return nil, nil, 1, errors.New("execute candidate host: nil workload")
	}

	// If MutantCorruptReadOnlyInput is active, simulate the rogue write into
	// read-only input buffer "x" and latch d_fault = 1.
	if cand.Mutant == MutantCorruptReadOnlyInput {
		faultWord = 1
		if sandbox != nil {
			if xBuf, ok := sandbox.Buffer("x"); ok && len(xBuf.Data) >= 2 {
				binary.LittleEndian.PutUint16(xBuf.Data[0:2], EncodeBF16(-999.0))
			}
			if faultBuf, ok := sandbox.Buffer("d_fault"); ok && len(faultBuf.Data) >= 4 {
				binary.LittleEndian.PutUint32(faultBuf.Data[0:4], 1)
			}
			if posBuf, ok := sandbox.Buffer("d_pos"); ok && len(posBuf.Data) >= 4 {
				binary.LittleEndian.PutUint32(posBuf.Data[0:4], 9999)
			}
		}
	}

	// Stage or compute normalized input normX.
	normX := make([]float32, w.HiddenSize)
	if cand.Fusion == SearchFusionRMSNormGateUpSwiGLU && cand.Mutant != MutantNone {
		var sqTerms = make([]float32, w.HiddenSize)
		for k := 0; k < w.HiddenSize; k++ {
			xv := w.X[k]
			if cand.Mutant == MutantCorruptReadOnlyInput && k == 0 {
				xv = DecodeBF16(EncodeBF16(-999.0))
			}
			sqTerms[k] = xv * xv
		}
		totSq := ReduceFloat32WithOrder(sqTerms, AccumBlockTree, cand.Launch.BlockThreads)
		invRMS := float32(1.0 / math.Sqrt(float64(totSq)/float64(w.HiddenSize)+float64(w.RMSEps)))
		for k := 0; k < w.HiddenSize; k++ {
			xv := w.X[k]
			if cand.Mutant == MutantCorruptReadOnlyInput && k == 0 {
				xv = DecodeBF16(EncodeBF16(-999.0))
			}
			normX[k] = DecodeBF16(EncodeBF16(xv * invRMS * w.NormGamma[k]))
		}
	} else {
		copy(normX, w.NormX)
		if cand.Mutant == MutantCorruptReadOnlyInput && len(normX) > 0 {
			normX[0] = DecodeBF16(EncodeBF16(-999.0))
		}
	}

	swigluOut = make([]float32, w.InterSize)
	for row := 0; row < w.InterSize; row++ {
		gDot := simulateCTARowDot(w.WGate, normX, row, w.HiddenSize, cand)
		uDot := simulateCTARowDot(w.WUp, normX, row, w.HiddenSize, cand)

		switch cand.Fusion {
		case SearchFusionUnfused:
			// Unfused path quantizes intermediate gate and up to BF16 in global memory.
			gBF := DecodeBF16(EncodeBF16(gDot))
			uBF := DecodeBF16(EncodeBF16(uDot))
			silu := gBF / float32(1.0+math.Exp(float64(-gBF)))
			swigluOut[row] = DecodeBF16(EncodeBF16(silu * uBF))

		case SearchFusionGateUpSwiGLU, SearchFusionRMSNormGateUpSwiGLU:
			silu := gDot / float32(1.0+math.Exp(float64(-gDot)))
			swigluOut[row] = DecodeBF16(EncodeBF16(silu * uDot))
		}
	}

	finalYOut = make([]float32, w.HiddenSize)
	for h := 0; h < w.HiddenSize; h++ {
		dDot := simulateCTARowDot(w.WDown, swigluOut, h, w.InterSize, cand)
		finalYOut[h] = DecodeBF16(EncodeBF16(w.R[h] + dDot))
	}

	if sandbox != nil {
		if ySwiGLU, ok := sandbox.Buffer("y_swiglu"); ok && len(ySwiGLU.Data) == w.InterSize*2 {
			for i, v := range swigluOut {
				binary.LittleEndian.PutUint16(ySwiGLU.Data[i*2:(i+1)*2], EncodeBF16(v))
			}
		}
		if yFinal, ok := sandbox.Buffer("y_final"); ok && len(yFinal.Data) == w.HiddenSize*2 {
			for i, v := range finalYOut {
				binary.LittleEndian.PutUint16(yFinal.Data[i*2:(i+1)*2], EncodeBF16(v))
			}
		}
		if posBuf, ok := sandbox.Buffer("d_pos"); ok && len(posBuf.Data) >= 4 && cand.Mutant == MutantNone {
			cur := binary.LittleEndian.Uint32(posBuf.Data[0:4])
			binary.LittleEndian.PutUint32(posBuf.Data[0:4], cur+1)
		}
	}

	return swigluOut, finalYOut, faultWord, nil
}
