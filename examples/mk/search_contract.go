package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"sort"
	"strings"
)

// ErrHardwarePending is returned when a candidate or capability has been
// verified on the host (syntax/PTX/contract simulation) but has not yet been
// executed and timed on target GPU hardware.
var ErrHardwarePending = errors.New("native qualification pending: hardware execution not yet run")

// QualificationState classifies the verification and hardware-measurement
// status of a generated kernel candidate.
type QualificationState string

const (
	// QualStateHostVerified indicates the candidate passed host-side numerical
	// and mutable-state contracts, with native hardware execution still pending.
	QualStateHostVerified QualificationState = "host_verified"

	// QualStateNativeMeasured indicates the candidate was compiled, launched,
	// numerically verified, and timed on real target GPU hardware.
	QualStateNativeMeasured QualificationState = "native_measured"

	// QualStateHardwarePending indicates native GPU execution has not yet run.
	QualStateHardwarePending QualificationState = "hardware_pending"

	// QualStateRejected indicates the candidate violated the compilation,
	// numerical behavior, or mutable-state contract and was disqualified.
	QualStateRejected QualificationState = "rejected"
)

// Valid reports whether s is a recognized QualificationState.
func (s QualificationState) Valid() bool {
	switch s {
	case QualStateHostVerified, QualStateNativeMeasured, QualStateHardwarePending, QualStateRejected:
		return true
	default:
		return false
	}
}

// IsQualified reports whether the state represents a non-rejected candidate
// that passed host or native verification.
func (s QualificationState) IsQualified() bool {
	return s == QualStateHostVerified || s == QualStateNativeMeasured
}

// NativeStatusError returns nil only when s == QualStateNativeMeasured,
// ErrHardwarePending when hardware execution has not yet occurred, or a
// rejection error when s == QualStateRejected.
func (s QualificationState) NativeStatusError() error {
	switch s {
	case QualStateNativeMeasured:
		return nil
	case QualStateHostVerified, QualStateHardwarePending:
		return ErrHardwarePending
	case QualStateRejected:
		return errors.New("candidate rejected by contract verification")
	default:
		return fmt.Errorf("unknown qualification state %q", s)
	}
}

// AccumulationOrder specifies the floating-point reduction tree topology used
// by a kernel or reference evaluator.
type AccumulationOrder string

const (
	// AccumSequential accumulates elements strictly left-to-right (k = 0..K-1).
	AccumSequential AccumulationOrder = "sequential"

	// AccumWarpShuffle32 accumulates across 32 warp lanes followed by a
	// 5-step butterfly/down-shuffle tree reduction (offsets 16, 8, 4, 2, 1).
	AccumWarpShuffle32 AccumulationOrder = "warp_shuffle_32"

	// AccumBlockTree accumulates strided elements per thread across BlockThreads,
	// reduces each 32-lane warp via shuffle tree, and reduces warp sums in warp 0.
	AccumBlockTree AccumulationOrder = "block_tree"
)

// Valid reports whether o is a recognized AccumulationOrder.
func (o AccumulationOrder) Valid() bool {
	switch o {
	case AccumSequential, AccumWarpShuffle32, AccumBlockTree:
		return true
	default:
		return false
	}
}

// ReduceFloat32WithOrder reduces products using the specified accumulation tree
// topology so host reference evaluation can match warp/CTA reduction trees.
func ReduceFloat32WithOrder(terms []float32, order AccumulationOrder, blockThreads int) float32 {
	if len(terms) == 0 {
		return 0
	}
	switch order {
	case AccumSequential:
		var acc float32
		for _, v := range terms {
			acc += v
		}
		return acc

	case AccumWarpShuffle32:
		var lanes [32]float32
		for i, v := range terms {
			lanes[i&31] += v
		}
		for offset := 16; offset > 0; offset >>= 1 {
			for l := 0; l < offset; l++ {
				lanes[l] += lanes[l+offset]
			}
		}
		return lanes[0]

	case AccumBlockTree:
		if blockThreads <= 0 || blockThreads%32 != 0 || blockThreads > 1024 {
			blockThreads = 128
		}
		numWarps := blockThreads / 32
		threadSums := make([]float32, blockThreads)
		for i, v := range terms {
			threadSums[i%blockThreads] += v
		}
		warpSums := make([]float32, 32)
		for w := 0; w < numWarps; w++ {
			var lanes [32]float32
			base := w * 32
			for l := 0; l < 32; l++ {
				lanes[l] = threadSums[base+l]
			}
			for offset := 16; offset > 0; offset >>= 1 {
				for l := 0; l < offset; l++ {
					lanes[l] += lanes[l+offset]
				}
			}
			warpSums[w] = lanes[0]
		}
		for offset := 16; offset > 0; offset >>= 1 {
			for l := 0; l < offset; l++ {
				warpSums[l] += warpSums[l+offset]
			}
		}
		return warpSums[0]

	default:
		var acc float32
		for _, v := range terms {
			acc += v
		}
		return acc
	}
}

// NumericalContract defines the numerical accuracy, finiteness, accumulation-order,
// and device fault-latch invariants a candidate kernel must satisfy.
type NumericalContract struct {
	MaxAbsErr            float32           `json:"max_abs_err"`
	MaxRelErr            float32           `json:"max_rel_err"`
	MinCosine            float64           `json:"min_cosine"`
	BitExact             bool              `json:"bit_exact"`
	ReferenceAccumOrder  AccumulationOrder `json:"reference_accum_order"`
	RequireFinite        bool              `json:"require_finite"`
	RequireZeroFaultWord bool              `json:"require_zero_fault_word"`
}

// DefaultNumericalContract returns the standard BF16/FP32 numerical contract
// for megakernel candidate evaluation.
func DefaultNumericalContract() NumericalContract {
	return NumericalContract{
		MaxAbsErr:            2e-2,
		MaxRelErr:            5e-2,
		MinCosine:            0.999,
		BitExact:             false,
		ReferenceAccumOrder:  AccumBlockTree,
		RequireFinite:        true,
		RequireZeroFaultWord: true,
	}
}

// StrictBitExactContract returns a contract requiring 0-ULP bit-exact match
// under the specified ReferenceAccumOrder.
func StrictBitExactContract(order AccumulationOrder) NumericalContract {
	if !order.Valid() {
		order = AccumBlockTree
	}
	return NumericalContract{
		MaxAbsErr:            0,
		MaxRelErr:            0,
		MinCosine:            1.0,
		BitExact:             true,
		ReferenceAccumOrder:  order,
		RequireFinite:        true,
		RequireZeroFaultWord: true,
	}
}

// NumericalCheckResult summarizes the comparison of a candidate's output slice
// against the reference output under a NumericalContract.
type NumericalCheckResult struct {
	Passed           bool    `json:"passed"`
	FailureReason    string  `json:"failure_reason,omitempty"`
	MaxAbsDiff       float32 `json:"max_abs_diff"`
	MaxRelDiff       float32 `json:"max_rel_diff"`
	CosineSim        float64 `json:"cosine_sim"`
	ULPMatchCount    int     `json:"ulp_match_count"`
	TotalElements    int     `json:"total_elements"`
	MaxULPDiff       uint32  `json:"max_ulp_diff"`
	AllFinite        bool    `json:"all_finite"`
	NonFiniteCount   int     `json:"non_finite_count"`
	FaultWord        int32   `json:"fault_word"`
	FirstMismatchIdx int     `json:"first_mismatch_idx"`
}

func float32ULPDiff(a, b float32) uint32 {
	if math.IsNaN(float64(a)) || math.IsNaN(float64(b)) || math.IsInf(float64(a), 0) || math.IsInf(float64(b), 0) {
		return math.MaxUint32
	}
	if a == 0 && b == 0 {
		return 0
	}
	ia := int64(math.Float32bits(a))
	if ia < 0 {
		ia = -0x80000000 - ia
	}
	ib := int64(math.Float32bits(b))
	if ib < 0 {
		ib = -0x80000000 - ib
	}
	diff := ia - ib
	if diff < 0 {
		diff = -diff
	}
	if diff > math.MaxUint32 {
		return math.MaxUint32
	}
	return uint32(diff)
}

// VerifyNumericalContract compares got against want and evaluates all accuracy,
// finiteness, ULP, cosine similarity, and device fault-word invariants.
func VerifyNumericalContract(got, want []float32, faultWord int32, contract NumericalContract) NumericalCheckResult {
	res := NumericalCheckResult{
		TotalElements:    len(want),
		AllFinite:        true,
		FaultWord:        faultWord,
		FirstMismatchIdx: -1,
	}

	var reasons []string
	if contract.RequireZeroFaultWord && faultWord != 0 {
		reasons = append(reasons, fmt.Sprintf("device fault word non-zero: got %d, want 0", faultWord))
	}

	if len(got) != len(want) {
		reasons = append(reasons, fmt.Sprintf("output length mismatch: got %d, want %d", len(got), len(want)))
		res.Passed = false
		res.FailureReason = strings.Join(reasons, "; ")
		return res
	}
	if len(want) == 0 {
		reasons = append(reasons, "empty output slice")
		res.Passed = false
		res.FailureReason = strings.Join(reasons, "; ")
		return res
	}

	var dotProd, normGotSq, normWantSq float64
	for i := range want {
		g := got[i]
		w := want[i]
		gf := float64(g)
		wf := float64(w)

		gFinite := !math.IsNaN(gf) && !math.IsInf(gf, 0)
		wFinite := !math.IsNaN(wf) && !math.IsInf(wf, 0)
		if !gFinite || !wFinite {
			res.AllFinite = false
			res.NonFiniteCount++
			if res.FirstMismatchIdx < 0 {
				res.FirstMismatchIdx = i
			}
			continue
		}

		ulp := float32ULPDiff(g, w)
		if ulp == 0 {
			res.ULPMatchCount++
		} else if res.FirstMismatchIdx < 0 && contract.BitExact {
			res.FirstMismatchIdx = i
		}
		if ulp > res.MaxULPDiff {
			res.MaxULPDiff = ulp
		}

		absDiff := float32(math.Abs(gf - wf))
		if absDiff > res.MaxAbsDiff {
			res.MaxAbsDiff = absDiff
		}
		denom := float32(math.Max(math.Abs(wf), 1e-2))
		relDiff := absDiff / denom
		if relDiff > res.MaxRelDiff {
			res.MaxRelDiff = relDiff
		}
		if res.FirstMismatchIdx < 0 && contract.MaxAbsErr > 0 && absDiff > contract.MaxAbsErr {
			res.FirstMismatchIdx = i
		}

		dotProd += gf * wf
		normGotSq += gf * gf
		normWantSq += wf * wf
	}

	if res.AllFinite {
		switch {
		case normGotSq == 0 && normWantSq == 0:
			res.CosineSim = 1.0
		case normGotSq == 0 || normWantSq == 0:
			res.CosineSim = 0.0
		default:
			res.CosineSim = dotProd / (math.Sqrt(normGotSq) * math.Sqrt(normWantSq))
		}
	}

	if contract.RequireFinite && !res.AllFinite {
		reasons = append(reasons, fmt.Sprintf("non-finite elements detected: %d/%d", res.NonFiniteCount, res.TotalElements))
	}
	if contract.BitExact && res.ULPMatchCount != res.TotalElements {
		reasons = append(reasons, fmt.Sprintf("bit-exact check failed (order=%s): %d/%d ULP matches, max_ulp_diff=%d, max_abs_diff=%.6g",
			contract.ReferenceAccumOrder, res.ULPMatchCount, res.TotalElements, res.MaxULPDiff, res.MaxAbsDiff))
	}
	if contract.MaxAbsErr > 0 && res.MaxAbsDiff > contract.MaxAbsErr {
		reasons = append(reasons, fmt.Sprintf("max_abs_diff %.6g exceeds contract limit %.6g", res.MaxAbsDiff, contract.MaxAbsErr))
	}
	if contract.MaxRelErr > 0 && res.MaxRelDiff > contract.MaxRelErr {
		reasons = append(reasons, fmt.Sprintf("max_rel_diff %.6g exceeds contract limit %.6g", res.MaxRelDiff, contract.MaxRelErr))
	}
	if contract.MinCosine > 0 && res.CosineSim < contract.MinCosine {
		reasons = append(reasons, fmt.Sprintf("cosine_sim %.6f below contract minimum %.6f", res.CosineSim, contract.MinCosine))
	}

	if len(reasons) > 0 {
		res.Passed = false
		res.FailureReason = strings.Join(reasons, "; ")
		return res
	}
	res.Passed = true
	return res
}

// BufferMutabilityRole classifies how a device/host buffer may be accessed
// during candidate kernel execution.
type BufferMutabilityRole string

const (
	// RoleReadOnly marks immutable buffers (weights, block scales, norm gamma, input x).
	// Any modification during kernel execution is a fatal contract violation.
	RoleReadOnly BufferMutabilityRole = "read_only"

	// RoleWriteOnly marks scratch/output buffers (e.g. output y) that are
	// zeroed before candidate execution and written by the candidate.
	RoleWriteOnly BufferMutabilityRole = "write_only"

	// RoleReadWriteTransactional marks stateful buffers (KV cache, residual state,
	// d_pos, d_fault) that are snapshotted before candidate execution and
	// automatically rolled back if the candidate fails numerical or state verification.
	RoleReadWriteTransactional BufferMutabilityRole = "read_write_transactional"
)

// Valid reports whether r is a recognized BufferMutabilityRole.
func (r BufferMutabilityRole) Valid() bool {
	switch r {
	case RoleReadOnly, RoleWriteOnly, RoleReadWriteTransactional:
		return true
	default:
		return false
	}
}

// ComputeFNV1a64 returns the 64-bit FNV-1a digest of data.
func ComputeFNV1a64(data []byte) uint64 {
	h := fnv.New64a()
	// hash.Hash.Write never returns an error, but check explicitly to satisfy no-blank-errors.
	if _, err := h.Write(data); err != nil {
		return 0
	}
	return h.Sum64()
}

// ComputeSHA256Hex returns the lowercase hexadecimal SHA-256 digest of data.
func ComputeSHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// ComputeStringSHA256Hex returns the lowercase hexadecimal SHA-256 digest of s.
func ComputeStringSHA256Hex(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

// MutableStateBuffer tracks a named memory buffer and its mutability contract.
type MutableStateBuffer struct {
	Name    string               `json:"name"`
	Role    BufferMutabilityRole `json:"role"`
	Data    []byte               `json:"-"`
	ByteLen int                  `json:"byte_len"`
	FNV1a64 uint64               `json:"fnv1a64"`
	SHA256  string               `json:"sha256"`
}

// MutableStateSnapshot captures pre-execution digests of all RoleReadOnly
// buffers and deep byte copies of all RoleReadOnly and RoleReadWriteTransactional
// buffers so any failed or rogue candidate can be cleanly rolled back.
type MutableStateSnapshot struct {
	ReadOnlyFNV1a       map[string]uint64 `json:"read_only_fnv1a"`
	ReadOnlySHA256      map[string]string `json:"read_only_sha256"`
	ReadOnlyCopies      map[string][]byte `json:"-"`
	TransactionalFNV1a  map[string]uint64 `json:"transactional_fnv1a"`
	TransactionalSHA256 map[string]string `json:"transactional_sha256"`
	TransactionalCopies map[string][]byte `json:"-"`
	WriteOnlySizes      map[string]int    `json:"write_only_sizes,omitempty"`
}

// MutableStateSandbox enforces BufferMutabilityRole invariants across candidate
// kernel runs and restores transactional/read-only state upon failure.
type MutableStateSandbox struct {
	buffers map[string]*MutableStateBuffer
	order   []string
}

// NewMutableStateSandbox constructs an empty MutableStateSandbox.
func NewMutableStateSandbox() *MutableStateSandbox {
	return &MutableStateSandbox{
		buffers: make(map[string]*MutableStateBuffer),
	}
}

func (s *MutableStateSandbox) ensureInit() {
	if s.buffers == nil {
		s.buffers = make(map[string]*MutableStateBuffer)
	}
}

// RegisterBuffer registers a named buffer slice with the given mutability role.
// The sandbox retains the slice header pointing to data so in-place mutations
// by a candidate are observed directly and rolled back in place when needed.
func (s *MutableStateSandbox) RegisterBuffer(name string, role BufferMutabilityRole, data []byte) {
	if s == nil {
		return
	}
	s.ensureInit()
	if _, exists := s.buffers[name]; !exists {
		s.order = append(s.order, name)
		sort.Strings(s.order)
	}
	s.buffers[name] = &MutableStateBuffer{
		Name:    name,
		Role:    role,
		Data:    data,
		ByteLen: len(data),
		FNV1a64: ComputeFNV1a64(data),
		SHA256:  ComputeSHA256Hex(data),
	}
}

// Buffer returns the registered MutableStateBuffer for name, if present.
func (s *MutableStateSandbox) Buffer(name string) (*MutableStateBuffer, bool) {
	if s == nil || s.buffers == nil {
		return nil, false
	}
	b, ok := s.buffers[name]
	return b, ok
}

// Buffers returns all registered buffers in deterministic name order.
func (s *MutableStateSandbox) Buffers() []*MutableStateBuffer {
	if s == nil || len(s.buffers) == 0 {
		return nil
	}
	out := make([]*MutableStateBuffer, 0, len(s.order))
	for _, name := range s.order {
		if b, ok := s.buffers[name]; ok {
			out = append(out, b)
		}
	}
	return out
}

// TakeSnapshot records FNV-1a and SHA-256 digests of all RoleReadOnly buffers,
// deep copies of all RoleReadOnly and RoleReadWriteTransactional buffers, and
// zeroes all RoleWriteOnly buffers prior to candidate execution.
func (s *MutableStateSandbox) TakeSnapshot() *MutableStateSnapshot {
	snap := &MutableStateSnapshot{
		ReadOnlyFNV1a:       make(map[string]uint64),
		ReadOnlySHA256:      make(map[string]string),
		ReadOnlyCopies:      make(map[string][]byte),
		TransactionalFNV1a:  make(map[string]uint64),
		TransactionalSHA256: make(map[string]string),
		TransactionalCopies: make(map[string][]byte),
		WriteOnlySizes:      make(map[string]int),
	}
	if s == nil || len(s.buffers) == 0 {
		return snap
	}

	for _, name := range s.order {
		buf := s.buffers[name]
		if buf == nil {
			continue
		}
		fnvSum := ComputeFNV1a64(buf.Data)
		shaSum := ComputeSHA256Hex(buf.Data)
		buf.ByteLen = len(buf.Data)
		buf.FNV1a64 = fnvSum
		buf.SHA256 = shaSum

		switch buf.Role {
		case RoleReadOnly:
			snap.ReadOnlyFNV1a[name] = fnvSum
			snap.ReadOnlySHA256[name] = shaSum
			cp := make([]byte, len(buf.Data))
			copy(cp, buf.Data)
			snap.ReadOnlyCopies[name] = cp

		case RoleReadWriteTransactional:
			snap.TransactionalFNV1a[name] = fnvSum
			snap.TransactionalSHA256[name] = shaSum
			cp := make([]byte, len(buf.Data))
			copy(cp, buf.Data)
			snap.TransactionalCopies[name] = cp

		case RoleWriteOnly:
			snap.WriteOnlySizes[name] = len(buf.Data)
			clear(buf.Data)
			buf.FNV1a64 = ComputeFNV1a64(buf.Data)
			buf.SHA256 = ComputeSHA256Hex(buf.Data)
		}
	}
	return snap
}

// VerifyAndRestoreOnFailure verifies that every RoleReadOnly buffer retains its
// exact pre-execution FNV-1a and SHA-256 digests from snap. If any RoleReadOnly
// buffer was mutated or if !candidatePassed, it restores all RoleReadOnly and
// RoleReadWriteTransactional buffers from snap and zeroes RoleWriteOnly buffers
// so subsequent candidates run against uncorrupted state.
func (s *MutableStateSandbox) VerifyAndRestoreOnFailure(snap *MutableStateSnapshot, candidatePassed bool) (stateViolation string, restored bool) {
	if s == nil || snap == nil {
		return "", false
	}

	var violations []string
	for _, name := range s.order {
		buf := s.buffers[name]
		if buf == nil || buf.Role != RoleReadOnly {
			continue
		}
		wantSHA, hasSHA := snap.ReadOnlySHA256[name]
		wantFNV := snap.ReadOnlyFNV1a[name]
		gotFNV := ComputeFNV1a64(buf.Data)
		gotSHA := ComputeSHA256Hex(buf.Data)
		buf.FNV1a64 = gotFNV
		buf.SHA256 = gotSHA

		if !hasSHA {
			violations = append(violations, fmt.Sprintf("read-only buffer %q missing from snapshot", name))
			continue
		}
		if gotSHA != wantSHA || gotFNV != wantFNV || !bytes.Equal(buf.Data, snap.ReadOnlyCopies[name]) {
			violations = append(violations, fmt.Sprintf(
				"read-only buffer %q corrupted during execution: sha256 got %s, want %s (fnv1a got 0x%016x, want 0x%016x)",
				name, gotSHA, wantSHA, gotFNV, wantFNV,
			))
		}
	}

	stateViolation = strings.Join(violations, "; ")
	if stateViolation != "" || !candidatePassed {
		for _, name := range s.order {
			buf := s.buffers[name]
			if buf == nil {
				continue
			}
			switch buf.Role {
			case RoleReadOnly:
				if saved, ok := snap.ReadOnlyCopies[name]; ok && len(buf.Data) == len(saved) {
					copy(buf.Data, saved)
					buf.FNV1a64 = snap.ReadOnlyFNV1a[name]
					buf.SHA256 = snap.ReadOnlySHA256[name]
				}
			case RoleReadWriteTransactional:
				if saved, ok := snap.TransactionalCopies[name]; ok && len(buf.Data) == len(saved) {
					copy(buf.Data, saved)
					buf.FNV1a64 = snap.TransactionalFNV1a[name]
					buf.SHA256 = snap.TransactionalSHA256[name]
				}
			case RoleWriteOnly:
				clear(buf.Data)
				buf.FNV1a64 = ComputeFNV1a64(buf.Data)
				buf.SHA256 = ComputeSHA256Hex(buf.Data)
			}
		}
		return stateViolation, true
	}

	// Candidate passed and no read-only state was violated; refresh transactional digests.
	for _, name := range s.order {
		buf := s.buffers[name]
		if buf == nil {
			continue
		}
		buf.FNV1a64 = ComputeFNV1a64(buf.Data)
		buf.SHA256 = ComputeSHA256Hex(buf.Data)
	}
	return "", false
}

// LaunchGeometry describes the CUDA grid/block dimensions, dynamic shared-memory
// allocation, and number of kernel launches per decode step for a candidate.
type LaunchGeometry struct {
	GridX            uint32 `json:"grid_x"`
	GridY            uint32 `json:"grid_y"`
	GridZ            uint32 `json:"grid_z"`
	BlockX           uint32 `json:"block_x"`
	BlockY           uint32 `json:"block_y"`
	BlockZ           uint32 `json:"block_z"`
	DynamicSMEMBytes uint32 `json:"dynamic_smem_bytes"`
	LaunchesPerStep  int    `json:"launches_per_step"`
}

// TotalThreadsPerCTA returns BlockX * BlockY * BlockZ.
func (g LaunchGeometry) TotalThreadsPerCTA() uint32 {
	bx := g.BlockX
	if bx == 0 {
		bx = 1
	}
	by := g.BlockY
	if by == 0 {
		by = 1
	}
	bz := g.BlockZ
	if bz == 0 {
		bz = 1
	}
	return bx * by * bz
}

// TotalCTAs returns GridX * GridY * GridZ.
func (g LaunchGeometry) TotalCTAs() uint32 {
	gx := g.GridX
	if gx == 0 {
		gx = 1
	}
	gy := g.GridY
	if gy == 0 {
		gy = 1
	}
	gz := g.GridZ
	if gz == 0 {
		gz = 1
	}
	return gx * gy * gz
}

// WarpsPerCTA returns the number of 32-lane warps per CTA.
func (g LaunchGeometry) WarpsPerCTA() uint32 {
	return (g.TotalThreadsPerCTA() + 31) / 32
}

// Validate checks that grid/block dimensions and launch count are positive and legal.
func (g LaunchGeometry) Validate() error {
	if g.GridX == 0 || g.GridY == 0 || g.GridZ == 0 {
		return fmt.Errorf("launch geometry: grid dimensions (%d, %d, %d) must be >= 1", g.GridX, g.GridY, g.GridZ)
	}
	if g.BlockX == 0 || g.BlockY == 0 || g.BlockZ == 0 {
		return fmt.Errorf("launch geometry: block dimensions (%d, %d, %d) must be >= 1", g.BlockX, g.BlockY, g.BlockZ)
	}
	threads := g.TotalThreadsPerCTA()
	if threads > 1024 || threads%32 != 0 {
		return fmt.Errorf("launch geometry: total CTA threads (%d) must be a multiple of 32 in [32, 1024]", threads)
	}
	if g.LaunchesPerStep <= 0 {
		return fmt.Errorf("launch geometry: LaunchesPerStep (%d) must be > 0", g.LaunchesPerStep)
	}
	return nil
}

// ExecutableProvenance records the cryptographic digests, source/PTX artifacts,
// launch geometry, and memory-traffic metrics of a compiled candidate kernel.
type ExecutableProvenance struct {
	CandidateID      string         `json:"candidate_id"`
	EntrySymbol      string         `json:"entry_symbol"`
	CUDAArch         string         `json:"cuda_arch"`
	SourceCode       string         `json:"source_code,omitempty"`
	SourceSHA256     string         `json:"source_sha256"`
	PTXCode          string         `json:"ptx_code,omitempty"`
	PTXSHA256        string         `json:"ptx_sha256,omitempty"`
	Geometry         LaunchGeometry `json:"geometry"`
	GlobalBytesMoved int64          `json:"global_bytes_moved"`
	SharedBytesUsed  int            `json:"shared_bytes_used"`
	VectorWidthBytes int            `json:"vector_width_bytes"`
}

// RoundingPolicy specifies the authoritative floating-point rounding mode
// required when materializing or storing tensor values.
type RoundingPolicy string

const (
	// RoundingBF16RNE rounds float32 values to bfloat16 using round-to-nearest-even.
	RoundingBF16RNE RoundingPolicy = "bf16_rne"

	// RoundingFP32IEEE preserves IEEE-754 binary32 round-to-nearest-even representation.
	RoundingFP32IEEE RoundingPolicy = "fp32_ieee"
)

// Valid reports whether p is a recognized RoundingPolicy.
func (p RoundingPolicy) Valid() bool {
	switch p {
	case RoundingBF16RNE, RoundingFP32IEEE:
		return true
	default:
		return false
	}
}

// IntermediateMaterializationPolicy governs whether fused candidates are
// permitted to elide intermediate BF16 materialization between projections
// and activation epilogues.
type IntermediateMaterializationPolicy string

const (
	// IntermediateStrictBF16Cotemporal requires intermediate tensors (such as
	// GateSub and UpSub prior to SwiGLU) to match the cotemporal BF16-rounded
	// semantics of the unfused operator graph. Candidates that fuse across the
	// boundary and keep unrounded FP32 intermediates are rejected under this policy.
	IntermediateStrictBF16Cotemporal IntermediateMaterializationPolicy = "strict_bf16_cotemporal"

	// IntermediateAllowFP32Unrounded explicitly permits fused candidates (such as
	// fused Gate+Up+SwiGLU) to retain unrounded FP32 dot-product accumulators
	// in registers prior to the SiLU*Up activation epilogue.
	IntermediateAllowFP32Unrounded IntermediateMaterializationPolicy = "allow_fp32_unrounded_intermediate"
)

// Valid reports whether p is a recognized IntermediateMaterializationPolicy.
func (p IntermediateMaterializationPolicy) Valid() bool {
	switch p {
	case IntermediateStrictBF16Cotemporal, IntermediateAllowFP32Unrounded:
		return true
	default:
		return false
	}
}

// AllowedQuantVariancePolicy declares whether a workload contract permits
// dynamic activation/weight quantization drift relative to the BF16 baseline.
type AllowedQuantVariancePolicy string

const (
	// QuantVarianceNone forbids any unapproved quantization error expansion;
	// candidates using reduced-precision quantization (e.g. MXFP8 or FP8) must
	// still satisfy the strict baseline numerical tolerance or be rejected.
	QuantVarianceNone AllowedQuantVariancePolicy = "none"

	// QuantVariancePerTokenFP8 permits bounded per-token FP8 E4M3 quantization variance.
	QuantVariancePerTokenFP8 AllowedQuantVariancePolicy = "per_token_fp8"

	// QuantVarianceBlock32MXFP8 permits bounded OCP block-32 MXFP8 (E4M3 + UE8M0)
	// quantization variance on Tensor Core (tcgen05_mxfp8) candidates.
	QuantVarianceBlock32MXFP8 AllowedQuantVariancePolicy = "block32_mxfp8"
)

// Valid reports whether p is a recognized AllowedQuantVariancePolicy.
func (p AllowedQuantVariancePolicy) Valid() bool {
	switch p {
	case QuantVarianceNone, QuantVariancePerTokenFP8, QuantVarianceBlock32MXFP8:
		return true
	default:
		return false
	}
}

// TieBreakingPolicy specifies how exact floating-point score ties must be broken
// when selecting top-k experts or greedy token IDs.
type TieBreakingPolicy string

const (
	// TieBreakLowestID resolves exact score ties in favor of the smaller index/ID.
	TieBreakLowestID TieBreakingPolicy = "lowest_id"
)

// Valid reports whether p is a recognized TieBreakingPolicy.
func (p TieBreakingPolicy) Valid() bool {
	return p == TieBreakLowestID
}

// FaultBehaviorPolicy specifies the required device fault-word protocol when
// a kernel encounters NaN/Inf, out-of-range indices, or illegal state mutation.
type FaultBehaviorPolicy string

const (
	// FaultStickyAtomicAbort requires kernels to atomically latch a non-zero
	// code into d_fault and abort further state mutation so the host sandbox
	// can reject the candidate and roll back transactional state.
	FaultStickyAtomicAbort FaultBehaviorPolicy = "sticky_atomic_abort"
)

// Valid reports whether p is a recognized FaultBehaviorPolicy.
func (p FaultBehaviorPolicy) Valid() bool {
	return p == FaultStickyAtomicAbort
}

// BufferedLifetimeContract declares the mutability role, lifetime scope,
// explicit release obligation, rounding mode, and element stride of a named
// workload buffer before candidate search begins.
type BufferedLifetimeContract struct {
	BufferName              string               `json:"buffer_name"`
	Role                    BufferMutabilityRole `json:"role"`
	Scope                   string               `json:"scope"`
	MustReleaseBeforeReturn bool                 `json:"must_release_before_return"`
	Rounding                RoundingPolicy       `json:"rounding"`
	ElementStride           int                  `json:"element_stride"`
}

// Validate checks that all fields of BufferedLifetimeContract are well-formed.
func (b BufferedLifetimeContract) Validate() error {
	if strings.TrimSpace(b.BufferName) == "" {
		return errors.New("buffered lifetime contract: empty BufferName")
	}
	if !b.Role.Valid() {
		return fmt.Errorf("buffered lifetime contract %q: invalid role %q", b.BufferName, b.Role)
	}
	switch b.Scope {
	case "ephemeral_step", "persistent_session", "immutable_model":
	default:
		return fmt.Errorf("buffered lifetime contract %q: invalid scope %q", b.BufferName, b.Scope)
	}
	if !b.Rounding.Valid() {
		return fmt.Errorf("buffered lifetime contract %q: invalid rounding policy %q", b.BufferName, b.Rounding)
	}
	if b.ElementStride <= 0 {
		return fmt.Errorf("buffered lifetime contract %q: ElementStride (%d) must be > 0", b.BufferName, b.ElementStride)
	}
	if b.BufferName == "act_q" && !b.MustReleaseBeforeReturn {
		return fmt.Errorf("buffered lifetime contract %q: ephemeral quantized scratch buffer must set MustReleaseBeforeReturn=true", b.BufferName)
	}
	if b.Scope == "immutable_model" && b.Role != RoleReadOnly {
		return fmt.Errorf("buffered lifetime contract %q: immutable_model scope requires RoleReadOnly, got %q", b.BufferName, b.Role)
	}
	return nil
}

// AuthoritativeWorkloadContract is the pre-search authoritative specification
// of numerical tolerances, accumulation order, rounding, intermediate
// materialization, quantization variance, tie-breaking, fault behavior, and
// buffer lifetimes for a workload. Candidates are verified against this contract
// and may never redefine correctness to match their own implementation drift.
type AuthoritativeWorkloadContract struct {
	Numerical                        NumericalContract                 `json:"numerical"`
	Rounding                         RoundingPolicy                    `json:"rounding"`
	AllowedQuantVariance             AllowedQuantVariancePolicy        `json:"allowed_quant_variance"`
	IntermediateMaterialization      IntermediateMaterializationPolicy `json:"intermediate_materialization"`
	TieBreaking                      TieBreakingPolicy                 `json:"tie_breaking"`
	FaultBehavior                    FaultBehaviorPolicy               `json:"fault_behavior"`
	BufferLifetimes                  []BufferedLifetimeContract        `json:"buffer_lifetimes"`
	RequireEnclosingDeterministicIDs bool                              `json:"require_enclosing_deterministic_ids"`
}

// DefaultAuthoritativeWorkloadContract returns the standard pre-search
// authoritative contract for megakernel candidate search on w. It explicitly
// declares IntermediateAllowFP32Unrounded so fused Gate+Up+SwiGLU kernels are
// permitted to accumulate in FP32 prior to SwiGLU, while forbidding unapproved
// quantization drift (QuantVarianceNone) and enforcing lowest-ID tie-breaking,
// sticky atomic fault abort, and explicit release of ephemeral act_q buffers.
func DefaultAuthoritativeWorkloadContract(w *SyntheticSearchWorkload) AuthoritativeWorkloadContract {
	hidden := 256
	inter := 512
	if w != nil {
		if w.HiddenSize > 0 {
			hidden = w.HiddenSize
		}
		if w.InterSize > 0 {
			inter = w.InterSize
		}
	}
	return AuthoritativeWorkloadContract{
		Numerical:                        DefaultSearchNumericalContract(),
		Rounding:                         RoundingBF16RNE,
		AllowedQuantVariance:             QuantVarianceNone,
		IntermediateMaterialization:      IntermediateAllowFP32Unrounded,
		TieBreaking:                      TieBreakLowestID,
		FaultBehavior:                    FaultStickyAtomicAbort,
		RequireEnclosingDeterministicIDs: true,
		BufferLifetimes: []BufferedLifetimeContract{
			{
				BufferName:              "x",
				Role:                    RoleReadOnly,
				Scope:                   "ephemeral_step",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
			{
				BufferName:              "r",
				Role:                    RoleReadWriteTransactional,
				Scope:                   "persistent_session",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
			{
				BufferName:              "gamma",
				Role:                    RoleReadOnly,
				Scope:                   "immutable_model",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
			{
				BufferName:              "w_gate",
				Role:                    RoleReadOnly,
				Scope:                   "immutable_model",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
			{
				BufferName:              "w_up",
				Role:                    RoleReadOnly,
				Scope:                   "immutable_model",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
			{
				BufferName:              "w_down",
				Role:                    RoleReadOnly,
				Scope:                   "immutable_model",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           inter,
			},
			{
				BufferName:              "d_pos",
				Role:                    RoleReadWriteTransactional,
				Scope:                   "persistent_session",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingFP32IEEE,
				ElementStride:           1,
			},
			{
				BufferName:              "d_fault",
				Role:                    RoleReadWriteTransactional,
				Scope:                   "persistent_session",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingFP32IEEE,
				ElementStride:           1,
			},
			{
				BufferName:              "y",
				Role:                    RoleWriteOnly,
				Scope:                   "ephemeral_step",
				MustReleaseBeforeReturn: false,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
			{
				BufferName:              "act_q",
				Role:                    RoleWriteOnly,
				Scope:                   "ephemeral_step",
				MustReleaseBeforeReturn: true,
				Rounding:                RoundingBF16RNE,
				ElementStride:           hidden,
			},
		},
	}
}

// StrictCotemporalAuthoritativeContract returns an authoritative contract
// requiring 0-ULP bit-exact match under AccumBlockTree and strict cotemporal
// BF16 intermediate materialization (IntermediateStrictBF16Cotemporal). Under
// this contract, unfused candidates that materialize BF16 GateSub/UpSub pass
// bit-exactly, whereas fused candidates that elide intermediate BF16 rounding
// are rejected.
func StrictCotemporalAuthoritativeContract(w *SyntheticSearchWorkload) AuthoritativeWorkloadContract {
	c := DefaultAuthoritativeWorkloadContract(w)
	c.Numerical = StrictBitExactContract(AccumBlockTree)
	c.Rounding = RoundingBF16RNE
	c.IntermediateMaterialization = IntermediateStrictBF16Cotemporal
	c.AllowedQuantVariance = QuantVarianceNone
	c.TieBreaking = TieBreakLowestID
	c.FaultBehavior = FaultStickyAtomicAbort
	c.RequireEnclosingDeterministicIDs = true
	return c
}

// Validate checks that all numerical, rounding, quantization variance,
// intermediate materialization, tie-breaking, fault behavior, and buffer
// lifetime policies of c are valid prior to candidate search.
func (c AuthoritativeWorkloadContract) Validate() error {
	if !c.Numerical.ReferenceAccumOrder.Valid() {
		return fmt.Errorf("authoritative contract: invalid ReferenceAccumOrder %q", c.Numerical.ReferenceAccumOrder)
	}
	if !c.Numerical.RequireFinite {
		return errors.New("authoritative contract: Numerical.RequireFinite must be true")
	}
	if !c.Numerical.RequireZeroFaultWord {
		return errors.New("authoritative contract: Numerical.RequireZeroFaultWord must be true")
	}
	if c.Numerical.MaxAbsErr < 0 || c.Numerical.MaxRelErr < 0 {
		return fmt.Errorf("authoritative contract: negative error tolerances (max_abs=%g, max_rel=%g)",
			c.Numerical.MaxAbsErr, c.Numerical.MaxRelErr)
	}
	if !c.Numerical.BitExact && (c.Numerical.MaxAbsErr <= 0 || c.Numerical.MaxRelErr <= 0) {
		return fmt.Errorf("authoritative contract: non-bit-exact contract requires positive MaxAbsErr (%g) and MaxRelErr (%g)",
			c.Numerical.MaxAbsErr, c.Numerical.MaxRelErr)
	}
	if c.Numerical.MinCosine <= 0 || c.Numerical.MinCosine > 1.0 {
		return fmt.Errorf("authoritative contract: Numerical.MinCosine (%g) must be in (0, 1]", c.Numerical.MinCosine)
	}
	if !c.Rounding.Valid() {
		return fmt.Errorf("authoritative contract: invalid Rounding policy %q", c.Rounding)
	}
	if !c.AllowedQuantVariance.Valid() {
		return fmt.Errorf("authoritative contract: invalid AllowedQuantVariance policy %q", c.AllowedQuantVariance)
	}
	if !c.IntermediateMaterialization.Valid() {
		return fmt.Errorf("authoritative contract: invalid IntermediateMaterialization policy %q", c.IntermediateMaterialization)
	}
	if !c.TieBreaking.Valid() {
		return fmt.Errorf("authoritative contract: invalid TieBreaking policy %q", c.TieBreaking)
	}
	if !c.FaultBehavior.Valid() {
		return fmt.Errorf("authoritative contract: invalid FaultBehavior policy %q", c.FaultBehavior)
	}
	if len(c.BufferLifetimes) == 0 {
		return errors.New("authoritative contract: BufferLifetimes must not be empty")
	}
	seen := make(map[string]bool, len(c.BufferLifetimes))
	for _, bl := range c.BufferLifetimes {
		if err := bl.Validate(); err != nil {
			return err
		}
		if seen[bl.BufferName] {
			return fmt.Errorf("authoritative contract: duplicate buffer lifetime entry %q", bl.BufferName)
		}
		seen[bl.BufferName] = true
	}
	for _, req := range []string{"x", "r", "gamma", "w_gate", "w_up", "w_down", "d_pos", "d_fault", "y", "act_q"} {
		if !seen[req] {
			return fmt.Errorf("authoritative contract: missing required buffer lifetime entry %q", req)
		}
	}
	return nil
}

func resolveSandboxBufferWithAlias(sandbox *MutableStateSandbox, name string) (*MutableStateBuffer, bool) {
	if sandbox == nil {
		return nil, false
	}
	if b, ok := sandbox.Buffer(name); ok && b != nil {
		return b, true
	}
	var alias string
	switch name {
	case "r":
		alias = "residual"
	case "residual":
		alias = "r"
	case "gamma":
		alias = "norm_gamma"
	case "norm_gamma":
		alias = "gamma"
	case "y":
		alias = "y_final"
	case "y_final":
		alias = "y"
	}
	if alias != "" {
		if b, ok := sandbox.Buffer(alias); ok && b != nil {
			return b, true
		}
	}
	return nil, false
}

// ValidateSandboxBuffers checks that every required buffer in c.BufferLifetimes
// (except ephemeral quantized scratch act_q) is registered in sandbox with the
// declared BufferMutabilityRole.
func (c AuthoritativeWorkloadContract) ValidateSandboxBuffers(sandbox *MutableStateSandbox) error {
	if sandbox == nil {
		return errors.New("validate sandbox buffers: nil sandbox")
	}
	if len(c.BufferLifetimes) == 0 {
		return errors.New("validate sandbox buffers: empty BufferLifetimes in contract")
	}
	for _, bl := range c.BufferLifetimes {
		if bl.BufferName == "act_q" {
			if b, ok := sandbox.Buffer("act_q"); ok && b != nil && b.Role != bl.Role {
				return fmt.Errorf("sandbox buffer %q role = %q, want %q", bl.BufferName, b.Role, bl.Role)
			}
			continue
		}
		buf, ok := resolveSandboxBufferWithAlias(sandbox, bl.BufferName)
		if !ok || buf == nil {
			return fmt.Errorf("required contract buffer %q (role=%s, scope=%s) is not registered in MutableStateSandbox",
				bl.BufferName, bl.Role, bl.Scope)
		}
		if buf.Role != bl.Role {
			return fmt.Errorf("sandbox buffer %q has role %q, contract requires %q",
				bl.BufferName, buf.Role, bl.Role)
		}
		if len(buf.Data) == 0 {
			return fmt.Errorf("sandbox buffer %q has empty backing slice", bl.BufferName)
		}
	}
	return nil
}

// DeterministicTopKTieBreak selects the top k indices from scores in descending
// score order, enforcing policy (lowest index wins on exact floating-point ties)
// and rejecting any non-finite score.
func DeterministicTopKTieBreak(scores []float32, k int, policy TieBreakingPolicy) ([]int32, error) {
	if !policy.Valid() {
		return nil, fmt.Errorf("deterministic top-k tie-break: unsupported policy %q", policy)
	}
	if len(scores) == 0 {
		return nil, errors.New("deterministic top-k tie-break: empty scores slice")
	}
	if k <= 0 || k > len(scores) {
		return nil, fmt.Errorf("deterministic top-k tie-break: k (%d) out of range [1, %d]", k, len(scores))
	}
	for i, s := range scores {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return nil, fmt.Errorf("deterministic top-k tie-break: non-finite score at index %d (%v)", i, s)
		}
	}

	indices := make([]int32, len(scores))
	for i := range scores {
		indices[i] = int32(i)
	}
	sort.Slice(indices, func(i, j int) bool {
		idA := indices[i]
		idB := indices[j]
		sa := scores[idA]
		sb := scores[idB]
		if sa != sb {
			return sa > sb
		}
		return idA < idB
	})
	return indices[:k], nil
}

// VerifyDeterministicTieBreaking checks that gotIDs matches the authoritative
// top-k index sequence for scores under policy.
func VerifyDeterministicTieBreaking(scores []float32, k int, gotIDs []int32, policy TieBreakingPolicy) error {
	wantIDs, err := DeterministicTopKTieBreak(scores, k, policy)
	if err != nil {
		return err
	}
	if len(gotIDs) != len(wantIDs) {
		return fmt.Errorf("verify deterministic tie-breaking: len(gotIDs)=%d, want %d", len(gotIDs), len(wantIDs))
	}
	for i := range wantIDs {
		if gotIDs[i] != wantIDs[i] {
			return fmt.Errorf("verify deterministic tie-breaking: rank %d got id %d, want id %d (policy=%s)",
				i, gotIDs[i], wantIDs[i], policy)
		}
	}
	return nil
}
