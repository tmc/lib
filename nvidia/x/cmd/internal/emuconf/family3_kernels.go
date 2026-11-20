package emuconf

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// Family3Suite holds deterministic fuzztape-generated inputs and launch shapes
// for all 8 Family 3 whole-kernel differential conformance tests.
type Family3Suite struct {
	// F3-DYNREV: dynamic smem block reverse, ragged N.
	DynRevGrid, DynRevBlock, DynRevN int32
	DynRevIn                         []uint32

	// F3-WARPCOLL: warp butterfly sum + ballot popc over multiple warps.
	WarpGrid, WarpBlock int32
	WarpIn              []uint32

	// F3-ATOMIC: multi-block histogram + max bucket.
	AtomGrid, AtomBlock, AtomBins int32
	AtomKeys                      []uint32
	AtomVals                      []uint32

	// F3-NORM-INT: multi-block cooperative 2-phase sum/scale via grid.sync().
	NormIntGrid, NormIntBlock int32
	NormIntIn                 []int32

	// F3-NORM-FP32: row-wise RMSNorm (rsqrtf + shared tree reduction).
	NormFPRows, NormFPCols int32
	NormFPIn               []uint32
	NormFPEps              uint32

	// F3-CVT-PACK: finite f32 -> bf16 -> f32 and f32 -> e4m3 -> f32 roundtrip.
	CvtGrid, CvtBlock, CvtN int32
	CvtIn                   []uint32

	// F3-ROPE: rotary embedding with small + large position angles (ds4-min lead).
	RopeRows, RopeDim int32 // dim must be even <= 64
	RopeIn            []uint32
	RopePos           []int32

	// F3-STENCIL: 1D 3-point halo stencil in shared memory (int + f32 dual).
	StencilGrid, StencilBlock, StencilN int32
	StencilIntIn                        []int32
	StencilFPIn                         []uint32
}

// BuildFamily3Suite generates a deterministic fuzztape-seeded Family3Suite.
func BuildFamily3Suite(seed uint64) *Family3Suite {
	r := rand.New(rand.NewPCG(seed, seed^0xd1b54a32d192ed03))
	raw := make([]byte, 512*1024)
	for i := 0; i < len(raw); i += 8 {
		binary.LittleEndian.PutUint64(raw[i:], r.Uint64())
	}
	t := fuzztape.New(raw)

	drawFiniteF32 := func(lo, hi float32) uint32 {
		u := float32(t.Uint64()&0xffffff) / float32(1<<24)
		return math.Float32bits(lo + u*(hi-lo))
	}

	s := &Family3Suite{
		DynRevGrid:   3,
		DynRevBlock:  64,
		DynRevN:      173, // ragged tail inside last block
		WarpGrid:     4,
		WarpBlock:    64,
		AtomGrid:     2,
		AtomBlock:    128,
		AtomBins:     16,
		NormIntGrid:  4,
		NormIntBlock: 16,
		NormFPRows:   8,
		NormFPCols:   64,
		NormFPEps:    math.Float32bits(1e-5),
		CvtGrid:      4,
		CvtBlock:     64,
		CvtN:         240,
		RopeRows:     16,
		RopeDim:      32,
		StencilGrid:  4,
		StencilBlock: 32,
		StencilN:     117, // ragged tail
	}

	s.DynRevIn = make([]uint32, s.DynRevN)
	for i := range s.DynRevIn {
		s.DynRevIn[i] = uint32(t.Uint64())
	}
	s.WarpIn = make([]uint32, s.WarpGrid*s.WarpBlock)
	for i := range s.WarpIn {
		s.WarpIn[i] = uint32(t.IntN(1000)) - 500
	}
	nAtom := int(s.AtomGrid * s.AtomBlock)
	s.AtomKeys = make([]uint32, nAtom)
	s.AtomVals = make([]uint32, nAtom)
	for i := range nAtom {
		s.AtomKeys[i] = uint32(t.IntN(int(s.AtomBins)))
		s.AtomVals[i] = uint32(t.IntN(100) + 1)
	}
	s.NormIntIn = make([]int32, s.NormIntGrid*s.NormIntBlock)
	for i := range s.NormIntIn {
		s.NormIntIn[i] = int32(t.IntN(50) + 1)
	}
	s.NormFPIn = make([]uint32, s.NormFPRows*s.NormFPCols)
	for i := range s.NormFPIn {
		s.NormFPIn[i] = drawFiniteF32(-4.0, 4.0)
	}
	s.CvtIn = make([]uint32, s.CvtN)
	for i := range s.CvtIn {
		if i < 16 {
			// Include rounding ties and saturation boundaries.
			ties := []uint32{
				0x00000000, 0x80000000, 0x3f808000, 0x3f818000,
				0x3f800000, 0xbf800000, 0x43d80000, 0x43e00000,
				0x43f00000, 0xc3f00000, 0x3a800000, 0x3b000000,
				0x3c800000, 0x3f000000, 0x40200000, 0x40600000,
			}
			s.CvtIn[i] = ties[i]
		} else {
			s.CvtIn[i] = drawFiniteF32(-32.0, 32.0)
		}
	}
	s.RopeIn = make([]uint32, s.RopeRows*s.RopeDim)
	for i := range s.RopeIn {
		s.RopeIn[i] = drawFiniteF32(-2.0, 2.0)
	}
	// Mix small, medium, and large sequence positions to stress sinf/cosf range reduction.
	posSamples := []int32{0, 1, 2, 7, 15, 64, 255, 512, 1024, 2048, 4096, 8192, 10000, 16384, 32768, 65535}
	s.RopePos = make([]int32, s.RopeRows)
	for i := range s.RopePos {
		s.RopePos[i] = posSamples[i%len(posSamples)]
	}
	s.StencilIntIn = make([]int32, s.StencilN)
	s.StencilFPIn = make([]uint32, s.StencilN)
	for i := range s.StencilIntIn {
		s.StencilIntIn[i] = int32(t.IntN(200) - 100)
		s.StencilFPIn[i] = drawFiniteF32(-8.0, 8.0)
	}
	if t.Done() {
		panic(fmt.Sprintf("BuildFamily3Suite: fuzztape exhausted (%d/%d bytes)", t.Pos(), t.Len()))
	}
	return s
}

// MarshalBinary encodes s into a deterministic little-endian byte stream.
func (s *Family3Suite) MarshalBinary() []byte {
	var buf bytes.Buffer
	writeI32 := func(v int32) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	writeU32 := func(v uint32) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	writeU32s := func(xs []uint32) {
		writeU32(uint32(len(xs)))
		_ = binary.Write(&buf, binary.LittleEndian, xs)
	}
	writeI32s := func(xs []int32) {
		writeU32(uint32(len(xs)))
		_ = binary.Write(&buf, binary.LittleEndian, xs)
	}
	writeI32(s.DynRevGrid)
	writeI32(s.DynRevBlock)
	writeI32(s.DynRevN)
	writeU32s(s.DynRevIn)
	writeI32(s.WarpGrid)
	writeI32(s.WarpBlock)
	writeU32s(s.WarpIn)
	writeI32(s.AtomGrid)
	writeI32(s.AtomBlock)
	writeI32(s.AtomBins)
	writeU32s(s.AtomKeys)
	writeU32s(s.AtomVals)
	writeI32(s.NormIntGrid)
	writeI32(s.NormIntBlock)
	writeI32s(s.NormIntIn)
	writeI32(s.NormFPRows)
	writeI32(s.NormFPCols)
	writeU32(s.NormFPEps)
	writeU32s(s.NormFPIn)
	writeI32(s.CvtGrid)
	writeI32(s.CvtBlock)
	writeI32(s.CvtN)
	writeU32s(s.CvtIn)
	writeI32(s.RopeRows)
	writeI32(s.RopeDim)
	writeU32s(s.RopeIn)
	writeI32s(s.RopePos)
	writeI32(s.StencilGrid)
	writeI32(s.StencilBlock)
	writeI32(s.StencilN)
	writeI32s(s.StencilIntIn)
	writeU32s(s.StencilFPIn)
	return buf.Bytes()
}

// SHA256 returns the hex SHA-256 digest of s.
func (s *Family3Suite) SHA256() string {
	sum := sha256.Sum256(s.MarshalBinary())
	return hex.EncodeToString(sum[:])
}

// Family3Output holds all outputs and optional detsched hazard counts from
// executing a Family3Suite.
type Family3Output struct {
	HasWarpColl bool
	HasNormInt  bool
	HasCvtPack  bool
	Hazards     map[string]int // non-nil for detsched

	DynRevOut     []uint32
	WarpSumOut    []uint32
	WarpBallotOut []uint32
	AtomHistOut   []uint32
	AtomMaxOut    []uint32
	NormIntOut    []int32
	NormFPOut     []uint32
	CvtBF16Out    []uint32
	CvtE4M3Out    []uint32
	RopeOut       []uint32
	StencilIntOut []int32
	StencilFPOut  []uint32
}

// RunFamily3Host compiles and executes the Family 3 suite on one host runtime.
func RunFamily3Host(ctx context.Context, dir, runtimeName, detschedPath string, suite *Family3Suite, plant *PlantSpec) (*Family3Output, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := WritePatchedHeaders(dir, detschedPath, plant); err != nil {
		return nil, err
	}
	cxx, err := hostemu.Compiler()
	if err != nil {
		return nil, err
	}
	ccPath := filepath.Join(dir, "f3_host.cc")
	if err := os.WriteFile(ccPath, []byte(family3HostCXX), 0o644); err != nil {
		return nil, err
	}
	binPath := filepath.Join(dir, "f3_host")

	args := []string{"-std=c++20", "-O1", "-w", "-I", dir}
	switch runtimeName {
	case RuntimeHostemuThreads:
		args = append(args, "-pthread")
	case RuntimeHostemuFibers:
		args = append(args, "-pthread", "-DEG_EMU_FIBERS=1")
	case RuntimeDetsched:
		if detschedPath == "" {
			return nil, fmt.Errorf("detsched.h path required for %s", runtimeName)
		}
		args = append(args, "-DEMUCONF_DETSCHED=1")
	default:
		return nil, fmt.Errorf("unsupported Family 3 runtime %q", runtimeName)
	}
	args = append(args, "-o", binPath, ccPath)

	compile := exec.CommandContext(ctx, cxx, args...)
	compile.WaitDelay = time.Second
	if out, err := compile.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile f3 %s: %v\n%s", runtimeName, err, out)
	}

	inPath := filepath.Join(dir, "f3_in.bin")
	outPath := filepath.Join(dir, "f3_out.bin")
	if err := os.WriteFile(inPath, suite.MarshalBinary(), 0o644); err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, binPath, inPath, outPath)
	cmd.WaitDelay = time.Second
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("run f3 %s: %v\n%s", runtimeName, err, out)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		return nil, err
	}
	return unmarshalFamily3Output(raw, runtimeName == RuntimeDetsched)
}

func unmarshalFamily3Output(data []byte, isDet bool) (*Family3Output, error) {
	r := bytes.NewReader(data)
	var magic [4]byte
	if _, err := r.Read(magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "F3O1" {
		return nil, fmt.Errorf("bad Family3Output magic %q", magic[:])
	}
	var flags uint32
	if err := binary.Read(r, binary.LittleEndian, &flags); err != nil {
		return nil, err
	}
	o := &Family3Output{
		HasWarpColl: (flags & 1) != 0,
		HasNormInt:  (flags & 2) != 0,
		HasCvtPack:  (flags & 4) != 0,
	}
	readU32s := func() ([]uint32, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		xs := make([]uint32, n)
		if n > 0 {
			if err := binary.Read(r, binary.LittleEndian, xs); err != nil {
				return nil, err
			}
		}
		return xs, nil
	}
	readI32s := func() ([]int32, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		xs := make([]int32, n)
		if n > 0 {
			if err := binary.Read(r, binary.LittleEndian, xs); err != nil {
				return nil, err
			}
		}
		return xs, nil
	}
	var err error
	if o.DynRevOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.WarpSumOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.WarpBallotOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.AtomHistOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.AtomMaxOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.NormIntOut, err = readI32s(); err != nil {
		return nil, err
	}
	if o.NormFPOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.CvtBF16Out, err = readU32s(); err != nil {
		return nil, err
	}
	if o.CvtE4M3Out, err = readU32s(); err != nil {
		return nil, err
	}
	if o.RopeOut, err = readU32s(); err != nil {
		return nil, err
	}
	if o.StencilIntOut, err = readI32s(); err != nil {
		return nil, err
	}
	if o.StencilFPOut, err = readU32s(); err != nil {
		return nil, err
	}
	haz, err := readU32s()
	if err != nil {
		return nil, err
	}
	if isDet && len(haz) >= 8 {
		names := []string{"F3-DYNREV", "F3-WARPCOLL", "F3-ATOMIC", "F3-NORM-INT", "F3-NORM-FP32", "F3-CVT-PACK", "F3-ROPE", "F3-STENCIL"}
		o.Hazards = make(map[string]int, len(names))
		for i, nm := range names {
			o.Hazards[nm] = int(haz[i])
		}
	}
	return o, nil
}

// CompareFamily3 evaluates all 8 Family 3 whole-kernel rows against ref.
func CompareFamily3(ref, emu *Family3Output, runtimeName, gpuFlags, label string, fastMath bool) []Row {
	var rows []Row
	add := func(r Row) {
		r.Family = "3-kernel"
		r.Runtime = runtimeName
		r.GPUCompileFlags = gpuFlags
		r.Label = label
		if emu.Hazards != nil {
			if h := emu.Hazards[r.RowID]; h > 0 {
				r.Verdict = VerdictMismatch
				r.Notes = fmt.Sprintf("detsched reported %d hazards on race-free kernel; %s", h, r.Notes)
			}
		}
		rows = append(rows, r)
	}

	// F3-DYNREV (exact u32)
	add(compareExactU32Kernel("F3-DYNREV", "dynamic smem block reverse (ragged n)", ref.DynRevOut, emu.DynRevOut))

	// F3-WARPCOLL (exact u32)
	if ref.HasWarpColl && emu.HasWarpColl {
		r1 := compareExactU32Kernel("F3-WARPCOLL", "warp butterfly sum + ballot popc",
			append(append([]uint32(nil), ref.WarpSumOut...), ref.WarpBallotOut...),
			append(append([]uint32(nil), emu.WarpSumOut...), emu.WarpBallotOut...),
		)
		add(r1)
	} else {
		add(Row{
			RowID:          "F3-WARPCOLL",
			Operation:      "warp butterfly sum + ballot popc",
			Verdict:        VerdictKnownGapUndeclared,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "warp ops undeclared in detsched.h"},
			Notes:          "not declared in detsched.h",
		})
	}

	// F3-ATOMIC (exact u32)
	add(compareExactU32Kernel("F3-ATOMIC", "multi-block histogram + max bucket (atomicAdd/atomicMax)",
		append(append([]uint32(nil), ref.AtomHistOut...), ref.AtomMaxOut...),
		append(append([]uint32(nil), emu.AtomHistOut...), emu.AtomMaxOut...),
	))

	// F3-NORM-INT (exact i32; cooperative grid.sync)
	if ref.HasNormInt && emu.HasNormInt {
		add(compareExactI32Kernel("F3-NORM-INT", "2-phase cooperative grid.sync() integer norm", ref.NormIntOut, emu.NormIntOut))
	} else {
		add(Row{
			RowID:          "F3-NORM-INT",
			Operation:      "2-phase cooperative grid.sync() integer norm",
			Verdict:        VerdictKnownGapUndeclared,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "cooperative_groups::this_grid() undeclared in cudahostemu.h"},
			Notes:          "not declared in cudahostemu.h",
		})
	}

	// F3-NORM-FP32 (tolerated ULP due to rsqrtf + reduction)
	normTol := uint64(8)
	normReason := "rsqrtf approximation + tree-reduction rounding (<= 8 ULP)"
	if fastMath {
		normTol = 32
		normReason = "--use_fast_math rsqrtf + FTZ/FMA contraction (<= 32 ULP)"
	}
	add(compareFloatKernel("F3-NORM-FP32", "row-wise RMSNorm (rsqrtf + shared tree reduction)", ref.NormFPOut, emu.NormFPOut, normTol, normReason))

	// F3-CVT-PACK (exact finite f32->bf16/e4m3->f32)
	if ref.HasCvtPack && emu.HasCvtPack {
		add(compareExactU32Kernel("F3-CVT-PACK", "f32->bf16/fp8-e4m3->f32 round-trip pack kernel",
			append(append([]uint32(nil), ref.CvtBF16Out...), ref.CvtE4M3Out...),
			append(append([]uint32(nil), emu.CvtBF16Out...), emu.CvtE4M3Out...),
		))
	} else {
		add(Row{
			RowID:          "F3-CVT-PACK",
			Operation:      "f32->bf16/fp8-e4m3->f32 round-trip pack kernel",
			Verdict:        VerdictKnownGapUndeclared,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "narrow-float cvt undeclared in detsched.h"},
			Notes:          "not declared in detsched.h",
		})
	}

	// F3-ROPE (probing ds4-min cosf/sinf --use_fast_math lead!)
	ropeTol := uint64(8)
	ropeReason := "libm vs CUDA sinf/cosf + fmaf rounding (<= 8 ULP at default flags; --use_fast_math expected to diverge at large pos)"
	if fastMath {
		ropeTol = 8 // intentionally keep tight tolerance so --use_fast_math divergence is surfaced clearly!
	}
	add(compareFloatKernel("F3-ROPE", "RoPE rotary embedding with pos up to 65535 (sinf/cosf + fmaf)", ref.RopeOut, emu.RopeOut, ropeTol, ropeReason))

	// F3-STENCIL (exact int + <=4 ULP float)
	stInt := compareExactI32Kernel("F3-STENCIL", "1D 3-point shared-memory halo stencil (int + f32)", ref.StencilIntOut, emu.StencilIntOut)
	stFP := compareFloatKernel("F3-STENCIL", "1D 3-point shared-memory halo stencil (int + f32)", ref.StencilFPOut, emu.StencilFPOut, 4, "f32 weighted average rounding (<= 4 ULP)")
	if stInt.Verdict != VerdictBitExact {
		stInt.MaxULP = stFP.MaxULP
		stInt.Notes = "int mismatch: " + stInt.Notes + "; fp: " + stFP.Notes
		add(stInt)
	} else {
		stFP.SampleCount += stInt.SampleCount
		stFP.Notes = fmt.Sprintf("int %d/%d exact; fp: %s", stInt.SampleCount, stInt.SampleCount, stFP.Notes)
		add(stFP)
	}

	return rows
}

func compareExactU32Kernel(id, op string, ref, emu []uint32) Row {
	n := min(len(ref), len(emu))
	var exact, diff int64
	var first string
	for i := range n {
		if ref[i] == emu[i] {
			exact++
		} else {
			diff++
			if first == "" {
				first = fmt.Sprintf("idx=%d ref=0x%08x emu=0x%08x", i, ref[i], emu[i])
			}
		}
	}
	v := VerdictBitExact
	notes := fmt.Sprintf("%d/%d bit-exact", exact, n)
	if diff > 0 || len(ref) != len(emu) {
		v = VerdictMismatch
		notes = fmt.Sprintf("%d/%d bit-exact (%d diffs; len %d vs %d); first: %s", exact, n, diff, len(ref), len(emu), first)
	}
	return Row{RowID: id, Operation: op, Verdict: v, SampleCount: int64(n), Notes: notes}
}

func compareExactI32Kernel(id, op string, ref, emu []int32) Row {
	n := min(len(ref), len(emu))
	var exact, diff int64
	var first string
	for i := range n {
		if ref[i] == emu[i] {
			exact++
		} else {
			diff++
			if first == "" {
				first = fmt.Sprintf("idx=%d ref=%d emu=%d", i, ref[i], emu[i])
			}
		}
	}
	v := VerdictBitExact
	notes := fmt.Sprintf("%d/%d exact", exact, n)
	if diff > 0 || len(ref) != len(emu) {
		v = VerdictMismatch
		notes = fmt.Sprintf("%d/%d exact (%d diffs; len %d vs %d); first: %s", exact, n, diff, len(ref), len(emu), first)
	}
	return Row{RowID: id, Operation: op, Verdict: v, SampleCount: int64(n), Notes: notes}
}

func compareFloatKernel(id, op string, ref, emu []uint32, tolULP uint64, reason string) Row {
	n := min(len(ref), len(emu))
	var exact, nonExact int64
	var maxULP uint64
	var maxAbsDiff float64
	var worst string
	for i := range n {
		if ref[i] == emu[i] {
			exact++
			continue
		}
		nonExact++
		u := ULP32(ref[i], emu[i])
		rf := float64(math.Float32frombits(ref[i]))
		ef := float64(math.Float32frombits(emu[i]))
		ad := math.Abs(rf - ef)
		if ad > maxAbsDiff {
			maxAbsDiff = ad
		}
		if u > maxULP {
			maxULP = u
			worst = fmt.Sprintf("idx=%d ref=%.7g(0x%08x) emu=%.7g(0x%08x) ulp=%d abs=%.3e",
				i, rf, ref[i], ef, emu[i], u, ad)
		}
	}
	v := VerdictBitExact
	if nonExact > 0 {
		if maxULP <= tolULP {
			v = VerdictToleratedDiff
		} else {
			v = VerdictMismatch
		}
	}
	if len(ref) != len(emu) {
		v = VerdictMismatch
	}
	notes := fmt.Sprintf("%d/%d bit-exact (max_ulp=%d, max_abs=%.3e)", exact, n, maxULP, maxAbsDiff)
	if worst != "" {
		notes += "; worst: " + worst
	}
	return Row{
		RowID:           id,
		Operation:       op,
		Verdict:         v,
		SampleCount:     int64(n),
		MaxULP:          maxULP,
		ToleranceReason: reason,
		Notes:           notes,
	}
}

// RunFamily3Plants compiles and runs every Family 3 plant in PlantCatalog,
// checking whether each planted bug is caught against baseline.
func RunFamily3Plants(ctx context.Context, dir, detschedPath string, suite *Family3Suite, baseThreads, baseFibers, baseDet *Family3Output) (map[string]DetectionPower, error) {
	results := make(map[string]DetectionPower)
	var mu sync.Mutex
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup

	for i := range PlantCatalog {
		pl := &PlantCatalog[i]
		var f3Rows []string
		for _, rid := range pl.RowIDs {
			if strings.HasPrefix(rid, "F3-") {
				f3Rows = append(f3Rows, rid)
			}
		}
		if len(f3Rows) == 0 {
			continue
		}
		for _, rt := range expandPlantRuntimes(pl.Runtime, detschedPath != "") {
			var base *Family3Output
			switch rt {
			case RuntimeHostemuThreads:
				base = baseThreads
			case RuntimeHostemuFibers:
				base = baseFibers
			case RuntimeDetsched:
				base = baseDet
			}
			if base == nil {
				continue
			}
			wg.Add(1)
			go func(pl *PlantSpec, rt string, f3Rows []string, base *Family3Output) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()

				pDir := filepath.Join(dir, fmt.Sprintf("plant_%s_%s", pl.ID, rt))
				got, err := RunFamily3Host(ctx, pDir, rt, detschedPath, suite, pl)
				if err != nil {
					mu.Lock()
					for _, rid := range f3Rows {
						results[rid+"|"+rt] = DetectionPower{
							PlantID:       pl.ID,
							PlantCompiled: false,
							PlantCaught:   false,
							Status:        DetectionPowerNone,
							KillDetail:    "compile/run failed: " + firstErrorLine(err.Error()),
						}
					}
					mu.Unlock()
					return
				}
				cmpRows := CompareFamily3(base, got, rt, "plant-vs-baseline", LabelTested, false)
				byID := make(map[string]Row, len(cmpRows))
				for _, r := range cmpRows {
					byID[r.RowID] = r
				}
				mu.Lock()
				for _, rid := range f3Rows {
					r, ok := byID[rid]
					caught := ok && r.Verdict != VerdictBitExact && r.Verdict != VerdictKnownGapUndeclared
					dp := DetectionPower{
						PlantID:       pl.ID,
						PlantCompiled: true,
						PlantCaught:   caught,
						PlantResult:   LabelMeasured,
						Status:        DetectionPowerNone,
					}
					if caught {
						dp.Status = DetectionPowerCaught
						dp.KillDetail = fmt.Sprintf("caught (%s): %s", r.Verdict, r.Notes)
					} else {
						dp.KillDetail = fmt.Sprintf("MISSED: planted output matched baseline on %s (%s)", rid, r.Notes)
					}
					results[rid+"|"+rt] = dp
				}
				mu.Unlock()
			}(pl, rt, f3Rows, base)
		}
	}
	wg.Wait()
	return results, nil
}

const family3HostCXX = `
#ifdef EMUCONF_DETSCHED
#include "detsched.h"
#else
#include "cudahostemu.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool read_exact(FILE* f, void* p, size_t n) { return n == 0 || std::fread(p, 1, n, f) == n; }
static bool write_exact(FILE* f, const void* p, size_t n) { return n == 0 || std::fwrite(p, 1, n, f) == n; }
template <typename T>
static bool read_vec(FILE* f, std::vector<T>& v) {
    uint32_t n = 0;
    if (!read_exact(f, &n, 4)) return false;
    v.resize(n);
    return read_exact(f, v.data(), n * sizeof(T));
}
template <typename T>
static bool write_vec(FILE* f, const std::vector<T>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    if (!write_exact(f, &n, 4)) return false;
    return write_exact(f, v.data(), n * sizeof(T));
}

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// F3-DYNREV
__global__ void k_f3_dynrev(const uint32_t* in, uint32_t* out, int n) {
    uint32_t* s = reinterpret_cast<uint32_t*>(eg_emu_dynamic_smem());
    int base = static_cast<int>(blockIdx.x * blockDim.x);
    int bsz = static_cast<int>(blockDim.x);
    if (base + bsz > n) bsz = n - base;
    int t = static_cast<int>(threadIdx.x);
    if (t < bsz) {
#ifdef EMUCONF_DETSCHED
        eg_det_store(&s[t], in[base + t]);
#else
        s[t] = in[base + t];
#endif
    }
    __syncthreads();
    if (t < bsz) {
#ifdef EMUCONF_DETSCHED
        out[base + t] = eg_det_load(&s[bsz - 1 - t]);
#else
        out[base + t] = s[bsz - 1 - t];
#endif
    }
}

#ifndef EMUCONF_DETSCHED
// F3-WARPCOLL
__global__ void k_f3_warpcoll(const uint32_t* in, uint32_t* sum_out, uint32_t* ballot_out) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int wid = tid / 32;
    int lane = tid & 31;
    uint32_t v = in[tid];
    unsigned m = __ballot_sync(0xffffffffu, (static_cast<int32_t>(v) > 0) ? 1 : 0);
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
        sum_out[wid] = v;
        ballot_out[wid] = (m & 0xffff0000u) | static_cast<uint32_t>(__popc(m));
    }
}
#endif

// F3-ATOMIC
__global__ void k_f3_atomic(const uint32_t* keys, const uint32_t* vals, uint32_t* hist, uint32_t* maxv, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    uint32_t k = keys[i];
    uint32_t v = vals[i];
    atomicAdd(&hist[k], v);
    atomicMax(&maxv[k], v);
}

#ifdef EMUCONF_DETSCHED
// F3-NORM-INT (cooperative grid.sync)
__global__ void k_f3_norm_int(const int32_t* in, int32_t* out, int32_t* gsum, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) atomicAdd(gsum, in[i]);
    cooperative_groups::this_grid().sync();
    int32_t total = eg_det_load(gsum);
    if (i < n) out[i] = (in[i] * 1024) / (total ? total : 1);
}
#endif

// F3-NORM-FP32 (row-wise RMSNorm)
__global__ void k_f3_norm_fp32(const uint32_t* in, uint32_t* out, uint32_t eps_u, int cols) {
    CUDAHOSTEMU_SHARED(float, s, [64]);
    int row = static_cast<int>(blockIdx.x);
    int t = static_cast<int>(threadIdx.x);
    float x = u2f(in[row * cols + t]);
#ifdef EMUCONF_DETSCHED
    eg_det_store(&s[t], __fmul_rn(x, x));
#else
    s[t] = __fmul_rn(x, x);
#endif
    __syncthreads();
    for (int stride = cols / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
#ifdef EMUCONF_DETSCHED
            float a = eg_det_load(&s[t]);
            float b = eg_det_load(&s[t + stride]);
            eg_det_store(&s[t], __fadd_rn(a, b));
#else
            s[t] = __fadd_rn(s[t], s[t + stride]);
#endif
        }
        __syncthreads();
    }
#ifdef EMUCONF_DETSCHED
    float ss = eg_det_load(&s[0]);
#else
    float ss = s[0];
#endif
    float inv = rsqrtf(ss / static_cast<float>(cols) + u2f(eps_u));
    out[row * cols + t] = f2u(__fmul_rn(x, inv));
}

#ifndef EMUCONF_DETSCHED
// F3-CVT-PACK
__global__ void k_f3_cvt_pack(const uint32_t* in, uint32_t* out_bf16, uint32_t* out_e4m3, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float x = u2f(in[i]);
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    out_bf16[i] = f2u(__bfloat162float(b));
    uint8_t e = eg_emu_f32_to_e4m3(x);
    out_e4m3[i] = f2u(eg_emu_e4m3(e));
}
#endif

// F3-ROPE
__global__ void k_f3_rope(const uint32_t* in, const int32_t* pos, uint32_t* out, int dim) {
    int row = static_cast<int>(blockIdx.x);
    int pair = static_cast<int>(threadIdx.x);
    int half = dim / 2;
    if (pair >= half) return;
    float inv_freq = powf(10000.0f, -2.0f * static_cast<float>(pair) / static_cast<float>(dim));
    float angle = static_cast<float>(pos[row]) * inv_freq;
#ifdef EMUCONF_DETSCHED
    float s = sinf(angle);
    float c = cosf(angle);
#else
    float s = 0.0f, c = 0.0f;
    sincosf(angle, &s, &c);
#endif
    float x0 = u2f(in[row * dim + 2 * pair]);
    float x1 = u2f(in[row * dim + 2 * pair + 1]);
    out[row * dim + 2 * pair] = f2u(fmaf(x0, c, -x1 * s));
    out[row * dim + 2 * pair + 1] = f2u(fmaf(x0, s, x1 * c));
}

// F3-STENCIL (2-phase shared-memory halo stencil)
__global__ void k_f3_stencil(const int32_t* in_i, const uint32_t* in_f, int32_t* out_i, uint32_t* out_f, int n) {
    CUDAHOSTEMU_SHARED(int32_t, si, [34]);
    CUDAHOSTEMU_SHARED(float, sf, [34]);
    int base = static_cast<int>(blockIdx.x * blockDim.x);
    int t = static_cast<int>(threadIdx.x);
    int g = base + t;
    auto clamp = [n](int idx) { return idx < 0 ? 0 : (idx >= n ? n - 1 : idx); };
#ifdef EMUCONF_DETSCHED
    eg_det_store(&si[t + 1], in_i[clamp(g)]);
    eg_det_store(&sf[t + 1], u2f(in_f[clamp(g)]));
    if (t == 0) {
        eg_det_store(&si[0], in_i[clamp(base - 1)]);
        eg_det_store(&sf[0], u2f(in_f[clamp(base - 1)]));
    }
    if (t == static_cast<int>(blockDim.x) - 1) {
        eg_det_store(&si[blockDim.x + 1], in_i[clamp(base + static_cast<int>(blockDim.x))]);
        eg_det_store(&sf[blockDim.x + 1], u2f(in_f[clamp(base + static_cast<int>(blockDim.x))]));
    }
#else
    si[t + 1] = in_i[clamp(g)];
    sf[t + 1] = u2f(in_f[clamp(g)]);
    if (t == 0) {
        si[0] = in_i[clamp(base - 1)];
        sf[0] = u2f(in_f[clamp(base - 1)]);
    }
    if (t == static_cast<int>(blockDim.x) - 1) {
        si[blockDim.x + 1] = in_i[clamp(base + static_cast<int>(blockDim.x))];
        sf[blockDim.x + 1] = u2f(in_f[clamp(base + static_cast<int>(blockDim.x))]);
    }
#endif
    __syncthreads();
    if (g < n) {
#ifdef EMUCONF_DETSCHED
        int32_t vi = eg_det_load(&si[t]) + 2 * eg_det_load(&si[t + 1]) + eg_det_load(&si[t + 2]);
        float vf = 0.25f * eg_det_load(&sf[t]) + 0.5f * eg_det_load(&sf[t + 1]) + 0.25f * eg_det_load(&sf[t + 2]);
#else
        int32_t vi = si[t] + 2 * si[t + 1] + si[t + 2];
        float vf = 0.25f * sf[t] + 0.5f * sf[t + 1] + 0.25f * sf[t + 2];
#endif
        out_i[g] = vi;
        out_f[g] = f2u(vf);
    }
    __syncthreads();
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* in = std::fopen(argv[1], "rb");
    if (!in) return 2;
    int32_t dr_g, dr_b, dr_n, w_g, w_b, a_g, a_b, a_bins, ni_g, ni_b, nf_r, nf_c, c_g, c_b, c_n, r_r, r_d, st_g, st_b, st_n;
    uint32_t nf_eps;
    std::vector<uint32_t> dr_in, w_in, a_k, a_v, nf_in, c_in, r_in, st_fin;
    std::vector<int32_t> ni_in, r_pos, st_iin;

    bool ok = read_exact(in, &dr_g, 4) && read_exact(in, &dr_b, 4) && read_exact(in, &dr_n, 4) && read_vec(in, dr_in) &&
              read_exact(in, &w_g, 4) && read_exact(in, &w_b, 4) && read_vec(in, w_in) &&
              read_exact(in, &a_g, 4) && read_exact(in, &a_b, 4) && read_exact(in, &a_bins, 4) && read_vec(in, a_k) && read_vec(in, a_v) &&
              read_exact(in, &ni_g, 4) && read_exact(in, &ni_b, 4) && read_vec(in, ni_in) &&
              read_exact(in, &nf_r, 4) && read_exact(in, &nf_c, 4) && read_exact(in, &nf_eps, 4) && read_vec(in, nf_in) &&
              read_exact(in, &c_g, 4) && read_exact(in, &c_b, 4) && read_exact(in, &c_n, 4) && read_vec(in, c_in) &&
              read_exact(in, &r_r, 4) && read_exact(in, &r_d, 4) && read_vec(in, r_in) && read_vec(in, r_pos) &&
              read_exact(in, &st_g, 4) && read_exact(in, &st_b, 4) && read_exact(in, &st_n, 4) && read_vec(in, st_iin) && read_vec(in, st_fin);
    std::fclose(in);
    if (!ok) return 3;

    std::vector<uint32_t> dr_out(dr_n, 0xdeadbeefu);
    std::vector<uint32_t> w_sum, w_bal;
    std::vector<uint32_t> a_hist(a_bins, 0), a_max(a_bins, 0);
    std::vector<int32_t> ni_out;
    std::vector<uint32_t> nf_out(nf_r * nf_c, 0);
    std::vector<uint32_t> c_bf16, c_e4m3;
    std::vector<uint32_t> r_out(r_r * r_d, 0);
    std::vector<int32_t> st_iout(st_n, 0);
    std::vector<uint32_t> st_fout(st_n, 0);
    std::vector<uint32_t> hazards(8, 0);
    uint32_t flags = 0;

#ifdef EMUCONF_DETSCHED
    flags = 2u; // HasNormInt only
    auto run_det = [&](int idx, dim3 g, dim3 b, size_t smem, std::function<void()> body) {
        eg_det_runtime rt;
        rt.sm_count = 16;
        rt.blocks_per_sm = 2;
        rt.shared_bytes = smem;
        rt.max_steps = 400000;
        rt.tape.reset_seed(0x517cc1b727220a95ull ^ static_cast<uint64_t>(idx + 1));
        eg_det_run_launch(rt, g, b, body);
        hazards[idx] = static_cast<uint32_t>(rt.hazards.size());
    };
    run_det(0, dim3(dr_g), dim3(dr_b), dr_b * sizeof(uint32_t), [&]() {
        k_f3_dynrev(dr_in.data(), dr_out.data(), dr_n);
    });
    run_det(2, dim3(a_g), dim3(a_b), 0, [&]() {
        k_f3_atomic(a_k.data(), a_v.data(), a_hist.data(), a_max.data(), static_cast<int>(a_k.size()));
    });
    ni_out.assign(ni_g * ni_b, 0);
    int32_t gsum = 0;
    run_det(3, dim3(ni_g), dim3(ni_b), 0, [&]() {
        k_f3_norm_int(ni_in.data(), ni_out.data(), &gsum, static_cast<int>(ni_in.size()));
    });
    run_det(4, dim3(nf_r), dim3(nf_c), 0, [&]() {
        k_f3_norm_fp32(nf_in.data(), nf_out.data(), nf_eps, nf_c);
    });
    run_det(6, dim3(r_r), dim3(r_d / 2), 0, [&]() {
        k_f3_rope(r_in.data(), r_pos.data(), r_out.data(), r_d);
    });
    run_det(7, dim3(st_g), dim3(st_b), 0, [&]() {
        k_f3_stencil(st_iin.data(), st_fin.data(), st_iout.data(), st_fout.data(), st_n);
    });
#else
    flags = 1u | 4u; // HasWarpColl | HasCvtPack
    eg_emu_launch(dim3(dr_g), dim3(dr_b), dr_b * sizeof(uint32_t), k_f3_dynrev, dr_in.data(), dr_out.data(), dr_n);
    w_sum.assign((w_g * w_b) / 32, 0);
    w_bal.assign((w_g * w_b) / 32, 0);
    eg_emu_launch(dim3(w_g), dim3(w_b), 0, k_f3_warpcoll, w_in.data(), w_sum.data(), w_bal.data());
    eg_emu_launch(dim3(a_g), dim3(a_b), 0, k_f3_atomic, a_k.data(), a_v.data(), a_hist.data(), a_max.data(), static_cast<int>(a_k.size()));
    eg_emu_launch(dim3(nf_r), dim3(nf_c), 0, k_f3_norm_fp32, nf_in.data(), nf_out.data(), nf_eps, nf_c);
    c_bf16.assign(c_n, 0);
    c_e4m3.assign(c_n, 0);
    eg_emu_launch(dim3(c_g), dim3(c_b), 0, k_f3_cvt_pack, c_in.data(), c_bf16.data(), c_e4m3.data(), c_n);
    eg_emu_launch(dim3(r_r), dim3(r_d / 2), 0, k_f3_rope, r_in.data(), r_pos.data(), r_out.data(), r_d);
    eg_emu_launch(dim3(st_g), dim3(st_b), 0, k_f3_stencil, st_iin.data(), st_fin.data(), st_iout.data(), st_fout.data(), st_n);
#endif

    FILE* out = std::fopen(argv[2], "wb");
    if (!out) return 4;
    const char magic[4] = {'F', '3', 'O', '1'};
    bool wok = write_exact(out, magic, 4) && write_exact(out, &flags, 4) &&
               write_vec(out, dr_out) && write_vec(out, w_sum) && write_vec(out, w_bal) &&
               write_vec(out, a_hist) && write_vec(out, a_max) && write_vec(out, ni_out) &&
               write_vec(out, nf_out) && write_vec(out, c_bf16) && write_vec(out, c_e4m3) &&
               write_vec(out, r_out) && write_vec(out, st_iout) && write_vec(out, st_fout) &&
               write_vec(out, hazards);
    std::fclose(out);
    return wok ? 0 : 5;
}
`

// Family3CUDASource returns the standalone GB10 sm_121a CUDA C++ source for
// all 8 Family 3 whole-kernel differential fixtures.
func Family3CUDASource() string {
	return family3CUDASource
}

const family3CUDASource = `
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

namespace cg = cooperative_groups;

__device__ __forceinline__ float u2f(uint32_t u) { return __uint_as_float(u); }
__device__ __forceinline__ uint32_t f2u(float f) { return __float_as_uint(f); }

extern "C" __global__ void f3_dynrev(const uint32_t* in, uint32_t* out, int n) {
    extern __shared__ uint32_t s[];
    int base = blockIdx.x * blockDim.x;
    int bsz = blockDim.x;
    if (base + bsz > n) bsz = n - base;
    int t = threadIdx.x;
    if (t < bsz) s[t] = in[base + t];
    __syncthreads();
    if (t < bsz) out[base + t] = s[bsz - 1 - t];
}

extern "C" __global__ void f3_warpcoll(const uint32_t* in, uint32_t* sum_out, uint32_t* ballot_out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int wid = tid / 32;
    int lane = tid & 31;
    uint32_t v = in[tid];
    unsigned m = __ballot_sync(0xffffffffu, (static_cast<int32_t>(v) > 0) ? 1 : 0);
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
        sum_out[wid] = v;
        ballot_out[wid] = (m & 0xffff0000u) | static_cast<uint32_t>(__popc(m));
    }
}

extern "C" __global__ void f3_atomic(const uint32_t* keys, const uint32_t* vals, uint32_t* hist, uint32_t* maxv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t k = keys[i];
    uint32_t v = vals[i];
    atomicAdd(&hist[k], v);
    atomicMax(&maxv[k], v);
}

extern "C" __global__ void f3_norm_int(const int32_t* in, int32_t* out, int32_t* gsum, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(gsum, in[i]);
    cg::this_grid().sync();
    int32_t total = *gsum;
    if (i < n) out[i] = (in[i] * 1024) / (total ? total : 1);
}

extern "C" __global__ void f3_norm_fp32(const uint32_t* in, uint32_t* out, uint32_t eps_u, int cols) {
    __shared__ float s[64];
    int row = blockIdx.x;
    int t = threadIdx.x;
    float x = u2f(in[row * cols + t]);
    s[t] = __fmul_rn(x, x);
    __syncthreads();
    for (int stride = cols / 2; stride > 0; stride >>= 1) {
        if (t < stride) s[t] = __fadd_rn(s[t], s[t + stride]);
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / static_cast<float>(cols) + u2f(eps_u));
    out[row * cols + t] = f2u(__fmul_rn(x, inv));
}

extern "C" __global__ void f3_cvt_pack(const uint32_t* in, uint32_t* out_bf16, uint32_t* out_e4m3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = u2f(in[i]);
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    out_bf16[i] = f2u(__bfloat162float(b));
    __nv_fp8_storage_t e = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(e, __NV_E4M3);
    out_e4m3[i] = f2u(__half2float(__half(hr)));
}

extern "C" __global__ void f3_rope(const uint32_t* in, const int32_t* pos, uint32_t* out, int dim) {
    int row = blockIdx.x;
    int pair = threadIdx.x;
    int half = dim / 2;
    if (pair >= half) return;
    float inv_freq = powf(10000.0f, -2.0f * static_cast<float>(pair) / static_cast<float>(dim));
    float angle = static_cast<float>(pos[row]) * inv_freq;
    float s = 0.0f, c = 0.0f;
    sincosf(angle, &s, &c);
    float x0 = u2f(in[row * dim + 2 * pair]);
    float x1 = u2f(in[row * dim + 2 * pair + 1]);
    out[row * dim + 2 * pair] = f2u(fmaf(x0, c, -x1 * s));
    out[row * dim + 2 * pair + 1] = f2u(fmaf(x0, s, x1 * c));
}

extern "C" __global__ void f3_stencil(const int32_t* in_i, const uint32_t* in_f, int32_t* out_i, uint32_t* out_f, int n) {
    __shared__ int32_t si[34];
    __shared__ float sf[34];
    int base = blockIdx.x * blockDim.x;
    int t = threadIdx.x;
    int g = base + t;
    auto clamp = [n](int idx) { return idx < 0 ? 0 : (idx >= n ? n - 1 : idx); };
    si[t + 1] = in_i[clamp(g)];
    sf[t + 1] = u2f(in_f[clamp(g)]);
    if (t == 0) {
        si[0] = in_i[clamp(base - 1)];
        sf[0] = u2f(in_f[clamp(base - 1)]);
    }
    if (t == static_cast<int>(blockDim.x) - 1) {
        si[blockDim.x + 1] = in_i[clamp(base + static_cast<int>(blockDim.x))];
        sf[blockDim.x + 1] = u2f(in_f[clamp(base + static_cast<int>(blockDim.x))]);
    }
    __syncthreads();
    if (g < n) {
        out_i[g] = si[t] + 2 * si[t + 1] + si[t + 2];
        out_f[g] = f2u(0.25f * sf[t] + 0.5f * sf[t + 1] + 0.25f * sf[t + 2]);
    }
    __syncthreads();
}
`
