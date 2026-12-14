package emuconf

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// Family1Output holds raw bit-pattern outputs for every Family 1 instruction
// group executed over a shared Family1Corpus.
type Family1Output struct {
	HasNarrowFloat bool
	HasWarp        bool
	HasBytePerm    bool
	HasSincos      bool

	FmaF       []uint32
	PlainMad   []uint32
	FaddFmulRN []uint32
	FaddRN     []uint32
	FmulRN     []uint32
	FsubRN     []uint32
	FdivRN     []uint32
	FrcpRN     []uint32
	FsqrtRN    []uint32
	FdivideF   []uint32

	CvtBF16RN       []uint16
	CvtBF16F2BF     []uint16
	CvtBF16AllToF32 []uint32 // 65536
	CvtF16ToF16     []uint16
	CvtF16AllToF32  []uint32 // 65536
	CvtE4M3ToE4M3   []uint8
	CvtE4M3AllToF32 []uint32 // 256
	CvtFP4AllToF32  []uint32 // 16
	CvtIntRN        []int32

	FminF     []uint32
	FmaxF     []uint32
	MinUnqual []uint32
	MaxUnqual []uint32

	Popc     []uint32
	BytePerm []uint32
	IntArith []uint32

	ShflIdx    []uint32
	ShflDown   []uint32
	ShflUp     []uint32
	ShflXor    []uint32
	VoteBallot []uint32
	VoteAny    []uint32
	VoteAll    []uint32

	AtomAddU32          []uint32
	AtomExchU32         []uint32
	AtomCasU32          []uint32
	AtomMinU32          []uint32
	AtomMaxU32          []uint32
	AtomOrU32           []uint32
	AtomAndU32          []uint32
	AtomAddF32          []uint32
	AtomContendFinal    uint32
	AtomContendExpected uint32

	ExpF    []uint32
	ExpfStd []uint32
	RsqrtF  []uint32
	Sinf    []uint32
	Cosf    []uint32
	SincosS []uint32
	SincosC []uint32
	Logf    []uint32
	Powf    []uint32
}

// CompileFamily1Host compiles the Family 1 conformance runner against a scratch
// copy of cudahostemu.h or detsched.h (with optional plant applied only to the
// scratch copy).
func CompileFamily1Host(ctx context.Context, dir, runtimeName, detschedPath string, plant *PlantSpec) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	if err := WritePatchedHeaders(dir, detschedPath, plant); err != nil {
		return "", err
	}
	cxx, err := hostemu.Compiler()
	if err != nil {
		return "", err
	}

	ccPath := filepath.Join(dir, "f1_host.cc")
	if err := os.WriteFile(ccPath, []byte(family1HostCXX), 0o644); err != nil {
		return "", err
	}
	binPath := filepath.Join(dir, "f1_host")

	args := []string{"-std=c++20", "-O1", "-w", "-I", dir}
	switch runtimeName {
	case RuntimeHostemuThreads:
		args = append(args, "-pthread")
	case RuntimeHostemuFibers:
		args = append(args, "-pthread", "-DEG_EMU_FIBERS=1")
	case RuntimeDetsched:
		if detschedPath == "" {
			return "", fmt.Errorf("detsched.h path required for runtime %s", runtimeName)
		}
		args = append(args, "-DEMUCONF_DETSCHED=1")
	default:
		return "", fmt.Errorf("unsupported Family 1 host runtime %q", runtimeName)
	}
	args = append(args, "-o", binPath, ccPath)

	cmd := exec.CommandContext(ctx, cxx, args...)
	cmd.WaitDelay = time.Second
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("compile %s: %v\n%s", runtimeName, err, out)
	}
	return binPath, nil
}

// RunFamily1Binary executes a compiled Family 1 host runner on corpus.
func RunFamily1Binary(ctx context.Context, binPath string, corpus *Family1Corpus) (*Family1Output, error) {
	workDir := filepath.Dir(binPath)
	inPath := filepath.Join(workDir, "corpus.bin")
	outPath := filepath.Join(workDir, "output.bin")
	if err := os.WriteFile(inPath, corpus.MarshalBinary(), 0o644); err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, binPath, inPath, outPath)
	cmd.WaitDelay = time.Second
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("run %s: %v\n%s", binPath, err, out)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		return nil, err
	}
	return UnmarshalFamily1Output(raw)
}

// UnmarshalFamily1Output decodes the binary output written by f1_host.
func UnmarshalFamily1Output(data []byte) (*Family1Output, error) {
	r := bytes.NewReader(data)
	var magic [4]byte
	if _, err := r.Read(magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "F1O1" {
		return nil, fmt.Errorf("bad Family1Output magic %q", magic[:])
	}
	var flags uint32
	if err := binary.Read(r, binary.LittleEndian, &flags); err != nil {
		return nil, err
	}
	o := &Family1Output{
		HasNarrowFloat: (flags & 1) != 0,
		HasWarp:        (flags & 2) != 0,
		HasBytePerm:    (flags & 4) != 0,
		HasSincos:      (flags & 8) != 0,
	}
	readU32 := func() ([]uint32, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		s := make([]uint32, n)
		if n > 0 {
			if err := binary.Read(r, binary.LittleEndian, s); err != nil {
				return nil, err
			}
		}
		return s, nil
	}
	readU16 := func() ([]uint16, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		s := make([]uint16, n)
		if n > 0 {
			if err := binary.Read(r, binary.LittleEndian, s); err != nil {
				return nil, err
			}
		}
		return s, nil
	}
	readU8 := func() ([]uint8, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		s := make([]uint8, n)
		if n > 0 {
			if err := binary.Read(r, binary.LittleEndian, s); err != nil {
				return nil, err
			}
		}
		return s, nil
	}
	readI32 := func() ([]int32, error) {
		var n uint32
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		s := make([]int32, n)
		if n > 0 {
			if err := binary.Read(r, binary.LittleEndian, s); err != nil {
				return nil, err
			}
		}
		return s, nil
	}

	var err error
	for _, dst := range []*[]uint32{
		&o.FmaF, &o.PlainMad, &o.FaddFmulRN,
		&o.FaddRN, &o.FmulRN, &o.FsubRN, &o.FdivRN, &o.FrcpRN, &o.FsqrtRN, &o.FdivideF,
	} {
		if *dst, err = readU32(); err != nil {
			return nil, err
		}
	}
	if o.CvtBF16RN, err = readU16(); err != nil {
		return nil, err
	}
	if o.CvtBF16F2BF, err = readU16(); err != nil {
		return nil, err
	}
	if o.CvtBF16AllToF32, err = readU32(); err != nil {
		return nil, err
	}
	if o.CvtF16ToF16, err = readU16(); err != nil {
		return nil, err
	}
	if o.CvtF16AllToF32, err = readU32(); err != nil {
		return nil, err
	}
	if o.CvtE4M3ToE4M3, err = readU8(); err != nil {
		return nil, err
	}
	if o.CvtE4M3AllToF32, err = readU32(); err != nil {
		return nil, err
	}
	if o.CvtFP4AllToF32, err = readU32(); err != nil {
		return nil, err
	}
	if o.CvtIntRN, err = readI32(); err != nil {
		return nil, err
	}
	for _, dst := range []*[]uint32{
		&o.FminF, &o.FmaxF, &o.MinUnqual, &o.MaxUnqual,
		&o.Popc, &o.BytePerm, &o.IntArith,
		&o.ShflIdx, &o.ShflDown, &o.ShflUp, &o.ShflXor,
		&o.VoteBallot, &o.VoteAny, &o.VoteAll,
		&o.AtomAddU32, &o.AtomExchU32, &o.AtomCasU32,
		&o.AtomMinU32, &o.AtomMaxU32, &o.AtomOrU32, &o.AtomAndU32, &o.AtomAddF32,
	} {
		if *dst, err = readU32(); err != nil {
			return nil, err
		}
	}
	if err := binary.Read(r, binary.LittleEndian, &o.AtomContendFinal); err != nil {
		return nil, err
	}
	if err := binary.Read(r, binary.LittleEndian, &o.AtomContendExpected); err != nil {
		return nil, err
	}
	for _, dst := range []*[]uint32{
		&o.ExpF, &o.ExpfStd, &o.RsqrtF, &o.Sinf, &o.Cosf, &o.SincosS, &o.SincosC, &o.Logf, &o.Powf,
	} {
		if *dst, err = readU32(); err != nil {
			return nil, err
		}
	}
	return o, nil
}

// CompareFamily1 compares emu against ref (GB10 hardware or baseline runtime)
// and emits structured Family 1 rows with operand-class breakdown and max ULP.
func CompareFamily1(ref, emu *Family1Output, corpus *Family1Corpus, runtimeName, gpuFlags, label string) []Row {
	var rows []Row
	add := func(r Row) {
		r.Family = "1-inst"
		r.Runtime = runtimeName
		r.GPUCompileFlags = gpuFlags
		r.Label = label
		rows = append(rows, r)
	}

	// F1-FP-FMA
	add(compareF32Row("F1-FP-FMA", "fmaf(a,b,c)",
		ref.FmaF, emu.FmaF,
		func(i int) FloatClass {
			return ClassifyF32Triple(corpus.F32TriA[i], corpus.F32TriB[i], corpus.F32TriC[i])
		},
		func(i int) string {
			return fmt.Sprintf("a=0x%08x b=0x%08x c=0x%08x", corpus.F32TriA[i], corpus.F32TriB[i], corpus.F32TriC[i])
		},
	))

	// F1-FP-RN: __fadd_rn, __fmul_rn, __fsub_rn, __fdiv_rn, __frcp_rn, __fsqrt_rn, __fadd_rn(__fmul_rn(a,b),c)
	add(compareMultiF32Row("F1-FP-RN", "__f{add,mul,sub,div}_rn, __frcp_rn, __fsqrt_rn, __fadd_rn(__fmul_rn)",
		[]f32Series{
			{"__fadd_rn", ref.FaddRN, emu.FaddRN, binClass(corpus), binFmt(corpus)},
			{"__fmul_rn", ref.FmulRN, emu.FmulRN, binClass(corpus), binFmt(corpus)},
			{"__fsub_rn", ref.FsubRN, emu.FsubRN, binClass(corpus), binFmt(corpus)},
			{"__fdiv_rn", ref.FdivRN, emu.FdivRN, binClass(corpus), binFmt(corpus)},
			{"__frcp_rn", ref.FrcpRN, emu.FrcpRN, unClass(corpus), unFmt(corpus)},
			{"__fsqrt_rn", ref.FsqrtRN, emu.FsqrtRN, unClass(corpus), unFmt(corpus)},
			{"__fadd_rn(__fmul_rn)", ref.FaddFmulRN, emu.FaddFmulRN, triClass(corpus), triFmt(corpus)},
		},
	))

	// F1-FP-PLAIN: a*b+c (checks FP_CONTRACT / FMA contraction differences vs GPU flags)
	add(compareF32Row("F1-FP-PLAIN", "plain a*b+c (contraction check)",
		ref.PlainMad, emu.PlainMad, triClass(corpus), triFmt(corpus),
	))

	// Narrow-float conversions (present in cudahostemu, undeclared in detsched).
	if emu.HasNarrowFloat && ref.HasNarrowFloat {
		add(compareBF16Row(ref, emu, corpus))
		add(compareF16Row(ref, emu, corpus))
		add(compareE4M3Row(ref, emu, corpus))
		add(compareFP4Row(ref, emu))
	} else {
		for _, spec := range [][2]string{
			{"F1-CVT-BF16", "cvt f32<->bf16 (__float2bfloat16_rn, eg_emu_f32_to_bf16, __bfloat162float)"},
			{"F1-CVT-F16", "cvt f32<->f16 (eg_emu_f32_to_f16, eg_emu_f16_value)"},
			{"F1-CVT-E4M3", "cvt f32<->fp8 e4m3 (eg_emu_f32_to_e4m3, eg_emu_e4m3)"},
			{"F1-CVT-FP4", "cvt fp4 e2m1->f32 (eg_emu_e2m1)"},
		} {
			add(Row{
				RowID:          spec[0],
				Operation:      spec[1],
				Verdict:        VerdictKnownGapUndeclared,
				DetectionPower: DetectionPower{Status: "N/A", KillDetail: "undeclared in runtime header"},
				Notes:          "not declared in detsched.h",
			})
		}
	}

	// F1-CVT-INT: __float2int_rn
	add(compareCvtIntRow(ref.CvtIntRN, emu.CvtIntRN, corpus))

	// F1-MINMAX (fminf/fmaxf) AND F1-MINMAX-UNQUAL (min/max)
	add(compareMultiF32Row("F1-MINMAX", "fminf(a,b), fmaxf(a,b)",
		[]f32Series{
			{"fminf", ref.FminF, emu.FminF, binClass(corpus), binFmt(corpus)},
			{"fmaxf", ref.FmaxF, emu.FmaxF, binClass(corpus), binFmt(corpus)},
		},
	))
	add(compareMultiF32Row("F1-MINMAX-UNQUAL", "unqualified min(a,b), max(a,b) (using std::min/max check)",
		[]f32Series{
			{"min", ref.MinUnqual, emu.MinUnqual, binClass(corpus), binFmt(corpus)},
			{"max", ref.MaxUnqual, emu.MaxUnqual, binClass(corpus), binFmt(corpus)},
		},
	))

	// F1-INT
	add(compareIntRow(ref, emu, corpus))

	// F1-SHFL & F1-VOTE
	if emu.HasWarp && ref.HasWarp {
		add(compareShflRow(ref, emu, corpus))
		add(compareVoteRow(ref, emu, corpus))
	} else {
		add(Row{
			RowID:          "F1-SHFL",
			Operation:      "__shfl_{sync,down_sync,up_sync,xor_sync}",
			Verdict:        VerdictKnownGapUndeclared,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "warp shuffles undeclared in runtime header"},
			Notes:          "not declared in detsched.h",
		})
		add(Row{
			RowID:          "F1-VOTE",
			Operation:      "__ballot_sync, __any_sync, __all_sync",
			Verdict:        VerdictKnownGapUndeclared,
			DetectionPower: DetectionPower{Status: "N/A", KillDetail: "warp vote undeclared in runtime header"},
			Notes:          "not declared in detsched.h",
		})
	}

	// F1-ATOMICS
	add(compareAtomicsRow(ref, emu, corpus))

	// F1-FASTMATH: __expf, expf, rsqrtf, __fdividef, sinf, cosf, sincosf, logf, powf
	fmSeries := []f32Series{
		{"__expf", ref.ExpF, emu.ExpF, unClass(corpus), unFmt(corpus)},
		{"expf", ref.ExpfStd, emu.ExpfStd, unClass(corpus), unFmt(corpus)},
		{"rsqrtf", ref.RsqrtF, emu.RsqrtF, unClass(corpus), unFmt(corpus)},
		{"__fdividef", ref.FdivideF, emu.FdivideF, binClass(corpus), binFmt(corpus)},
		{"sinf", ref.Sinf, emu.Sinf, unClass(corpus), unFmt(corpus)},
		{"cosf", ref.Cosf, emu.Cosf, unClass(corpus), unFmt(corpus)},
		{"logf", ref.Logf, emu.Logf, unClass(corpus), unFmt(corpus)},
		{"powf", ref.Powf, emu.Powf, binClass(corpus), binFmt(corpus)},
	}
	if emu.HasSincos && ref.HasSincos {
		fmSeries = append(fmSeries,
			f32Series{"sincosf.sin", ref.SincosS, emu.SincosS, unClass(corpus), unFmt(corpus)},
			f32Series{"sincosf.cos", ref.SincosC, emu.SincosC, unClass(corpus), unFmt(corpus)},
		)
	}
	fmRow := compareMultiF32Row("F1-FASTMATH", "__expf, expf, rsqrtf, __fdividef, sinf, cosf, sincosf, logf, powf", fmSeries)
	if fmRow.Verdict == VerdictSemanticMismatch && fmRow.MaxULP < math.MaxUint64 {
		fmRow.Verdict = VerdictULPDiff
	}
	add(fmRow)

	return rows
}

type f32Series struct {
	name     string
	ref, emu []uint32
	classFn  func(int) FloatClass
	fmtFn    func(int) string
}

func unClass(c *Family1Corpus) func(int) FloatClass {
	return func(i int) FloatClass { return ClassifyF32(c.F32Unary[i]) }
}
func unFmt(c *Family1Corpus) func(int) string {
	return func(i int) string { return fmt.Sprintf("x=0x%08x", c.F32Unary[i]) }
}
func binClass(c *Family1Corpus) func(int) FloatClass {
	return func(i int) FloatClass { return ClassifyF32Pair(c.F32BinA[i], c.F32BinB[i]) }
}
func binFmt(c *Family1Corpus) func(int) string {
	return func(i int) string { return fmt.Sprintf("a=0x%08x b=0x%08x", c.F32BinA[i], c.F32BinB[i]) }
}
func triClass(c *Family1Corpus) func(int) FloatClass {
	return func(i int) FloatClass { return ClassifyF32Triple(c.F32TriA[i], c.F32TriB[i], c.F32TriC[i]) }
}
func triFmt(c *Family1Corpus) func(int) string {
	return func(i int) string {
		return fmt.Sprintf("a=0x%08x b=0x%08x c=0x%08x", c.F32TriA[i], c.F32TriB[i], c.F32TriC[i])
	}
}

func compareF32Row(rowID, op string, ref, emu []uint32, classFn func(int) FloatClass, fmtFn func(int) string) Row {
	return compareMultiF32Row(rowID, op, []f32Series{{op, ref, emu, classFn, fmtFn}})
}

func compareMultiF32Row(rowID, op string, series []f32Series) Row {
	classOrder := []FloatClass{ClassZero, ClassSubnormal, ClassNormal, ClassInf, ClassNaN}
	byClass := make(map[FloatClass]*OperandClassStats, len(classOrder))
	for _, cl := range classOrder {
		byClass[cl] = &OperandClassStats{Class: string(cl)}
	}
	var total, exact, nanOnlyDiff, nonNaNMismatch int64
	var maxFiniteULP uint64
	var signZeroDiff int64
	var worstFinite, worstOther string

	for _, s := range series {
		n := min(len(s.ref), len(s.emu))
		for i := range n {
			total++
			cl := s.classFn(i)
			st := byClass[cl]
			st.Total++
			r, e := s.ref[i], s.emu[i]
			if r == e {
				exact++
				st.BitExact++
				continue
			}
			st.Mismatch++
			cr, ce := ClassifyF32(r), ClassifyF32(e)
			if cr == ClassNaN && ce == ClassNaN {
				nanOnlyDiff++
				if st.WorstExample == "" {
					st.WorstExample = fmt.Sprintf("%s(%s): ref=0x%08x emu=0x%08x (NaN payload/sign)", s.name, s.fmtFn(i), r, e)
				}
				continue
			}
			nonNaNMismatch++
			if cr == ClassZero && ce == ClassZero {
				signZeroDiff++
				if st.WorstExample == "" {
					st.WorstExample = fmt.Sprintf("%s(%s): ref=0x%08x emu=0x%08x (signed-zero)", s.name, s.fmtFn(i), r, e)
				}
				if worstOther == "" {
					worstOther = st.WorstExample
				}
				continue
			}
			ulp := ULP32(r, e)
			if ulp > st.MaxULP {
				st.MaxULP = ulp
				st.WorstExample = fmt.Sprintf("%s(%s): ref=0x%08x emu=0x%08x (ulp=%d)", s.name, s.fmtFn(i), r, e, ulp)
			}
			if ulp == math.MaxUint64 {
				if worstOther == "" {
					worstOther = fmt.Sprintf("%s(%s): ref=0x%08x emu=0x%08x (class %s vs %s)", s.name, s.fmtFn(i), r, e, cr, ce)
				}
			} else if ulp > maxFiniteULP {
				maxFiniteULP = ulp
				worstFinite = fmt.Sprintf("%s(%s): ref=0x%08x emu=0x%08x (ulp=%d)", s.name, s.fmtFn(i), r, e, ulp)
			}
		}
	}

	var stats []OperandClassStats
	for _, cl := range classOrder {
		if byClass[cl].Total > 0 {
			stats = append(stats, *byClass[cl])
		}
	}

	verdict := VerdictBitExact
	var notes []string
	switch {
	case nonNaNMismatch == 0 && nanOnlyDiff == 0:
		verdict = VerdictBitExact
		notes = append(notes, fmt.Sprintf("%d/%d bit-exact", exact, total))
	case nonNaNMismatch == 0 && nanOnlyDiff > 0:
		verdict = VerdictBitExactFiniteNaNDiff
		notes = append(notes, fmt.Sprintf("%d/%d bit-exact; %d NaN payload/canonicalization-only diffs", exact, total, nanOnlyDiff))
	case worstOther == "" && maxFiniteULP > 0 && signZeroDiff == 0:
		verdict = VerdictULPDiff
		notes = append(notes, fmt.Sprintf("%d/%d bit-exact; %d finite diffs (max_ulp=%d); worst: %s", exact, total, nonNaNMismatch, maxFiniteULP, worstFinite))
	default:
		verdict = VerdictSemanticMismatch
		ex := worstOther
		if ex == "" {
			ex = worstFinite
		}
		notes = append(notes, fmt.Sprintf("%d/%d bit-exact; %d non-NaN diffs (signed0=%d, max_ulp=%d); worst: %s", exact, total, nonNaNMismatch, signZeroDiff, maxFiniteULP, ex))
	}

	return Row{
		RowID:          rowID,
		Operation:      op,
		Verdict:        verdict,
		SampleCount:    total,
		MaxULP:         maxFiniteULP,
		OperandClasses: stats,
		Notes:          strings.Join(notes, "; "),
	}
}

func compareBF16Row(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, nanOnly, diff int64
	var worst string
	isBF16NaN := func(u uint16) bool { return (u & 0x7fff) > 0x7f80 }
	check16 := func(name string, rs, es []uint16) {
		n := min(len(rs), len(es))
		for i := range n {
			total++
			if rs[i] == es[i] {
				exact++
				continue
			}
			if isBF16NaN(rs[i]) && isBF16NaN(es[i]) {
				nanOnly++
				if worst == "" {
					worst = fmt.Sprintf("%s(x=0x%08x): ref=0x%04x emu=0x%04x (NaN)", name, corpus.F32Unary[i], rs[i], es[i])
				}
				continue
			}
			diff++
			if worst == "" {
				worst = fmt.Sprintf("%s(x=0x%08x): ref=0x%04x emu=0x%04x", name, corpus.F32Unary[i], rs[i], es[i])
			}
		}
	}
	check16("__float2bfloat16_rn", ref.CvtBF16RN, emu.CvtBF16RN)
	check16("eg_emu_f32_to_bf16", ref.CvtBF16F2BF, emu.CvtBF16F2BF)
	nAll := min(len(ref.CvtBF16AllToF32), len(emu.CvtBF16AllToF32))
	for i := range nAll {
		total++
		r, e := ref.CvtBF16AllToF32[i], emu.CvtBF16AllToF32[i]
		if r == e {
			exact++
			continue
		}
		if ClassifyF32(r) == ClassNaN && ClassifyF32(e) == ClassNaN {
			nanOnly++
			continue
		}
		diff++
		if worst == "" {
			worst = fmt.Sprintf("bf16_to_f32(0x%04x): ref=0x%08x emu=0x%08x", i, r, e)
		}
	}
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	} else if nanOnly > 0 {
		v = VerdictBitExactFiniteNaNDiff
	}
	notes := fmt.Sprintf("%d/%d bit-exact (%d NaN-only, %d non-NaN)", exact, total, nanOnly, diff)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-CVT-BF16", Operation: "cvt f32<->bf16 (__float2bfloat16_rn, eg_emu_f32_to_bf16, all 65536 bf16->f32)", Verdict: v, SampleCount: total, Notes: notes}
}

func compareF16Row(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, nanOnly, diff int64
	var worst string
	isF16NaN := func(u uint16) bool { return (u & 0x7fff) > 0x7c00 }
	n := min(len(ref.CvtF16ToF16), len(emu.CvtF16ToF16))
	for i := range n {
		total++
		r, e := ref.CvtF16ToF16[i], emu.CvtF16ToF16[i]
		if r == e {
			exact++
			continue
		}
		if isF16NaN(r) && isF16NaN(e) {
			nanOnly++
			if worst == "" {
				worst = fmt.Sprintf("f32_to_f16(x=0x%08x): ref=0x%04x emu=0x%04x (NaN)", corpus.F32Unary[i], r, e)
			}
			continue
		}
		diff++
		if worst == "" {
			worst = fmt.Sprintf("f32_to_f16(x=0x%08x): ref=0x%04x emu=0x%04x", corpus.F32Unary[i], r, e)
		}
	}
	nAll := min(len(ref.CvtF16AllToF32), len(emu.CvtF16AllToF32))
	for i := range nAll {
		total++
		r, e := ref.CvtF16AllToF32[i], emu.CvtF16AllToF32[i]
		if r == e {
			exact++
			continue
		}
		if ClassifyF32(r) == ClassNaN && ClassifyF32(e) == ClassNaN {
			nanOnly++
			continue
		}
		diff++
		if worst == "" {
			worst = fmt.Sprintf("f16_to_f32(0x%04x): ref=0x%08x emu=0x%08x", i, r, e)
		}
	}
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	} else if nanOnly > 0 {
		v = VerdictBitExactFiniteNaNDiff
	}
	notes := fmt.Sprintf("%d/%d bit-exact (%d NaN-only, %d non-NaN)", exact, total, nanOnly, diff)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-CVT-F16", Operation: "cvt f32<->f16 (eg_emu_f32_to_f16, all 65536 f16->f32)", Verdict: v, SampleCount: total, Notes: notes}
}

func compareE4M3Row(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, nanOnly, diff int64
	var worst string
	isE4M3NaN := func(u uint8) bool { return (u & 0x7f) == 0x7f }
	n := min(len(ref.CvtE4M3ToE4M3), len(emu.CvtE4M3ToE4M3))
	for i := range n {
		total++
		r, e := ref.CvtE4M3ToE4M3[i], emu.CvtE4M3ToE4M3[i]
		if r == e {
			exact++
			continue
		}
		if isE4M3NaN(r) && isE4M3NaN(e) {
			nanOnly++
			if worst == "" {
				worst = fmt.Sprintf("f32_to_e4m3(x=0x%08x): ref=0x%02x emu=0x%02x (NaN)", corpus.F32Unary[i], r, e)
			}
			continue
		}
		diff++
		if worst == "" {
			worst = fmt.Sprintf("f32_to_e4m3(x=0x%08x): ref=0x%02x emu=0x%02x", corpus.F32Unary[i], r, e)
		}
	}
	nAll := min(len(ref.CvtE4M3AllToF32), len(emu.CvtE4M3AllToF32))
	for i := range nAll {
		total++
		r, e := ref.CvtE4M3AllToF32[i], emu.CvtE4M3AllToF32[i]
		if r == e {
			exact++
			continue
		}
		if ClassifyF32(r) == ClassNaN && ClassifyF32(e) == ClassNaN {
			nanOnly++
			continue
		}
		diff++
		if worst == "" {
			worst = fmt.Sprintf("e4m3_to_f32(0x%02x): ref=0x%08x emu=0x%08x", i, r, e)
		}
	}
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	} else if nanOnly > 0 {
		v = VerdictBitExactFiniteNaNDiff
	}
	notes := fmt.Sprintf("%d/%d bit-exact (%d NaN-only, %d non-NaN)", exact, total, nanOnly, diff)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-CVT-E4M3", Operation: "cvt f32<->fp8 e4m3 (satfinite RN + all 256 e4m3->f32)", Verdict: v, SampleCount: total, Notes: notes}
}

func compareFP4Row(ref, emu *Family1Output) Row {
	if len(ref.CvtFP4AllToF32) == 0 {
		return Row{
			RowID:     "F1-CVT-FP4",
			Operation: "cvt fp4 e2m1->f32 (all 16 nibbles)",
			Verdict:   VerdictKnownGapUndeclared,
			Notes:     "cvt_f16x2_e2m1x2 not supported/verified on target per devicetable",
		}
	}
	var total, exact, diff int64
	var worst string
	n := min(len(ref.CvtFP4AllToF32), len(emu.CvtFP4AllToF32))
	for i := range n {
		total++
		if ref.CvtFP4AllToF32[i] == emu.CvtFP4AllToF32[i] {
			exact++
		} else {
			diff++
			if worst == "" {
				worst = fmt.Sprintf("e2m1(0x%x): ref=0x%08x emu=0x%08x", i, ref.CvtFP4AllToF32[i], emu.CvtFP4AllToF32[i])
			}
		}
	}
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	}
	notes := fmt.Sprintf("%d/%d bit-exact (all 16 e2m1 codes; f32->fp4 encode is undeclared in cudahostemu.h)", exact, total)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-CVT-FP4", Operation: "cvt fp4 e2m1->f32 (all 16 nibbles)", Verdict: v, SampleCount: total, Notes: notes}
}

func compareCvtIntRow(ref, emu []int32, corpus *Family1Corpus) Row {
	var total, exact, inRangeDiff, outRangeDiff int64
	var worstIn, worstOut string
	n := min(len(ref), len(emu))
	for i := range n {
		total++
		if ref[i] == emu[i] {
			exact++
			continue
		}
		u := corpus.F32Unary[i]
		f := math.Float32frombits(u)
		inRange := !math.IsNaN(float64(f)) && !math.IsInf(float64(f), 0) && f >= -2147483648.0 && f < 2147483648.0
		if inRange {
			inRangeDiff++
			if worstIn == "" {
				worstIn = fmt.Sprintf("__float2int_rn(0x%08x=%g): ref=%d emu=%d", u, f, ref[i], emu[i])
			}
		} else {
			outRangeDiff++
			if worstOut == "" {
				worstOut = fmt.Sprintf("__float2int_rn(0x%08x=%g): ref=0x%08x emu=0x%08x", u, f, uint32(ref[i]), uint32(emu[i]))
			}
		}
	}
	v := VerdictBitExact
	if inRangeDiff > 0 || outRangeDiff > 0 {
		v = VerdictSemanticMismatch
	}
	notes := fmt.Sprintf("%d/%d exact (in-range diffs=%d, out-of-range/NaN/Inf diffs=%d)", exact, total, inRangeDiff, outRangeDiff)
	if worstIn != "" {
		notes += "; first in-range: " + worstIn
	}
	if worstOut != "" {
		notes += "; first OOR/NaN: " + worstOut
	}
	return Row{RowID: "F1-CVT-INT", Operation: "__float2int_rn(f32->s32)", Verdict: v, SampleCount: total, Notes: notes}
}

func compareIntRow(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, diff int64
	var worst string
	check := func(name string, rs, es []uint32) {
		n := min(len(rs), len(es))
		for i := range n {
			total++
			if rs[i] == es[i] {
				exact++
			} else {
				diff++
				if worst == "" {
					worst = fmt.Sprintf("%s(a=0x%08x b=0x%08x s=0x%04x): ref=0x%08x emu=0x%08x",
						name, corpus.IntA[i], corpus.IntB[i], corpus.IntSel[i], rs[i], es[i])
				}
			}
		}
	}
	check("__popc", ref.Popc, emu.Popc)
	if ref.HasBytePerm && emu.HasBytePerm {
		check("__byte_perm", ref.BytePerm, emu.BytePerm)
	}
	check("int_arith", ref.IntArith, emu.IntArith)
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	}
	op := "__popc, __byte_perm, u32 arith"
	if !emu.HasBytePerm {
		op = "__popc, u32 arith (__byte_perm undeclared in detsched.h)"
	}
	notes := fmt.Sprintf("%d/%d bit-exact", exact, total)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-INT", Operation: op, Verdict: v, SampleCount: total, Notes: notes}
}

func compareShflRow(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, diff int64
	var worst string
	check := func(name string, rs, es []uint32) {
		n := min(len(rs), len(es))
		for i := range n {
			total++
			if rs[i] == es[i] {
				exact++
			} else {
				diff++
				if worst == "" {
					ci, lane := i/32, i%32
					sc := corpus.ShflCases[ci]
					worst = fmt.Sprintf("%s(case=%d lane=%d mask=0x%08x param=%d width=%d): ref=0x%08x emu=0x%08x",
						name, ci, lane, sc.Mask, sc.Param, sc.Width, rs[i], es[i])
				}
			}
		}
	}
	check("__shfl_sync", ref.ShflIdx, emu.ShflIdx)
	check("__shfl_down_sync", ref.ShflDown, emu.ShflDown)
	check("__shfl_up_sync", ref.ShflUp, emu.ShflUp)
	check("__shfl_xor_sync", ref.ShflXor, emu.ShflXor)
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	}
	notes := fmt.Sprintf("%d/%d bit-exact (%d mismatches)", exact, total, diff)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-SHFL", Operation: "__shfl_{sync,down_sync,up_sync,xor_sync} (widths 2..32, full+subwarp masks)", Verdict: v, SampleCount: total, Notes: notes}
}

func compareVoteRow(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, diff int64
	var worst string
	check := func(name string, rs, es []uint32) {
		n := min(len(rs), len(es))
		for i := range n {
			total++
			if rs[i] == es[i] {
				exact++
			} else {
				diff++
				if worst == "" {
					ci, lane := i/32, i%32
					sc := corpus.ShflCases[ci]
					worst = fmt.Sprintf("%s(case=%d lane=%d mask=0x%08x pred=0x%08x): ref=0x%08x emu=0x%08x",
						name, ci, lane, sc.Mask, sc.PredBits, rs[i], es[i])
				}
			}
		}
	}
	check("__ballot_sync", ref.VoteBallot, emu.VoteBallot)
	check("__any_sync", ref.VoteAny, emu.VoteAny)
	check("__all_sync", ref.VoteAll, emu.VoteAll)
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	}
	notes := fmt.Sprintf("%d/%d bit-exact (%d mismatches)", exact, total, diff)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-VOTE", Operation: "__ballot_sync, __any_sync, __all_sync", Verdict: v, SampleCount: total, Notes: notes}
}

func compareAtomicsRow(ref, emu *Family1Output, corpus *Family1Corpus) Row {
	var total, exact, nanOnly, diff int64
	var worst string
	checkU := func(name string, rs, es []uint32) {
		n := min(len(rs), len(es))
		for i := range n {
			total++
			if rs[i] == es[i] {
				exact++
			} else {
				diff++
				if worst == "" {
					worst = fmt.Sprintf("%s(a=0x%08x b=0x%08x): ref=0x%08x emu=0x%08x",
						name, corpus.AtomU32A[i], corpus.AtomU32B[i], rs[i], es[i])
				}
			}
		}
	}
	checkU("atomicAdd(u32)", ref.AtomAddU32, emu.AtomAddU32)
	checkU("atomicExch(u32)", ref.AtomExchU32, emu.AtomExchU32)
	checkU("atomicCAS(u32)", ref.AtomCasU32, emu.AtomCasU32)
	checkU("atomicMin(u32)", ref.AtomMinU32, emu.AtomMinU32)
	checkU("atomicMax(u32)", ref.AtomMaxU32, emu.AtomMaxU32)
	checkU("atomicOr(u32)", ref.AtomOrU32, emu.AtomOrU32)
	checkU("atomicAnd(u32)", ref.AtomAndU32, emu.AtomAndU32)
	nF := min(len(ref.AtomAddF32), len(emu.AtomAddF32))
	for i := range nF {
		total++
		r, e := ref.AtomAddF32[i], emu.AtomAddF32[i]
		if r == e {
			exact++
			continue
		}
		if ClassifyF32(r) == ClassNaN && ClassifyF32(e) == ClassNaN {
			nanOnly++
			continue
		}
		diff++
		if worst == "" {
			worst = fmt.Sprintf("atomicAdd(f32)(a=0x%08x b=0x%08x): ref=0x%08x emu=0x%08x",
				corpus.AtomF32A[i], corpus.AtomF32B[i], r, e)
		}
	}
	// Contended atomicAdd conservation check.
	total++
	if emu.AtomContendFinal == emu.AtomContendExpected && ref.AtomContendFinal == ref.AtomContendExpected {
		exact++
	} else {
		diff++
		worst = fmt.Sprintf("contended atomicAdd: emu=%d/%d ref=%d/%d",
			emu.AtomContendFinal, emu.AtomContendExpected, ref.AtomContendFinal, ref.AtomContendExpected)
	}
	v := VerdictBitExact
	if diff > 0 {
		v = VerdictSemanticMismatch
	} else if nanOnly > 0 {
		v = VerdictBitExactFiniteNaNDiff
	}
	notes := fmt.Sprintf("%d/%d bit-exact (contended %d/%d; NaN-only=%d)",
		exact, total, emu.AtomContendFinal, emu.AtomContendExpected, nanOnly)
	if worst != "" {
		notes += "; first: " + worst
	}
	return Row{RowID: "F1-ATOMICS", Operation: "atomic{Add,Exch,CAS,Min,Max,Or,And}(u32), atomicAdd(f32), contended RMW", Verdict: v, SampleCount: total, Notes: notes}
}

// ProbeUndeclaredGaps verifies by host compilation that undeclared CUDA
// intrinsics fail to compile in cudahostemu.h (and detsched.h if present),
// emitting KNOWN_GAP_UNDECLARED rows with verified compiler error diagnostics.
func ProbeUndeclaredGaps(ctx context.Context, dir, detschedPath string) ([]Row, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := WritePatchedHeaders(dir, detschedPath, nil); err != nil {
		return nil, err
	}
	cxx, err := hostemu.Compiler()
	if err != nil {
		return nil, err
	}

	type gapProbe struct {
		rowID   string
		runtime string
		header  string
		op      string
		stmt    string
	}
	probes := []gapProbe{
		{"F1-FP-ROUND-GAP", RuntimeHostemuThreads, "cudahostemu.h", "__fadd_rz / __fadd_ru / __fadd_rd", "volatile float r = __fadd_rz(1.0f, 2.0f); (void)r;"},
		{"F1-CVT-E5M2-GAP", RuntimeHostemuThreads, "cudahostemu.h", "__nv_fp8_e5m2 / __NV_E5M2", "__nv_fp8_e5m2 v; (void)v;"},
		{"F1-CVT-F16TYPE-GAP", RuntimeHostemuThreads, "cudahostemu.h", "__half / __float2half_rn", "__half h = __float2half_rn(1.0f); (void)h;"},
		{"F1-FASTMATH-GAP", RuntimeHostemuThreads, "cudahostemu.h", "__saturatef (and CUDA __sinf/__cosf/__logf/__powf; note glibc declares __sinf/__cosf internally on Linux)", "volatile float r = __saturatef(1.0f); (void)r;"},
		{"F1-INT-BIT-GAP", RuntimeHostemuThreads, "cudahostemu.h", "__clz / __ffs / __brev", "volatile int r = __clz(1u) + __ffs(1) + (int)__brev(1u); (void)r;"},
		{"F1-ATOMIC-GAP", RuntimeHostemuThreads, "cudahostemu.h", "atomicSub / atomicXor / atomicInc / atomicDec", "unsigned x = 0; atomicSub(&x, 1u); atomicXor(&x, 1u);"},
		{"F2-FENCE-SYS-GAP", RuntimeHostemuThreads, "cudahostemu.h", "__threadfence_system()", "__threadfence_system();"},
		{"F2-GRID-SYNC-GAP", RuntimeHostemuThreads, "cudahostemu.h", "cooperative_groups::this_grid()", "auto g = cooperative_groups::this_grid(); g.sync();"},
	}
	if detschedPath != "" {
		probes = append(probes,
			gapProbe{"F1-DET-WARP-GAP", RuntimeDetsched, "detsched.h", "__shfl_xor_sync / __ballot_sync", "volatile unsigned r = __ballot_sync(0xffffffffu, 1); (void)r;"},
			gapProbe{"F1-DET-NARROW-GAP", RuntimeDetsched, "detsched.h", "__nv_bfloat16 / __float2bfloat16_rn", "__nv_bfloat16 b = __float2bfloat16_rn(1.0f); (void)b;"},
			gapProbe{"F1-DET-BYTEPERM-GAP", RuntimeDetsched, "detsched.h", "__byte_perm", "volatile unsigned r = __byte_perm(1u, 2u, 0x3210u); (void)r;"},
		)
	}

	rows := make([]Row, len(probes))
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	var firstErr error
	var mu sync.Mutex
	for i, p := range probes {
		wg.Add(1)
		go func(i int, p gapProbe) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			src := fmt.Sprintf("#include %q\nvoid probe() { %s }\n", p.header, p.stmt)
			cc := filepath.Join(dir, fmt.Sprintf("gap_%d.cc", i))
			obj := filepath.Join(dir, fmt.Sprintf("gap_%d.o", i))
			if err := os.WriteFile(cc, []byte(src), 0o644); err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				mu.Unlock()
				return
			}
			cmd := exec.CommandContext(ctx, cxx, "-std=c++20", "-c", "-I", dir, cc, "-o", obj)
			cmd.WaitDelay = time.Second
			out, err := cmd.CombinedOutput()
			if err == nil {
				rows[i] = Row{
					RowID:          p.rowID,
					Family:         "1-inst",
					Operation:      p.op,
					Runtime:        p.runtime,
					Label:          LabelTested,
					Verdict:        VerdictSemanticMismatch,
					DetectionPower: DetectionPower{Status: "N/A"},
					Notes:          "UNEXPECTED: probe compiled cleanly; header now declares this op",
				}
				return
			}
			rows[i] = Row{
				RowID:          p.rowID,
				Family:         "1-inst",
				Operation:      p.op,
				Runtime:        p.runtime,
				Label:          LabelTested,
				Verdict:        VerdictKnownGapUndeclared,
				DetectionPower: DetectionPower{Status: "N/A", KillDetail: "compile-time gap probe"},
				Notes:          "verified compile error: " + firstErrorLine(string(out)),
			}
		}(i, p)
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return rows, nil
}

func firstErrorLine(s string) string {
	for _, line := range strings.Split(s, "\n") {
		if strings.Contains(line, "error:") {
			return strings.TrimSpace(line)
		}
	}
	line := strings.TrimSpace(s)
	if len(line) > 120 {
		return line[:120]
	}
	return line
}

// flippedContraction checks (1+2^-12)^2 - (1+2^-11). Only a fused
// multiply-add keeps the low bit through cancellation.
func flippedContraction(c *Family1Corpus, base, planted []uint32) bool {
	x := math.Float32bits(1 + 0x1p-12)
	y := math.Float32bits(-(1 + 0x1p-11))
	fused := math.Float32bits(0x1p-24)
	for i := range min(len(base), len(planted), len(c.F32TriA), len(c.F32TriB), len(c.F32TriC)) {
		if c.F32TriA[i] == x && c.F32TriB[i] == x && c.F32TriC[i] == y {
			return base[i] == 0 && planted[i] == fused || base[i] == fused && planted[i] == 0
		}
	}
	return false
}

// RunFamily1Plants compiles and executes every Family 1 plant in PlantCatalog
// against scratch copies of the headers, returning DetectionPower keyed by
// "rowID|runtime".
func RunFamily1Plants(ctx context.Context, dir, detschedPath string, corpus *Family1Corpus, baseThreads, baseFibers, baseDet *Family1Output) (map[string]DetectionPower, error) {
	results := make(map[string]DetectionPower)
	var mu sync.Mutex
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup

	for i := range PlantCatalog {
		pl := &PlantCatalog[i]
		var f1Rows []string
		for _, rid := range pl.RowIDs {
			if strings.HasPrefix(rid, "F1-") {
				f1Rows = append(f1Rows, rid)
			}
		}
		if len(f1Rows) == 0 {
			continue
		}
		for _, rt := range expandPlantRuntimes(pl.Runtime, detschedPath != "") {
			var base *Family1Output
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
			go func(pl *PlantSpec, rt string, f1Rows []string, base *Family1Output) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()

				pDir := filepath.Join(dir, fmt.Sprintf("plant_%s_%s", pl.ID, rt))
				bin, err := CompileFamily1Host(ctx, pDir, rt, detschedPath, pl)
				if err != nil {
					mu.Lock()
					for _, rid := range f1Rows {
						results[rid+"|"+rt] = DetectionPower{
							PlantID:       pl.ID,
							PlantCompiled: false,
							PlantCaught:   false,
							Status:        DetectionPowerNone,
							KillDetail:    "compile failed: " + firstErrorLine(err.Error()),
						}
					}
					mu.Unlock()
					return
				}
				got, err := RunFamily1Binary(ctx, bin, corpus)
				if err != nil {
					mu.Lock()
					for _, rid := range f1Rows {
						results[rid+"|"+rt] = DetectionPower{
							PlantID:       pl.ID,
							PlantCompiled: true,
							PlantCaught:   false,
							Status:        DetectionPowerNone,
							KillDetail:    "planted binary failed at runtime: " + firstErrorLine(err.Error()),
						}
					}
					mu.Unlock()
					return
				}
				cmpRows := CompareFamily1(base, got, corpus, rt, "plant-vs-baseline", LabelTested)
				byID := make(map[string]Row, len(cmpRows))
				for _, r := range cmpRows {
					byID[r.RowID] = r
				}
				mu.Lock()
				for _, rid := range f1Rows {
					r, ok := byID[rid]
					caught := ok && r.Verdict != VerdictBitExact
					dp := DetectionPower{
						PlantID:       pl.ID,
						PlantCompiled: true,
						PlantCaught:   caught,
						PlantResult:   LabelMeasured,
						Status:        DetectionPowerNone,
					}
					if rid == "F1-FP-PLAIN" && !flippedContraction(corpus, base.PlainMad, got.PlainMad) {
						dp.PlantCaught = false
						dp.KillDetail = "MISSED: cancellation witness did not switch between zero and 2^-24"
					} else if caught {
						dp.Status = DetectionPowerCaught
						dp.KillDetail = fmt.Sprintf("caught (%s): %s", r.Verdict, r.Notes)
					} else {
						dp.KillDetail = fmt.Sprintf("MISSED: planted output matched baseline on %s", rid)
					}
					results[rid+"|"+rt] = dp
				}
				mu.Unlock()
			}(pl, rt, f1Rows, base)
		}
	}
	wg.Wait()
	return results, nil
}

func expandPlantRuntimes(rt string, hasDetsched bool) []string {
	switch rt {
	case "cudahostemu":
		return []string{RuntimeHostemuThreads, RuntimeHostemuFibers}
	case RuntimeDetsched:
		if hasDetsched {
			return []string{RuntimeDetsched}
		}
		return nil
	default:
		return []string{rt}
	}
}

// family1HostCXX is the C++ runner compiled against either cudahostemu.h
// (threads or fibers) or detsched.h.
const family1HostCXX = `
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

struct ShflCase {
    uint32_t mask;
    int32_t param;
    int32_t width;
    uint32_t pred_bits;
};

static bool read_exact(FILE* f, void* p, size_t n) {
    return n == 0 || std::fread(p, 1, n, f) == n;
}
static bool write_exact(FILE* f, const void* p, size_t n) {
    return n == 0 || std::fwrite(p, 1, n, f) == n;
}
static bool read_u32_vec(FILE* f, std::vector<uint32_t>& v) {
    uint32_t n = 0;
    if (!read_exact(f, &n, 4)) return false;
    v.resize(n);
    return read_exact(f, v.data(), n * sizeof(uint32_t));
}
template <typename T>
static bool write_vec(FILE* f, const std::vector<T>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    if (!write_exact(f, &n, 4)) return false;
    return write_exact(f, v.data(), n * sizeof(T));
}

__global__ void k_contend_atomic(uint32_t* counter, int iters) {
    for (int i = 0; i < iters; ++i) {
        atomicAdd(counter, 1u);
    }
}

#ifndef EMUCONF_DETSCHED
__global__ void k_shfl_vote(
    const uint32_t* vals,
    const ShflCase* cases,
    int ncases,
    uint32_t* out_idx,
    uint32_t* out_down,
    uint32_t* out_up,
    uint32_t* out_xor,
    uint32_t* out_ballot,
    uint32_t* out_any,
    uint32_t* out_all) {
    int c = static_cast<int>(blockIdx.x);
    int lane = static_cast<int>(threadIdx.x);
    if (c >= ncases || lane >= 32) return;
    ShflCase sc = cases[c];
    unsigned mask = sc.mask;
    if (mask == 0x000000ffu) {
        mask = 0xffu << ((lane / 8) * 8);
    }
    uint32_t v = vals[c * 32 + lane];
    int pred = static_cast<int>((sc.pred_bits >> lane) & 1u);
    int o = c * 32 + lane;
    out_idx[o] = __shfl_sync(mask, v, sc.param, sc.width);
    out_down[o] = __shfl_down_sync(mask, v, static_cast<unsigned>(sc.param), sc.width);
    out_up[o] = __shfl_up_sync(mask, v, static_cast<unsigned>(sc.param), sc.width);
    out_xor[o] = __shfl_xor_sync(mask, v, sc.param, sc.width);
    out_ballot[o] = __ballot_sync(mask, pred);
    out_any[o] = static_cast<uint32_t>(__any_sync(mask, pred) != 0 ? 1 : 0);
    out_all[o] = static_cast<uint32_t>(__all_sync(mask, pred) != 0 ? 1 : 0);
}
#endif

static uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
static float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s corpus.bin output.bin\n", argv[0]);
        return 2;
    }
    FILE* in = std::fopen(argv[1], "rb");
    if (!in) {
        std::perror("fopen corpus");
        return 2;
    }
    std::vector<uint32_t> f32_un, f32_ba, f32_bb, f32_ta, f32_tb, f32_tc;
    std::vector<uint32_t> int_a, int_b, int_sel, shfl_vals;
    std::vector<ShflCase> shfl_cases;
    std::vector<uint32_t> atom_ua, atom_ub, atom_fa, atom_fb;

    bool ok = read_u32_vec(in, f32_un) &&
              read_u32_vec(in, f32_ba) && read_u32_vec(in, f32_bb) &&
              read_u32_vec(in, f32_ta) && read_u32_vec(in, f32_tb) && read_u32_vec(in, f32_tc) &&
              read_u32_vec(in, int_a) && read_u32_vec(in, int_b) && read_u32_vec(in, int_sel) &&
              read_u32_vec(in, shfl_vals);
    if (ok) {
        uint32_t nsc = 0;
        ok = read_exact(in, &nsc, 4);
        if (ok) {
            shfl_cases.resize(nsc);
            ok = read_exact(in, shfl_cases.data(), nsc * sizeof(ShflCase));
        }
    }
    ok = ok && read_u32_vec(in, atom_ua) && read_u32_vec(in, atom_ub) &&
         read_u32_vec(in, atom_fa) && read_u32_vec(in, atom_fb);
    std::fclose(in);
    if (!ok) {
        std::fprintf(stderr, "failed to read corpus\n");
        return 3;
    }

    const size_t n_un = f32_un.size();
    const size_t n_bin = f32_ba.size();
    const size_t n_tri = f32_ta.size();
    const size_t n_int = int_a.size();
    const size_t n_au = atom_ua.size();
    const size_t n_af = atom_fa.size();

    std::vector<uint32_t> fmaf_out(n_tri), plain_mad(n_tri), fadd_fmul_rn(n_tri);
    std::vector<uint32_t> fadd_rn(n_bin), fmul_rn(n_bin), fsub_rn(n_bin), fdiv_rn(n_bin), fdivf(n_bin);
    std::vector<uint32_t> frcp_rn(n_un), fsqrt_rn(n_un);
    std::vector<uint16_t> bf16_rn, bf16_f2bf, f16_out;
    std::vector<uint32_t> bf16_all, f16_all, e4m3_all, fp4_all;
    std::vector<uint8_t> e4m3_out;
    std::vector<int32_t> cvt_int(n_un);
    std::vector<uint32_t> fmin_out(n_bin), fmax_out(n_bin), min_unq(n_bin), max_unq(n_bin);
    std::vector<uint32_t> popc_out(n_int), bperm_out, int_arith(n_int);
    std::vector<uint32_t> shfl_idx, shfl_down, shfl_up, shfl_xor, v_ballot, v_any, v_all;
    std::vector<uint32_t> a_add(n_au), a_exch(n_au), a_cas(n_au), a_min(n_au), a_max(n_au), a_or(n_au), a_and(n_au);
    std::vector<uint32_t> a_addf(n_af);
    std::vector<uint32_t> expf_fast(n_un), expf_std(n_un), rsqrt_out(n_un), sin_out(n_un), cos_out(n_un);
    std::vector<uint32_t> sc_s, sc_c, log_out(n_un), pow_out(n_bin);

    for (size_t i = 0; i < n_tri; ++i) {
        float a = u2f(f32_ta[i]), b = u2f(f32_tb[i]), c = u2f(f32_tc[i]);
        fmaf_out[i] = f2u(fmaf(a, b, c));
#ifdef EMUCONF_FLIP_CONTRACTION
        plain_mad[i] = f2u(eg_plant_plain_mad(a, b, c));
#else
        plain_mad[i] = f2u(a * b + c);
#endif
        fadd_fmul_rn[i] = f2u(__fadd_rn(__fmul_rn(a, b), c));
    }
    for (size_t i = 0; i < n_bin; ++i) {
        float a = u2f(f32_ba[i]), b = u2f(f32_bb[i]);
        fadd_rn[i] = f2u(__fadd_rn(a, b));
        fmul_rn[i] = f2u(__fmul_rn(a, b));
        fsub_rn[i] = f2u(__fsub_rn(a, b));
        fdiv_rn[i] = f2u(__fdiv_rn(a, b));
        fdivf[i] = f2u(__fdividef(a, b));
        fmin_out[i] = f2u(fminf(a, b));
        fmax_out[i] = f2u(fmaxf(a, b));
        min_unq[i] = f2u(min(a, b));
        max_unq[i] = f2u(max(a, b));
        pow_out[i] = f2u(powf(a, b));
    }
    for (size_t i = 0; i < n_un; ++i) {
        float x = u2f(f32_un[i]);
        frcp_rn[i] = f2u(__frcp_rn(x));
        fsqrt_rn[i] = f2u(__fsqrt_rn(x));
        cvt_int[i] = static_cast<int32_t>(__float2int_rn(x));
        expf_fast[i] = f2u(__expf(x));
        expf_std[i] = f2u(expf(x));
        rsqrt_out[i] = f2u(rsqrtf(x));
        sin_out[i] = f2u(sinf(x));
        cos_out[i] = f2u(cosf(x));
        log_out[i] = f2u(logf(x));
    }
    for (size_t i = 0; i < n_int; ++i) {
        uint32_t a = int_a[i], b = int_b[i];
        popc_out[i] = static_cast<uint32_t>(__popc(a));
        uint32_t sh = b & 31u;
        uint32_t d = (b == 0) ? 1u : b;
        int_arith[i] = (a + b) ^ (a * b) ^ (a >> sh) ^ (a << sh) ^ (a / d) ^ (a % d);
    }

    // Single-op atomics (run inside a 1x1 launch so detsched runtime is active).
    auto run_single_atomics = [&]() {
        for (size_t i = 0; i < n_au; ++i) {
            uint32_t x;
            x = atom_ua[i]; atomicAdd(&x, atom_ub[i]); a_add[i] = x;
            x = atom_ua[i]; uint32_t old = atomicExch(&x, atom_ub[i]); a_exch[i] = old ^ x;
            x = atom_ua[i]; uint32_t cmp = (i & 1) ? atom_ua[i] : (atom_ua[i] ^ 1u);
            atomicCAS(&x, cmp, atom_ub[i]); a_cas[i] = x;
            x = atom_ua[i]; atomicMin(&x, atom_ub[i]); a_min[i] = x;
            x = atom_ua[i]; atomicMax(&x, atom_ub[i]); a_max[i] = x;
            x = atom_ua[i]; atomicOr(&x, atom_ub[i]); a_or[i] = x;
            x = atom_ua[i]; atomicAnd(&x, atom_ub[i]); a_and[i] = x;
        }
        for (size_t i = 0; i < n_af; ++i) {
            float fx = u2f(atom_fa[i]);
            atomicAdd(&fx, u2f(atom_fb[i]));
            a_addf[i] = f2u(fx);
        }
    };

    uint32_t contend_counter = 0;
    uint32_t contend_expected = 0;
    uint32_t flags = 0;

#ifdef EMUCONF_DETSCHED
    {
        eg_det_runtime rt;
        rt.max_steps = 400000;
        rt.tape.reset_seed(0x123456789abcdef0ull);
        eg_det_run_launch(rt, dim3(1), dim3(1), run_single_atomics);
    }
    {
        eg_det_runtime rt;
        rt.sm_count = 4;
        rt.max_steps = 400000;
        rt.tape.reset_seed(0xfeedfacecafebeefull);
        const int blocks = 4, threads = 8, iters = 16;
        contend_expected = static_cast<uint32_t>(blocks * threads * iters);
        eg_det_run_launch(rt, dim3(blocks), dim3(threads), [&]() {
            k_contend_atomic(&contend_counter, iters);
        });
    }
#else
    flags = 1u | 2u | 4u | 8u;
    bf16_rn.resize(n_un);
    bf16_f2bf.resize(n_un);
    f16_out.resize(n_un);
    e4m3_out.resize(n_un);
    sc_s.resize(n_un);
    sc_c.resize(n_un);
    for (size_t i = 0; i < n_un; ++i) {
        float x = u2f(f32_un[i]);
        __nv_bfloat16 b = __float2bfloat16_rn(x);
        bf16_rn[i] = b.b;
        bf16_f2bf[i] = eg_emu_f32_to_bf16(x);
        f16_out[i] = eg_emu_f32_to_f16(x);
        e4m3_out[i] = eg_emu_f32_to_e4m3(x);
        float s = 0, c = 0;
        sincosf(x, &s, &c);
        sc_s[i] = f2u(s);
        sc_c[i] = f2u(c);
    }
    bf16_all.resize(65536);
    f16_all.resize(65536);
    for (uint32_t u = 0; u < 65536; ++u) {
        __nv_bfloat16 b{static_cast<uint16_t>(u)};
        bf16_all[u] = f2u(__bfloat162float(b));
        f16_all[u] = f2u(eg_emu_f16_value(static_cast<uint16_t>(u)));
    }
    e4m3_all.resize(256);
    for (uint32_t u = 0; u < 256; ++u) {
        e4m3_all[u] = f2u(eg_emu_e4m3(u));
    }
    fp4_all.resize(16);
    for (uint32_t u = 0; u < 16; ++u) {
        fp4_all[u] = f2u(eg_emu_e2m1(u));
    }
    bperm_out.resize(n_int);
    for (size_t i = 0; i < n_int; ++i) {
        bperm_out[i] = __byte_perm(int_a[i], int_b[i], int_sel[i]);
    }
    const size_t n_sv = shfl_cases.size() * 32;
    shfl_idx.resize(n_sv);
    shfl_down.resize(n_sv);
    shfl_up.resize(n_sv);
    shfl_xor.resize(n_sv);
    v_ballot.resize(n_sv);
    v_any.resize(n_sv);
    v_all.resize(n_sv);
    eg_emu_launch(dim3(static_cast<unsigned>(shfl_cases.size())), dim3(32), 0,
                  k_shfl_vote, shfl_vals.data(), shfl_cases.data(), static_cast<int>(shfl_cases.size()),
                  shfl_idx.data(), shfl_down.data(), shfl_up.data(), shfl_xor.data(),
                  v_ballot.data(), v_any.data(), v_all.data());
    run_single_atomics();
    {
        const int blocks = 1, threads = 128, iters = 64;
        contend_expected = static_cast<uint32_t>(blocks * threads * iters);
        eg_emu_launch(dim3(blocks), dim3(threads), 0, k_contend_atomic, &contend_counter, iters);
    }
#endif

    FILE* out = std::fopen(argv[2], "wb");
    if (!out) {
        std::perror("fopen output");
        return 4;
    }
    const char magic[4] = {'F', '1', 'O', '1'};
    bool wok = write_exact(out, magic, 4) && write_exact(out, &flags, 4) &&
               write_vec(out, fmaf_out) && write_vec(out, plain_mad) && write_vec(out, fadd_fmul_rn) &&
               write_vec(out, fadd_rn) && write_vec(out, fmul_rn) && write_vec(out, fsub_rn) &&
               write_vec(out, fdiv_rn) && write_vec(out, frcp_rn) && write_vec(out, fsqrt_rn) && write_vec(out, fdivf) &&
               write_vec(out, bf16_rn) && write_vec(out, bf16_f2bf) && write_vec(out, bf16_all) &&
               write_vec(out, f16_out) && write_vec(out, f16_all) &&
               write_vec(out, e4m3_out) && write_vec(out, e4m3_all) && write_vec(out, fp4_all) &&
               write_vec(out, cvt_int) &&
               write_vec(out, fmin_out) && write_vec(out, fmax_out) && write_vec(out, min_unq) && write_vec(out, max_unq) &&
               write_vec(out, popc_out) && write_vec(out, bperm_out) && write_vec(out, int_arith) &&
               write_vec(out, shfl_idx) && write_vec(out, shfl_down) && write_vec(out, shfl_up) && write_vec(out, shfl_xor) &&
               write_vec(out, v_ballot) && write_vec(out, v_any) && write_vec(out, v_all) &&
               write_vec(out, a_add) && write_vec(out, a_exch) && write_vec(out, a_cas) &&
               write_vec(out, a_min) && write_vec(out, a_max) && write_vec(out, a_or) && write_vec(out, a_and) &&
               write_vec(out, a_addf) &&
               write_exact(out, &contend_counter, 4) && write_exact(out, &contend_expected, 4) &&
               write_vec(out, expf_fast) && write_vec(out, expf_std) && write_vec(out, rsqrt_out) &&
               write_vec(out, sin_out) && write_vec(out, cos_out) && write_vec(out, sc_s) && write_vec(out, sc_c) &&
               write_vec(out, log_out) && write_vec(out, pow_out);
    std::fclose(out);
    return wok ? 0 : 5;
}
`

// Family1CUDASource returns the standalone CUDA C++ source for GB10 sm_121a
// producing exact bit-pattern outputs for every Family 1 instruction group.
func Family1CUDASource() string {
	return family1CUDASource
}

const family1CUDASource = `
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

struct ShflCase {
    uint32_t mask;
    int32_t param;
    int32_t width;
    uint32_t pred_bits;
};

__device__ __forceinline__ float u2f(uint32_t u) { return __uint_as_float(u); }
__device__ __forceinline__ uint32_t f2u(float f) { return __float_as_uint(f); }

extern "C" __global__ void f1_tri_ops(
    const uint32_t* a_in, const uint32_t* b_in, const uint32_t* c_in, int n,
    uint32_t* fma_out, uint32_t* plain_mad, uint32_t* fadd_fmul_rn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = u2f(a_in[i]), b = u2f(b_in[i]), c = u2f(c_in[i]);
    fma_out[i] = f2u(fmaf(a, b, c));
    plain_mad[i] = f2u(a * b + c);
    fadd_fmul_rn[i] = f2u(__fadd_rn(__fmul_rn(a, b), c));
}

extern "C" __global__ void f1_bin_ops(
    const uint32_t* a_in, const uint32_t* b_in, int n,
    uint32_t* fadd_rn, uint32_t* fmul_rn, uint32_t* fsub_rn, uint32_t* fdiv_rn, uint32_t* fdivf,
    uint32_t* fmin_out, uint32_t* fmax_out, uint32_t* min_unq, uint32_t* max_unq, uint32_t* pow_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = u2f(a_in[i]), b = u2f(b_in[i]);
    fadd_rn[i] = f2u(__fadd_rn(a, b));
    fmul_rn[i] = f2u(__fmul_rn(a, b));
    fsub_rn[i] = f2u(__fsub_rn(a, b));
    fdiv_rn[i] = f2u(__fdiv_rn(a, b));
    fdivf[i] = f2u(__fdividef(a, b));
    fmin_out[i] = f2u(fminf(a, b));
    fmax_out[i] = f2u(fmaxf(a, b));
    min_unq[i] = f2u(min(a, b));
    max_unq[i] = f2u(max(a, b));
    pow_out[i] = f2u(powf(a, b));
}

extern "C" __global__ void f1_unary_ops(
    const uint32_t* x_in, int n,
    uint32_t* frcp_rn, uint32_t* fsqrt_rn,
    uint16_t* bf16_rn, uint16_t* f16_out, uint8_t* e4m3_out, int32_t* cvt_int,
    uint32_t* expf_fast, uint32_t* expf_std, uint32_t* rsqrt_out,
    uint32_t* sin_out, uint32_t* cos_out, uint32_t* sc_s, uint32_t* sc_c, uint32_t* log_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = u2f(x_in[i]);
    frcp_rn[i] = f2u(__frcp_rn(x));
    fsqrt_rn[i] = f2u(__fsqrt_rn(x));
    __nv_bfloat16 bf = __float2bfloat16_rn(x);
    bf16_rn[i] = __bfloat16_as_ushort(bf);
    __half hf = __float2half_rn(x);
    f16_out[i] = __half_as_ushort(hf);
    e4m3_out[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
    cvt_int[i] = static_cast<int32_t>(__float2int_rn(x));
    expf_fast[i] = f2u(__expf(x));
    expf_std[i] = f2u(expf(x));
    rsqrt_out[i] = f2u(rsqrtf(x));
    sin_out[i] = f2u(sinf(x));
    cos_out[i] = f2u(cosf(x));
    float s = 0.0f, c = 0.0f;
    sincosf(x, &s, &c);
    sc_s[i] = f2u(s);
    sc_c[i] = f2u(c);
    log_out[i] = f2u(logf(x));
}

extern "C" __global__ void f1_narrow_tables(
    uint32_t* bf16_all, uint32_t* f16_all, uint32_t* e4m3_all, uint32_t* fp4_all) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) {
        bf16_all[i] = f2u(__bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(i))));
        f16_all[i] = f2u(__half2float(__ushort_as_half(static_cast<uint16_t>(i))));
    }
    if (i < 256) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(i), __NV_E4M3);
        e4m3_all[i] = f2u(__half2float(__half(hr)));
    }
    if (i < 16) {
#if defined(EMUCONF_HAS_CVT_F16X2_E2M1X2)
        uint32_t h2 = 0;
        uint32_t in_byte = static_cast<uint32_t>(i);
        asm("{\n.reg .b8 q;\ncvt.u8.u32 q, %1;\ncvt.rn.f16x2.e2m1x2 %0, q;\n}" : "=r"(h2) : "r"(in_byte));
        fp4_all[i] = f2u(__half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xffffu))));
#else
        fp4_all[i] = 0u;
#endif
    }
}

extern "C" __global__ void f1_int_ops(
    const uint32_t* a_in, const uint32_t* b_in, const uint32_t* sel_in, int n,
    uint32_t* popc_out, uint32_t* bperm_out, uint32_t* arith_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a = a_in[i], b = b_in[i], s = sel_in[i];
    popc_out[i] = static_cast<uint32_t>(__popc(a));
    bperm_out[i] = __byte_perm(a, b, s);
    uint32_t sh = b & 31u;
    uint32_t d = (b == 0) ? 1u : b;
    arith_out[i] = (a + b) ^ (a * b) ^ (a >> sh) ^ (a << sh) ^ (a / d) ^ (a % d);
}

extern "C" __global__ void f1_shfl_vote(
    const uint32_t* vals, const ShflCase* cases, int ncases,
    uint32_t* out_idx, uint32_t* out_down, uint32_t* out_up, uint32_t* out_xor,
    uint32_t* out_ballot, uint32_t* out_any, uint32_t* out_all) {
    int c = blockIdx.x;
    int lane = threadIdx.x;
    if (c >= ncases || lane >= 32) return;
    ShflCase sc = cases[c];
    unsigned mask = sc.mask;
    if (mask == 0x000000ffu) {
        mask = 0xffu << ((lane / 8) * 8);
    }
    uint32_t v = vals[c * 32 + lane];
    int pred = static_cast<int>((sc.pred_bits >> lane) & 1u);
    int o = c * 32 + lane;
    out_idx[o] = __shfl_sync(mask, v, sc.param, sc.width);
    out_down[o] = __shfl_down_sync(mask, v, static_cast<unsigned>(sc.param), sc.width);
    out_up[o] = __shfl_up_sync(mask, v, static_cast<unsigned>(sc.param), sc.width);
    out_xor[o] = __shfl_xor_sync(mask, v, sc.param, sc.width);
    out_ballot[o] = __ballot_sync(mask, pred);
    out_any[o] = static_cast<uint32_t>(__any_sync(mask, pred) != 0 ? 1 : 0);
    out_all[o] = static_cast<uint32_t>(__all_sync(mask, pred) != 0 ? 1 : 0);
}

extern "C" __global__ void f1_atomics_single(
    const uint32_t* ua, const uint32_t* ub, int nu,
    const uint32_t* fa, const uint32_t* fb, int nf,
    uint32_t* scratch_u, float* scratch_f,
    uint32_t* a_add, uint32_t* a_exch, uint32_t* a_cas,
    uint32_t* a_min, uint32_t* a_max, uint32_t* a_or, uint32_t* a_and, uint32_t* a_addf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nu) {
        uint32_t* p = &scratch_u[i];
        *p = ua[i]; atomicAdd(p, ub[i]); a_add[i] = *p;
        *p = ua[i]; uint32_t old = atomicExch(p, ub[i]); a_exch[i] = old ^ *p;
        *p = ua[i]; uint32_t cmp = (i & 1) ? ua[i] : (ua[i] ^ 1u);
        atomicCAS(p, cmp, ub[i]); a_cas[i] = *p;
        *p = ua[i]; atomicMin(p, ub[i]); a_min[i] = *p;
        *p = ua[i]; atomicMax(p, ub[i]); a_max[i] = *p;
        *p = ua[i]; atomicOr(p, ub[i]); a_or[i] = *p;
        *p = ua[i]; atomicAnd(p, ub[i]); a_and[i] = *p;
    }
    if (i < nf) {
        float* fp = &scratch_f[i];
        *fp = u2f(fa[i]);
        atomicAdd(fp, u2f(fb[i]));
        a_addf[i] = f2u(*fp);
    }
}

extern "C" __global__ void f1_atomics_contend(uint32_t* counter, int iters) {
    for (int i = 0; i < iters; ++i) {
        atomicAdd(counter, 1u);
    }
}
`
