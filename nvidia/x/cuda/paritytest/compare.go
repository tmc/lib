package paritytest

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// DefaultRepeatRuns is the default number of additional candidate executions
// used to verify bit-identical repeatability in [CompareKernels].
const DefaultRepeatRuns = 3

// Element constrains kernel output buffers supported by [CompareOutputs] and [CompareKernels].
// Use uint16 for IEEE binary16 (default) or bfloat16 (with CompareOpts.DType = cuda.BF16).
type Element interface {
	~float32 | ~float64 | ~uint16
}

// KernelRunner launches a GPU kernel onto stream.
type KernelRunner func(stream *cuda.Stream) error

// CompareOpts configures numerical tolerances, repeatability count, and receipt provenance.
// When MaxAbsDiff, MaxULP, RelRMSEMax, and CosineMin are all zero, CompareOutputs requires
// zero-ULP / zero-diff numerical agreement in addition to bit-identical repeats.
type CompareOpts struct {
	DType          cuda.DType // optional BF16/F16 disambiguator for ~uint16 buffers (default cuda.F16)
	MaxAbsDiff     float64    // maximum |cand - ref| (>0 enables threshold)
	MaxULP         uint64     // maximum IEEE ULP distance (>0 enables threshold)
	RelRMSEMax     float64    // maximum ||cand - ref||_2 / ||ref||_2 (>0 enables threshold)
	CosineMin      float64    // minimum cosine similarity (>0 enables threshold)
	RepeatRuns     int        // candidate repeat runs in CompareKernels (0 => DefaultRepeatRuns; <0 => 0)
	SourceSHA256   string     // bound kernel/source/binary SHA-256 (maps to BinarySHA256)
	InputSHA256    string     // deterministic input digest (maps to PromptSHA256)
	CaptureSHA256  string     // optional CUPTI capture digest (maps to CaptureSHA256)
	GitSHA         string
	GitDirty       bool
	OverrideFlags  []string
	AllowNonFinite bool
}

// CompareResult reports single-buffer A/B numerical parity and N-run repeatability.
type CompareResult struct {
	Passed             bool     `json:"passed"`
	Elements           int      `json:"elements"`
	FirstDiffPos       int      `json:"first_diff_pos"`
	MaxAbsDiff         float64  `json:"max_abs_diff"`
	RelRMSE            float64  `json:"rel_rmse"`
	CosineSim          float64  `json:"cosine_sim"`
	OutsideFrac        float64  `json:"outside_frac"`
	MaxULP             uint64   `json:"max_ulp"`
	AllFinite          bool     `json:"all_finite"`
	RepeatBitIdentical bool     `json:"repeat_bit_identical"`
	RepeatRuns         int      `json:"repeat_runs"`
	UniqueRunHashes    int      `json:"unique_run_hashes"`
	RefSHA256          string   `json:"ref_sha256"`
	CandSHA256         string   `json:"cand_sha256"`
	RunSHA256s         []string `json:"run_sha256s,omitempty"`
	Detail             string   `json:"detail"`
}

// CompareOutputs compares host slices ref and cand, checks that every slice in repeats
// is byte-for-byte identical to cand, and emits a hash-bound [cudaprofparity.Receipt].
func CompareOutputs[T Element](ref, cand []T, repeats [][]T, opts CompareOpts) (*CompareResult, *cudaprofparity.Receipt) {
	refBytes := encodeElementsLE(ref)
	candBytes := encodeElementsLE(cand)
	res := &CompareResult{
		Elements:           len(ref),
		FirstDiffPos:       -1,
		AllFinite:          true,
		RepeatBitIdentical: true,
		RepeatRuns:         len(repeats),
		RefSHA256:          cudaprofparity.SHA256Bytes(refBytes),
		CandSHA256:         cudaprofparity.SHA256Bytes(candBytes),
	}

	seenHashes := map[string]bool{res.CandSHA256: true}
	for _, run := range repeats {
		rb := encodeElementsLE(run)
		h := cudaprofparity.SHA256Bytes(rb)
		res.RunSHA256s = append(res.RunSHA256s, h)
		seenHashes[h] = true
		if len(run) != len(cand) || !bytes.Equal(candBytes, rb) {
			res.RepeatBitIdentical = false
		}
	}
	res.UniqueRunHashes = len(seenHashes)

	if len(ref) == 0 || len(ref) != len(cand) {
		res.Passed = false
		res.FirstDiffPos = 0
		res.Detail = fmt.Sprintf("length mismatch: ref=%d cand=%d", len(ref), len(cand))
		return res, buildCompareReceipt(res, opts)
	}

	exactMode := opts.MaxAbsDiff <= 0 && opts.MaxULP == 0 && opts.RelRMSEMax <= 0 && opts.CosineMin <= 0

	var refSq, candSq, diffSq, dot float64
	outsideCount := 0
	kind := reflect.TypeFor[T]().Kind()
	isBF16 := kind == reflect.Uint16 && opts.DType == cuda.BF16

	for i := range ref {
		rv, rBits, rFin := promoteElement(ref[i], kind, isBF16)
		cv, cBits, cFin := promoteElement(cand[i], kind, isBF16)
		if !rFin || !cFin {
			res.AllFinite = false
		}
		ulp := elementULP(rBits, cBits, rFin, cFin, rv, cv, kind, isBF16)
		if ulp > res.MaxULP {
			res.MaxULP = ulp
		}

		elemBad := false
		if !rFin || !cFin {
			if !opts.AllowNonFinite || ulp != 0 {
				elemBad = true
			}
		} else {
			d := cv - rv
			ad := math.Abs(d)
			if ad > res.MaxAbsDiff {
				res.MaxAbsDiff = ad
			}
			refSq += rv * rv
			candSq += cv * cv
			diffSq += d * d
			dot += rv * cv

			if exactMode {
				if ulp > 0 || ad > 0 {
					elemBad = true
				}
			} else {
				if opts.MaxAbsDiff > 0 && ad > opts.MaxAbsDiff {
					elemBad = true
				}
				if opts.MaxULP > 0 && ulp > opts.MaxULP {
					elemBad = true
				}
			}
		}
		if elemBad {
			outsideCount++
			if res.FirstDiffPos < 0 {
				res.FirstDiffPos = i
			}
		}
	}

	res.OutsideFrac = float64(outsideCount) / float64(len(ref))
	if refSq > 0 {
		res.RelRMSE = math.Sqrt(diffSq / refSq)
	} else if diffSq > 0 {
		res.RelRMSE = math.Inf(1)
	}
	if refSq > 0 && candSq > 0 {
		res.CosineSim = dot / (math.Sqrt(refSq) * math.Sqrt(candSq))
	} else if refSq == 0 && candSq == 0 {
		res.CosineSim = 1.0
	}

	pass := res.RepeatBitIdentical && outsideCount == 0
	if !res.AllFinite && !opts.AllowNonFinite {
		pass = false
	}
	if opts.RelRMSEMax > 0 && res.RelRMSE > opts.RelRMSEMax {
		pass = false
		if res.FirstDiffPos < 0 {
			res.FirstDiffPos = 0
		}
	}
	if opts.CosineMin > 0 && res.CosineSim < opts.CosineMin {
		pass = false
		if res.FirstDiffPos < 0 {
			res.FirstDiffPos = 0
		}
	}
	if !res.RepeatBitIdentical && res.FirstDiffPos < 0 {
		res.FirstDiffPos = 0
	}
	res.Passed = pass
	res.Detail = fmt.Sprintf("max_abs=%.3e; rel_rmse=%.3e; cos=%.6f; max_ulp=%d; repeat_identical=%v(%d_runs,%d_hashes); cand_sha256=%s",
		res.MaxAbsDiff, res.RelRMSE, res.CosineSim, res.MaxULP, res.RepeatBitIdentical, res.RepeatRuns, res.UniqueRunHashes, res.CandSHA256[:12])
	return res, buildCompareReceipt(res, opts)
}

func buildCompareReceipt(res *CompareResult, opts CompareOpts) *cudaprofparity.Receipt {
	maxAbs := res.MaxAbsDiff
	cosSim := res.CosineSim
	outFrac := res.OutsideFrac
	allFin := res.AllFinite
	return &cudaprofparity.Receipt{
		ParityInput: diff.ParityInput{
			Status:        diff.StatusMeasured,
			Passed:        res.Passed,
			MTimeOnly:     false,
			BinarySHA256:  opts.SourceSHA256,
			PromptSHA256:  opts.InputSHA256,
			CaptureSHA256: opts.CaptureSHA256,
			FirstDiffPos:  res.FirstDiffPos,
			MaxAbsDiff:    &maxAbs,
			CosineSim:     &cosSim,
			OutsideFrac:   &outFrac,
			AllFinite:     &allFin,
			Detail:        res.Detail,
		},
		GitSHA:        opts.GitSHA,
		GitDirty:      opts.GitDirty,
		OverrideFlags: slices.Clone(opts.OverrideFlags),
	}
}

// CompareKernels executes ref and cand on the exact same GPU buffer out, verifies
// N-run bit-identical repeatability on cand, fails tb on execution or parity errors,
// and returns the comparison result and hash-bound [cudaprofparity.Receipt].
func CompareKernels[T Element](
	tb testing.TB, dev *cuda.Device,
	ref, cand KernelRunner,
	out cuda.Slice[T], reset func() error,
	opts CompareOpts,
) (*CompareResult, *cudaprofparity.Receipt) {
	tb.Helper()
	res, rec, err := RunCompareKernels(dev, ref, cand, out, reset, opts)
	if err != nil {
		tb.Fatalf("paritytest.CompareKernels: %v", err)
	}
	if !res.Passed {
		tb.Errorf("paritytest.CompareKernels failed: %s", res.Detail)
	}
	return res, rec
}

// RunCompareKernels is the non-testing.TB entry point for [CompareKernels].
// When dev is nil, it returns an error wrapping [cuda.ErrHardwarePending].
func RunCompareKernels[T Element](
	dev *cuda.Device,
	ref, cand KernelRunner,
	out cuda.Slice[T], reset func() error,
	opts CompareOpts,
) (*CompareResult, *cudaprofparity.Receipt, error) {
	if ref == nil || cand == nil {
		return nil, nil, errors.New("paritytest: nil reference or candidate KernelRunner")
	}
	if reset == nil {
		return nil, nil, errors.New("paritytest: nil shared-buffer reset callback")
	}
	if dev == nil {
		return nil, nil, fmt.Errorf("paritytest: compare kernels: nil device: %w", cuda.ErrHardwarePending)
	}
	if out.Len() <= 0 {
		return nil, nil, fmt.Errorf("paritytest: output slice length %d must be positive", out.Len())
	}

	stream, err := dev.NewStream()
	if err != nil {
		return nil, nil, fmt.Errorf("paritytest: create stream: %w", err)
	}
	defer stream.Close()

	basePtr := out.Ptr()
	return runSingleBufferProtocol(
		out.Len(),
		reset,
		func() error {
			if out.Ptr() != basePtr {
				return fmt.Errorf("paritytest: output buffer pointer changed from 0x%x to 0x%x", uint64(basePtr), uint64(out.Ptr()))
			}
			if err := ref(stream); err != nil {
				return err
			}
			return stream.Synchronize(context.Background())
		},
		func() error {
			if out.Ptr() != basePtr {
				return fmt.Errorf("paritytest: output buffer pointer changed from 0x%x to 0x%x", uint64(basePtr), uint64(out.Ptr()))
			}
			if err := cand(stream); err != nil {
				return err
			}
			return stream.Synchronize(context.Background())
		},
		func(dst []T) error {
			return out.CopyToHost(dst)
		},
		opts,
	)
}

// runSingleBufferProtocol implements the shared single-buffer reset -> ref -> copy ->
// reset -> cand -> copy -> N-repeat protocol so host unit tests verify every step.
func runSingleBufferProtocol[T Element](
	n int,
	reset func() error,
	runRef func() error,
	runCand func() error,
	copyOut func(dst []T) error,
	opts CompareOpts,
) (*CompareResult, *cudaprofparity.Receipt, error) {
	repeats := opts.RepeatRuns
	if repeats == 0 {
		repeats = DefaultRepeatRuns
	} else if repeats < 0 {
		repeats = 0
	}

	if err := reset(); err != nil {
		return nil, nil, fmt.Errorf("paritytest: reset before ref: %w", err)
	}
	if err := runRef(); err != nil {
		return nil, nil, fmt.Errorf("paritytest: run ref: %w", err)
	}
	refHost := make([]T, n)
	if err := copyOut(refHost); err != nil {
		return nil, nil, fmt.Errorf("paritytest: copy ref output: %w", err)
	}

	if err := reset(); err != nil {
		return nil, nil, fmt.Errorf("paritytest: reset before cand: %w", err)
	}
	if err := runCand(); err != nil {
		return nil, nil, fmt.Errorf("paritytest: run cand: %w", err)
	}
	candHost := make([]T, n)
	if err := copyOut(candHost); err != nil {
		return nil, nil, fmt.Errorf("paritytest: copy cand output: %w", err)
	}

	repeatHosts := make([][]T, 0, repeats)
	for r := 0; r < repeats; r++ {
		if err := reset(); err != nil {
			return nil, nil, fmt.Errorf("paritytest: reset before repeat %d: %w", r, err)
		}
		if err := runCand(); err != nil {
			return nil, nil, fmt.Errorf("paritytest: run repeat %d: %w", r, err)
		}
		runHost := make([]T, n)
		if err := copyOut(runHost); err != nil {
			return nil, nil, fmt.Errorf("paritytest: copy repeat %d output: %w", r, err)
		}
		repeatHosts = append(repeatHosts, runHost)
	}

	res, rec := CompareOutputs(refHost, candHost, repeatHosts, opts)
	return res, rec, nil
}

func encodeElementsLE[T Element](xs []T) []byte {
	kind := reflect.TypeFor[T]().Kind()
	switch kind {
	case reflect.Uint16:
		buf := make([]byte, len(xs)*2)
		for i, x := range xs {
			u := uint16(reflect.ValueOf(x).Uint())
			binary.LittleEndian.PutUint16(buf[i*2:i*2+2], u)
		}
		return buf
	case reflect.Float32:
		buf := make([]byte, len(xs)*4)
		for i, x := range xs {
			f := float32(reflect.ValueOf(x).Float())
			binary.LittleEndian.PutUint32(buf[i*4:i*4+4], math.Float32bits(f))
		}
		return buf
	case reflect.Float64:
		buf := make([]byte, len(xs)*8)
		for i, x := range xs {
			f := reflect.ValueOf(x).Float()
			binary.LittleEndian.PutUint64(buf[i*8:i*8+8], math.Float64bits(f))
		}
		return buf
	default:
		panic(fmt.Sprintf("unsupported Element kind %v", kind))
	}
}

func promoteElement[T Element](x T, kind reflect.Kind, isBF16 bool) (val float64, bits uint64, finite bool) {
	switch kind {
	case reflect.Uint16:
		u := uint16(reflect.ValueOf(x).Uint())
		var f float32
		if isBF16 {
			f = cuda.BF16frombits(u)
		} else {
			f = cuda.F16frombits(u)
		}
		v := float64(f)
		return v, uint64(u), !math.IsNaN(v) && !math.IsInf(v, 0)
	case reflect.Float32:
		f := float32(reflect.ValueOf(x).Float())
		v := float64(f)
		return v, uint64(math.Float32bits(f)), !math.IsNaN(v) && !math.IsInf(v, 0)
	case reflect.Float64:
		v := reflect.ValueOf(x).Float()
		return v, math.Float64bits(v), !math.IsNaN(v) && !math.IsInf(v, 0)
	default:
		return 0, 0, false
	}
}

func elementULP(aBits, bBits uint64, aFin, bFin bool, av, bv float64, kind reflect.Kind, isBF16 bool) uint64 {
	if math.IsNaN(av) || math.IsNaN(bv) {
		return math.MaxUint64
	}
	if !aFin || !bFin {
		if math.IsInf(av, 1) && math.IsInf(bv, 1) {
			return 0
		}
		if math.IsInf(av, -1) && math.IsInf(bv, -1) {
			return 0
		}
		return math.MaxUint64
	}
	switch kind {
	case reflect.Uint16:
		_ = isBF16
		ka := orderedKey16(uint16(aBits))
		kb := orderedKey16(uint16(bBits))
		if ka >= kb {
			return uint64(ka - kb)
		}
		return uint64(kb - ka)
	case reflect.Float32:
		ka := orderedKey32(uint32(aBits))
		kb := orderedKey32(uint32(bBits))
		if ka >= kb {
			return uint64(ka - kb)
		}
		return uint64(kb - ka)
	case reflect.Float64:
		ka := orderedKey64(aBits)
		kb := orderedKey64(bBits)
		if ka >= kb {
			return ka - kb
		}
		return kb - ka
	default:
		return math.MaxUint64
	}
}

// orderedKey16/32/64 map IEEE sign-magnitude integers to an unsigned monotonic
// scale where -0.0 and +0.0 map to the same midpoint (distance 0).
func orderedKey16(u uint16) uint16 {
	if u&0x8000 != 0 {
		return 0x8000 - (u & 0x7fff)
	}
	return 0x8000 + u
}

func orderedKey32(u uint32) uint32 {
	if u&0x80000000 != 0 {
		return 0x80000000 - (u & 0x7fffffff)
	}
	return 0x80000000 + u
}

func orderedKey64(u uint64) uint64 {
	const sign = uint64(1) << 63
	if u&sign != 0 {
		return sign - (u & (sign - 1))
	}
	return sign + u
}

// Ensure driver import is kept for pointer checks shared across package files.
var _ driver.DevicePtr
