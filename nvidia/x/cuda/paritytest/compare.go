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
	refBytes, candBytes := encodeElementsLE(ref), encodeElementsLE(cand)
	res := &CompareResult{
		Elements: len(ref), FirstDiffPos: -1, AllFinite: true, RepeatBitIdentical: true,
		RepeatRuns: len(repeats), RefSHA256: cudaprofparity.SHA256Bytes(refBytes), CandSHA256: cudaprofparity.SHA256Bytes(candBytes),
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
		ulp := elementULP(rBits, cBits, rFin, cFin, rv, cv, kind)
		res.MaxULP = max(res.MaxULP, ulp)

		elemBad := false
		if !rFin || !cFin {
			elemBad = !opts.AllowNonFinite || ulp != 0
		} else {
			d := cv - rv
			ad := math.Abs(d)
			res.MaxAbsDiff = max(res.MaxAbsDiff, ad)
			refSq += rv * rv
			candSq += cv * cv
			diffSq += d * d
			dot += rv * cv
			if exactMode {
				elemBad = ulp > 0 || ad > 0
			} else {
				elemBad = (opts.MaxAbsDiff > 0 && ad > opts.MaxAbsDiff) || (opts.MaxULP > 0 && ulp > opts.MaxULP)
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

	pass := res.RepeatBitIdentical && outsideCount == 0 && (res.AllFinite || opts.AllowNonFinite)
	if (opts.RelRMSEMax > 0 && res.RelRMSE > opts.RelRMSEMax) || (opts.CosineMin > 0 && res.CosineSim < opts.CosineMin) {
		pass = false
	}
	if (!pass || !res.RepeatBitIdentical) && res.FirstDiffPos < 0 {
		res.FirstDiffPos = 0
	}
	res.Passed = pass
	res.Detail = fmt.Sprintf("max_abs=%.3e; rel_rmse=%.3e; cos=%.6f; max_ulp=%d; repeat_identical=%v(%d_runs,%d_hashes); cand_sha256=%s",
		res.MaxAbsDiff, res.RelRMSE, res.CosineSim, res.MaxULP, res.RepeatBitIdentical, res.RepeatRuns, res.UniqueRunHashes, res.CandSHA256[:12])
	return res, buildCompareReceipt(res, opts)
}

func buildCompareReceipt(res *CompareResult, opts CompareOpts) *cudaprofparity.Receipt {
	maxAbs, cosSim, outFrac, allFin := res.MaxAbsDiff, res.CosineSim, res.OutsideFrac, res.AllFinite
	return &cudaprofparity.Receipt{
		ParityInput: diff.ParityInput{
			Status: diff.StatusMeasured, Passed: res.Passed,
			BinarySHA256: opts.SourceSHA256, PromptSHA256: opts.InputSHA256, CaptureSHA256: opts.CaptureSHA256,
			FirstDiffPos: res.FirstDiffPos, MaxAbsDiff: &maxAbs, CosineSim: &cosSim, OutsideFrac: &outFrac, AllFinite: &allFin,
			Detail: res.Detail,
		},
		GitSHA: opts.GitSHA, GitDirty: opts.GitDirty, OverrideFlags: slices.Clone(opts.OverrideFlags),
	}
}

// CompareKernels executes ref and cand on the exact same GPU buffer out, verifies
// N-run bit-identical repeatability on cand, fails tb on execution or parity errors,
// and returns the comparison result and hash-bound [cudaprofparity.Receipt].
func CompareKernels[T Element](tb testing.TB, dev *cuda.Device, ref, cand KernelRunner, out cuda.Slice[T], reset func() error, opts CompareOpts) (*CompareResult, *cudaprofparity.Receipt) {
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
func RunCompareKernels[T Element](dev *cuda.Device, ref, cand KernelRunner, out cuda.Slice[T], reset func() error, opts CompareOpts) (*CompareResult, *cudaprofparity.Receipt, error) {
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
	runOn := func(fn KernelRunner) func() error {
		return func() error {
			if out.Ptr() != basePtr {
				return fmt.Errorf("paritytest: output buffer pointer changed from 0x%x to 0x%x", uint64(basePtr), uint64(out.Ptr()))
			}
			if err := fn(stream); err != nil {
				return err
			}
			return stream.Synchronize(context.Background())
		}
	}
	return runSingleBufferProtocol(out.Len(), reset, runOn(ref), runOn(cand), out.CopyToHost, opts)
}

func runSingleBufferProtocol[T Element](n int, reset, runRef, runCand func() error, copyOut func([]T) error, opts CompareOpts) (*CompareResult, *cudaprofparity.Receipt, error) {
	repeats := opts.RepeatRuns
	if repeats == 0 {
		repeats = DefaultRepeatRuns
	} else if repeats < 0 {
		repeats = 0
	}
	capture := func(label string, run func() error) ([]T, error) {
		if err := reset(); err != nil {
			return nil, fmt.Errorf("paritytest: reset before %s: %w", label, err)
		}
		if err := run(); err != nil {
			return nil, fmt.Errorf("paritytest: run %s: %w", label, err)
		}
		dst := make([]T, n)
		if err := copyOut(dst); err != nil {
			return nil, fmt.Errorf("paritytest: copy %s output: %w", label, err)
		}
		return dst, nil
	}
	refHost, err := capture("ref", runRef)
	if err != nil {
		return nil, nil, err
	}
	candHost, err := capture("cand", runCand)
	if err != nil {
		return nil, nil, err
	}
	repeatHosts := make([][]T, 0, repeats)
	for r := range repeats {
		runHost, err := capture(fmt.Sprintf("repeat %d", r), runCand)
		if err != nil {
			return nil, nil, err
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
			binary.LittleEndian.PutUint16(buf[i*2:], uint16(reflect.ValueOf(x).Uint()))
		}
		return buf
	case reflect.Float32:
		buf := make([]byte, len(xs)*4)
		for i, x := range xs {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(reflect.ValueOf(x).Float())))
		}
		return buf
	case reflect.Float64:
		buf := make([]byte, len(xs)*8)
		for i, x := range xs {
			binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(reflect.ValueOf(x).Float()))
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
		f := cuda.F16frombits(u)
		if isBF16 {
			f = cuda.BF16frombits(u)
		}
		val, bits = float64(f), uint64(u)
	case reflect.Float32:
		f := float32(reflect.ValueOf(x).Float())
		val, bits = float64(f), uint64(math.Float32bits(f))
	case reflect.Float64:
		val = reflect.ValueOf(x).Float()
		bits = math.Float64bits(val)
	default:
		return 0, 0, false
	}
	return val, bits, !math.IsNaN(val) && !math.IsInf(val, 0)
}

func elementULP(aBits, bBits uint64, aFin, bFin bool, av, bv float64, kind reflect.Kind) uint64 {
	if math.IsNaN(av) || math.IsNaN(bv) {
		return math.MaxUint64
	}
	if !aFin || !bFin {
		if (math.IsInf(av, 1) && math.IsInf(bv, 1)) || (math.IsInf(av, -1) && math.IsInf(bv, -1)) {
			return 0
		}
		return math.MaxUint64
	}
	var width uint
	switch kind {
	case reflect.Uint16:
		width = 16
	case reflect.Float32:
		width = 32
	case reflect.Float64:
		width = 64
	default:
		return math.MaxUint64
	}
	ka, kb := orderedKey(aBits, width), orderedKey(bBits, width)
	if ka >= kb {
		return ka - kb
	}
	return kb - ka
}

// orderedKey maps a width-bit IEEE sign-magnitude integer to an unsigned
// monotonic scale where -0.0 and +0.0 map to the same midpoint (distance 0).
func orderedKey(u uint64, width uint) uint64 {
	sign := uint64(1) << (width - 1)
	if u&sign != 0 {
		return sign - (u & (sign - 1))
	}
	return sign + u
}

var _ driver.DevicePtr
