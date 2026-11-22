package cudakorrect

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// HostEmuInput is a frozen input buffer passed into [hostemu.Run].
type HostEmuInput struct {
	Name  string
	CType string // C++ element type, such as "float", "uint16_t", or "int32_t"
	Data  []byte
}

// Float32Input builds a frozen float32 input buffer.
func Float32Input(name string, vals []float32) HostEmuInput {
	return HostEmuInput{Name: name, CType: "float", Data: Float32Bytes(vals)}
}

// BF16Input builds a frozen bfloat16 input buffer (raw uint16 bit patterns).
func BF16Input(name string, vals []uint16) HostEmuInput {
	return HostEmuInput{Name: name, CType: "uint16_t", Data: Uint16Bytes(vals)}
}

// Int32Input builds a frozen int32 input buffer.
func Int32Input(name string, vals []int32) HostEmuInput {
	return HostEmuInput{Name: name, CType: "int32_t", Data: Int32Bytes(vals)}
}

// HostEmuOutput specifies one expected output buffer for Stage 2.
//
// Exactly one of WantF32, WantBF16, WantI32, or WantRoute must be non-empty.
// Before launch, the buffer is prefilled with [hostemu.Poison] (0xff bytes,
// NaN in float32/bf16) unless PoisonInt32 or PoisonByte overrides it for
// integer outputs.
type HostEmuOutput struct {
	Name        string
	CType       string // defaults to "float", "uint16_t", or "int32_t" based on Want*
	WantF32     []float32
	WantBF16    []uint16
	WantI32     []int32
	WantRoute   []int32
	Tolerance   SliceTolerance
	PoisonByte  byte
	PoisonInt32 *int32
}

type outputKind int

const (
	outputInvalid outputKind = iota
	outputF32
	outputBF16
	outputI32
	outputRoute
)

func (o HostEmuOutput) kind() (outputKind, int, string, error) {
	if o.Name == "" {
		return outputInvalid, 0, "", fmt.Errorf("output buffer name is empty")
	}
	var k outputKind
	var nbytes int
	var defType string
	count := 0
	if len(o.WantF32) > 0 {
		k, nbytes, defType = outputF32, len(o.WantF32)*4, "float"
		count++
	}
	if len(o.WantBF16) > 0 {
		k, nbytes, defType = outputBF16, len(o.WantBF16)*2, "uint16_t"
		count++
	}
	if len(o.WantI32) > 0 {
		k, nbytes, defType = outputI32, len(o.WantI32)*4, "int32_t"
		count++
	}
	if len(o.WantRoute) > 0 {
		k, nbytes, defType = outputRoute, len(o.WantRoute)*4, "int32_t"
		count++
	}
	if count == 0 {
		return outputInvalid, 0, "", fmt.Errorf("output %q has no expected reference slice", o.Name)
	}
	if count > 1 {
		return outputInvalid, 0, "", fmt.Errorf("output %q sets multiple Want* slices", o.Name)
	}
	ctype := o.CType
	if ctype == "" {
		ctype = defType
	}
	return k, nbytes, ctype, nil
}

func (o HostEmuOutput) poison(k outputKind, nbytes int) []byte {
	if (k == outputI32 || k == outputRoute) && o.PoisonInt32 != nil {
		n := nbytes / 4
		buf := make([]byte, nbytes)
		v := uint32(*o.PoisonInt32)
		for i := range n {
			binary.LittleEndian.PutUint32(buf[4*i:], v)
		}
		return buf
	}
	if o.PoisonByte != 0 {
		return bytes.Repeat([]byte{o.PoisonByte}, nbytes)
	}
	return hostemu.Poison(nbytes)
}

// HostEmuSpec configures Stage 2 host CPU emulation via [hostemu.Run].
type HostEmuSpec struct {
	// Launch is the C++ launch statement executed in main once all input and
	// output buffers are bound by name, e.g.
	// "eg_emu_launch(dim3(1), dim3(32), 0, saxpy, x, y, out)".
	Launch        string
	Inputs        []HostEmuInput
	Outputs       []HostEmuOutput
	Flags         []string
	Mock          bool
	Schedule      hostemu.Schedule
	FixtureID     string
	FixtureSHA256 string
}

// FixtureDigest returns a deterministic SHA-256 hex digest of spec's frozen
// launch statement, inputs, and expected outputs.
func (s HostEmuSpec) FixtureDigest() string {
	return s.digest()
}

func (s HostEmuSpec) digest() string {
	if s.FixtureSHA256 != "" {
		return s.FixtureSHA256
	}
	h := sha256.New()
	writeLenStr := func(v string) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], uint64(len(v)))
		h.Write(b[:])
		h.Write([]byte(v))
	}
	writeLenBytes := func(v []byte) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], uint64(len(v)))
		h.Write(b[:])
		h.Write(v)
	}
	writeLenStr(s.FixtureID)
	writeLenStr(s.Launch)
	for _, in := range s.Inputs {
		writeLenStr("in")
		writeLenStr(in.Name)
		writeLenStr(in.CType)
		writeLenBytes(in.Data)
	}
	for _, out := range s.Outputs {
		writeLenStr("out")
		writeLenStr(out.Name)
		writeLenStr(out.CType)
		writeLenBytes(Float32Bytes(out.WantF32))
		writeLenBytes(Uint16Bytes(out.WantBF16))
		writeLenBytes(Int32Bytes(out.WantI32))
		writeLenBytes(Int32Bytes(out.WantRoute))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// RunHostEmu compiles and executes candidate.Source on the host CPU via
// [hostemu.Run], prefilling every output buffer with NaN/sentinel bytes before
// launch, and compares every named output slice against spec.Outputs.
func RunHostEmu(ctx context.Context, spec HostEmuSpec, candidate Candidate) (Verdict, error) {
	sourceSHA := SHA256Hex([]byte(candidate.Source))
	fixtureSHA := spec.digest()
	base := Verdict{
		Pass:          false,
		Stage:         StageHostEmu,
		FixtureSHA256: fixtureSHA,
		SourceSHA256:  sourceSHA,
		Unmeasured:    DefaultUnmeasured(),
	}

	if err := ctx.Err(); err != nil {
		base.Outcome = hotswap.OutcomeTimeout
		base.Reason = err.Error()
		return base, fmt.Errorf("cudakorrect: hostemu: %w", err)
	}
	if strings.TrimSpace(candidate.Source) == "" {
		base.Outcome = hotswap.OutcomeCompileError
		base.Reason = "empty CUDA candidate source"
		return base, nil
	}
	if strings.TrimSpace(spec.Launch) == "" {
		base.Outcome = hotswap.OutcomeHarnessError
		base.Reason = "hostemu launch statement is empty"
		return base, fmt.Errorf("cudakorrect: hostemu: launch statement is empty")
	}
	if len(spec.Outputs) == 0 {
		base.Outcome = hotswap.OutcomeHarnessError
		base.Reason = "hostemu spec defines no expected outputs"
		return base, fmt.Errorf("cudakorrect: hostemu: spec defines no expected outputs")
	}

	seen := make(map[string]bool, len(spec.Inputs)+len(spec.Outputs))
	buffers := make([]hostemu.Buffer, 0, len(spec.Inputs)+len(spec.Outputs))
	for _, in := range spec.Inputs {
		if in.Name == "" || in.CType == "" {
			base.Outcome = hotswap.OutcomeHarnessError
			base.Reason = "hostemu input missing name or ctype"
			return base, fmt.Errorf("cudakorrect: hostemu: input %q missing name or ctype", in.Name)
		}
		if seen[in.Name] {
			base.Outcome = hotswap.OutcomeHarnessError
			base.Reason = fmt.Sprintf("duplicate buffer %q", in.Name)
			return base, fmt.Errorf("cudakorrect: hostemu: duplicate buffer %q", in.Name)
		}
		seen[in.Name] = true
		buffers = append(buffers, hostemu.Buffer{
			Name:  in.Name,
			CType: in.CType,
			Data:  append([]byte(nil), in.Data...),
		})
	}

	type resolvedOut struct {
		spec   HostEmuOutput
		kind   outputKind
		nbytes int
	}
	resolved := make([]resolvedOut, 0, len(spec.Outputs))
	for _, out := range spec.Outputs {
		k, nbytes, ctype, err := out.kind()
		if err != nil {
			base.Outcome = hotswap.OutcomeHarnessError
			base.Reason = err.Error()
			return base, fmt.Errorf("cudakorrect: hostemu: %w", err)
		}
		if seen[out.Name] {
			base.Outcome = hotswap.OutcomeHarnessError
			base.Reason = fmt.Sprintf("duplicate buffer %q", out.Name)
			return base, fmt.Errorf("cudakorrect: hostemu: duplicate buffer %q", out.Name)
		}
		seen[out.Name] = true
		resolved = append(resolved, resolvedOut{spec: out, kind: k, nbytes: nbytes})
		buffers = append(buffers, hostemu.Buffer{
			Name:  out.Name,
			CType: ctype,
			Data:  out.poison(k, nbytes),
		})
	}

	dir, err := os.MkdirTemp("", "cudakorrect-hostemu-*")
	if err != nil {
		base.Outcome = hotswap.OutcomeHarnessError
		base.Reason = err.Error()
		return base, fmt.Errorf("cudakorrect: hostemu temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	gotBuffers, err := hostemu.Run(ctx, dir, hostemu.Program{
		Source:   candidate.Source,
		Launch:   spec.Launch,
		Buffers:  buffers,
		Flags:    append([]string(nil), spec.Flags...),
		Mock:     spec.Mock,
		Schedule: spec.Schedule,
	})
	if err != nil {
		return classifyHostEmuError(ctx, base, err)
	}

	var worstCE *Counterexample
	worstScore := math.Inf(-1)
	var failReasons []string

	for _, ro := range resolved {
		raw, ok := gotBuffers[ro.spec.Name]
		if !ok || len(raw) != ro.nbytes {
			base.Outcome = hotswap.OutcomeHarnessError
			base.Reason = fmt.Sprintf("hostemu output %q returned %d bytes, want %d", ro.spec.Name, len(raw), ro.nbytes)
			return base, fmt.Errorf("cudakorrect: %s", base.Reason)
		}

		switch ro.kind {
		case outputF32:
			got, err := BytesToFloat32(raw)
			if err != nil {
				base.Outcome = hotswap.OutcomeHarnessError
				base.Reason = err.Error()
				return base, err
			}
			sr := CompareSlices(ro.spec.Name, ro.spec.WantF32, got, ro.spec.Tolerance)
			base.Slices = append(base.Slices, sr)
			if !sr.Passed {
				failReasons = append(failReasons, fmt.Sprintf("slice %s failed: %s", sr.Name, sr.Reason))
				ce, score := worstFloatCounterexample(ro.spec.Name, ro.spec.WantF32, got, ro.spec.Tolerance, sr.Reason)
				if ce != nil && (worstCE == nil || score > worstScore) {
					worstCE = ce
					worstScore = score
				}
			}

		case outputBF16:
			got, err := BytesToUint16(raw)
			if err != nil {
				base.Outcome = hotswap.OutcomeHarnessError
				base.Reason = err.Error()
				return base, err
			}
			sr := CompareBF16Slices(ro.spec.Name, ro.spec.WantBF16, got, ro.spec.Tolerance)
			base.Slices = append(base.Slices, sr)
			if !sr.Passed {
				failReasons = append(failReasons, fmt.Sprintf("slice %s failed: %s", sr.Name, sr.Reason))
				wf := make([]float32, len(ro.spec.WantBF16))
				gf := make([]float32, len(got))
				for i := range wf {
					wf[i] = BF16ToFloat32(ro.spec.WantBF16[i])
					gf[i] = BF16ToFloat32(got[i])
				}
				ce, score := worstFloatCounterexample(ro.spec.Name, wf, gf, ro.spec.Tolerance, sr.Reason)
				if ce != nil && (worstCE == nil || score > worstScore) {
					worstCE = ce
					worstScore = score
				}
			}

		case outputI32:
			got, err := BytesToInt32(raw)
			if err != nil {
				base.Outcome = hotswap.OutcomeHarnessError
				base.Reason = err.Error()
				return base, err
			}
			sr := CompareInt32Slices(ro.spec.Name, ro.spec.WantI32, got)
			base.Slices = append(base.Slices, sr)
			if !sr.Passed {
				failReasons = append(failReasons, fmt.Sprintf("slice %s failed: %s", sr.Name, sr.Reason))
				ce, score := worstInt32Counterexample(ro.spec.Name, ro.spec.WantI32, got, sr.Reason)
				if ce != nil && (worstCE == nil || score > worstScore) {
					worstCE = ce
					worstScore = score
				}
			}

		case outputRoute:
			got, err := BytesToInt32(raw)
			if err != nil {
				base.Outcome = hotswap.OutcomeHarnessError
				base.Reason = err.Error()
				return base, err
			}
			rr := CompareNamedRouteSets(ro.spec.Name, ro.spec.WantRoute, got)
			base.Routes = append(base.Routes, rr)
			if !rr.Passed {
				failReasons = append(failReasons, fmt.Sprintf("route %s failed: %s", rr.Name, rr.Reason))
				if worstCE == nil {
					worstCE = &Counterexample{
						Kind:  "route_mismatch",
						Slice: ro.spec.Name,
						Index: -1,
						Note:  rr.Reason,
					}
				}
			}
		}
	}

	if len(failReasons) > 0 {
		base.Pass = false
		base.Outcome = hotswap.OutcomeWrongAnswer
		base.Reason = strings.Join(failReasons, "; ")
		base.Counterexample = worstCE
		return base, nil
	}

	base.Pass = true
	base.Outcome = hotswap.OutcomeOK
	return base, nil
}

func classifyHostEmuError(ctx context.Context, base Verdict, err error) (Verdict, error) {
	base.Reason = err.Error()
	switch {
	case errors.Is(err, hostemu.ErrNoCompiler):
		base.Outcome = hotswap.OutcomeHarnessError
		return base, fmt.Errorf("cudakorrect: hostemu: %w", err)
	case errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded):
		base.Outcome = hotswap.OutcomeTimeout
		return base, nil
	case strings.HasPrefix(err.Error(), "compile:"):
		base.Outcome = hotswap.OutcomeCompileError
		return base, nil
	case strings.HasPrefix(err.Error(), "run "):
		base.Outcome = hotswap.OutcomeDeviceFault
		return base, nil
	default:
		base.Outcome = hotswap.OutcomeHarnessError
		return base, fmt.Errorf("cudakorrect: hostemu: %w", err)
	}
}

// worstFloatCounterexample selects the deterministic worst element in a failed
// float slice: non-finite mismatches always rank highest, then the largest
// error-to-allowance ratio, breaking ties by lowest index.
func worstFloatCounterexample(name string, want, got []float32, tol SliceTolerance, note string) (*Counterexample, float64) {
	if len(want) == 0 || len(want) != len(got) {
		return &Counterexample{Kind: "shape_mismatch", Slice: name, Index: -1, Note: note}, math.Inf(1)
	}
	var best *Counterexample
	bestScore := math.Inf(-1)
	for i := range want {
		w := float64(want[i])
		g := float64(got[i])
		wNF := math.IsNaN(w) || math.IsInf(w, 0)
		gNF := math.IsNaN(g) || math.IsInf(g, 0)
		if wNF || gNF {
			sameNF := tol.AllowNonFinite &&
				((math.IsNaN(w) && math.IsNaN(g)) ||
					(math.IsInf(w, 1) && math.IsInf(g, 1)) ||
					(math.IsInf(w, -1) && math.IsInf(g, -1)))
			if sameNF {
				continue
			}
			// First non-finite mismatch wins deterministically over finite errors.
			return &Counterexample{
				Kind:     "first_nonfinite_mismatch",
				Slice:    name,
				Index:    i,
				Expected: w,
				Actual:   g,
				AbsErr:   math.NaN(),
				RelErr:   math.NaN(),
				Note:     note,
			}, math.Inf(1)
		}
		absErr := math.Abs(g - w)
		allow := tol.MaxAbs + tol.RelMax*math.Abs(w)
		var score float64
		if allow > 0 {
			score = absErr / allow
		} else if absErr > 0 {
			score = math.Inf(1)
		} else {
			score = 0
		}
		if best == nil || score > bestScore {
			relErr := 0.0
			if absErr > 0 {
				if w != 0 {
					relErr = absErr / math.Abs(w)
				} else {
					relErr = math.Inf(1)
				}
			}
			bestScore = score
			best = &Counterexample{
				Kind:     "worst_error_to_tolerance",
				Slice:    name,
				Index:    i,
				Expected: w,
				Actual:   g,
				AbsErr:   absErr,
				RelErr:   relErr,
				Note:     note,
			}
		}
	}
	return best, bestScore
}

func worstInt32Counterexample(name string, want, got []int32, note string) (*Counterexample, float64) {
	if len(want) == 0 || len(want) != len(got) {
		return &Counterexample{Kind: "shape_mismatch", Slice: name, Index: -1, Note: note}, math.Inf(1)
	}
	var best *Counterexample
	bestAbs := -1.0
	for i := range want {
		if want[i] == got[i] {
			continue
		}
		w := float64(want[i])
		g := float64(got[i])
		absErr := math.Abs(g - w)
		if best == nil || absErr > bestAbs {
			relErr := math.Inf(1)
			if w != 0 {
				relErr = absErr / math.Abs(w)
			}
			bestAbs = absErr
			best = &Counterexample{
				Kind:     "worst_max_abs",
				Slice:    name,
				Index:    i,
				Expected: w,
				Actual:   g,
				AbsErr:   absErr,
				RelErr:   relErr,
				Note:     note,
			}
		}
	}
	return best, bestAbs
}
