package cudakorrect

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

// SliceTolerance bounds numerical error for one output slice.
//
// An element i passes when |got[i]-want[i]| <= MaxAbs + RelMax*|want[i]|.
// When RMS > 0, the root-mean-square error across finite elements must also
// not exceed RMS. When ExactCountMin > 0, at least ExactCountMin elements must
// match exactly. Non-finite values fail unless AllowNonFinite is true.
type SliceTolerance struct {
	MaxAbs         float64 `json:"max_abs"`
	RelMax         float64 `json:"rel_max"`
	RMS            float64 `json:"rms,omitempty"`
	ExactCountMin  int     `json:"exact_count_min,omitempty"`
	AllowNonFinite bool    `json:"allow_non_finite,omitempty"`
}

// SliceResult summarizes an elementwise comparison of one named output slice.
//
// FirstMismatchIndex is -1 when every element satisfies the tolerance. When
// FirstMismatchIndex >= 0, ExpectedSample and ActualSample hold the values at
// FirstMismatchIndex; otherwise they hold element 0 when Elements > 0.
// Non-finite float fields encode in JSON as "NaN", "+Inf", or "-Inf".
type SliceResult struct {
	Name               string  `json:"name"`
	Passed             bool    `json:"passed"`
	Elements           int     `json:"elements"`
	ExactCount         int     `json:"exact_count"`
	MaxAbs             float64 `json:"max_abs"`
	RelMax             float64 `json:"rel_max"`
	RMS                float64 `json:"rms"`
	NonFinite          int     `json:"non_finite"`
	FirstMismatchIndex int     `json:"first_mismatch_index"`
	ExpectedSample     float64 `json:"expected_sample"`
	ActualSample       float64 `json:"actual_sample"`
	Reason             string  `json:"reason,omitempty"`
}

type sliceResultJSON struct {
	Name               string    `json:"name"`
	Passed             bool      `json:"passed"`
	Elements           int       `json:"elements"`
	ExactCount         int       `json:"exact_count"`
	MaxAbs             jsonFloat `json:"max_abs"`
	RelMax             jsonFloat `json:"rel_max"`
	RMS                jsonFloat `json:"rms"`
	NonFinite          int       `json:"non_finite"`
	FirstMismatchIndex int       `json:"first_mismatch_index"`
	ExpectedSample     jsonFloat `json:"expected_sample"`
	ActualSample       jsonFloat `json:"actual_sample"`
	Reason             string    `json:"reason,omitempty"`
}

// MarshalJSON preserves non-finite metrics using explicit "NaN", "+Inf", and
// "-Inf" JSON strings while encoding finite values as ordinary JSON numbers.
// MarshalJSON encodes non-finite metrics as JSON strings.
func (r SliceResult) MarshalJSON() ([]byte, error) {
	return json.Marshal(sliceResultJSON{
		Name:               r.Name,
		Passed:             r.Passed,
		Elements:           r.Elements,
		ExactCount:         r.ExactCount,
		MaxAbs:             jsonFloat(r.MaxAbs),
		RelMax:             jsonFloat(r.RelMax),
		RMS:                jsonFloat(r.RMS),
		NonFinite:          r.NonFinite,
		FirstMismatchIndex: r.FirstMismatchIndex,
		ExpectedSample:     jsonFloat(r.ExpectedSample),
		ActualSample:       jsonFloat(r.ActualSample),
		Reason:             r.Reason,
	})
}

// UnmarshalJSON decodes SliceResult including "NaN", "+Inf", and "-Inf" strings.
// UnmarshalJSON decodes metrics, including non-finite values.
func (r *SliceResult) UnmarshalJSON(b []byte) error {
	if r == nil {
		return fmt.Errorf("cudakorrect: decode slice result: nil destination")
	}
	var j sliceResultJSON
	if err := json.Unmarshal(b, &j); err != nil {
		return fmt.Errorf("cudakorrect: decode slice result: %w", err)
	}
	*r = SliceResult{
		Name:               j.Name,
		Passed:             j.Passed,
		Elements:           j.Elements,
		ExactCount:         j.ExactCount,
		MaxAbs:             float64(j.MaxAbs),
		RelMax:             float64(j.RelMax),
		RMS:                float64(j.RMS),
		NonFinite:          j.NonFinite,
		FirstMismatchIndex: j.FirstMismatchIndex,
		ExpectedSample:     float64(j.ExpectedSample),
		ActualSample:       float64(j.ActualSample),
		Reason:             j.Reason,
	}
	return nil
}

type jsonFloat float64

func (v jsonFloat) MarshalJSON() ([]byte, error) {
	switch f := float64(v); {
	case math.IsNaN(f):
		return []byte(`"NaN"`), nil
	case math.IsInf(f, 1):
		return []byte(`"+Inf"`), nil
	case math.IsInf(f, -1):
		return []byte(`"-Inf"`), nil
	default:
		return json.Marshal(f)
	}
}

func (v *jsonFloat) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if string(b) == "null" {
		return fmt.Errorf("numeric field is null")
	}
	var f float64
	if len(b) > 0 && b[0] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		switch s {
		case "NaN":
			f = math.NaN()
		case "+Inf":
			f = math.Inf(1)
		case "-Inf":
			f = math.Inf(-1)
		default:
			return fmt.Errorf("unknown non-finite float %q", s)
		}
	} else if err := json.Unmarshal(b, &f); err != nil {
		return err
	}
	*v = jsonFloat(f)
	return nil
}

func validTolerance(tol SliceTolerance) bool {
	if tol.MaxAbs < 0 || tol.RelMax < 0 || tol.RMS < 0 || tol.ExactCountMin < 0 {
		return false
	}
	if math.IsNaN(tol.MaxAbs) || math.IsInf(tol.MaxAbs, 0) {
		return false
	}
	if math.IsNaN(tol.RelMax) || math.IsInf(tol.RelMax, 0) {
		return false
	}
	if math.IsNaN(tol.RMS) || math.IsInf(tol.RMS, 0) {
		return false
	}
	return true
}

// CompareSlices compares got against want under tol.
//
// Empty slices, mismatched lengths, and negative or non-finite tolerances
// always fail with Passed set to false.
func CompareSlices(name string, want, got []float32, tol SliceTolerance) SliceResult {
	res := SliceResult{
		Name:               name,
		Elements:           len(want),
		FirstMismatchIndex: -1,
	}
	if !validTolerance(tol) {
		res.Reason = "invalid tolerance"
		return res
	}
	if len(want) != len(got) {
		res.FirstMismatchIndex = min(len(want), len(got))
		res.Reason = fmt.Sprintf("length mismatch: want %d, got %d", len(want), len(got))
		return res
	}
	if len(want) == 0 {
		res.Reason = "empty slice"
		return res
	}

	var sumSq float64
	var finiteCount int
	var firstReason string

	for i := range want {
		w := float64(want[i])
		g := float64(got[i])
		wNF := math.IsNaN(w) || math.IsInf(w, 0)
		gNF := math.IsNaN(g) || math.IsInf(g, 0)

		if wNF || gNF {
			res.NonFinite++
			sameNF := tol.AllowNonFinite &&
				((math.IsNaN(w) && math.IsNaN(g)) ||
					(math.IsInf(w, 1) && math.IsInf(g, 1)) ||
					(math.IsInf(w, -1) && math.IsInf(g, -1)))
			if sameNF {
				res.ExactCount++
				continue
			}
			if res.FirstMismatchIndex < 0 {
				res.FirstMismatchIndex = i
				res.ExpectedSample = w
				res.ActualSample = g
				if !tol.AllowNonFinite {
					firstReason = fmt.Sprintf("non-finite value at index %d", i)
				} else {
					firstReason = fmt.Sprintf("non-finite mismatch at index %d", i)
				}
			}
			continue
		}

		if want[i] == got[i] {
			res.ExactCount++
		}
		absErr := math.Abs(g - w)
		sumSq += absErr * absErr
		finiteCount++
		if absErr > res.MaxAbs {
			res.MaxAbs = absErr
		}
		var relErr float64
		if absErr > 0 {
			if w != 0 {
				relErr = absErr / math.Abs(w)
			} else {
				relErr = math.Inf(1)
			}
		}
		if relErr > res.RelMax {
			res.RelMax = relErr
		}
		allow := tol.MaxAbs + tol.RelMax*math.Abs(w)
		if absErr > allow && res.FirstMismatchIndex < 0 {
			res.FirstMismatchIndex = i
			res.ExpectedSample = w
			res.ActualSample = g
			firstReason = fmt.Sprintf("element %d exceeds tolerance: abs_err=%g allow=%g", i, absErr, allow)
		}
	}

	if finiteCount > 0 {
		res.RMS = math.Sqrt(sumSq / float64(finiteCount))
	}

	res.Passed = res.FirstMismatchIndex < 0
	if !res.Passed {
		res.Reason = firstReason
	}
	if tol.RMS > 0 && res.RMS > tol.RMS {
		res.Passed = false
		if res.Reason == "" {
			res.Reason = fmt.Sprintf("rms %g exceeds limit %g", res.RMS, tol.RMS)
		}
	}
	if tol.ExactCountMin > 0 && res.ExactCount < tol.ExactCountMin {
		res.Passed = false
		if res.Reason == "" {
			res.Reason = fmt.Sprintf("exact count %d below minimum %d", res.ExactCount, tol.ExactCountMin)
		}
	}
	if res.FirstMismatchIndex < 0 {
		res.ExpectedSample = float64(want[0])
		res.ActualSample = float64(got[0])
	}
	return res
}

// BF16ToFloat32 converts an IEEE 754 bfloat16 bit pattern to float32.
func BF16ToFloat32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

// Float32ToBF16 rounds a float32 to its IEEE 754 bfloat16 bit pattern using
// round-to-nearest-even (preserving NaN payloads as quiet NaN).
func Float32ToBF16(v float32) uint16 {
	u := math.Float32bits(v)
	if (u&0x7f800000) == 0x7f800000 && (u&0x007fffff) != 0 {
		return uint16(u>>16) | 0x0040
	}
	roundBias := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + roundBias) >> 16)
}

// CompareBF16Slices converts bfloat16 bit patterns to float32 and compares them
// with [CompareSlices].
func CompareBF16Slices(name string, want, got []uint16, tol SliceTolerance) SliceResult {
	wf := make([]float32, len(want))
	for i, b := range want {
		wf[i] = BF16ToFloat32(b)
	}
	gf := make([]float32, len(got))
	for i, b := range got {
		gf[i] = BF16ToFloat32(b)
	}
	return CompareSlices(name, wf, gf, tol)
}

// CompareInt32Slices performs exact elementwise comparison of two int32 slices.
func CompareInt32Slices(name string, want, got []int32) SliceResult {
	res := SliceResult{
		Name:               name,
		Elements:           len(want),
		FirstMismatchIndex: -1,
	}
	if len(want) != len(got) {
		res.FirstMismatchIndex = min(len(want), len(got))
		res.Reason = fmt.Sprintf("length mismatch: want %d, got %d", len(want), len(got))
		return res
	}
	if len(want) == 0 {
		res.Reason = "empty slice"
		return res
	}
	var sumSq float64
	for i := range want {
		w := float64(want[i])
		g := float64(got[i])
		if want[i] == got[i] {
			res.ExactCount++
			continue
		}
		absErr := math.Abs(g - w)
		sumSq += absErr * absErr
		if absErr > res.MaxAbs {
			res.MaxAbs = absErr
		}
		relErr := math.Inf(1)
		if w != 0 {
			relErr = absErr / math.Abs(w)
		}
		if relErr > res.RelMax {
			res.RelMax = relErr
		}
		if res.FirstMismatchIndex < 0 {
			res.FirstMismatchIndex = i
			res.ExpectedSample = w
			res.ActualSample = g
			res.Reason = fmt.Sprintf("element %d mismatch: want %d, got %d", i, want[i], got[i])
		}
	}
	res.RMS = math.Sqrt(sumSq / float64(len(want)))
	res.Passed = res.FirstMismatchIndex < 0
	if res.Passed {
		res.ExpectedSample = float64(want[0])
		res.ActualSample = float64(got[0])
	}
	return res
}

// RouteResult summarizes an exact unordered top-k route-set comparison.
type RouteResult struct {
	Name    string  `json:"name,omitempty"`
	Passed  bool    `json:"passed"`
	Want    []int32 `json:"want"`
	Got     []int32 `json:"got"`
	Missing []int32 `json:"missing,omitempty"`
	Extra   []int32 `json:"extra,omitempty"`
	Reason  string  `json:"reason,omitempty"`
}

// CompareRouteSets checks exact unordered equality (including multiplicity)
// between want and got top-k expert/route IDs. An empty want slice fails.
func CompareRouteSets(want, got []int32) RouteResult {
	return CompareNamedRouteSets("", want, got)
}

// CompareNamedRouteSets is [CompareRouteSets] with a slice name recorded on the result.
func CompareNamedRouteSets(name string, want, got []int32) RouteResult {
	res := RouteResult{
		Name: name,
		Want: slices.Clone(want),
		Got:  slices.Clone(got),
	}
	if len(want) == 0 {
		res.Reason = "empty route set"
		return res
	}
	ws := slices.Clone(want)
	gs := slices.Clone(got)
	slices.Sort(ws)
	slices.Sort(gs)

	i, j := 0, 0
	for i < len(ws) && j < len(gs) {
		switch {
		case ws[i] == gs[j]:
			i++
			j++
		case ws[i] < gs[j]:
			res.Missing = append(res.Missing, ws[i])
			i++
		default:
			res.Extra = append(res.Extra, gs[j])
			j++
		}
	}
	for ; i < len(ws); i++ {
		res.Missing = append(res.Missing, ws[i])
	}
	for ; j < len(gs); j++ {
		res.Extra = append(res.Extra, gs[j])
	}

	if len(res.Missing) == 0 && len(res.Extra) == 0 {
		res.Passed = true
		return res
	}
	res.Reason = fmt.Sprintf("route set mismatch: missing=%v extra=%v", res.Missing, res.Extra)
	return res
}

// Float32Bytes encodes vals as little-endian IEEE 754 float32 bytes.
func Float32Bytes(vals []float32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

// BytesToFloat32 decodes little-endian IEEE 754 float32 bytes.
func BytesToFloat32(b []byte) ([]float32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("cudakorrect: float32 byte length %d is not a multiple of 4", len(b))
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out, nil
}

// Uint16Bytes encodes vals as little-endian uint16 bytes (e.g., BF16 payloads).
func Uint16Bytes(vals []uint16) []byte {
	b := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(b[2*i:], v)
	}
	return b
}

// BytesToUint16 decodes little-endian uint16 bytes.
func BytesToUint16(b []byte) ([]uint16, error) {
	if len(b)%2 != 0 {
		return nil, fmt.Errorf("cudakorrect: uint16 byte length %d is not a multiple of 2", len(b))
	}
	out := make([]uint16, len(b)/2)
	for i := range out {
		out[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return out, nil
}

// Int32Bytes encodes vals as little-endian int32 bytes.
func Int32Bytes(vals []int32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(v))
	}
	return b
}

// BytesToInt32 decodes little-endian int32 bytes.
func BytesToInt32(b []byte) ([]int32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("cudakorrect: int32 byte length %d is not a multiple of 4", len(b))
	}
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out, nil
}
