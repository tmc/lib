package parity

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"

	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// DType identifies the on-disk storage format of a raw tensor dump.
type DType string

const (
	DTypeF32       DType = "f32"
	DTypeBF16      DType = "bf16"
	DTypeF16       DType = "f16"
	DTypeFP8E4M3FN DType = "fp8e4m3fn"
	DTypeQ8_1      DType = "q8_1"
)

// ErrNonFinite reports that a decoded tensor contains NaN or Inf values.
var ErrNonFinite = errors.New("parity: non-finite value in tensor")

// ParseDType parses a tensor storage dtype string into its canonical DType.
func ParseDType(s string) (DType, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "f32", "fp32", "float32":
		return DTypeF32, nil
	case "bf16", "bfloat16":
		return DTypeBF16, nil
	case "f16", "fp16", "float16":
		return DTypeF16, nil
	case "fp8e4m3fn", "e4m3", "fp8_e4m3fn", "float8_e4m3fn":
		return DTypeFP8E4M3FN, nil
	case "q8_1":
		return DTypeQ8_1, nil
	default:
		return "", fmt.Errorf("parity: unsupported dtype %q", s)
	}
}

// ExpectedBytes returns the exact byte length required for rows x cols of dtype.
func ExpectedBytes(dtype DType, rows, cols int) (int, error) {
	dt, err := ParseDType(string(dtype))
	if err != nil {
		return 0, err
	}
	if rows <= 0 || cols <= 0 {
		return 0, fmt.Errorf("parity: invalid shape %dx%d: dimensions must be positive", rows, cols)
	}
	elems, ok := checkedMul(rows, cols)
	if !ok {
		return 0, fmt.Errorf("parity: shape %dx%d overflows", rows, cols)
	}
	switch dt {
	case DTypeF32:
		n, ok := checkedMul(elems, 4)
		if !ok {
			return 0, fmt.Errorf("parity: f32 byte length overflows for %dx%d", rows, cols)
		}
		return n, nil
	case DTypeBF16, DTypeF16:
		n, ok := checkedMul(elems, 2)
		if !ok {
			return 0, fmt.Errorf("parity: %s byte length overflows for %dx%d", dt, rows, cols)
		}
		return n, nil
	case DTypeFP8E4M3FN:
		return elems, nil
	case DTypeQ8_1:
		if cols%32 != 0 {
			return 0, fmt.Errorf("parity: q8_1 cols %d must be divisible by 32", cols)
		}
		blocks, ok := checkedMul(rows, cols/32)
		if !ok {
			return 0, fmt.Errorf("parity: q8_1 block count overflows for %dx%d", rows, cols)
		}
		n, ok := checkedMul(blocks, 36)
		if !ok {
			return 0, fmt.Errorf("parity: q8_1 byte length overflows for %dx%d", rows, cols)
		}
		return n, nil
	default:
		return 0, fmt.Errorf("parity: unsupported dtype %q", dtype)
	}
}

// DecodedTensor holds decoded FP64 values, finiteness metadata, and source digest.
type DecodedTensor struct {
	Values         []float64
	Rows           int
	Cols           int
	DType          DType
	AllFinite      bool
	NonFiniteCount int
	FirstNonFinite int
	SHA256         string
}

// Decode decodes raw little-endian bytes of shape rows x cols into float64 values,
// failing closed with an error wrapping [ErrNonFinite] if any value (or Q8_1 block
// header scale/sum) is NaN or Inf.
func Decode(raw []byte, dtype DType, rows, cols int) ([]float64, error) {
	dt, err := DecodeTensor(raw, dtype, rows, cols)
	if err != nil {
		return nil, err
	}
	if !dt.AllFinite {
		return nil, fmt.Errorf("%w: %d non-finite elements (first at flat index %d)", ErrNonFinite, dt.NonFiniteCount, dt.FirstNonFinite)
	}
	return dt.Values, nil
}

// DecodeTensor verifies exact byte length and decodes raw little-endian bytes into
// float64 values while recording finiteness without discarding the decoded buffer.
func DecodeTensor(raw []byte, dtype DType, rows, cols int) (*DecodedTensor, error) {
	canon, err := ParseDType(string(dtype))
	if err != nil {
		return nil, err
	}
	wantBytes, err := ExpectedBytes(canon, rows, cols)
	if err != nil {
		return nil, err
	}
	if len(raw) != wantBytes {
		return nil, fmt.Errorf("parity: %s %dx%d byte length %d != expected %d", canon, rows, cols, len(raw), wantBytes)
	}

	out := make([]float64, rows*cols)
	allFinite := true
	nonFiniteCount := 0
	firstNonFinite := -1
	noteNonFinite := func(idx int) {
		allFinite = false
		nonFiniteCount++
		if firstNonFinite < 0 {
			firstNonFinite = idx
		}
	}

	switch canon {
	case DTypeF32:
		for i := range out {
			bits := binary.LittleEndian.Uint32(raw[i*4 : i*4+4])
			v := float64(math.Float32frombits(bits))
			out[i] = v
			if !isFinite(v) {
				noteNonFinite(i)
			}
		}
	case DTypeBF16:
		for i := range out {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			v := float64(bf16FromBits(bits))
			out[i] = v
			if !isFinite(v) {
				noteNonFinite(i)
			}
		}
	case DTypeF16:
		for i := range out {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			v := float64(f16FromBits(bits))
			out[i] = v
			if !isFinite(v) {
				noteNonFinite(i)
			}
		}
	case DTypeFP8E4M3FN:
		for i := range out {
			v := float64(e4m3FromBits(raw[i]))
			out[i] = v
			if !isFinite(v) {
				noteNonFinite(i)
			}
		}
	case DTypeQ8_1:
		blocksPerRow := cols / 32
		totalBlocks := rows * blocksPerRow
		for b := 0; b < totalBlocks; b++ {
			off := b * 36
			d := float64(f16FromBits(binary.LittleEndian.Uint16(raw[off : off+2])))
			s := float64(f16FromBits(binary.LittleEndian.Uint16(raw[off+2 : off+4])))
			headerBad := !isFinite(d) || !isFinite(s)
			base := b * 32
			for m := 0; m < 32; m++ {
				q := int8(raw[off+4+m])
				v := d * float64(q)
				if headerBad || !isFinite(v) {
					if isFinite(v) {
						v = math.NaN()
					}
					noteNonFinite(base + m)
				}
				out[base+m] = v
			}
		}
	}

	return &DecodedTensor{
		Values:         out,
		Rows:           rows,
		Cols:           cols,
		DType:          canon,
		AllFinite:      allFinite,
		NonFiniteCount: nonFiniteCount,
		FirstNonFinite: firstNonFinite,
		SHA256:         cudaprofparity.SHA256Bytes(raw),
	}, nil
}

// Encode serializes a rows x cols float64 tensor into raw little-endian dtype bytes.
func Encode(vals []float64, dtype DType, rows, cols int) ([]byte, error) {
	canon, err := ParseDType(string(dtype))
	if err != nil {
		return nil, err
	}
	wantBytes, err := ExpectedBytes(canon, rows, cols)
	if err != nil {
		return nil, err
	}
	if len(vals) != rows*cols {
		return nil, fmt.Errorf("parity: value count %d != shape %dx%d (%d)", len(vals), rows, cols, rows*cols)
	}
	buf := make([]byte, wantBytes)
	switch canon {
	case DTypeF32:
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[i*4:i*4+4], math.Float32bits(float32(v)))
		}
	case DTypeBF16:
		for i, v := range vals {
			binary.LittleEndian.PutUint16(buf[i*2:i*2+2], bf16Bits(float32(v)))
		}
	case DTypeF16:
		for i, v := range vals {
			binary.LittleEndian.PutUint16(buf[i*2:i*2+2], f16Bits(float32(v)))
		}
	case DTypeFP8E4M3FN:
		for i, v := range vals {
			buf[i] = e4m3Bits(float32(v))
		}
	case DTypeQ8_1:
		totalBlocks := (rows * cols) / 32
		for b := 0; b < totalBlocks; b++ {
			off := b * 36
			base := b * 32
			var amax float32
			hasNaN := false
			for m := 0; m < 32; m++ {
				fv := float32(vals[base+m])
				if math.IsNaN(float64(fv)) || math.IsInf(float64(fv), 0) {
					hasNaN = true
					break
				}
				if a := float32(math.Abs(float64(fv))); a > amax {
					amax = a
				}
			}
			if hasNaN {
				binary.LittleEndian.PutUint16(buf[off:off+2], 0x7e00)
				binary.LittleEndian.PutUint16(buf[off+2:off+4], 0x7e00)
				continue
			}
			dBits := f16Bits(amax / 127.0)
			d := f16FromBits(dBits)
			binary.LittleEndian.PutUint16(buf[off:off+2], dBits)
			if d == 0 {
				binary.LittleEndian.PutUint16(buf[off+2:off+4], 0)
				continue
			}
			invD := 1.0 / float64(d)
			sumQ := 0
			for m := 0; m < 32; m++ {
				q := int(math.Round(float64(float32(vals[base+m])) * invD))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				buf[off+4+m] = byte(int8(q))
				sumQ += q
			}
			sBits := f16Bits(d * float32(sumQ))
			binary.LittleEndian.PutUint16(buf[off+2:off+4], sBits)
		}
	}
	return buf, nil
}

// LoadTensorFile loads either a JSON tensor file (`{"logits":[...]}` or `[...]`)
// when path ends in `.json`, or a raw little-endian binary dump of dtype.
func LoadTensorFile(path string, dtype DType, rows, cols int) (*DecodedTensor, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("parity: invalid shape %dx%d", rows, cols)
	}
	elems, ok := checkedMul(rows, cols)
	if !ok {
		return nil, fmt.Errorf("parity: shape %dx%d overflows", rows, cols)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(strings.ToLower(path), ".json") {
		vals, allFinite, nonFiniteCount, firstNonFinite, err := decodeJSONTensor(raw, rows, cols, elems)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		return &DecodedTensor{
			Values:         vals,
			Rows:           rows,
			Cols:           cols,
			DType:          DTypeF32,
			AllFinite:      allFinite,
			NonFiniteCount: nonFiniteCount,
			FirstNonFinite: firstNonFinite,
			SHA256:         cudaprofparity.SHA256Bytes(raw),
		}, nil
	}
	dt, err := DecodeTensor(raw, dtype, rows, cols)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return dt, nil
}

func decodeJSONTensor(raw []byte, rows, cols, elems int) ([]float64, bool, int, int, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, false, 0, -1, errors.New("parity: empty JSON tensor")
	}
	var payload any
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	if err := dec.Decode(&payload); err != nil {
		return nil, false, 0, -1, fmt.Errorf("parity: parse JSON tensor: %w", err)
	}
	if m, ok := payload.(map[string]any); ok {
		if v, exists := m["logits"]; exists {
			payload = v
		} else if v, exists := m["values"]; exists {
			payload = v
		} else {
			return nil, false, 0, -1, errors.New("parity: JSON object missing \"logits\" or \"values\" field")
		}
	}
	out := make([]float64, 0, elems)
	allFinite := true
	nonFiniteCount := 0
	firstNonFinite := -1
	appendVal := func(item any) error {
		switch x := item.(type) {
		case float64:
			if !isFinite(x) {
				allFinite = false
				nonFiniteCount++
				if firstNonFinite < 0 {
					firstNonFinite = len(out)
				}
			}
			out = append(out, x)
			return nil
		case string:
			switch strings.ToLower(strings.TrimSpace(x)) {
			case "nan":
				allFinite = false
				nonFiniteCount++
				if firstNonFinite < 0 {
					firstNonFinite = len(out)
				}
				out = append(out, math.NaN())
				return nil
			case "inf", "+inf", "infinity", "+infinity":
				allFinite = false
				nonFiniteCount++
				if firstNonFinite < 0 {
					firstNonFinite = len(out)
				}
				out = append(out, math.Inf(1))
				return nil
			case "-inf", "-infinity":
				allFinite = false
				nonFiniteCount++
				if firstNonFinite < 0 {
					firstNonFinite = len(out)
				}
				out = append(out, math.Inf(-1))
				return nil
			}
		}
		return fmt.Errorf("parity: non-numeric JSON element %T", item)
	}

	arr, ok := payload.([]any)
	if !ok {
		return nil, false, 0, -1, fmt.Errorf("parity: expected JSON array, got %T", payload)
	}
	if len(arr) > 0 {
		if _, is2D := arr[0].([]any); is2D {
			if len(arr) != rows {
				return nil, false, 0, -1, fmt.Errorf("parity: JSON 2D rows %d != expected %d", len(arr), rows)
			}
			for rIdx, rowAny := range arr {
				rowSlice, ok := rowAny.([]any)
				if !ok {
					return nil, false, 0, -1, fmt.Errorf("parity: JSON row %d is %T, want array", rIdx, rowAny)
				}
				if len(rowSlice) != cols {
					return nil, false, 0, -1, fmt.Errorf("parity: JSON row %d cols %d != expected %d", rIdx, len(rowSlice), cols)
				}
				for _, item := range rowSlice {
					if err := appendVal(item); err != nil {
						return nil, false, 0, -1, err
					}
				}
			}
		} else {
			for _, item := range arr {
				if err := appendVal(item); err != nil {
					return nil, false, 0, -1, err
				}
			}
		}
	}
	if len(out) != elems {
		return nil, false, 0, -1, fmt.Errorf("parity: JSON element count %d != expected %d (%dx%d)", len(out), elems, rows, cols)
	}
	return out, allFinite, nonFiniteCount, firstNonFinite, nil
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func checkedMul(a, b int) (int, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxInt/b {
		return 0, false
	}
	return a * b, true
}

// bf16Bits matches PTX cvt.rn.bf16.f32 (round-to-nearest-even, canonical NaN 0x7fc0|sign).
func bf16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7fffffff > 0x7f800000 {
		return 0x7fc0 | uint16(u>>16)&0x8000
	}
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

func bf16FromBits(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// f16Bits matches PTX cvt.rn.f16.f32 (round-to-nearest-even, canonical NaN 0x7e00|sign).
func f16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	s, a := uint16(u>>16)&0x8000, u&0x7fffffff
	switch {
	case a > 0x7f800000:
		return s | 0x7e00
	case a >= 0x477ff000:
		return s | 0x7c00
	case a < 0x38800000:
		return s | uint16(math.RoundToEven(float64(math.Float32frombits(a))*(1<<24)))
	}
	r := ((a>>23)-112)<<10 | (a>>13)&0x3ff
	if rem := a & 0x1fff; rem > 0x1000 || rem == 0x1000 && r&1 == 1 {
		r++
	}
	return s | uint16(r)
}

func f16FromBits(h uint16) float32 {
	s := uint32(h&0x8000) << 16
	e := uint32(h>>10) & 31
	m := uint32(h & 0x3ff)
	switch {
	case e == 0:
		v := float32(m) / (1 << 24)
		if s != 0 {
			return -v
		}
		return v
	case e == 31:
		return math.Float32frombits(s | 0x7f800000 | m<<13)
	}
	return math.Float32frombits(s | (e+112)<<23 | m<<13)
}

// e4m3Bits matches PTX cvt.rn.satfinite.e4m3x2.f32 (saturating to ±448, NaN -> 0x7f).
func e4m3Bits(f float32) uint8 {
	bits := math.Float32bits(f)
	sign := uint8(bits>>24) & 0x80
	a := bits & 0x7fffffff
	if a > 0x7f800000 {
		return 0x7f
	}
	if a >= 0x43e00000 {
		return sign | 0x7e
	}
	if a < 0x3c800000 {
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 512))
		return sign | m
	}
	e := int(a>>23) - 127 + 7
	m := (a >> 20) & 7
	rem := a & 0xfffff
	if rem > 0x80000 || rem == 0x80000 && m&1 == 1 {
		m++
		if m == 8 {
			m = 0
			e++
		}
	}
	return sign | uint8(e<<3) | uint8(m)
}

func e4m3FromBits(b uint8) float32 {
	e, m := int(b>>3)&15, int(b&7)
	var v float32
	switch {
	case e == 15 && m == 7:
		v = float32(math.NaN())
	case e == 0:
		v = float32(m) / 512
	default:
		v = float32(math.Ldexp(1+float64(m)/8, e-7))
	}
	if b&0x80 != 0 {
		return -v
	}
	return v
}

// e4m3Step returns the local FP8 E4M3FN grid spacing Δ(x) of the interval containing finite x.
func e4m3Step(x float64) float64 {
	ax := math.Abs(x)
	if ax >= 448.0 {
		return 0
	}
	if ax < 1.0/64.0 {
		return 1.0 / 512.0
	}
	_, exp := math.Frexp(ax) // ax in [2^(exp-1), 2^exp)
	return math.Ldexp(1.0, exp-4)
}
