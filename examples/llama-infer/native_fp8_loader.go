package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// NativeQuantFormat identifies the native HuggingFace safetensors quantization
// layout discovered in a checkpoint.
type NativeQuantFormat string

const (
	NativeQuantNone         NativeQuantFormat = ""
	NativeQuantBlockFP8     NativeQuantFormat = "fp8_block"
	NativeQuantPerTensorFP8 NativeQuantFormat = "fp8_tensor"
	NativeQuantNVFP4        NativeQuantFormat = "nvfp4"
)

// NativeQuantConfig summarizes quantization metadata extracted from a
// checkpoint's config.json (supporting both top-level quantization_config and
// nested text_config.quantization_config).
type NativeQuantConfig struct {
	QuantMethod     string
	Format          NativeQuantFormat
	FP8Fmt          string // e.g. "e4m3"
	WeightBlockRows int    // e.g. 128 for FineGrainedFP8
	WeightBlockCols int    // e.g. 128 for FineGrainedFP8
	GroupSize       int    // e.g. 16 for NVFP4
	IgnoredModules  []string
}

// NativeQuantTensorSpec describes one quantized linear weight tensor and its
// companion scale tensor(s) validated from safetensors headers.
type NativeQuantTensorSpec struct {
	Name        string
	Format      NativeQuantFormat
	Shard       string
	WeightDType string
	Rows        int // output features
	Cols        int // logical uncompressed input features
	BlockRows   int
	BlockCols   int
	GroupSize   int
	ScaleName   string
	ScaleDType  string
	ScaleShape  []int
	ScaleShard  string
	Scale2Name  string
	Scale2DType string
	Scale2Shard string
	InputScale  string
	WeightBytes int64
	ScaleBytes  int64
	BF16Bytes   int64
}

// NativeQuantReport is the checkpoint-level audit produced by
// DetectNativeQuantCheckpoint.
type NativeQuantReport struct {
	Dir                  string
	Config               NativeQuantConfig
	DetectedFormat       NativeQuantFormat
	Layers               []NativeQuantTensorSpec
	QuantizedCount       int
	UnquantizedCount     int
	QuantizedWeightBytes int64
	QuantizedScaleBytes  int64
	UnquantizedBytes     int64
	TotalStoredBytes     int64
	EquivalentBF16Bytes  int64
	CompressionRatio     float64
}

// NativeQuantLayer holds the raw weight and scale payloads loaded for a single
// quantized linear layer, ready for GPU upload or CPU reference dequantization.
type NativeQuantLayer struct {
	Spec        NativeQuantTensorSpec
	Weight      []byte
	ScaleRaw    []byte
	ScaleF32    []float32 // populated for FP8 weight_scale_inv / weight_scale
	Scale2      float32   // global NVFP4 tensor scale (1.0 when absent)
	InputScale  float32   // optional activation scale (0 when absent)
	StoredBytes int64
	BF16Bytes   int64
}

type nativeSTEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type nativeSTLocated struct {
	Shard      string
	DataOffset int64
	Entry      nativeSTEntry
}

// ParseNativeQuantConfig parses quantization_config from raw config.json bytes.
func ParseNativeQuantConfig(data []byte) (NativeQuantConfig, error) {
	var root struct {
		QuantizationConfig json.RawMessage `json:"quantization_config"`
		TextConfig         struct {
			QuantizationConfig json.RawMessage `json:"quantization_config"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &root); err != nil {
		return NativeQuantConfig{}, fmt.Errorf("parse config.json: %w", err)
	}
	rawQC := root.QuantizationConfig
	if len(rawQC) == 0 || string(rawQC) == "null" {
		rawQC = root.TextConfig.QuantizationConfig
	}
	if len(rawQC) == 0 || string(rawQC) == "null" {
		return NativeQuantConfig{}, nil
	}

	var qc struct {
		QuantMethod         string   `json:"quant_method"`
		Fmt                 string   `json:"fmt"`
		WeightBlockSize     []int    `json:"weight_block_size"`
		GroupSize           int      `json:"group_size"`
		ModulesToNotConvert []string `json:"modules_to_not_convert"`
		Ignore              []string `json:"ignore"`
		ConfigGroups        map[string]struct {
			Weights struct {
				NumBits   int    `json:"num_bits"`
				Type      string `json:"type"`
				GroupSize int    `json:"group_size"`
			} `json:"weights"`
		} `json:"config_groups"`
	}
	if err := json.Unmarshal(rawQC, &qc); err != nil {
		return NativeQuantConfig{}, fmt.Errorf("parse quantization_config: %w", err)
	}

	out := NativeQuantConfig{
		QuantMethod: strings.ToLower(strings.TrimSpace(qc.QuantMethod)),
		FP8Fmt:      strings.ToLower(strings.TrimSpace(qc.Fmt)),
		GroupSize:   qc.GroupSize,
	}
	out.IgnoredModules = append(out.IgnoredModules, qc.ModulesToNotConvert...)
	out.IgnoredModules = append(out.IgnoredModules, qc.Ignore...)

	if len(qc.WeightBlockSize) == 2 && qc.WeightBlockSize[0] > 0 && qc.WeightBlockSize[1] > 0 {
		out.WeightBlockRows = qc.WeightBlockSize[0]
		out.WeightBlockCols = qc.WeightBlockSize[1]
	}

	for _, g := range qc.ConfigGroups {
		if g.Weights.NumBits == 4 && strings.EqualFold(g.Weights.Type, "float") {
			out.Format = NativeQuantNVFP4
			if g.Weights.GroupSize > 0 {
				out.GroupSize = g.Weights.GroupSize
			}
			break
		}
	}

	switch {
	case out.Format == NativeQuantNVFP4:
	case strings.Contains(out.QuantMethod, "nvfp4") || strings.Contains(out.QuantMethod, "fp4"):
		out.Format = NativeQuantNVFP4
	case out.QuantMethod == "fp8":
		if out.WeightBlockRows > 0 && out.WeightBlockCols > 0 {
			out.Format = NativeQuantBlockFP8
		} else {
			// May still be block-scaled FP8 when weight_block_size is omitted
			// in config.json (as in Qwen3.8-27B-FP8); safetensors headers decide.
			out.Format = NativeQuantPerTensorFP8
		}
	}
	if out.Format == NativeQuantNVFP4 && out.GroupSize <= 0 {
		out.GroupSize = 16
	}
	return out, nil
}

// DetectNativeQuantCheckpoint inspects a checkpoint directory's config.json
// and safetensors headers (sharded or single-file) without reading weight
// payloads, validates per-layer weight/scale layouts, and computes exact
// stored vs BF16 memory footprints.
func DetectNativeQuantCheckpoint(dir string) (*NativeQuantReport, error) {
	if dir == "" {
		return nil, errors.New("detect native quant checkpoint: empty directory")
	}

	var qcfg NativeQuantConfig
	if cfgBytes, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		qcfg, err = ParseNativeQuantConfig(cfgBytes)
		if err != nil {
			return nil, err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("read config.json: %w", err)
	}

	tensors, err := readNativeSafetensorsIndex(dir)
	if err != nil {
		return nil, err
	}
	if len(tensors) == 0 {
		return nil, fmt.Errorf("detect native quant checkpoint: no tensors found in %s", dir)
	}

	rep := &NativeQuantReport{
		Dir:    dir,
		Config: qcfg,
	}

	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)

	consumed := make(map[string]bool, len(tensors))
	var hasBlockFP8, hasTensorFP8, hasNVFP4 bool

	for _, name := range names {
		if !strings.HasSuffix(name, ".weight") {
			continue
		}
		wt := tensors[name]
		prefix := strings.TrimSuffix(name, ".weight")
		scaleInv, hasScaleInv := tensors[prefix+".weight_scale_inv"]
		scale, hasScale := tensors[prefix+".weight_scale"]
		scale2, hasScale2 := tensors[prefix+".weight_scale_2"]
		inScale, hasInScale := tensors[prefix+".input_scale"]

		switch {
		case wt.Entry.DType == "F8_E4M3" && hasScaleInv:
			spec, err := validateBlockFP8Spec(name, wt, prefix+".weight_scale_inv", scaleInv, qcfg)
			if err != nil {
				return nil, err
			}
			if hasInScale {
				spec.InputScale = prefix + ".input_scale"
				consumed[spec.InputScale] = true
				spec.ScaleBytes += nativeEntryBytes(inScale.Entry)
			}
			consumed[name] = true
			consumed[spec.ScaleName] = true
			rep.Layers = append(rep.Layers, spec)
			rep.QuantizedCount++
			rep.QuantizedWeightBytes += spec.WeightBytes
			rep.QuantizedScaleBytes += spec.ScaleBytes
			rep.EquivalentBF16Bytes += spec.BF16Bytes
			hasBlockFP8 = true

		case wt.Entry.DType == "F8_E4M3" && hasScale:
			spec, err := validatePerTensorFP8Spec(name, wt, prefix+".weight_scale", scale)
			if err != nil {
				return nil, err
			}
			if hasInScale {
				spec.InputScale = prefix + ".input_scale"
				consumed[spec.InputScale] = true
				spec.ScaleBytes += nativeEntryBytes(inScale.Entry)
			}
			consumed[name] = true
			consumed[spec.ScaleName] = true
			rep.Layers = append(rep.Layers, spec)
			rep.QuantizedCount++
			rep.QuantizedWeightBytes += spec.WeightBytes
			rep.QuantizedScaleBytes += spec.ScaleBytes
			rep.EquivalentBF16Bytes += spec.BF16Bytes
			hasTensorFP8 = true

		case wt.Entry.DType == "F8_E4M3":
			return nil, fmt.Errorf("%s: F8_E4M3 weight missing weight_scale_inv or weight_scale", name)

		case wt.Entry.DType == "U8" && hasScale && scale.Entry.DType == "F8_E4M3":
			var s2Ptr *nativeSTLocated
			var s2Name string
			if hasScale2 {
				s2Ptr = &scale2
				s2Name = prefix + ".weight_scale_2"
			}
			spec, err := validateNVFP4Spec(name, wt, prefix+".weight_scale", scale, s2Name, s2Ptr, qcfg)
			if err != nil {
				return nil, err
			}
			if hasInScale {
				spec.InputScale = prefix + ".input_scale"
				consumed[spec.InputScale] = true
				spec.ScaleBytes += nativeEntryBytes(inScale.Entry)
			}
			consumed[name] = true
			consumed[spec.ScaleName] = true
			if s2Name != "" {
				consumed[s2Name] = true
			}
			rep.Layers = append(rep.Layers, spec)
			rep.QuantizedCount++
			rep.QuantizedWeightBytes += spec.WeightBytes
			rep.QuantizedScaleBytes += spec.ScaleBytes
			rep.EquivalentBF16Bytes += spec.BF16Bytes
			hasNVFP4 = true
		}
	}

	for _, name := range names {
		if consumed[name] {
			continue
		}
		nbytes := nativeEntryBytes(tensors[name].Entry)
		rep.UnquantizedCount++
		rep.UnquantizedBytes += nbytes
		rep.EquivalentBF16Bytes += nbytes
	}

	rep.TotalStoredBytes = rep.QuantizedWeightBytes + rep.QuantizedScaleBytes + rep.UnquantizedBytes
	if rep.TotalStoredBytes > 0 {
		rep.CompressionRatio = float64(rep.EquivalentBF16Bytes) / float64(rep.TotalStoredBytes)
	}

	switch {
	case hasNVFP4:
		rep.DetectedFormat = NativeQuantNVFP4
	case hasBlockFP8:
		rep.DetectedFormat = NativeQuantBlockFP8
	case hasTensorFP8:
		rep.DetectedFormat = NativeQuantPerTensorFP8
	default:
		rep.DetectedFormat = NativeQuantNone
	}
	return rep, nil
}

// LoadNativeQuantLayer loads and validates one quantized linear layer's weight
// and scale tensors from dir using random-access reads against the shard(s).
func LoadNativeQuantLayer(dir string, weightName string) (*NativeQuantLayer, error) {
	rep, err := DetectNativeQuantCheckpoint(dir)
	if err != nil {
		return nil, err
	}
	var spec *NativeQuantTensorSpec
	for i := range rep.Layers {
		if rep.Layers[i].Name == weightName {
			spec = &rep.Layers[i]
			break
		}
	}
	if spec == nil {
		return nil, fmt.Errorf("load native quant layer: %q not found in %s", weightName, dir)
	}

	tensors, err := readNativeSafetensorsIndex(dir)
	if err != nil {
		return nil, err
	}

	wBytes, err := readNativeTensorPayload(dir, tensors[spec.Name])
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", spec.Name, err)
	}
	sBytes, err := readNativeTensorPayload(dir, tensors[spec.ScaleName])
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", spec.ScaleName, err)
	}

	layer := &NativeQuantLayer{
		Spec:        *spec,
		Weight:      wBytes,
		ScaleRaw:    sBytes,
		Scale2:      1.0,
		StoredBytes: spec.WeightBytes + spec.ScaleBytes,
		BF16Bytes:   spec.BF16Bytes,
	}

	switch spec.Format {
	case NativeQuantBlockFP8, NativeQuantPerTensorFP8:
		scales, err := decodeFloatTensor(spec.ScaleDType, sBytes)
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", spec.ScaleName, err)
		}
		for i, v := range scales {
			if !(v > 0) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("%s[%d] = %g: want positive finite scale", spec.ScaleName, i, v)
			}
		}
		layer.ScaleF32 = scales

	case NativeQuantNVFP4:
		for i, b := range sBytes {
			v := DecodeFP8E4M3(b)
			if !(v > 0) || math.IsNaN(float64(v)) {
				return nil, fmt.Errorf("%s[%d] = %g (0x%02x): want positive finite FP8 scale", spec.ScaleName, i, v, b)
			}
		}
		if spec.Scale2Name != "" {
			s2Raw, err := readNativeTensorPayload(dir, tensors[spec.Scale2Name])
			if err != nil {
				return nil, fmt.Errorf("read %s: %w", spec.Scale2Name, err)
			}
			s2Vals, err := decodeFloatTensor(spec.Scale2DType, s2Raw)
			if err != nil || len(s2Vals) != 1 {
				return nil, fmt.Errorf("decode %s: want scalar float, err=%v", spec.Scale2Name, err)
			}
			if !(s2Vals[0] > 0) || math.IsInf(float64(s2Vals[0]), 0) {
				return nil, fmt.Errorf("%s = %g: want positive finite scale", spec.Scale2Name, s2Vals[0])
			}
			layer.Scale2 = s2Vals[0]
		}
	}

	if spec.InputScale != "" {
		inLoc := tensors[spec.InputScale]
		inRaw, err := readNativeTensorPayload(dir, inLoc)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", spec.InputScale, err)
		}
		inVals, err := decodeFloatTensor(inLoc.Entry.DType, inRaw)
		if err == nil && len(inVals) == 1 {
			layer.InputScale = inVals[0]
		}
	}

	return layer, nil
}

// DequantF32ToBF16 converts a float32 slice to IEEE-754 bfloat16 (round-to-nearest-even).
func DequantF32ToBF16(src []float32) []uint16 {
	out := make([]uint16, len(src))
	for i, v := range src {
		bits := math.Float32bits(v)
		if (bits & 0x7FFFFFFF) > 0x7F800000 {
			out[i] = uint16((bits >> 16) | 0x0040)
			continue
		}
		roundBit := uint32(0x7FFF) + ((bits >> 16) & 1)
		out[i] = uint16((bits + roundBit) >> 16)
	}
	return out
}

// LoadNativeQuantToBF16 loads a single native HF block-FP8, per-tensor FP8, or
// NVFP4 weight tensor from dir, dequantizes it on CPU using the exact reference
// scale formula, and packs the result into row-major BF16 (uint16) for
// drop-in use by BF16 serving backends.
func LoadNativeQuantToBF16(dir string, weightName string) ([]uint16, NativeQuantTensorSpec, error) {
	layer, err := LoadNativeQuantLayer(dir, weightName)
	if err != nil {
		return nil, NativeQuantTensorSpec{}, err
	}
	f32, err := layer.DequantToF32()
	if err != nil {
		return nil, NativeQuantTensorSpec{}, err
	}
	return DequantF32ToBF16(f32), layer.Spec, nil
}

// DequantToF32 dequantizes l into a row-major float32 matrix of shape
// [l.Spec.Rows, l.Spec.Cols] using the exact CPU reference formula.
func (l *NativeQuantLayer) DequantToF32() ([]float32, error) {
	if l == nil {
		return nil, errors.New("dequant: nil layer")
	}
	switch l.Spec.Format {
	case NativeQuantBlockFP8:
		return DequantBlockFP8ToF32(
			l.Weight, l.Spec.Rows, l.Spec.Cols,
			l.ScaleF32, l.Spec.BlockRows, l.Spec.BlockCols,
		)
	case NativeQuantPerTensorFP8:
		if len(l.ScaleF32) == 1 {
			return DequantBlockFP8ToF32(l.Weight, l.Spec.Rows, l.Spec.Cols, l.ScaleF32, l.Spec.Rows, l.Spec.Cols)
		}
		if len(l.ScaleF32) == l.Spec.Rows {
			return DequantBlockFP8ToF32(l.Weight, l.Spec.Rows, l.Spec.Cols, l.ScaleF32, 1, l.Spec.Cols)
		}
		return nil, fmt.Errorf("dequant per-tensor fp8: unexpected scale count %d for %d rows", len(l.ScaleF32), l.Spec.Rows)
	case NativeQuantNVFP4:
		return DequantNVFP4ToF32(
			l.Weight, l.Spec.Rows, l.Spec.Cols,
			l.ScaleRaw, l.Spec.GroupSize, l.Scale2,
		)
	default:
		return nil, fmt.Errorf("dequant: unsupported format %q", l.Spec.Format)
	}
}

// DecodeFP8E4M3 converts an OCP/IEEE float8_e4m3fn byte to float32.
// Bit 7 is sign, bits 6..3 are exponent (bias 7), bits 2..0 are mantissa.
// Only 0x7F and 0xFF are NaN (no infinities in e4m3fn).
func DecodeFP8E4M3(b byte) float32 {
	sign := uint32(b>>7) & 1
	exp := int((b >> 3) & 0x0F)
	mant := int(b & 0x07)

	if exp == 0x0F && mant == 0x07 {
		return float32(math.NaN())
	}
	var val float64
	if exp == 0 {
		val = math.Ldexp(float64(mant)/8.0, -6)
	} else {
		val = math.Ldexp(1.0+float64(mant)/8.0, exp-7)
	}
	if sign != 0 {
		val = -val
	}
	return float32(val)
}

// EncodeFP8E4M3 rounds a finite float32 to the nearest float8_e4m3fn byte
// (saturating to ±448.0 rather than overflowing to NaN).
func EncodeFP8E4M3(v float32) byte {
	if math.IsNaN(float64(v)) {
		return 0x7F
	}
	var sign byte
	if math.Signbit(float64(v)) {
		sign = 0x80
		v = -v
	}
	if v == 0 {
		return sign
	}
	if v >= 448.0 {
		return sign | 0x7E
	}
	bestCode := byte(0)
	bestErr := math.Inf(1)
	for code := byte(0); code <= 0x7E; code++ {
		cand := float64(DecodeFP8E4M3(code))
		diff := math.Abs(cand - float64(v))
		if diff < bestErr {
			bestErr = diff
			bestCode = code
		}
	}
	return sign | bestCode
}

var fp4E2M1LUT = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

// DecodeFP4E2M1 converts a 4-bit OCP/NVFP4 E2M1 nibble (low 4 bits) to float32.
func DecodeFP4E2M1(nibble byte) float32 {
	return fp4E2M1LUT[nibble&0x0F]
}

// DequantBlockFP8ToF32 dequantizes a row-major [rows, cols] float8_e4m3fn
// weight matrix using block-wise inverse scales of shape
// [ceil(rows/blockRows), ceil(cols/blockCols)].
func DequantBlockFP8ToF32(weight []byte, rows, cols int, scaleInv []float32, blockRows, blockCols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 || blockRows <= 0 || blockCols <= 0 {
		return nil, fmt.Errorf("dequant block fp8: invalid dims rows=%d cols=%d block=[%d,%d]", rows, cols, blockRows, blockCols)
	}
	if len(weight) != rows*cols {
		return nil, fmt.Errorf("dequant block fp8: weight len %d != %d*%d", len(weight), rows, cols)
	}
	scaleRows := ceilDivInt(rows, blockRows)
	scaleCols := ceilDivInt(cols, blockCols)
	if len(scaleInv) != scaleRows*scaleCols {
		return nil, fmt.Errorf("dequant block fp8: scale_inv len %d != %d*%d", len(scaleInv), scaleRows, scaleCols)
	}

	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		sr := r / blockRows
		rowOff := r * cols
		scaleRowOff := sr * scaleCols
		for c := 0; c < cols; c++ {
			sc := c / blockCols
			out[rowOff+c] = DecodeFP8E4M3(weight[rowOff+c]) * scaleInv[scaleRowOff+sc]
		}
	}
	return out, nil
}

// DequantNVFP4ToF32 dequantizes a packed NVFP4 weight matrix of shape
// [rows, cols/2] (U8, low nibble = even col, high nibble = odd col) using
// per-group float8_e4m3fn blockScales [rows, ceil(cols/groupSize)] and scalar
// globalScale (weight_scale_2).
func DequantNVFP4ToF32(packed []byte, rows, cols int, blockScales []byte, groupSize int, globalScale float32) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%2 != 0 || groupSize <= 0 {
		return nil, fmt.Errorf("dequant nvfp4: invalid dims rows=%d cols=%d group=%d", rows, cols, groupSize)
	}
	packedCols := cols / 2
	if len(packed) != rows*packedCols {
		return nil, fmt.Errorf("dequant nvfp4: packed len %d != %d*%d", len(packed), rows, packedCols)
	}
	scaleCols := ceilDivInt(cols, groupSize)
	if len(blockScales) != rows*scaleCols {
		return nil, fmt.Errorf("dequant nvfp4: block_scales len %d != %d*%d", len(blockScales), rows, scaleCols)
	}

	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		pRow := r * packedCols
		sRow := r * scaleCols
		oRow := r * cols
		for j := 0; j < packedCols; j++ {
			b := packed[pRow+j]
			c0 := 2 * j
			c1 := c0 + 1
			s0 := DecodeFP8E4M3(blockScales[sRow+c0/groupSize]) * globalScale
			s1 := DecodeFP8E4M3(blockScales[sRow+c1/groupSize]) * globalScale
			out[oRow+c0] = DecodeFP4E2M1(b&0x0F) * s0
			out[oRow+c1] = DecodeFP4E2M1((b>>4)&0x0F) * s1
		}
	}
	return out, nil
}

func validateBlockFP8Spec(
	wName string, wt nativeSTLocated,
	sName string, st nativeSTLocated,
	qcfg NativeQuantConfig,
) (NativeQuantTensorSpec, error) {
	if len(wt.Entry.Shape) != 2 {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: expected 2D F8_E4M3 weight, got shape %v", wName, wt.Entry.Shape)
	}
	if !isFloatScaleDType(st.Entry.DType) {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: unsupported weight_scale_inv dtype %q", sName, st.Entry.DType)
	}
	if len(st.Entry.Shape) != 2 || st.Entry.Shape[0] <= 0 || st.Entry.Shape[1] <= 0 {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: expected 2D weight_scale_inv shape, got %v", sName, st.Entry.Shape)
	}
	rows, cols := wt.Entry.Shape[0], wt.Entry.Shape[1]
	br, bc := qcfg.WeightBlockRows, qcfg.WeightBlockCols
	if br <= 0 || bc <= 0 {
		br = ceilDivInt(rows, st.Entry.Shape[0])
		bc = ceilDivInt(cols, st.Entry.Shape[1])
	}
	if ceilDivInt(rows, br) != st.Entry.Shape[0] || ceilDivInt(cols, bc) != st.Entry.Shape[1] {
		return NativeQuantTensorSpec{}, fmt.Errorf(
			"%s: weight shape [%d,%d] with block [%d,%d] mismatches %s shape %v",
			wName, rows, cols, br, bc, sName, st.Entry.Shape,
		)
	}
	return NativeQuantTensorSpec{
		Name:        wName,
		Format:      NativeQuantBlockFP8,
		Shard:       wt.Shard,
		WeightDType: wt.Entry.DType,
		Rows:        rows,
		Cols:        cols,
		BlockRows:   br,
		BlockCols:   bc,
		ScaleName:   sName,
		ScaleDType:  st.Entry.DType,
		ScaleShape:  append([]int(nil), st.Entry.Shape...),
		ScaleShard:  st.Shard,
		WeightBytes: nativeEntryBytes(wt.Entry),
		ScaleBytes:  nativeEntryBytes(st.Entry),
		BF16Bytes:   int64(rows) * int64(cols) * 2,
	}, nil
}

func validatePerTensorFP8Spec(
	wName string, wt nativeSTLocated,
	sName string, st nativeSTLocated,
) (NativeQuantTensorSpec, error) {
	if len(wt.Entry.Shape) != 2 {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: expected 2D F8_E4M3 weight, got shape %v", wName, wt.Entry.Shape)
	}
	if !isFloatScaleDType(st.Entry.DType) {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: unsupported weight_scale dtype %q", sName, st.Entry.DType)
	}
	rows, cols := wt.Entry.Shape[0], wt.Entry.Shape[1]
	n := shapeElemCount(st.Entry.Shape)
	if n != 1 && n != rows {
		return NativeQuantTensorSpec{}, fmt.Errorf(
			"%s: weight_scale shape %v has %d elements, want 1 (per-tensor) or %d (per-channel)",
			sName, st.Entry.Shape, n, rows,
		)
	}
	return NativeQuantTensorSpec{
		Name:        wName,
		Format:      NativeQuantPerTensorFP8,
		Shard:       wt.Shard,
		WeightDType: wt.Entry.DType,
		Rows:        rows,
		Cols:        cols,
		BlockRows:   rows,
		BlockCols:   cols,
		ScaleName:   sName,
		ScaleDType:  st.Entry.DType,
		ScaleShape:  append([]int(nil), st.Entry.Shape...),
		ScaleShard:  st.Shard,
		WeightBytes: nativeEntryBytes(wt.Entry),
		ScaleBytes:  nativeEntryBytes(st.Entry),
		BF16Bytes:   int64(rows) * int64(cols) * 2,
	}, nil
}

func validateNVFP4Spec(
	wName string, wt nativeSTLocated,
	sName string, st nativeSTLocated,
	s2Name string, s2 *nativeSTLocated,
	qcfg NativeQuantConfig,
) (NativeQuantTensorSpec, error) {
	if len(wt.Entry.Shape) != 2 || wt.Entry.Shape[0] <= 0 || wt.Entry.Shape[1] <= 0 {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: expected 2D U8 NVFP4 weight, got shape %v", wName, wt.Entry.Shape)
	}
	rows := wt.Entry.Shape[0]
	cols := wt.Entry.Shape[1] * 2
	if len(st.Entry.Shape) != 2 || st.Entry.Shape[0] != rows || st.Entry.Shape[1] <= 0 {
		return NativeQuantTensorSpec{}, fmt.Errorf("%s: NVFP4 weight_scale shape %v mismatches weight rows %d", sName, st.Entry.Shape, rows)
	}
	groupSize := qcfg.GroupSize
	if groupSize <= 0 {
		groupSize = ceilDivInt(cols, st.Entry.Shape[1])
	}
	if ceilDivInt(cols, groupSize) != st.Entry.Shape[1] {
		return NativeQuantTensorSpec{}, fmt.Errorf(
			"%s: NVFP4 logical shape [%d,%d] group_size=%d mismatches %s shape %v",
			wName, rows, cols, groupSize, sName, st.Entry.Shape,
		)
	}
	scaleBytes := nativeEntryBytes(st.Entry)
	spec := NativeQuantTensorSpec{
		Name:        wName,
		Format:      NativeQuantNVFP4,
		Shard:       wt.Shard,
		WeightDType: wt.Entry.DType,
		Rows:        rows,
		Cols:        cols,
		GroupSize:   groupSize,
		ScaleName:   sName,
		ScaleDType:  st.Entry.DType,
		ScaleShape:  append([]int(nil), st.Entry.Shape...),
		ScaleShard:  st.Shard,
		WeightBytes: nativeEntryBytes(wt.Entry),
		ScaleBytes:  scaleBytes,
		BF16Bytes:   int64(rows) * int64(cols) * 2,
	}
	if s2 != nil {
		if !isFloatScaleDType(s2.Entry.DType) || shapeElemCount(s2.Entry.Shape) != 1 {
			return NativeQuantTensorSpec{}, fmt.Errorf("%s: expected scalar float weight_scale_2, got %s %v", s2Name, s2.Entry.DType, s2.Entry.Shape)
		}
		spec.Scale2Name = s2Name
		spec.Scale2DType = s2.Entry.DType
		spec.Scale2Shard = s2.Shard
		spec.ScaleBytes += nativeEntryBytes(s2.Entry)
	}
	return spec, nil
}

func readNativeSafetensorsIndex(dir string) (map[string]nativeSTLocated, error) {
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	var shards []string
	if data, err := os.ReadFile(indexPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(data, &idx); err != nil {
			return nil, fmt.Errorf("parse %s: %w", indexPath, err)
		}
		seen := make(map[string]bool)
		for _, shard := range idx.WeightMap {
			if !seen[shard] {
				seen[shard] = true
				shards = append(shards, shard)
			}
		}
		sort.Strings(shards)
	} else if errors.Is(err, os.ErrNotExist) {
		single := filepath.Join(dir, "model.safetensors")
		if _, err := os.Stat(single); err == nil {
			shards = []string{"model.safetensors"}
		} else {
			matches, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
			if err != nil {
				return nil, err
			}
			for _, m := range matches {
				shards = append(shards, filepath.Base(m))
			}
			sort.Strings(shards)
		}
	} else {
		return nil, fmt.Errorf("read %s: %w", indexPath, err)
	}

	if len(shards) == 0 {
		return nil, fmt.Errorf("no safetensors files found in %s", dir)
	}

	out := make(map[string]nativeSTLocated)
	for _, shard := range shards {
		entries, dataOff, err := readNativeSafetensorsHeader(filepath.Join(dir, shard))
		if err != nil {
			return nil, fmt.Errorf("read safetensors header %s: %w", shard, err)
		}
		for name, entry := range entries {
			out[name] = nativeSTLocated{
				Shard:      shard,
				DataOffset: dataOff,
				Entry:      entry,
			}
		}
	}
	return out, nil
}

func readNativeSafetensorsHeader(path string) (map[string]nativeSTEntry, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()

	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return nil, 0, fmt.Errorf("read header length: %w", err)
	}
	if hdrLen == 0 || hdrLen > 256<<20 {
		return nil, 0, fmt.Errorf("invalid safetensors header length %d", hdrLen)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBytes); err != nil {
		return nil, 0, fmt.Errorf("read header body: %w", err)
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &raw); err != nil {
		return nil, 0, fmt.Errorf("parse header json: %w", err)
	}
	entries := make(map[string]nativeSTEntry, len(raw))
	for name, val := range raw {
		if name == "__metadata__" {
			continue
		}
		var e nativeSTEntry
		if err := json.Unmarshal(val, &e); err != nil {
			return nil, 0, fmt.Errorf("parse tensor %q: %w", name, err)
		}
		entries[name] = e
	}
	return entries, 8 + int64(hdrLen), nil
}

func readNativeTensorPayload(dir string, loc nativeSTLocated) ([]byte, error) {
	n := nativeEntryBytes(loc.Entry)
	if n < 0 {
		return nil, fmt.Errorf("invalid data_offsets %v", loc.Entry.DataOffsets)
	}
	f, err := os.Open(filepath.Join(dir, loc.Shard))
	if err != nil {
		return nil, err
	}
	defer f.Close()

	buf := make([]byte, n)
	if _, err := f.ReadAt(buf, loc.DataOffset+loc.Entry.DataOffsets[0]); err != nil {
		return nil, err
	}
	return buf, nil
}

func decodeFloatTensor(dtype string, raw []byte) ([]float32, error) {
	switch dtype {
	case "F32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("F32 byte length %d not divisible by 4", len(raw))
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out, nil
	case "BF16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("BF16 byte length %d not divisible by 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			bits := uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16
			out[i] = math.Float32frombits(bits)
		}
		return out, nil
	case "F16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("F16 byte length %d not divisible by 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = nativeF16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported float dtype %q", dtype)
	}
}

func nativeF16ToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := int((h >> 10) & 0x1F)
	mant := int(h & 0x03FF)
	var val float64
	switch exp {
	case 0:
		val = math.Ldexp(float64(mant)/1024.0, -14)
	case 31:
		if mant == 0 {
			if sign != 0 {
				return float32(math.Inf(-1))
			}
			return float32(math.Inf(1))
		}
		return float32(math.NaN())
	default:
		val = math.Ldexp(1.0+float64(mant)/1024.0, exp-15)
	}
	if sign != 0 {
		val = -val
	}
	return float32(val)
}

func isFloatScaleDType(dtype string) bool {
	return dtype == "F32" || dtype == "BF16" || dtype == "F16"
}

func nativeEntryBytes(e nativeSTEntry) int64 {
	return e.DataOffsets[1] - e.DataOffsets[0]
}

func shapeElemCount(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

func ceilDivInt(a, b int) int {
	return (a + b - 1) / b
}
