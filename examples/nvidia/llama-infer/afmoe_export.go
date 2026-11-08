package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaquant"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// AfmoeCheckpointFormat identifies the storage format of an AFMoE checkpoint.
type AfmoeCheckpointFormat string

const (
	AfmoeFormatFP32  AfmoeCheckpointFormat = "fp32"
	AfmoeFormatBF16  AfmoeCheckpointFormat = "bf16"
	AfmoeFormatMXFP8 AfmoeCheckpointFormat = "mxfp8"
)

const (
	// afmoeExportStreamChunk is the 4 MiB bounded host chunk buffer used when
	// streaming or converting large FP32 AFMoE checkpoints.
	afmoeExportStreamChunk = 4 << 20

	// afmoeMXFP8BlockSize is the number of contiguous elements per E8M0 scale
	// in MXFP8 block-scaled quantization.
	afmoeMXFP8BlockSize = 32

	// afmoeDefaultMaxShardBytes is the default 5 GiB maximum shard size used
	// when maxShardBytes <= 0.
	afmoeDefaultMaxShardBytes int64 = 5 << 30

	// afmoeQualificationManifestFile is the manifest written alongside exported
	// sharded safetensors checkpoints.
	afmoeQualificationManifestFile = "qualification_manifest.json"

	weightMXFP8      weightDType = "mxfp8"
	weightMXFP8Scale weightDType = "mxfp8_scale"
)

// ParseAfmoeCheckpointFormat normalizes a checkpoint format name.
func ParseAfmoeCheckpointFormat(s string) (AfmoeCheckpointFormat, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "fp32", "float32", "f32":
		return AfmoeFormatFP32, nil
	case "bf16", "bfloat16":
		return AfmoeFormatBF16, nil
	case "mxfp8", "fp8_e4m3", "f8_e4m3":
		return AfmoeFormatMXFP8, nil
	default:
		return "", fmt.Errorf("afmoe format: unsupported checkpoint format %q", s)
	}
}

// afmoeScaleTensorName returns the companion E8M0 scale tensor name for a 2D
// MXFP8 weight tensor.
func afmoeScaleTensorName(name string) string {
	return name + "_scale"
}

// parseAfmoeExportConfig parses an AFMoE config.json for FP32, BF16, or MXFP8
// checkpoints across Trinity-Mini and scaled test geometries.
func parseAfmoeExportConfig(data []byte) (*afmoeConfig, AfmoeCheckpointFormat, map[string]any, error) {
	var c afmoeConfig
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, "", nil, fmt.Errorf("afmoe export config: %w", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, "", nil, fmt.Errorf("afmoe export config: %w", err)
	}
	if c.ModelType != "afmoe" {
		return nil, "", nil, fmt.Errorf("afmoe export config: model_type %q, want \"afmoe\"", c.ModelType)
	}
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.VocabSize <= 0 {
		return nil, "", nil, fmt.Errorf("afmoe export config: non-positive model dimensions")
	}
	if c.NumDenseLayers < 0 || c.NumDenseLayers > c.NumHiddenLayers {
		return nil, "", nil, fmt.Errorf("afmoe export config: invalid num_dense_layers %d for %d layers", c.NumDenseLayers, c.NumHiddenLayers)
	}
	if c.NumDenseLayers < c.NumHiddenLayers && (c.MoEIntermediateSize <= 0 || c.NumExperts <= 0 || c.NumSharedExperts < 0) {
		return nil, "", nil, fmt.Errorf("afmoe export config: invalid MoE dimensions")
	}
	formatStr := c.DType
	if f, ok := raw["afmoe_checkpoint_format"].(string); ok && f != "" {
		formatStr = f
	} else if qcfg, ok := raw["quantization_config"].(map[string]any); ok {
		if qm, ok := qcfg["quant_method"].(string); ok && qm != "" {
			formatStr = qm
		}
	}
	format, err := ParseAfmoeCheckpointFormat(formatStr)
	if err != nil {
		return nil, "", nil, err
	}
	return &c, format, raw, nil
}

// AfmoeShardTensorPlan describes one physical tensor entry in a planned shard.
type AfmoeShardTensorPlan struct {
	Name      string            `json:"name"`
	Dtype     safetensors.Dtype `json:"dtype"`
	Shape     []int             `json:"shape"`
	Shard     string            `json:"shard"`
	Offset    int64             `json:"offset"`
	SizeBytes int64             `json:"size_bytes"`
}

// AfmoeShardFilePlan describes one planned .safetensors shard file.
type AfmoeShardFilePlan struct {
	Filename   string                 `json:"filename"`
	Index      int                    `json:"index"`
	HeaderSize int64                  `json:"header_size"`
	DataBytes  int64                  `json:"data_bytes"`
	TotalBytes int64                  `json:"total_bytes"`
	Tensors    []AfmoeShardTensorPlan `json:"tensors"`
}

// AfmoeShardPlan holds the complete shard layout and byte accounting for an
// AFMoE checkpoint in FP32, BF16, or MXFP8 format using 64-bit arithmetic.
type AfmoeShardPlan struct {
	Format          AfmoeCheckpointFormat `json:"format"`
	MaxShardBytes   int64                 `json:"max_shard_bytes"`
	TotalParameters int64                 `json:"total_parameters"`
	MatrixElements  int64                 `json:"matrix_elements"`
	VectorElements  int64                 `json:"vector_elements"`
	DataBytes       int64                 `json:"data_bytes"`
	ScaleBytes      int64                 `json:"scale_bytes"`
	TotalDataBytes  int64                 `json:"total_data_bytes"`
	TotalFileBytes  int64                 `json:"total_file_bytes"`
	LogicalTensors  int                   `json:"logical_tensors"`
	PhysicalTensors int                   `json:"physical_tensors"`
	Shards          []AfmoeShardFilePlan  `json:"shards"`
	WeightMap       map[string]string     `json:"weight_map"`
}

func afmoeShapeElements64(name string, shape []int) (int64, error) {
	if len(shape) == 0 {
		return 0, fmt.Errorf("afmoe tensor %s: empty shape", name)
	}
	n := int64(1)
	for _, d := range shape {
		if d <= 0 || n > math.MaxInt64/int64(d) {
			return 0, fmt.Errorf("afmoe tensor %s: shape %v overflows int64", name, shape)
		}
		n *= int64(d)
	}
	return n, nil
}

func addInt64Checked(a, b int64) (int64, error) {
	if b > 0 && a > math.MaxInt64-b {
		return 0, fmt.Errorf("afmoe byte count overflows int64")
	}
	return a + b, nil
}

func mulInt64Checked(a, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("afmoe negative byte count")
	}
	if a != 0 && b > math.MaxInt64/a {
		return 0, fmt.Errorf("afmoe byte count overflows int64")
	}
	return a * b, nil
}

// PlanAfmoeShardLayout computes the exact 64-bit tensor sizes, scale tensor
// sizes, and sharded safetensors file layout for specs in targetFormat without
// integer overflow.
func PlanAfmoeShardLayout(specs []afmoeTensor, targetFormat AfmoeCheckpointFormat, maxShardBytes int64) (*AfmoeShardPlan, error) {
	if len(specs) == 0 {
		return nil, fmt.Errorf("afmoe shard plan: empty tensor specifications")
	}
	switch targetFormat {
	case AfmoeFormatFP32, AfmoeFormatBF16, AfmoeFormatMXFP8:
	default:
		return nil, fmt.Errorf("afmoe shard plan: unsupported target format %q", targetFormat)
	}
	if maxShardBytes <= 0 {
		maxShardBytes = afmoeDefaultMaxShardBytes
	}

	type logicalGroup struct {
		entries   []AfmoeShardTensorPlan
		groupSize int64
	}

	plan := &AfmoeShardPlan{
		Format:         targetFormat,
		MaxShardBytes:  maxShardBytes,
		LogicalTensors: len(specs),
		WeightMap:      make(map[string]string, len(specs)*2),
	}

	groups := make([]logicalGroup, 0, len(specs))
	seen := make(map[string]bool, len(specs))
	for _, spec := range specs {
		if spec.Name == "" || seen[spec.Name] {
			return nil, fmt.Errorf("afmoe shard plan: empty or duplicate tensor %q", spec.Name)
		}
		seen[spec.Name] = true
		elems, err := afmoeShapeElements64(spec.Name, spec.Shape)
		if err != nil {
			return nil, err
		}
		plan.TotalParameters, err = addInt64Checked(plan.TotalParameters, elems)
		if err != nil {
			return nil, err
		}

		switch len(spec.Shape) {
		case 1:
			plan.VectorElements, err = addInt64Checked(plan.VectorElements, elems)
			if err != nil {
				return nil, err
			}
			dtype := safetensors.F32
			elemBytes := int64(4)
			if targetFormat == AfmoeFormatBF16 {
				dtype = safetensors.BF16
				elemBytes = 2
			}
			sz, err := mulInt64Checked(elems, elemBytes)
			if err != nil {
				return nil, err
			}
			plan.DataBytes, err = addInt64Checked(plan.DataBytes, sz)
			if err != nil {
				return nil, err
			}
			groups = append(groups, logicalGroup{
				entries: []AfmoeShardTensorPlan{{
					Name:      spec.Name,
					Dtype:     dtype,
					Shape:     slices.Clone(spec.Shape),
					SizeBytes: sz,
				}},
				groupSize: sz,
			})
		case 2:
			plan.MatrixElements, err = addInt64Checked(plan.MatrixElements, elems)
			if err != nil {
				return nil, err
			}
			switch targetFormat {
			case AfmoeFormatFP32:
				sz, err := mulInt64Checked(elems, 4)
				if err != nil {
					return nil, err
				}
				plan.DataBytes, err = addInt64Checked(plan.DataBytes, sz)
				if err != nil {
					return nil, err
				}
				groups = append(groups, logicalGroup{
					entries: []AfmoeShardTensorPlan{{
						Name:      spec.Name,
						Dtype:     safetensors.F32,
						Shape:     slices.Clone(spec.Shape),
						SizeBytes: sz,
					}},
					groupSize: sz,
				})
			case AfmoeFormatBF16:
				sz, err := mulInt64Checked(elems, 2)
				if err != nil {
					return nil, err
				}
				plan.DataBytes, err = addInt64Checked(plan.DataBytes, sz)
				if err != nil {
					return nil, err
				}
				groups = append(groups, logicalGroup{
					entries: []AfmoeShardTensorPlan{{
						Name:      spec.Name,
						Dtype:     safetensors.BF16,
						Shape:     slices.Clone(spec.Shape),
						SizeBytes: sz,
					}},
					groupSize: sz,
				})
			case AfmoeFormatMXFP8:
				rows, cols := spec.Shape[0], spec.Shape[1]
				if cols%afmoeMXFP8BlockSize != 0 {
					return nil, fmt.Errorf("afmoe shard plan: tensor %s cols %d is not a multiple of %d", spec.Name, cols, afmoeMXFP8BlockSize)
				}
				dataSz := elems
				scaleSz := elems / afmoeMXFP8BlockSize
				plan.DataBytes, err = addInt64Checked(plan.DataBytes, dataSz)
				if err != nil {
					return nil, err
				}
				plan.ScaleBytes, err = addInt64Checked(plan.ScaleBytes, scaleSz)
				if err != nil {
					return nil, err
				}
				grpSz, err := addInt64Checked(dataSz, scaleSz)
				if err != nil {
					return nil, err
				}
				scaleName := afmoeScaleTensorName(spec.Name)
				groups = append(groups, logicalGroup{
					entries: []AfmoeShardTensorPlan{
						{
							Name:      spec.Name,
							Dtype:     safetensors.F8E4M3,
							Shape:     []int{rows, cols},
							SizeBytes: dataSz,
						},
						{
							Name:      scaleName,
							Dtype:     safetensors.U8,
							Shape:     []int{rows, cols / afmoeMXFP8BlockSize},
							SizeBytes: scaleSz,
						},
					},
					groupSize: grpSz,
				})
			}
		default:
			return nil, fmt.Errorf("afmoe shard plan: tensor %s has unsupported rank %d", spec.Name, len(spec.Shape))
		}
	}

	var err error
	plan.TotalDataBytes, err = addInt64Checked(plan.DataBytes, plan.ScaleBytes)
	if err != nil {
		return nil, err
	}

	var rawShards [][]AfmoeShardTensorPlan
	var cur []AfmoeShardTensorPlan
	var curBytes int64
	for _, g := range groups {
		if len(cur) > 0 && curBytes+g.groupSize > maxShardBytes {
			rawShards = append(rawShards, cur)
			cur = nil
			curBytes = 0
		}
		cur = append(cur, g.entries...)
		curBytes += g.groupSize
	}
	if len(cur) > 0 {
		rawShards = append(rawShards, cur)
	}

	numShards := len(rawShards)
	plan.Shards = make([]AfmoeShardFilePlan, numShards)
	for i, entries := range rawShards {
		filename := fmt.Sprintf("model-%05d-of-%05d.safetensors", i+1, numShards)
		var off int64
		for j := range entries {
			entries[j].Shard = filename
			entries[j].Offset = off
			off += entries[j].SizeBytes
			plan.WeightMap[entries[j].Name] = filename
			plan.PhysicalTensors++
		}
		hdr, err := encodePlannedSafetensorsHeader(entries, nil)
		if err != nil {
			return nil, err
		}
		hdrTotal := int64(8 + len(hdr))
		totalBytes, err := addInt64Checked(hdrTotal, off)
		if err != nil {
			return nil, err
		}
		plan.TotalFileBytes, err = addInt64Checked(plan.TotalFileBytes, totalBytes)
		if err != nil {
			return nil, err
		}
		plan.Shards[i] = AfmoeShardFilePlan{
			Filename:   filename,
			Index:      i + 1,
			HeaderSize: int64(len(hdr)),
			DataBytes:  off,
			TotalBytes: totalBytes,
			Tensors:    entries,
		}
	}
	return plan, nil
}

// encodePlannedSafetensorsHeader encodes a safetensors JSON header for planned
// tensor entries without requiring their payload bytes in memory.
func encodePlannedSafetensorsHeader(tensors []AfmoeShardTensorPlan, metadata map[string]string) ([]byte, error) {
	var b strings.Builder
	b.WriteByte('{')
	if len(metadata) > 0 {
		m, err := json.Marshal(metadata)
		if err != nil {
			return nil, fmt.Errorf("encode metadata: %w", err)
		}
		b.WriteString(`"__metadata__":`)
		b.Write(m)
	}
	var offset int64
	for _, t := range tensors {
		if b.Len() > 1 {
			b.WriteByte(',')
		}
		nameJSON, err := json.Marshal(t.Name)
		if err != nil {
			return nil, fmt.Errorf("encode tensor name %q: %w", t.Name, err)
		}
		b.Write(nameJSON)
		b.WriteString(`:{"dtype":"` + string(t.Dtype) + `","shape":[`)
		for j, d := range t.Shape {
			if j > 0 {
				b.WriteByte(',')
			}
			b.WriteString(strconv.Itoa(d))
		}
		b.WriteString(`],"data_offsets":[` + strconv.FormatInt(offset, 10) + "," + strconv.FormatInt(offset+t.SizeBytes, 10) + "]}")
		offset += t.SizeBytes
	}
	b.WriteByte('}')
	for (8+b.Len())%8 != 0 {
		b.WriteByte(' ')
	}
	return []byte(b.String()), nil
}

// afmoeE4M3Table holds the positive magnitudes of IEEE-like FP8 E4M3 codes
// 0x00..0x7E (0x7F is NaN).
var afmoeE4M3Table = func() [127]float64 {
	var t [127]float64
	for code := 0; code < 127; code++ {
		exp := (code >> 3) & 0x0F
		mant := code & 0x07
		if exp == 0 {
			t[code] = float64(mant) * (1.0 / 512.0)
		} else {
			t[code] = math.Ldexp(1.0+float64(mant)/8.0, exp-7)
		}
	}
	return t
}()

const afmoeFP8E4M3Max = 448.0

func encodeAfmoeFP8E4M3(x float32) uint8 {
	sign := uint8(0)
	v := float64(x)
	if math.Signbit(v) {
		sign = 0x80
		v = -v
	}
	if math.IsNaN(v) {
		return sign | 0x7F
	}
	if v >= afmoeFP8E4M3Max {
		return sign | 0x7E
	}
	if v == 0 {
		return sign
	}
	lo, hi := 0, len(afmoeE4M3Table)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if afmoeE4M3Table[mid] < v {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo == 0 {
		return sign
	}
	prev := lo - 1
	dl := v - afmoeE4M3Table[prev]
	du := afmoeE4M3Table[lo] - v
	if dl < du || (dl == du && prev%2 == 0) {
		return sign | uint8(prev)
	}
	return sign | uint8(lo)
}

func decodeAfmoeFP8E4M3(code uint8) (float32, bool) {
	mag := code & 0x7F
	if mag == 0x7F {
		return float32(math.NaN()), false
	}
	val := float32(afmoeE4M3Table[mag])
	if code&0x80 != 0 {
		val = -val
	}
	return val, true
}

// QuantizeAfmoeMXFP8Block quantizes 32 finite float32 values into 32 FP8 E4M3
// bytes and 1 E8M0 biased exponent scale byte.
func QuantizeAfmoeMXFP8Block(dstE4M3 []byte, block *[afmoeMXFP8BlockSize]float32) (uint8, error) {
	var amax float32
	for i := 0; i < afmoeMXFP8BlockSize; i++ {
		v := block[i]
		if !afmoeFinite(v) {
			return 0, fmt.Errorf("non-finite value %v at block offset %d", v, i)
		}
		av := float32(math.Abs(float64(v)))
		if av > amax {
			amax = av
		}
	}
	exp := cudaquant.QuantizeScaleUE8M0(amax, afmoeFP8E4M3Max)
	scale := cudaquant.DequantizeScaleUE8M0(exp)
	var invScale float32
	if scale > 0 {
		invScale = 1.0 / scale
	}
	for i := 0; i < afmoeMXFP8BlockSize; i++ {
		dstE4M3[i] = encodeAfmoeFP8E4M3(block[i] * invScale)
	}
	return exp, nil
}

// DequantizeAfmoeMXFP8Block reconstructs 32 float32 values from 32 FP8 E4M3
// bytes and 1 E8M0 scale byte.
func DequantizeAfmoeMXFP8Block(dst *[afmoeMXFP8BlockSize]float32, srcE4M3 []byte, scaleE8M0 uint8) error {
	if len(srcE4M3) < afmoeMXFP8BlockSize {
		return fmt.Errorf("mxfp8 block: %d bytes, want %d", len(srcE4M3), afmoeMXFP8BlockSize)
	}
	if scaleE8M0 == 0xFF {
		return fmt.Errorf("mxfp8 block: NaN E8M0 scale 0xff")
	}
	scale := cudaquant.DequantizeScaleUE8M0(scaleE8M0)
	for i := 0; i < afmoeMXFP8BlockSize; i++ {
		v, ok := decodeAfmoeFP8E4M3(srcE4M3[i])
		if !ok {
			return fmt.Errorf("mxfp8 block: NaN E4M3 byte %#02x at offset %d", srcE4M3[i], i)
		}
		dst[i] = v * scale
	}
	return nil
}

func checkAfmoeAnyTensor(ck checkpoint, spec afmoeTensor) (safetensors.TensorInfo, safetensors.TensorInfo, bool, error) {
	info, ok := ck.Info(spec.Name)
	if !ok {
		return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe checkpoint: missing tensor %s", spec.Name)
	}
	if !slices.Equal(info.Shape, spec.Shape) {
		return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe tensor %s: shape %v, want %v", spec.Name, info.Shape, spec.Shape)
	}
	switch len(spec.Shape) {
	case 1:
		if info.Dtype != safetensors.F32 && info.Dtype != safetensors.BF16 {
			return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe 1D tensor %s: dtype %s, want F32 or BF16", spec.Name, info.Dtype)
		}
		return info, safetensors.TensorInfo{}, false, nil
	case 2:
		switch info.Dtype {
		case safetensors.F32, safetensors.BF16:
			return info, safetensors.TensorInfo{}, false, nil
		case safetensors.F8E4M3:
			rows, cols := spec.Shape[0], spec.Shape[1]
			if cols%afmoeMXFP8BlockSize != 0 {
				return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe mxfp8 tensor %s: cols %d not divisible by %d", spec.Name, cols, afmoeMXFP8BlockSize)
			}
			scaleName := afmoeScaleTensorName(spec.Name)
			sinfo, sok := ck.Info(scaleName)
			if !sok {
				return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe mxfp8 tensor %s: missing scale tensor %s", spec.Name, scaleName)
			}
			wantScaleShape := []int{rows, cols / afmoeMXFP8BlockSize}
			if sinfo.Dtype != safetensors.U8 || !slices.Equal(sinfo.Shape, wantScaleShape) {
				return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe mxfp8 scale %s: shape %v dtype %s, want %v U8", scaleName, sinfo.Shape, sinfo.Dtype, wantScaleShape)
			}
			return info, sinfo, true, nil
		default:
			return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe 2D tensor %s: unsupported dtype %s", spec.Name, info.Dtype)
		}
	default:
		return safetensors.TensorInfo{}, safetensors.TensorInfo{}, false, fmt.Errorf("afmoe tensor %s: unsupported rank %d", spec.Name, len(spec.Shape))
	}
}

// streamAfmoeAnyDTypeWeights streams F32, BF16, or pre-converted MXFP8
// safetensors weights into device memory using a bounded host chunk buffer.
func streamAfmoeAnyDTypeWeights(ck checkpoint, specs []afmoeTensor, targetFormat AfmoeCheckpointFormat, buf []byte,
	alloc func(int, weightDType) (deviceWeight, error),
	write func(deviceBuffer, int, []byte) error) (*afmoeWeights, error) {
	return StreamAfmoeCheckpointConverted(ck, specs, targetFormat, buf, alloc, write)
}

// StreamAfmoeCheckpointConverted accepts any checkpoint implementing checkpoint
// (safetensors.F32, safetensors.BF16, or MXFP8 pair <tensor> + <tensor>_scale)
// and streams each tensor into alloc / write using a bounded host buffer buf:
//   - 1D norm/bias tensors (len(shape) == 1) are uploaded as exact weightF32
//     after verifying every element is finite via afmoeFinite.
//   - 2D matrix tensors (len(shape) == 2) are converted on the fly to BF16
//     (with RNE rounding), F32, or MXFP8 (dataE4M3 + scalesE8M0 at 1 scale byte
//     per 32 elements).
func StreamAfmoeCheckpointConverted(ck checkpoint, specs []afmoeTensor, targetFormat AfmoeCheckpointFormat, buf []byte,
	alloc func(int, weightDType) (deviceWeight, error),
	write func(deviceBuffer, int, []byte) error) (res *afmoeWeights, err error) {
	if len(buf) == 0 {
		buf = make([]byte, afmoeExportStreamChunk)
	}
	if ck == nil || len(specs) == 0 || len(buf) < 4 || alloc == nil || write == nil {
		return nil, fmt.Errorf("afmoe stream converted: missing buffer or device operation")
	}
	switch targetFormat {
	case AfmoeFormatFP32, AfmoeFormatBF16, AfmoeFormatMXFP8:
	default:
		return nil, fmt.Errorf("afmoe stream converted: unsupported target format %q", targetFormat)
	}

	type checkedSpec struct {
		spec      afmoeTensor
		info      safetensors.TensorInfo
		scaleInfo safetensors.TensorInfo
		hasScale  bool
		elems     int
	}

	seen := make(map[string]bool, len(specs))
	checked := make([]checkedSpec, 0, len(specs))
	for _, spec := range specs {
		if spec.Name == "" || seen[spec.Name] || len(spec.Shape) == 0 {
			return nil, fmt.Errorf("afmoe stream converted: empty or duplicate tensor specification %q", spec.Name)
		}
		seen[spec.Name] = true
		info, sinfo, hasScale, cerr := checkAfmoeAnyTensor(ck, spec)
		if cerr != nil {
			return nil, cerr
		}
		n := 1
		for _, d := range spec.Shape {
			if d <= 0 || n > math.MaxInt/d {
				return nil, fmt.Errorf("afmoe tensor %s: element count overflows", spec.Name)
			}
			n *= d
		}
		if n > math.MaxInt/4 {
			return nil, fmt.Errorf("afmoe tensor %s: byte count overflows", spec.Name)
		}
		if len(spec.Shape) == 2 && targetFormat == AfmoeFormatMXFP8 && spec.Shape[1]%afmoeMXFP8BlockSize != 0 {
			return nil, fmt.Errorf("afmoe tensor %s: cols %d not divisible by %d for mxfp8", spec.Name, spec.Shape[1], afmoeMXFP8BlockSize)
		}
		checked = append(checked, checkedSpec{
			spec:      spec,
			info:      info,
			scaleInfo: sinfo,
			hasScale:  hasScale,
			elems:     n,
		})
	}

	w := &afmoeWeights{Tensors: make(map[string]deviceWeight, len(specs)*2)}
	defer func() {
		if err != nil {
			if cerr := w.Free(); cerr != nil {
				res = w
				err = errors.Join(err, cerr)
			}
		}
	}()

	for _, cs := range checked {
		spec := cs.spec
		n := cs.elems

		if len(spec.Shape) == 1 {
			tensor, aerr := alloc(n, weightF32)
			w.Tensors[spec.Name] = tensor
			if aerr != nil {
				return nil, fmt.Errorf("allocate afmoe tensor %s: %w", spec.Name, aerr)
			}
			if tensor.Ptr() == 0 || tensor.dtype != weightF32 {
				return nil, fmt.Errorf("allocate afmoe tensor %s: invalid owner or dtype", spec.Name)
			}
			if err := streamAfmoe1DFinite(ck, cs.info, n, buf, tensor.buf, write); err != nil {
				return nil, err
			}
			continue
		}

		// 2D matrix tensor.
		switch targetFormat {
		case AfmoeFormatBF16, AfmoeFormatFP32:
			to := weightBF16
			outElemBytes := 2
			if targetFormat == AfmoeFormatFP32 {
				to = weightF32
				outElemBytes = 4
			}
			tensor, aerr := alloc(n, to)
			w.Tensors[spec.Name] = tensor
			if aerr != nil {
				return nil, fmt.Errorf("allocate afmoe tensor %s: %w", spec.Name, aerr)
			}
			if tensor.Ptr() == 0 || tensor.dtype != to {
				return nil, fmt.Errorf("allocate afmoe tensor %s: invalid owner or dtype", spec.Name)
			}
			if cs.hasScale {
				if err := streamAfmoeMXFP8ToDense(ck, cs.info, cs.scaleInfo, n, to, outElemBytes, buf, tensor.buf, write); err != nil {
					return nil, err
				}
			} else {
				if err := streamAfmoeDenseToDense(ck, cs.info, n, to, outElemBytes, buf, tensor.buf, write); err != nil {
					return nil, err
				}
			}

		case AfmoeFormatMXFP8:
			dataTensor, aerr := alloc(n, weightMXFP8)
			w.Tensors[spec.Name] = dataTensor
			if aerr != nil {
				return nil, fmt.Errorf("allocate afmoe tensor %s: %w", spec.Name, aerr)
			}
			if dataTensor.Ptr() == 0 || dataTensor.dtype != weightMXFP8 {
				return nil, fmt.Errorf("allocate afmoe tensor %s: invalid owner or dtype", spec.Name)
			}
			scaleName := afmoeScaleTensorName(spec.Name)
			numBlocks := n / afmoeMXFP8BlockSize
			scaleTensor, saerr := alloc(numBlocks, weightMXFP8Scale)
			w.Tensors[scaleName] = scaleTensor
			if saerr != nil {
				return nil, fmt.Errorf("allocate afmoe scale %s: %w", scaleName, saerr)
			}
			if scaleTensor.Ptr() == 0 || scaleTensor.dtype != weightMXFP8Scale {
				return nil, fmt.Errorf("allocate afmoe scale %s: invalid owner or dtype", scaleName)
			}
			if cs.hasScale {
				if err := streamAfmoeMXFP8Direct(ck, cs.info, cs.scaleInfo, n, numBlocks, buf, dataTensor.buf, scaleTensor.buf, write); err != nil {
					return nil, err
				}
			} else {
				if err := streamAfmoeDenseToMXFP8(ck, cs.info, n, numBlocks, buf, dataTensor.buf, scaleTensor.buf, write); err != nil {
					return nil, err
				}
			}
		}
	}
	return w, nil
}

func decodeFiniteElementF32(b []byte, from safetensors.Dtype) (float32, error) {
	var v float32
	switch from {
	case safetensors.F32:
		v = math.Float32frombits(binary.LittleEndian.Uint32(b))
	case safetensors.BF16:
		v = safetensors.BFloat16ToFloat32(binary.LittleEndian.Uint16(b))
	default:
		return 0, fmt.Errorf("unsupported source dtype %s", from)
	}
	if !afmoeFinite(v) {
		return 0, fmt.Errorf("non-finite weight value %v", v)
	}
	return v, nil
}

func streamAfmoe1DFinite(ck checkpoint, info safetensors.TensorInfo, n int, buf []byte, dst deviceBuffer, write func(deviceBuffer, int, []byte) error) error {
	r, err := ck.TensorReader(info.Name)
	if err != nil {
		return fmt.Errorf("read afmoe tensor %s: %w", info.Name, err)
	}
	esize := info.Dtype.Size()
	wantSrc := int64(n) * int64(esize)
	if r.Size() != wantSrc {
		return fmt.Errorf("afmoe tensor %s: source length %d, want %d", info.Name, r.Size(), wantSrc)
	}
	chunk := buf[:len(buf)/esize*esize]
	if len(chunk) == 0 {
		return fmt.Errorf("afmoe tensor %s: buffer of %d bytes holds no %s element", info.Name, len(buf), info.Dtype)
	}
	source := &afmoeReadCount{Reader: r}
	wantOut := n * 4
	written := 0
	var outBuf []byte
	elemIdx := 0
	for {
		nr, rerr := io.ReadFull(source, chunk)
		if nr > 0 {
			if nr%esize != 0 {
				return fmt.Errorf("afmoe tensor %s: partial element read (%d bytes)", info.Name, nr)
			}
			elems := nr / esize
			outBuf = grow(outBuf, elems*4)
			for i := 0; i < elems; i++ {
				v, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype)
				if derr != nil {
					return fmt.Errorf("afmoe tensor %s element %d: %w", info.Name, elemIdx+i, derr)
				}
				binary.LittleEndian.PutUint32(outBuf[i*4:], math.Float32bits(v))
			}
			elemIdx += elems
			if written+len(outBuf) > wantOut {
				return fmt.Errorf("afmoe tensor %s: excess output (%d > %d)", info.Name, written+len(outBuf), wantOut)
			}
			if werr := write(dst, written, outBuf); werr != nil {
				return fmt.Errorf("upload afmoe tensor %s: %w", info.Name, werr)
			}
			written += len(outBuf)
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return fmt.Errorf("read afmoe tensor %s: %w", info.Name, rerr)
		}
	}
	if source.n != wantSrc || written != wantOut {
		return fmt.Errorf("afmoe tensor %s: short upload (read %d/%d, wrote %d/%d bytes)", info.Name, source.n, wantSrc, written, wantOut)
	}
	return nil
}

func streamAfmoeDenseToDense(ck checkpoint, info safetensors.TensorInfo, n int, to weightDType, outElemBytes int, buf []byte, dst deviceBuffer, write func(deviceBuffer, int, []byte) error) error {
	r, err := ck.TensorReader(info.Name)
	if err != nil {
		return fmt.Errorf("read afmoe tensor %s: %w", info.Name, err)
	}
	esize := info.Dtype.Size()
	wantSrc := int64(n) * int64(esize)
	if r.Size() != wantSrc {
		return fmt.Errorf("afmoe tensor %s: source length %d, want %d", info.Name, r.Size(), wantSrc)
	}
	chunk := buf[:len(buf)/esize*esize]
	if len(chunk) == 0 {
		return fmt.Errorf("afmoe tensor %s: buffer of %d bytes holds no %s element", info.Name, len(buf), info.Dtype)
	}
	source := &afmoeReadCount{Reader: r}
	wantOut := n * outElemBytes
	written := 0
	var outBuf []byte
	elemIdx := 0
	for {
		nr, rerr := io.ReadFull(source, chunk)
		if nr > 0 {
			if nr%esize != 0 {
				return fmt.Errorf("afmoe tensor %s: partial element read (%d bytes)", info.Name, nr)
			}
			elems := nr / esize
			outBuf = grow(outBuf, elems*outElemBytes)
			for i := 0; i < elems; i++ {
				v, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype)
				if derr != nil {
					return fmt.Errorf("afmoe tensor %s element %d: %w", info.Name, elemIdx+i, derr)
				}
				switch to {
				case weightBF16:
					binary.LittleEndian.PutUint16(outBuf[i*2:], safetensors.Float32ToBFloat16(v))
				case weightF32:
					binary.LittleEndian.PutUint32(outBuf[i*4:], math.Float32bits(v))
				}
			}
			elemIdx += elems
			if written+len(outBuf) > wantOut {
				return fmt.Errorf("afmoe tensor %s: excess output (%d > %d)", info.Name, written+len(outBuf), wantOut)
			}
			if werr := write(dst, written, outBuf); werr != nil {
				return fmt.Errorf("upload afmoe tensor %s: %w", info.Name, werr)
			}
			written += len(outBuf)
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return fmt.Errorf("read afmoe tensor %s: %w", info.Name, rerr)
		}
	}
	if source.n != wantSrc || written != wantOut {
		return fmt.Errorf("afmoe tensor %s: short upload (read %d/%d, wrote %d/%d bytes)", info.Name, source.n, wantSrc, written, wantOut)
	}
	return nil
}

func streamAfmoeDenseToMXFP8(ck checkpoint, info safetensors.TensorInfo, n, numBlocks int, buf []byte, dataDst, scaleDst deviceBuffer, write func(deviceBuffer, int, []byte) error) error {
	r, err := ck.TensorReader(info.Name)
	if err != nil {
		return fmt.Errorf("read afmoe tensor %s: %w", info.Name, err)
	}
	esize := info.Dtype.Size()
	wantSrc := int64(n) * int64(esize)
	if r.Size() != wantSrc {
		return fmt.Errorf("afmoe tensor %s: source length %d, want %d", info.Name, r.Size(), wantSrc)
	}
	chunk := buf[:len(buf)/esize*esize]
	if len(chunk) == 0 {
		return fmt.Errorf("afmoe tensor %s: buffer of %d bytes holds no %s element", info.Name, len(buf), info.Dtype)
	}
	source := &afmoeReadCount{Reader: r}
	var block [afmoeMXFP8BlockSize]float32
	inBlock := 0
	dataWritten := 0
	scaleWritten := 0

	maxBlocksPerChunk := max(1, (len(chunk)/esize)/afmoeMXFP8BlockSize+1)
	dataOut := make([]byte, 0, maxBlocksPerChunk*afmoeMXFP8BlockSize)
	scaleOut := make([]byte, 0, maxBlocksPerChunk)

	for {
		nr, rerr := io.ReadFull(source, chunk)
		if nr > 0 {
			if nr%esize != 0 {
				return fmt.Errorf("afmoe tensor %s: partial element read (%d bytes)", info.Name, nr)
			}
			elems := nr / esize
			dataOut = dataOut[:0]
			scaleOut = scaleOut[:0]
			for i := 0; i < elems; i++ {
				v, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype)
				if derr != nil {
					return fmt.Errorf("afmoe tensor %s: %w", info.Name, derr)
				}
				block[inBlock] = v
				inBlock++
				if inBlock == afmoeMXFP8BlockSize {
					var qBlock [afmoeMXFP8BlockSize]byte
					exp, qerr := QuantizeAfmoeMXFP8Block(qBlock[:], &block)
					if qerr != nil {
						return fmt.Errorf("afmoe tensor %s: %w", info.Name, qerr)
					}
					dataOut = append(dataOut, qBlock[:]...)
					scaleOut = append(scaleOut, exp)
					inBlock = 0
				}
			}
			if len(dataOut) > 0 {
				if dataWritten+len(dataOut) > n || scaleWritten+len(scaleOut) > numBlocks {
					return fmt.Errorf("afmoe tensor %s: excess mxfp8 output", info.Name)
				}
				if werr := write(dataDst, dataWritten, dataOut); werr != nil {
					return fmt.Errorf("upload afmoe tensor %s: %w", info.Name, werr)
				}
				dataWritten += len(dataOut)
				if werr := write(scaleDst, scaleWritten, scaleOut); werr != nil {
					return fmt.Errorf("upload afmoe scale %s_scale: %w", info.Name, werr)
				}
				scaleWritten += len(scaleOut)
			}
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return fmt.Errorf("read afmoe tensor %s: %w", info.Name, rerr)
		}
	}
	if inBlock != 0 || source.n != wantSrc || dataWritten != n || scaleWritten != numBlocks {
		return fmt.Errorf("afmoe tensor %s: short mxfp8 upload (read %d/%d, data %d/%d, scale %d/%d)", info.Name, source.n, wantSrc, dataWritten, n, scaleWritten, numBlocks)
	}
	return nil
}

func streamAfmoeMXFP8Direct(ck checkpoint, dataInfo, scaleInfo safetensors.TensorInfo, n, numBlocks int, buf []byte, dataDst, scaleDst deviceBuffer, write func(deviceBuffer, int, []byte) error) error {
	dr, err := ck.TensorReader(dataInfo.Name)
	if err != nil {
		return fmt.Errorf("read afmoe tensor %s: %w", dataInfo.Name, err)
	}
	if dr.Size() != int64(n) {
		return fmt.Errorf("afmoe tensor %s: source length %d, want %d", dataInfo.Name, dr.Size(), n)
	}
	sr, err := ck.TensorReader(scaleInfo.Name)
	if err != nil {
		return fmt.Errorf("read afmoe scale %s: %w", scaleInfo.Name, err)
	}
	if sr.Size() != int64(numBlocks) {
		return fmt.Errorf("afmoe scale %s: source length %d, want %d", scaleInfo.Name, sr.Size(), numBlocks)
	}

	dataSource := &afmoeReadCount{Reader: dr}
	dataWritten := 0
	for {
		nr, rerr := io.ReadFull(dataSource, buf)
		if nr > 0 {
			for i := 0; i < nr; i++ {
				if (buf[i] & 0x7F) == 0x7F {
					return fmt.Errorf("afmoe tensor %s: NaN E4M3 code %#02x at byte %d", dataInfo.Name, buf[i], dataWritten+i)
				}
			}
			if dataWritten+nr > n {
				return fmt.Errorf("afmoe tensor %s: excess mxfp8 data bytes", dataInfo.Name)
			}
			if werr := write(dataDst, dataWritten, buf[:nr]); werr != nil {
				return fmt.Errorf("upload afmoe tensor %s: %w", dataInfo.Name, werr)
			}
			dataWritten += nr
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return fmt.Errorf("read afmoe tensor %s: %w", dataInfo.Name, rerr)
		}
	}
	if dataSource.n != int64(n) || dataWritten != n {
		return fmt.Errorf("afmoe tensor %s: short mxfp8 data upload (%d/%d)", dataInfo.Name, dataWritten, n)
	}

	scaleSource := &afmoeReadCount{Reader: sr}
	scaleWritten := 0
	for {
		nr, rerr := io.ReadFull(scaleSource, buf)
		if nr > 0 {
			for i := 0; i < nr; i++ {
				if buf[i] == 0xFF {
					return fmt.Errorf("afmoe scale %s: NaN E8M0 scale 0xff at block %d", scaleInfo.Name, scaleWritten+i)
				}
			}
			if scaleWritten+nr > numBlocks {
				return fmt.Errorf("afmoe scale %s: excess mxfp8 scale bytes", scaleInfo.Name)
			}
			if werr := write(scaleDst, scaleWritten, buf[:nr]); werr != nil {
				return fmt.Errorf("upload afmoe scale %s: %w", scaleInfo.Name, werr)
			}
			scaleWritten += nr
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return fmt.Errorf("read afmoe scale %s: %w", scaleInfo.Name, rerr)
		}
	}
	if scaleSource.n != int64(numBlocks) || scaleWritten != numBlocks {
		return fmt.Errorf("afmoe scale %s: short mxfp8 scale upload (%d/%d)", scaleInfo.Name, scaleWritten, numBlocks)
	}
	return nil
}

func streamAfmoeMXFP8ToDense(ck checkpoint, dataInfo, scaleInfo safetensors.TensorInfo, n int, to weightDType, outElemBytes int, buf []byte, dst deviceBuffer, write func(deviceBuffer, int, []byte) error) error {
	numBlocks := n / afmoeMXFP8BlockSize
	dr, err := ck.TensorReader(dataInfo.Name)
	if err != nil {
		return fmt.Errorf("read afmoe tensor %s: %w", dataInfo.Name, err)
	}
	if dr.Size() != int64(n) {
		return fmt.Errorf("afmoe tensor %s: source length %d, want %d", dataInfo.Name, dr.Size(), n)
	}
	sr, err := ck.TensorReader(scaleInfo.Name)
	if err != nil {
		return fmt.Errorf("read afmoe scale %s: %w", scaleInfo.Name, err)
	}
	if sr.Size() != int64(numBlocks) {
		return fmt.Errorf("afmoe scale %s: source length %d, want %d", scaleInfo.Name, sr.Size(), numBlocks)
	}

	dataSource := &afmoeReadCount{Reader: dr}
	scaleSource := &afmoeReadCount{Reader: sr}
	blocksPerChunk := max(1, len(buf)/afmoeMXFP8BlockSize)
	dataChunk := make([]byte, blocksPerChunk*afmoeMXFP8BlockSize)
	scaleChunk := make([]byte, blocksPerChunk)
	outBuf := make([]byte, 0, blocksPerChunk*afmoeMXFP8BlockSize*outElemBytes)
	var deqBlock [afmoeMXFP8BlockSize]float32
	written := 0
	wantOut := n * outElemBytes

	for scaleSource.n < int64(numBlocks) {
		remBlocks := int(int64(numBlocks) - scaleSource.n)
		curBlocks := min(blocksPerChunk, remBlocks)
		if _, err := io.ReadFull(dataSource, dataChunk[:curBlocks*afmoeMXFP8BlockSize]); err != nil {
			return fmt.Errorf("read afmoe tensor %s: %w", dataInfo.Name, err)
		}
		if _, err := io.ReadFull(scaleSource, scaleChunk[:curBlocks]); err != nil {
			return fmt.Errorf("read afmoe scale %s: %w", scaleInfo.Name, err)
		}
		outBuf = grow(outBuf, curBlocks*afmoeMXFP8BlockSize*outElemBytes)
		for b := 0; b < curBlocks; b++ {
			if derr := DequantizeAfmoeMXFP8Block(&deqBlock, dataChunk[b*afmoeMXFP8BlockSize:(b+1)*afmoeMXFP8BlockSize], scaleChunk[b]); derr != nil {
				return fmt.Errorf("afmoe tensor %s block %d: %w", dataInfo.Name, b, derr)
			}
			base := b * afmoeMXFP8BlockSize
			for i := 0; i < afmoeMXFP8BlockSize; i++ {
				switch to {
				case weightBF16:
					binary.LittleEndian.PutUint16(outBuf[(base+i)*2:], safetensors.Float32ToBFloat16(deqBlock[i]))
				case weightF32:
					binary.LittleEndian.PutUint32(outBuf[(base+i)*4:], math.Float32bits(deqBlock[i]))
				}
			}
		}
		if written+len(outBuf) > wantOut {
			return fmt.Errorf("afmoe tensor %s: excess dequantized output", dataInfo.Name)
		}
		if werr := write(dst, written, outBuf); werr != nil {
			return fmt.Errorf("upload afmoe tensor %s: %w", dataInfo.Name, werr)
		}
		written += len(outBuf)
	}
	if dataSource.n != int64(n) || scaleSource.n != int64(numBlocks) || written != wantOut {
		return fmt.Errorf("afmoe tensor %s: short mxfp8 dequant upload", dataInfo.Name)
	}
	return nil
}

// AfmoeManifestShard describes one exported .safetensors shard file in
// qualification_manifest.json.
type AfmoeManifestShard struct {
	Filename    string `json:"filename"`
	SizeBytes   int64  `json:"size_bytes"`
	DataBytes   int64  `json:"data_bytes"`
	TensorCount int    `json:"tensor_count"`
	SHA256      string `json:"sha256"`
}

// AfmoeManifestTensor records per-tensor SHA-256 checksums, quantization error
// bounds, and finiteness verification in qualification_manifest.json.
type AfmoeManifestTensor struct {
	Name           string            `json:"name"`
	Dtype          safetensors.Dtype `json:"dtype"`
	Shape          []int             `json:"shape"`
	Shard          string            `json:"shard"`
	SizeBytes      int64             `json:"size_bytes"`
	SHA256         string            `json:"sha256"`
	ScaleName      string            `json:"scale_name,omitempty"`
	ScaleDtype     safetensors.Dtype `json:"scale_dtype,omitempty"`
	ScaleShape     []int             `json:"scale_shape,omitempty"`
	ScaleSizeBytes int64             `json:"scale_size_bytes,omitempty"`
	ScaleSHA256    string            `json:"scale_sha256,omitempty"`
	MaxAbsError    float64           `json:"max_abs_error"`
	MaxRelError    float64           `json:"max_rel_error"`
	CosineSim      float64           `json:"cosine_sim"`
	SNRdB          float64           `json:"snr_db"`
	NonFiniteCount int64             `json:"non_finite_count"`
	Finite         bool              `json:"finite"`
}

// AfmoeExportManifest is the qualification_manifest.json written by
// ExportAfmoeCheckpoint.
type AfmoeExportManifest struct {
	SourceFormat     AfmoeCheckpointFormat `json:"source_format"`
	TargetFormat     AfmoeCheckpointFormat `json:"target_format"`
	MaxShardBytes    int64                 `json:"max_shard_bytes"`
	ShardCount       int                   `json:"shard_count"`
	LogicalTensors   int                   `json:"logical_tensors"`
	PhysicalTensors  int                   `json:"physical_tensors"`
	TotalParameters  int64                 `json:"total_parameters"`
	SourceTotalBytes int64                 `json:"source_total_bytes"`
	TargetTotalBytes int64                 `json:"target_total_bytes"`
	MaxAbsQuantError float64               `json:"max_abs_quant_error"`
	MaxRelQuantError float64               `json:"max_rel_quant_error"`
	MinCosineSim     float64               `json:"min_cosine_sim"`
	MinSNRdB         float64               `json:"min_snr_db"`
	NonFiniteCount   int64                 `json:"non_finite_count"`
	AllFinite        bool                  `json:"all_finite"`
	Shards           []AfmoeManifestShard  `json:"shards"`
	Tensors          []AfmoeManifestTensor `json:"tensors"`
}

// ExportAfmoeConvertedCheckpoint converts a sharded FP32 or BF16 AFMoE
// checkpoint in srcDir into a pre-converted BF16 or MXFP8 sharded safetensors
// checkpoint in dstDir using bounded host memory.
func ExportAfmoeConvertedCheckpoint(srcDir, dstDir string, targetFormat AfmoeCheckpointFormat, maxShardBytes int64) (*AfmoeExportManifest, error) {
	return ExportAfmoeCheckpoint(srcDir, dstDir, targetFormat, maxShardBytes)
}

// ExportAfmoeCheckpoint streams all tensors from srcDir through a bounded 4 MiB
// chunk buffer, converts them to targetFormat (AfmoeFormatBF16,
// AfmoeFormatMXFP8, or AfmoeFormatFP32), and writes sharded .safetensors files,
// model.safetensors.index.json, updated config.json, and
// qualification_manifest.json to dstDir.
func ExportAfmoeCheckpoint(srcDir, dstDir string, targetFormat AfmoeCheckpointFormat, maxShardBytes int64) (manifest *AfmoeExportManifest, rerr error) {
	if srcDir == "" || dstDir == "" {
		return nil, fmt.Errorf("afmoe export: source and destination directories are required")
	}
	switch targetFormat {
	case AfmoeFormatFP32, AfmoeFormatBF16, AfmoeFormatMXFP8:
	default:
		return nil, fmt.Errorf("afmoe export: unsupported target format %q", targetFormat)
	}

	cfgBytes, err := os.ReadFile(filepath.Join(srcDir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("afmoe export config: %w", err)
	}
	cfg, srcFormat, rawCfg, err := parseAfmoeExportConfig(cfgBytes)
	if err != nil {
		return nil, err
	}

	ck, err := safetensors.OpenSharded(srcDir)
	if err != nil {
		return nil, fmt.Errorf("afmoe export open source: %w", err)
	}
	defer closeInto(&rerr, ck, "close source afmoe checkpoint")

	specs := cfg.tensors()
	var sourceBytes int64
	for _, spec := range specs {
		info, sinfo, hasScale, cerr := checkAfmoeAnyTensor(ck, spec)
		if cerr != nil {
			return nil, cerr
		}
		sourceBytes, err = addInt64Checked(sourceBytes, info.Size)
		if err != nil {
			return nil, err
		}
		if hasScale {
			sourceBytes, err = addInt64Checked(sourceBytes, sinfo.Size)
			if err != nil {
				return nil, err
			}
		}
	}

	plan, err := PlanAfmoeShardLayout(specs, targetFormat, maxShardBytes)
	if err != nil {
		return nil, err
	}

	if err := os.MkdirAll(dstDir, 0o755); err != nil {
		return nil, fmt.Errorf("afmoe export mkdir %s: %w", dstDir, err)
	}

	specByName := make(map[string]afmoeTensor, len(specs))
	for _, s := range specs {
		specByName[s.Name] = s
	}

	buf := make([]byte, afmoeExportStreamChunk)
	m := &AfmoeExportManifest{
		SourceFormat:     srcFormat,
		TargetFormat:     targetFormat,
		MaxShardBytes:    plan.MaxShardBytes,
		ShardCount:       len(plan.Shards),
		LogicalTensors:   plan.LogicalTensors,
		PhysicalTensors:  plan.PhysicalTensors,
		TotalParameters:  plan.TotalParameters,
		SourceTotalBytes: sourceBytes,
		TargetTotalBytes: plan.TotalDataBytes,
		MinCosineSim:     1.0,
		MinSNRdB:         100.0,
		AllFinite:        true,
		Shards:           make([]AfmoeManifestShard, 0, len(plan.Shards)),
		Tensors:          make([]AfmoeManifestTensor, 0, len(specs)),
	}

	for _, shardPlan := range plan.Shards {
		shardPath := filepath.Join(dstDir, shardPlan.Filename)
		shardRec, tensorRecs, serr := writeExportedAfmoeShard(shardPath, shardPlan, ck, specByName, targetFormat, buf)
		if serr != nil {
			return nil, serr
		}
		m.Shards = append(m.Shards, shardRec)
		for _, tr := range tensorRecs {
			if tr.MaxAbsError > m.MaxAbsQuantError {
				m.MaxAbsQuantError = tr.MaxAbsError
			}
			if tr.MaxRelError > m.MaxRelQuantError {
				m.MaxRelQuantError = tr.MaxRelError
			}
			if tr.CosineSim < m.MinCosineSim {
				m.MinCosineSim = tr.CosineSim
			}
			if tr.SNRdB < m.MinSNRdB {
				m.MinSNRdB = tr.SNRdB
			}
			m.NonFiniteCount += tr.NonFiniteCount
			if !tr.Finite {
				m.AllFinite = false
			}
			m.Tensors = append(m.Tensors, tr)
		}
	}

	// Write model.safetensors.index.json.
	indexPayload := struct {
		Metadata struct {
			TotalSize int64  `json:"total_size"`
			Format    string `json:"format"`
		} `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}{
		WeightMap: plan.WeightMap,
	}
	indexPayload.Metadata.TotalSize = plan.TotalDataBytes
	indexPayload.Metadata.Format = string(targetFormat)
	indexBytes, err := json.MarshalIndent(indexPayload, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("afmoe export marshal index: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dstDir, safetensors.IndexFile), indexBytes, 0o644); err != nil {
		return nil, fmt.Errorf("afmoe export write index: %w", err)
	}

	// Write updated config.json.
	switch targetFormat {
	case AfmoeFormatBF16:
		rawCfg["dtype"] = "bfloat16"
		delete(rawCfg, "afmoe_checkpoint_format")
		delete(rawCfg, "quantization_config")
	case AfmoeFormatFP32:
		rawCfg["dtype"] = "float32"
		delete(rawCfg, "afmoe_checkpoint_format")
		delete(rawCfg, "quantization_config")
	case AfmoeFormatMXFP8:
		rawCfg["dtype"] = "mxfp8"
		rawCfg["afmoe_checkpoint_format"] = "mxfp8"
		rawCfg["quantization_config"] = map[string]any{
			"quant_method": "mxfp8",
			"format":       "e4m3",
			"scale_dtype":  "e8m0",
			"block_size":   afmoeMXFP8BlockSize,
		}
	}
	updatedCfgBytes, err := json.MarshalIndent(rawCfg, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("afmoe export marshal config: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dstDir, "config.json"), updatedCfgBytes, 0o644); err != nil {
		return nil, fmt.Errorf("afmoe export write config: %w", err)
	}

	// Write qualification_manifest.json.
	manifestBytes, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("afmoe export marshal manifest: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dstDir, afmoeQualificationManifestFile), manifestBytes, 0o644); err != nil {
		return nil, fmt.Errorf("afmoe export write manifest: %w", err)
	}

	return m, nil
}

func writeExportedAfmoeShard(shardPath string, shardPlan AfmoeShardFilePlan, ck checkpoint, specByName map[string]afmoeTensor, targetFormat AfmoeCheckpointFormat, buf []byte) (shardRec AfmoeManifestShard, tensorRecs []AfmoeManifestTensor, rerr error) {
	hdr, err := encodePlannedSafetensorsHeader(shardPlan.Tensors, nil)
	if err != nil {
		return AfmoeManifestShard{}, nil, err
	}
	f, err := os.OpenFile(shardPath, os.O_CREATE|os.O_TRUNC|os.O_RDWR, 0o644)
	if err != nil {
		return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export create shard %s: %w", shardPath, err)
	}
	defer func() {
		if cerr := f.Close(); cerr != nil {
			rerr = errors.Join(rerr, cerr)
		}
		if rerr != nil {
			if remErr := os.Remove(shardPath); remErr != nil && !errors.Is(remErr, os.ErrNotExist) {
				rerr = errors.Join(rerr, remErr)
			}
		}
	}()

	bw := bufio.NewWriterSize(f, afmoeExportStreamChunk)
	var hlen [8]byte
	binary.LittleEndian.PutUint64(hlen[:], uint64(len(hdr)))
	if _, err := bw.Write(hlen[:]); err != nil {
		return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export write header len: %w", err)
	}
	if _, err := bw.Write(hdr); err != nil {
		return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export write header: %w", err)
	}

	for i := 0; i < len(shardPlan.Tensors); i++ {
		entry := shardPlan.Tensors[i]
		spec, ok := specByName[entry.Name]
		if !ok {
			return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export: unexpected planned tensor %s", entry.Name)
		}
		if targetFormat == AfmoeFormatMXFP8 && len(spec.Shape) == 2 {
			if i+1 >= len(shardPlan.Tensors) || shardPlan.Tensors[i+1].Name != afmoeScaleTensorName(entry.Name) {
				return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export: missing companion scale plan for %s", entry.Name)
			}
			scaleEntry := shardPlan.Tensors[i+1]
			rec, err := exportConvert2DMXFP8Tensor(bw, ck, spec, entry, scaleEntry, buf)
			if err != nil {
				return AfmoeManifestShard{}, nil, err
			}
			tensorRecs = append(tensorRecs, rec)
			i++ // consumed companion scale entry
			continue
		}
		rec, err := exportConvertSingleTensor(bw, ck, spec, entry, buf)
		if err != nil {
			return AfmoeManifestShard{}, nil, err
		}
		tensorRecs = append(tensorRecs, rec)
	}

	if err := bw.Flush(); err != nil {
		return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export flush shard %s: %w", shardPlan.Filename, err)
	}
	shardHash, shardSize, err := hashFileStream(f, buf)
	if err != nil {
		return AfmoeManifestShard{}, nil, err
	}
	if shardSize != shardPlan.TotalBytes {
		return AfmoeManifestShard{}, nil, fmt.Errorf("afmoe export shard %s: size %d, want %d", shardPlan.Filename, shardSize, shardPlan.TotalBytes)
	}
	shardRec = AfmoeManifestShard{
		Filename:    shardPlan.Filename,
		SizeBytes:   shardSize,
		DataBytes:   shardPlan.DataBytes,
		TensorCount: len(shardPlan.Tensors),
		SHA256:      shardHash,
	}
	return shardRec, tensorRecs, nil
}

func hashFileStream(f *os.File, buf []byte) (string, int64, error) {
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return "", 0, err
	}
	h := sha256.New()
	var total int64
	for {
		n, err := f.Read(buf)
		if n > 0 {
			if _, werr := h.Write(buf[:n]); werr != nil {
				return "", 0, werr
			}
			total += int64(n)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", 0, err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), total, nil
}

type afmoeQuantStats struct {
	maxAbsErr float64
	maxRelErr float64
	dot       float64
	normOrig  float64
	normRecon float64
	errEnergy float64
}

func (s *afmoeQuantStats) observe(orig, recon float32) {
	o := float64(orig)
	r := float64(recon)
	d := math.Abs(o - r)
	if d > s.maxAbsErr {
		s.maxAbsErr = d
	}
	if ao := math.Abs(o); ao > 1e-6 {
		rel := d / ao
		if rel > s.maxRelErr {
			s.maxRelErr = rel
		}
	}
	s.dot += o * r
	s.normOrig += o * o
	s.normRecon += r * r
	s.errEnergy += d * d
}

func (s *afmoeQuantStats) finalize() (cosSim, snrDB float64) {
	if s.normOrig == 0 && s.normRecon == 0 {
		return 1.0, 100.0
	}
	denom := math.Sqrt(s.normOrig) * math.Sqrt(s.normRecon)
	if denom > 0 {
		cosSim = min(1.0, max(-1.0, s.dot/denom))
	}
	if s.errEnergy <= 0 {
		snrDB = 100.0
	} else if s.normOrig > 0 {
		snrDB = 10.0 * math.Log10(s.normOrig/s.errEnergy)
	}
	return cosSim, snrDB
}

func exportConvertSingleTensor(w io.Writer, ck checkpoint, spec afmoeTensor, entry AfmoeShardTensorPlan, buf []byte) (AfmoeManifestTensor, error) {
	info, sinfo, hasScale, err := checkAfmoeAnyTensor(ck, spec)
	if err != nil {
		return AfmoeManifestTensor{}, err
	}
	elems64, err := afmoeShapeElements64(spec.Name, spec.Shape)
	if err != nil {
		return AfmoeManifestTensor{}, err
	}
	h := sha256.New()
	var stats afmoeQuantStats
	var written int64

	if hasScale {
		if err := exportMXFP8SourceToDense(w, h, &stats, &written, ck, info, sinfo, int(elems64), entry.Dtype, buf); err != nil {
			return AfmoeManifestTensor{}, err
		}
	} else {
		r, err := ck.TensorReader(spec.Name)
		if err != nil {
			return AfmoeManifestTensor{}, err
		}
		esize := info.Dtype.Size()
		wantSrc := elems64 * int64(esize)
		if r.Size() != wantSrc {
			return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: source length %d, want %d", spec.Name, r.Size(), wantSrc)
		}
		chunk := buf[:len(buf)/esize*esize]
		outElemSize := entry.Dtype.Size()
		var outBuf []byte
		source := &afmoeReadCount{Reader: r}
		for {
			nr, rerr := io.ReadFull(source, chunk)
			if nr > 0 {
				if nr%esize != 0 {
					return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: partial element read", spec.Name)
				}
				cnt := nr / esize
				outBuf = grow(outBuf, cnt*outElemSize)
				for i := 0; i < cnt; i++ {
					orig, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype)
					if derr != nil {
						return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: %w", spec.Name, derr)
					}
					var recon float32
					switch entry.Dtype {
					case safetensors.BF16:
						u := safetensors.Float32ToBFloat16(orig)
						binary.LittleEndian.PutUint16(outBuf[i*2:], u)
						recon = safetensors.BFloat16ToFloat32(u)
					case safetensors.F32:
						binary.LittleEndian.PutUint32(outBuf[i*4:], math.Float32bits(orig))
						recon = orig
					default:
						return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: unsupported target dtype %s", spec.Name, entry.Dtype)
					}
					stats.observe(orig, recon)
				}
				if _, werr := w.Write(outBuf); werr != nil {
					return AfmoeManifestTensor{}, werr
				}
				if _, herr := h.Write(outBuf); herr != nil {
					return AfmoeManifestTensor{}, herr
				}
				written += int64(len(outBuf))
			}
			if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
				break
			}
			if rerr != nil {
				return AfmoeManifestTensor{}, rerr
			}
		}
		if source.n != wantSrc {
			return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: short source read (%d/%d)", spec.Name, source.n, wantSrc)
		}
	}

	if written != entry.SizeBytes {
		return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: wrote %d bytes, want %d", spec.Name, written, entry.SizeBytes)
	}
	cosSim, snrDB := stats.finalize()
	return AfmoeManifestTensor{
		Name:        entry.Name,
		Dtype:       entry.Dtype,
		Shape:       slices.Clone(entry.Shape),
		Shard:       entry.Shard,
		SizeBytes:   entry.SizeBytes,
		SHA256:      hex.EncodeToString(h.Sum(nil)),
		MaxAbsError: stats.maxAbsErr,
		MaxRelError: stats.maxRelErr,
		CosineSim:   cosSim,
		SNRdB:       snrDB,
		Finite:      true,
	}, nil
}

func exportMXFP8SourceToDense(w io.Writer, h hash.Hash, stats *afmoeQuantStats, written *int64, ck checkpoint, dataInfo, scaleInfo safetensors.TensorInfo, n int, to safetensors.Dtype, buf []byte) error {
	numBlocks := n / afmoeMXFP8BlockSize
	dr, err := ck.TensorReader(dataInfo.Name)
	if err != nil {
		return err
	}
	sr, err := ck.TensorReader(scaleInfo.Name)
	if err != nil {
		return err
	}
	if dr.Size() != int64(n) || sr.Size() != int64(numBlocks) {
		return fmt.Errorf("afmoe export mxfp8 tensor %s: invalid source sizes", dataInfo.Name)
	}
	blocksPerChunk := max(1, len(buf)/afmoeMXFP8BlockSize)
	dataChunk := make([]byte, blocksPerChunk*afmoeMXFP8BlockSize)
	scaleChunk := make([]byte, blocksPerChunk)
	outElemSize := to.Size()
	var outBuf []byte
	var deqBlock [afmoeMXFP8BlockSize]float32
	rem := numBlocks
	for rem > 0 {
		cur := min(blocksPerChunk, rem)
		if _, err := io.ReadFull(dr, dataChunk[:cur*afmoeMXFP8BlockSize]); err != nil {
			return err
		}
		if _, err := io.ReadFull(sr, scaleChunk[:cur]); err != nil {
			return err
		}
		outBuf = grow(outBuf, cur*afmoeMXFP8BlockSize*outElemSize)
		for b := 0; b < cur; b++ {
			if err := DequantizeAfmoeMXFP8Block(&deqBlock, dataChunk[b*afmoeMXFP8BlockSize:(b+1)*afmoeMXFP8BlockSize], scaleChunk[b]); err != nil {
				return err
			}
			base := b * afmoeMXFP8BlockSize
			for i := 0; i < afmoeMXFP8BlockSize; i++ {
				orig := deqBlock[i]
				var recon float32
				switch to {
				case safetensors.BF16:
					u := safetensors.Float32ToBFloat16(orig)
					binary.LittleEndian.PutUint16(outBuf[(base+i)*2:], u)
					recon = safetensors.BFloat16ToFloat32(u)
				case safetensors.F32:
					binary.LittleEndian.PutUint32(outBuf[(base+i)*4:], math.Float32bits(orig))
					recon = orig
				}
				stats.observe(orig, recon)
			}
		}
		if _, err := w.Write(outBuf); err != nil {
			return err
		}
		if _, err := h.Write(outBuf); err != nil {
			return err
		}
		*written += int64(len(outBuf))
		rem -= cur
	}
	return nil
}

func exportConvert2DMXFP8Tensor(w io.Writer, ck checkpoint, spec afmoeTensor, dataEntry, scaleEntry AfmoeShardTensorPlan, buf []byte) (AfmoeManifestTensor, error) {
	info, sinfo, hasScale, err := checkAfmoeAnyTensor(ck, spec)
	if err != nil {
		return AfmoeManifestTensor{}, err
	}
	elems64, err := afmoeShapeElements64(spec.Name, spec.Shape)
	if err != nil {
		return AfmoeManifestTensor{}, err
	}
	numBlocks64 := elems64 / afmoeMXFP8BlockSize
	dataHash := sha256.New()
	scaleHash := sha256.New()
	var stats afmoeQuantStats

	if hasScale {
		dr, err := ck.TensorReader(info.Name)
		if err != nil {
			return AfmoeManifestTensor{}, err
		}
		sr, err := ck.TensorReader(sinfo.Name)
		if err != nil {
			return AfmoeManifestTensor{}, err
		}
		if dr.Size() != elems64 || sr.Size() != numBlocks64 {
			return AfmoeManifestTensor{}, fmt.Errorf("afmoe export mxfp8 %s: size mismatch", spec.Name)
		}
		var dataWritten int64
		for {
			nr, rerr := io.ReadFull(dr, buf)
			if nr > 0 {
				for i := 0; i < nr; i++ {
					if (buf[i] & 0x7F) == 0x7F {
						return AfmoeManifestTensor{}, fmt.Errorf("afmoe export %s: NaN E4M3 code", spec.Name)
					}
				}
				if _, werr := w.Write(buf[:nr]); werr != nil {
					return AfmoeManifestTensor{}, werr
				}
				if _, herr := dataHash.Write(buf[:nr]); herr != nil {
					return AfmoeManifestTensor{}, herr
				}
				dataWritten += int64(nr)
			}
			if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
				break
			}
			if rerr != nil {
				return AfmoeManifestTensor{}, rerr
			}
		}
		var scaleWritten int64
		for {
			nr, rerr := io.ReadFull(sr, buf)
			if nr > 0 {
				for i := 0; i < nr; i++ {
					if buf[i] == 0xFF {
						return AfmoeManifestTensor{}, fmt.Errorf("afmoe export %s: NaN E8M0 scale", sinfo.Name)
					}
				}
				if _, werr := w.Write(buf[:nr]); werr != nil {
					return AfmoeManifestTensor{}, werr
				}
				if _, herr := scaleHash.Write(buf[:nr]); herr != nil {
					return AfmoeManifestTensor{}, herr
				}
				scaleWritten += int64(nr)
			}
			if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
				break
			}
			if rerr != nil {
				return AfmoeManifestTensor{}, rerr
			}
		}
		if dataWritten != dataEntry.SizeBytes || scaleWritten != scaleEntry.SizeBytes {
			return AfmoeManifestTensor{}, fmt.Errorf("afmoe export %s: short mxfp8 copy", spec.Name)
		}
		return AfmoeManifestTensor{
			Name:           dataEntry.Name,
			Dtype:          dataEntry.Dtype,
			Shape:          slices.Clone(dataEntry.Shape),
			Shard:          dataEntry.Shard,
			SizeBytes:      dataEntry.SizeBytes,
			SHA256:         hex.EncodeToString(dataHash.Sum(nil)),
			ScaleName:      scaleEntry.Name,
			ScaleDtype:     scaleEntry.Dtype,
			ScaleShape:     slices.Clone(scaleEntry.Shape),
			ScaleSizeBytes: scaleEntry.SizeBytes,
			ScaleSHA256:    hex.EncodeToString(scaleHash.Sum(nil)),
			CosineSim:      1.0,
			SNRdB:          100.0,
			Finite:         true,
		}, nil
	}

	esize := info.Dtype.Size()
	wantSrc := elems64 * int64(esize)
	r, err := ck.TensorReader(spec.Name)
	if err != nil {
		return AfmoeManifestTensor{}, err
	}
	if r.Size() != wantSrc {
		return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: source length %d, want %d", spec.Name, r.Size(), wantSrc)
	}

	// Pass 1 streams the tensor in 4 MiB chunks to write the contiguous F8_E4M3
	// data section while accumulating quantization statistics; if numBlocks64
	// fits within the 4 MiB chunk budget, scales are buffered in scaleBuf and
	// written immediately after without a second pass. For giant tensors (> 128M
	// elements), pass 2 streams the scales in 4 MiB chunks so host RAM never
	// exceeds 4 MiB.
	var scaleStage []byte
	singlePassScales := numBlocks64 <= int64(len(buf))
	if singlePassScales {
		scaleStage = make([]byte, 0, int(numBlocks64))
	}

	chunk := buf[:len(buf)/esize*esize]
	source := &afmoeReadCount{Reader: r}
	var block [afmoeMXFP8BlockSize]float32
	var deqBlock [afmoeMXFP8BlockSize]float32
	inBlock := 0
	var dataWritten int64
	maxBlocksPerChunk := max(1, (len(chunk)/esize)/afmoeMXFP8BlockSize+1)
	dataOut := make([]byte, 0, maxBlocksPerChunk*afmoeMXFP8BlockSize)

	for {
		nr, rerr := io.ReadFull(source, chunk)
		if nr > 0 {
			if nr%esize != 0 {
				return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: partial element read", spec.Name)
			}
			elems := nr / esize
			dataOut = dataOut[:0]
			for i := 0; i < elems; i++ {
				v, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype)
				if derr != nil {
					return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: %w", spec.Name, derr)
				}
				block[inBlock] = v
				inBlock++
				if inBlock == afmoeMXFP8BlockSize {
					var qBlock [afmoeMXFP8BlockSize]byte
					exp, qerr := QuantizeAfmoeMXFP8Block(qBlock[:], &block)
					if qerr != nil {
						return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: %w", spec.Name, qerr)
					}
					if derr := DequantizeAfmoeMXFP8Block(&deqBlock, qBlock[:], exp); derr != nil {
						return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: %w", spec.Name, derr)
					}
					for j := 0; j < afmoeMXFP8BlockSize; j++ {
						stats.observe(block[j], deqBlock[j])
					}
					dataOut = append(dataOut, qBlock[:]...)
					if singlePassScales {
						scaleStage = append(scaleStage, exp)
					}
					inBlock = 0
				}
			}
			if len(dataOut) > 0 {
				if _, werr := w.Write(dataOut); werr != nil {
					return AfmoeManifestTensor{}, werr
				}
				if _, herr := dataHash.Write(dataOut); herr != nil {
					return AfmoeManifestTensor{}, herr
				}
				dataWritten += int64(len(dataOut))
			}
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return AfmoeManifestTensor{}, rerr
		}
	}
	if inBlock != 0 || source.n != wantSrc || dataWritten != dataEntry.SizeBytes {
		return AfmoeManifestTensor{}, fmt.Errorf("afmoe export tensor %s: short mxfp8 data write (%d/%d)", spec.Name, dataWritten, dataEntry.SizeBytes)
	}

	var scaleWritten int64
	if singlePassScales {
		if _, werr := w.Write(scaleStage); werr != nil {
			return AfmoeManifestTensor{}, werr
		}
		if _, herr := scaleHash.Write(scaleStage); herr != nil {
			return AfmoeManifestTensor{}, herr
		}
		scaleWritten = int64(len(scaleStage))
	} else {
		r2, err := ck.TensorReader(spec.Name)
		if err != nil {
			return AfmoeManifestTensor{}, err
		}
		scaleOut := make([]byte, 0, maxBlocksPerChunk)
		for {
			nr, rerr := io.ReadFull(r2, chunk)
			if nr > 0 {
				elems := nr / esize
				scaleOut = scaleOut[:0]
				for i := 0; i < elems; i++ {
					v, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype)
					if derr != nil {
						return AfmoeManifestTensor{}, derr
					}
					block[inBlock] = v
					inBlock++
					if inBlock == afmoeMXFP8BlockSize {
						var qBlock [afmoeMXFP8BlockSize]byte
						exp, qerr := QuantizeAfmoeMXFP8Block(qBlock[:], &block)
						if qerr != nil {
							return AfmoeManifestTensor{}, qerr
						}
						scaleOut = append(scaleOut, exp)
						inBlock = 0
					}
				}
				if len(scaleOut) > 0 {
					if _, werr := w.Write(scaleOut); werr != nil {
						return AfmoeManifestTensor{}, werr
					}
					if _, herr := scaleHash.Write(scaleOut); herr != nil {
						return AfmoeManifestTensor{}, herr
					}
					scaleWritten += int64(len(scaleOut))
				}
			}
			if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
				break
			}
			if rerr != nil {
				return AfmoeManifestTensor{}, rerr
			}
		}
	}
	if scaleWritten != scaleEntry.SizeBytes {
		return AfmoeManifestTensor{}, fmt.Errorf("afmoe export scale %s: wrote %d bytes, want %d", scaleEntry.Name, scaleWritten, scaleEntry.SizeBytes)
	}

	cosSim, snrDB := stats.finalize()
	return AfmoeManifestTensor{
		Name:           dataEntry.Name,
		Dtype:          dataEntry.Dtype,
		Shape:          slices.Clone(dataEntry.Shape),
		Shard:          dataEntry.Shard,
		SizeBytes:      dataEntry.SizeBytes,
		SHA256:         hex.EncodeToString(dataHash.Sum(nil)),
		ScaleName:      scaleEntry.Name,
		ScaleDtype:     scaleEntry.Dtype,
		ScaleShape:     slices.Clone(scaleEntry.Shape),
		ScaleSizeBytes: scaleEntry.SizeBytes,
		ScaleSHA256:    hex.EncodeToString(scaleHash.Sum(nil)),
		MaxAbsError:    stats.maxAbsErr,
		MaxRelError:    stats.maxRelErr,
		CosineSim:      cosSim,
		SNRdB:          snrDB,
		Finite:         true,
	}, nil
}

// AfmoeQualificationReceipt summarizes the verification performed by
// QualifyAfmoeCheckpoint.
type AfmoeQualificationReceipt struct {
	Dir              string                `json:"dir"`
	Format           AfmoeCheckpointFormat `json:"format"`
	ShardCount       int                   `json:"shard_count"`
	LogicalTensors   int                   `json:"logical_tensors"`
	PhysicalTensors  int                   `json:"physical_tensors"`
	TotalParameters  int64                 `json:"total_parameters"`
	TotalBytes       int64                 `json:"total_bytes"`
	ScaleTensors     int                   `json:"scale_tensors"`
	NormBiasTensors  int                   `json:"norm_bias_tensors"`
	AllFinite        bool                  `json:"all_finite"`
	ManifestVerified bool                  `json:"manifest_verified"`
	MinCosineSim     float64               `json:"min_cosine_sim"`
	MinSNRdB         float64               `json:"min_snr_db"`
	MaxAbsQuantError float64               `json:"max_abs_quant_error"`
}

// QualifyAfmoeCheckpointDir verifies an AFMoE checkpoint directory's inventory,
// shapes, dtypes, MXFP8 scale alignment, finiteness on 1D norms/biases, and
// round-trip fidelity.
func QualifyAfmoeCheckpointDir(dir string) (*AfmoeQualificationReceipt, error) {
	return QualifyAfmoeCheckpoint(dir)
}

// QualifyAfmoeCheckpoint validates header inventory, shard sizes, tensor
// shapes, MXFP8 scale shapes (shape / 32), finiteness on all tensors, and
// spot-checks dequantized cosine similarity and SNR.
func QualifyAfmoeCheckpoint(dir string) (receipt *AfmoeQualificationReceipt, rerr error) {
	if dir == "" {
		return nil, fmt.Errorf("afmoe qualify: empty checkpoint directory")
	}
	cfgBytes, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("afmoe qualify config: %w", err)
	}
	cfg, format, _, err := parseAfmoeExportConfig(cfgBytes)
	if err != nil {
		return nil, err
	}

	ck, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, fmt.Errorf("afmoe qualify open shards: %w", err)
	}
	defer closeInto(&rerr, ck, "close qualified afmoe checkpoint")

	specs := cfg.tensors()
	shardSet := make(map[string]bool)
	for _, shardFile := range ck.Shard {
		shardSet[shardFile] = true
	}

	var totalParams, totalBytes int64
	scaleTensors := 0
	normBiasTensors := 0
	buf := make([]byte, afmoeExportStreamChunk)
	minCosSim := 1.0
	minSNR := 100.0
	maxAbsErr := 0.0
	spotChecked := false

	for _, spec := range specs {
		info, sinfo, hasScale, cerr := checkAfmoeAnyTensor(ck, spec)
		if cerr != nil {
			return nil, cerr
		}
		elems, err := afmoeShapeElements64(spec.Name, spec.Shape)
		if err != nil {
			return nil, err
		}
		totalParams, err = addInt64Checked(totalParams, elems)
		if err != nil {
			return nil, err
		}
		totalBytes, err = addInt64Checked(totalBytes, info.Size)
		if err != nil {
			return nil, err
		}

		if len(spec.Shape) == 1 {
			normBiasTensors++
			if format == AfmoeFormatFP32 && info.Dtype != safetensors.F32 {
				return nil, fmt.Errorf("afmoe qualify %s: dtype %s in fp32 checkpoint, want F32", spec.Name, info.Dtype)
			}
			if format == AfmoeFormatBF16 && info.Dtype != safetensors.BF16 {
				return nil, fmt.Errorf("afmoe qualify %s: dtype %s in bf16 checkpoint, want BF16", spec.Name, info.Dtype)
			}
			if err := verifyAfmoeTensorFiniteStream(ck, info, int(elems), buf); err != nil {
				return nil, err
			}
			continue
		}

		// 2D matrix tensor.
		switch format {
		case AfmoeFormatFP32:
			if info.Dtype != safetensors.F32 {
				return nil, fmt.Errorf("afmoe qualify %s: dtype %s in fp32 checkpoint, want F32", spec.Name, info.Dtype)
			}
			if err := verifyAfmoeTensorFiniteStream(ck, info, int(elems), buf); err != nil {
				return nil, err
			}
		case AfmoeFormatBF16:
			if info.Dtype != safetensors.BF16 {
				return nil, fmt.Errorf("afmoe qualify %s: dtype %s in bf16 checkpoint, want BF16", spec.Name, info.Dtype)
			}
			if err := verifyAfmoeTensorFiniteStream(ck, info, int(elems), buf); err != nil {
				return nil, err
			}
		case AfmoeFormatMXFP8:
			if !hasScale || info.Dtype != safetensors.F8E4M3 {
				return nil, fmt.Errorf("afmoe qualify %s: dtype %s in mxfp8 checkpoint, want F8_E4M3 with scale", spec.Name, info.Dtype)
			}
			scaleTensors++
			totalBytes, err = addInt64Checked(totalBytes, sinfo.Size)
			if err != nil {
				return nil, err
			}
			if err := verifyAfmoeMXFP8Stream(ck, info, sinfo, int(elems), int(elems/afmoeMXFP8BlockSize), buf); err != nil {
				return nil, err
			}
		}

		if !spotChecked && elems >= afmoeMXFP8BlockSize {
			cos, snr, absE, serr := spotCheckAfmoe2DTensor(ck, info, sinfo, hasScale)
			if serr != nil {
				return nil, serr
			}
			minCosSim = min(minCosSim, cos)
			minSNR = min(minSNR, snr)
			maxAbsErr = max(maxAbsErr, absE)
			spotChecked = true
		}
	}

	wantPhysical := len(specs) + scaleTensors
	if len(ck.Shard) != wantPhysical {
		return nil, fmt.Errorf("afmoe qualify: checkpoint has %d tensors in weight_map, want %d", len(ck.Shard), wantPhysical)
	}

	manifestVerified := false
	manifestPath := filepath.Join(dir, afmoeQualificationManifestFile)
	if mBytes, err := os.ReadFile(manifestPath); err == nil {
		var m AfmoeExportManifest
		if uerr := json.Unmarshal(mBytes, &m); uerr != nil {
			return nil, fmt.Errorf("afmoe qualify manifest: %w", uerr)
		}
		if m.TargetFormat != format || m.LogicalTensors != len(specs) || m.PhysicalTensors != wantPhysical || !m.AllFinite || m.NonFiniteCount != 0 {
			return nil, fmt.Errorf("afmoe qualify manifest: contract mismatch (format=%s logical=%d physical=%d finite=%v)", m.TargetFormat, m.LogicalTensors, m.PhysicalTensors, m.AllFinite)
		}
		if m.MinCosineSim < 0.95 {
			return nil, fmt.Errorf("afmoe qualify manifest: min cosine similarity %.6f below threshold 0.95", m.MinCosineSim)
		}
		minCosSim = min(minCosSim, m.MinCosineSim)
		minSNR = min(minSNR, m.MinSNRdB)
		maxAbsErr = max(maxAbsErr, m.MaxAbsQuantError)
		manifestVerified = true
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("afmoe qualify read manifest: %w", err)
	}

	return &AfmoeQualificationReceipt{
		Dir:              dir,
		Format:           format,
		ShardCount:       len(shardSet),
		LogicalTensors:   len(specs),
		PhysicalTensors:  wantPhysical,
		TotalParameters:  totalParams,
		TotalBytes:       totalBytes,
		ScaleTensors:     scaleTensors,
		NormBiasTensors:  normBiasTensors,
		AllFinite:        true,
		ManifestVerified: manifestVerified,
		MinCosineSim:     minCosSim,
		MinSNRdB:         minSNR,
		MaxAbsQuantError: maxAbsErr,
	}, nil
}

func verifyAfmoeTensorFiniteStream(ck checkpoint, info safetensors.TensorInfo, n int, buf []byte) error {
	r, err := ck.TensorReader(info.Name)
	if err != nil {
		return err
	}
	esize := info.Dtype.Size()
	want := int64(n) * int64(esize)
	if r.Size() != want {
		return fmt.Errorf("afmoe qualify %s: size %d, want %d", info.Name, r.Size(), want)
	}
	chunk := buf[:len(buf)/esize*esize]
	source := &afmoeReadCount{Reader: r}
	for {
		nr, rerr := io.ReadFull(source, chunk)
		if nr > 0 {
			if nr%esize != 0 {
				return fmt.Errorf("afmoe qualify %s: partial element read", info.Name)
			}
			cnt := nr / esize
			for i := 0; i < cnt; i++ {
				if _, derr := decodeFiniteElementF32(chunk[i*esize:(i+1)*esize], info.Dtype); derr != nil {
					return fmt.Errorf("afmoe qualify %s: %w", info.Name, derr)
				}
			}
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return rerr
		}
	}
	if source.n != want {
		return fmt.Errorf("afmoe qualify %s: short read %d/%d", info.Name, source.n, want)
	}
	return nil
}

func verifyAfmoeMXFP8Stream(ck checkpoint, dataInfo, scaleInfo safetensors.TensorInfo, n, numBlocks int, buf []byte) error {
	dr, err := ck.TensorReader(dataInfo.Name)
	if err != nil {
		return err
	}
	sr, err := ck.TensorReader(scaleInfo.Name)
	if err != nil {
		return err
	}
	if dr.Size() != int64(n) || sr.Size() != int64(numBlocks) {
		return fmt.Errorf("afmoe qualify mxfp8 %s: size mismatch", dataInfo.Name)
	}
	dataSource := &afmoeReadCount{Reader: dr}
	for {
		nr, rerr := io.ReadFull(dataSource, buf)
		if nr > 0 {
			for i := 0; i < nr; i++ {
				if (buf[i] & 0x7F) == 0x7F {
					return fmt.Errorf("afmoe qualify %s: NaN E4M3 code %#02x", dataInfo.Name, buf[i])
				}
			}
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return rerr
		}
	}
	if dataSource.n != int64(n) {
		return fmt.Errorf("afmoe qualify %s: short data read", dataInfo.Name)
	}

	scaleSource := &afmoeReadCount{Reader: sr}
	for {
		nr, rerr := io.ReadFull(scaleSource, buf)
		if nr > 0 {
			for i := 0; i < nr; i++ {
				if buf[i] == 0xFF {
					return fmt.Errorf("afmoe qualify %s: NaN E8M0 scale 0xff", scaleInfo.Name)
				}
			}
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
		if rerr != nil {
			return rerr
		}
	}
	if scaleSource.n != int64(numBlocks) {
		return fmt.Errorf("afmoe qualify %s: short scale read", scaleInfo.Name)
	}
	return nil
}

func spotCheckAfmoe2DTensor(ck checkpoint, dataInfo, scaleInfo safetensors.TensorInfo, hasScale bool) (cosSim, snrDB, maxAbsErr float64, err error) {
	var stats afmoeQuantStats
	if hasScale {
		dr, err := ck.TensorReader(dataInfo.Name)
		if err != nil {
			return 0, 0, 0, err
		}
		sr, err := ck.TensorReader(scaleInfo.Name)
		if err != nil {
			return 0, 0, 0, err
		}
		var qBlock [afmoeMXFP8BlockSize]byte
		var sByte [1]byte
		var deq [afmoeMXFP8BlockSize]float32
		var reQ [afmoeMXFP8BlockSize]byte
		var reDeq [afmoeMXFP8BlockSize]float32
		if _, err := io.ReadFull(dr, qBlock[:]); err != nil {
			return 0, 0, 0, err
		}
		if _, err := io.ReadFull(sr, sByte[:]); err != nil {
			return 0, 0, 0, err
		}
		if err := DequantizeAfmoeMXFP8Block(&deq, qBlock[:], sByte[0]); err != nil {
			return 0, 0, 0, err
		}
		reExp, err := QuantizeAfmoeMXFP8Block(reQ[:], &deq)
		if err != nil {
			return 0, 0, 0, err
		}
		if err := DequantizeAfmoeMXFP8Block(&reDeq, reQ[:], reExp); err != nil {
			return 0, 0, 0, err
		}
		for i := 0; i < afmoeMXFP8BlockSize; i++ {
			stats.observe(deq[i], reDeq[i])
		}
		cos, snr := stats.finalize()
		return cos, snr, stats.maxAbsErr, nil
	}

	r, err := ck.TensorReader(dataInfo.Name)
	if err != nil {
		return 0, 0, 0, err
	}
	esize := dataInfo.Dtype.Size()
	raw := make([]byte, afmoeMXFP8BlockSize*esize)
	if _, err := io.ReadFull(r, raw); err != nil {
		return 0, 0, 0, err
	}
	var block [afmoeMXFP8BlockSize]float32
	for i := 0; i < afmoeMXFP8BlockSize; i++ {
		v, derr := decodeFiniteElementF32(raw[i*esize:(i+1)*esize], dataInfo.Dtype)
		if derr != nil {
			return 0, 0, 0, derr
		}
		block[i] = v
		stats.observe(v, safetensors.BFloat16ToFloat32(safetensors.Float32ToBFloat16(v)))
	}
	cos, snr := stats.finalize()
	return cos, snr, stats.maxAbsErr, nil
}
