// Command qwen27b-verify audits real HuggingFace block-scaled FP8 and NVFP4
// checkpoints (such as Qwen/Qwen3.8-27B-FP8 and RadixArk/Qwen3.8-27B-NVFP4),
// dequantizes a selected weight layer in pure Go (no cgo), evaluates a
// deterministic linear projection y = W @ x (in both float32 and BF16), and
// emits a JSON receipt for exact parity comparison against PyTorch.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type stEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type stLocated struct {
	Shard      string
	DataOffset int64
	Entry      stEntry
}

type verifyReceipt struct {
	Dir                  string    `json:"dir"`
	Layer                string    `json:"layer"`
	Format               string    `json:"format"`
	Rows                 int       `json:"rows"`
	Cols                 int       `json:"cols"`
	WeightDType          string    `json:"weight_dtype"`
	ScaleName            string    `json:"scale_name"`
	ScaleDType           string    `json:"scale_dtype"`
	ScaleShape           []int     `json:"scale_shape"`
	BlockRows            int       `json:"block_rows,omitempty"`
	BlockCols            int       `json:"block_cols,omitempty"`
	GroupSize            int       `json:"group_size,omitempty"`
	Scale2               float32   `json:"scale_2"`
	QuantizedTensors     int       `json:"quantized_tensors"`
	UnquantizedTensors   int       `json:"unquantized_tensors"`
	TotalStoredBytes     int64     `json:"total_stored_bytes"`
	EquivalentBF16Bytes  int64     `json:"equivalent_bf16_bytes"`
	OnDiskCompressionX   float64   `json:"on_disk_compression_vs_bf16_x"`
	ProjRowsEvaluated    int       `json:"proj_rows_evaluated"`
	YFirst16F32          []float64 `json:"y_first16_f32"`
	YFirst16BF16         []float64 `json:"y_first16_bf16"`
	YL2F32               float64   `json:"y_l2_f32"`
	YL2BF16              float64   `json:"y_l2_bf16"`
	MaxF32VsBF16AbsDiff  float64   `json:"max_f32_vs_bf16_abs_diff"`
}

var fp4LUT = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

func decodeFP8E4M3(b byte) float32 {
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

func f32ToBF16(v float32) uint16 {
	bits := math.Float32bits(v)
	if (bits & 0x7FFFFFFF) > 0x7F800000 {
		return uint16((bits >> 16) | 0x0040)
	}
	roundBit := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + roundBit) >> 16)
}

func bf16ToF32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}

func f16ToF32(h uint16) float32 {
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

func decodeFloat(dtype string, raw []byte) ([]float32, error) {
	switch dtype {
	case "F32":
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out, nil
	case "BF16":
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = bf16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out, nil
	case "F16":
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = f16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported float dtype %q", dtype)
	}
}

func ceilDiv(a, b int) int { return (a + b - 1) / b }

func readSTHeader(path string) (map[string]stEntry, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	var hlen uint64
	if err := binary.Read(f, binary.LittleEndian, &hlen); err != nil {
		return nil, 0, err
	}
	hb := make([]byte, hlen)
	if _, err := io.ReadFull(f, hb); err != nil {
		return nil, 0, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hb, &raw); err != nil {
		return nil, 0, err
	}
	out := make(map[string]stEntry, len(raw))
	for k, v := range raw {
		if k == "__metadata__" {
			continue
		}
		var e stEntry
		if err := json.Unmarshal(v, &e); err != nil {
			return nil, 0, err
		}
		out[k] = e
	}
	return out, 8 + int64(hlen), nil
}

func readSTIndex(dir string) (map[string]stLocated, error) {
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	var shards []string
	if b, err := os.ReadFile(idxPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(b, &idx); err != nil {
			return nil, err
		}
		seen := map[string]bool{}
		for _, s := range idx.WeightMap {
			if !seen[s] {
				seen[s] = true
				shards = append(shards, s)
			}
		}
		sort.Strings(shards)
	} else {
		shards = []string{"model.safetensors"}
	}
	out := map[string]stLocated{}
	for _, s := range shards {
		ents, off, err := readSTHeader(filepath.Join(dir, s))
		if err != nil {
			return nil, err
		}
		for k, e := range ents {
			out[k] = stLocated{Shard: s, DataOffset: off, Entry: e}
		}
	}
	return out, nil
}

func readPayload(dir string, loc stLocated) ([]byte, error) {
	n := loc.Entry.DataOffsets[1] - loc.Entry.DataOffsets[0]
	f, err := os.Open(filepath.Join(dir, loc.Shard))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	buf := make([]byte, n)
	_, err = f.ReadAt(buf, loc.DataOffset+loc.Entry.DataOffsets[0])
	return buf, err
}

func main() {
	dir := flag.String("dir", "", "HuggingFace safetensors checkpoint directory")
	layer := flag.String("layer", "", "Quantized weight tensor name to dequantize and verify")
	maxRows := flag.Int("max-rows", 256, "Number of output rows to evaluate in y = W @ x (0 = all)")
	outPath := flag.String("out", "", "Optional output JSON path")
	flag.Parse()

	if *dir == "" || *layer == "" {
		fmt.Fprintln(os.Stderr, "usage: qwen27b-verify -dir <checkpoint_dir> -layer <weight_name> [-max-rows 256] [-out receipt.json]")
		os.Exit(2)
	}

	tensors, err := readSTIndex(*dir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "index error: %v\n", err)
		os.Exit(1)
	}

	// Compute checkpoint-wide on-disk safetensors compression vs equivalent BF16.
	var qCount, uCount int
	var storedBytes, equivBF16 int64
	consumed := map[string]bool{}
	for k, loc := range tensors {
		if !strings.HasSuffix(k, ".weight") {
			continue
		}
		prefix := strings.TrimSuffix(k, ".weight")
		sInv, hasSInv := tensors[prefix+".weight_scale_inv"]
		s, hasS := tensors[prefix+".weight_scale"]
		s2, hasS2 := tensors[prefix+".weight_scale_2"]
		inS, hasInS := tensors[prefix+".input_scale"]
		wb := loc.Entry.DataOffsets[1] - loc.Entry.DataOffsets[0]
		switch {
		case loc.Entry.DType == "F8_E4M3" && (hasSInv || hasS):
			qCount++
			consumed[k] = true
			storedBytes += wb
			if hasSInv {
				consumed[prefix+".weight_scale_inv"] = true
				storedBytes += sInv.Entry.DataOffsets[1] - sInv.Entry.DataOffsets[0]
			} else {
				consumed[prefix+".weight_scale"] = true
				storedBytes += s.Entry.DataOffsets[1] - s.Entry.DataOffsets[0]
			}
			if hasInS {
				consumed[prefix+".input_scale"] = true
				storedBytes += inS.Entry.DataOffsets[1] - inS.Entry.DataOffsets[0]
			}
			equivBF16 += int64(loc.Entry.Shape[0]) * int64(loc.Entry.Shape[1]) * 2
		case loc.Entry.DType == "U8" && hasS && s.Entry.DType == "F8_E4M3":
			qCount++
			consumed[k] = true
			consumed[prefix+".weight_scale"] = true
			storedBytes += wb + (s.Entry.DataOffsets[1] - s.Entry.DataOffsets[0])
			if hasS2 {
				consumed[prefix+".weight_scale_2"] = true
				storedBytes += s2.Entry.DataOffsets[1] - s2.Entry.DataOffsets[0]
			}
			if hasInS {
				consumed[prefix+".input_scale"] = true
				storedBytes += inS.Entry.DataOffsets[1] - inS.Entry.DataOffsets[0]
			}
			equivBF16 += int64(loc.Entry.Shape[0]) * int64(loc.Entry.Shape[1]*2) * 2
		}
	}
	for k, loc := range tensors {
		if consumed[k] {
			continue
		}
		uCount++
		nb := loc.Entry.DataOffsets[1] - loc.Entry.DataOffsets[0]
		storedBytes += nb
		equivBF16 += nb
	}

	wt, ok := tensors[*layer]
	if !ok {
		fmt.Fprintf(os.Stderr, "layer %q not found\n", *layer)
		os.Exit(1)
	}
	wRaw, err := readPayload(*dir, wt)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read weight: %v\n", err)
		os.Exit(1)
	}

	prefix := strings.TrimSuffix(*layer, ".weight")
	rows := wt.Entry.Shape[0]
	var cols int
	rec := verifyReceipt{
		Dir:                 *dir,
		Layer:               *layer,
		Rows:                rows,
		WeightDType:         wt.Entry.DType,
		Scale2:              1.0,
		QuantizedTensors:    qCount,
		UnquantizedTensors:  uCount,
		TotalStoredBytes:    storedBytes,
		EquivalentBF16Bytes: equivBF16,
		OnDiskCompressionX:  float64(equivBF16) / float64(storedBytes),
	}

	evalRows := rows
	if *maxRows > 0 && *maxRows < evalRows {
		evalRows = *maxRows
	}
	rec.ProjRowsEvaluated = evalRows

	var deqF32 []float32
	if sInv, ok := tensors[prefix+".weight_scale_inv"]; ok && wt.Entry.DType == "F8_E4M3" {
		cols = wt.Entry.Shape[1]
		rec.Format = "fp8_block"
		rec.Cols = cols
		rec.ScaleName = prefix + ".weight_scale_inv"
		rec.ScaleDType = sInv.Entry.DType
		rec.ScaleShape = sInv.Entry.Shape
		rec.BlockRows = ceilDiv(rows, sInv.Entry.Shape[0])
		rec.BlockCols = ceilDiv(cols, sInv.Entry.Shape[1])
		sRaw, err := readPayload(*dir, sInv)
		if err != nil {
			fmt.Fprintf(os.Stderr, "read scale_inv: %v\n", err)
			os.Exit(1)
		}
		scales, err := decodeFloat(sInv.Entry.DType, sRaw)
		if err != nil {
			fmt.Fprintf(os.Stderr, "decode scale_inv: %v\n", err)
			os.Exit(1)
		}
		scaleCols := sInv.Entry.Shape[1]
		deqF32 = make([]float32, evalRows*cols)
		for r := 0; r < evalRows; r++ {
			sr := r / rec.BlockRows
			for c := 0; c < cols; c++ {
				deqF32[r*cols+c] = decodeFP8E4M3(wRaw[r*cols+c]) * scales[sr*scaleCols+(c/rec.BlockCols)]
			}
		}
	} else if s, ok := tensors[prefix+".weight_scale"]; ok && wt.Entry.DType == "U8" && s.Entry.DType == "F8_E4M3" {
		packedCols := wt.Entry.Shape[1]
		cols = packedCols * 2
		rec.Format = "nvfp4"
		rec.Cols = cols
		rec.ScaleName = prefix + ".weight_scale"
		rec.ScaleDType = s.Entry.DType
		rec.ScaleShape = s.Entry.Shape
		rec.GroupSize = ceilDiv(cols, s.Entry.Shape[1])
		sRaw, err := readPayload(*dir, s)
		if err != nil {
			fmt.Fprintf(os.Stderr, "read weight_scale: %v\n", err)
			os.Exit(1)
		}
		if s2, ok := tensors[prefix+".weight_scale_2"]; ok {
			s2Raw, err := readPayload(*dir, s2)
			if err == nil {
				if vals, err := decodeFloat(s2.Entry.DType, s2Raw); err == nil && len(vals) == 1 {
					rec.Scale2 = vals[0]
				}
			}
		}
		scaleCols := s.Entry.Shape[1]
		deqF32 = make([]float32, evalRows*cols)
		for r := 0; r < evalRows; r++ {
			for j := 0; j < packedCols; j++ {
				b := wRaw[r*packedCols+j]
				c0 := 2 * j
				c1 := c0 + 1
				s0 := decodeFP8E4M3(sRaw[r*scaleCols+c0/rec.GroupSize]) * rec.Scale2
				s1 := decodeFP8E4M3(sRaw[r*scaleCols+c1/rec.GroupSize]) * rec.Scale2
				deqF32[r*cols+c0] = fp4LUT[b&0x0F] * s0
				deqF32[r*cols+c1] = fp4LUT[(b>>4)&0x0F] * s1
			}
		}
	} else {
		fmt.Fprintf(os.Stderr, "unsupported layer format for %s (dtype=%s)\n", *layer, wt.Entry.DType)
		os.Exit(1)
	}

	// Deterministic input vector x[c] = float32(sin(0.013 * (c+1)) * 0.1).
	x := make([]float32, cols)
	for c := 0; c < cols; c++ {
		x[c] = float32(math.Sin(0.013*float64(c+1)) * 0.1)
	}

	yF32 := make([]float64, evalRows)
	yBF16 := make([]float64, evalRows)
	var l2F32, l2BF16, maxDiff float64
	for r := 0; r < evalRows; r++ {
		var accF32, accBF16 float64
		rowOff := r * cols
		for c := 0; c < cols; c++ {
			w := deqF32[rowOff+c]
			wb := bf16ToF32(f32ToBF16(w))
			xc := float64(x[c])
			accF32 += float64(w) * xc
			accBF16 += float64(wb) * xc
		}
		yF32[r] = accF32
		yBF16[r] = accBF16
		l2F32 += accF32 * accF32
		l2BF16 += accBF16 * accBF16
		if d := math.Abs(accF32 - accBF16); d > maxDiff {
			maxDiff = d
		}
	}
	rec.YL2F32 = math.Sqrt(l2F32)
	rec.YL2BF16 = math.Sqrt(l2BF16)
	rec.MaxF32VsBF16AbsDiff = maxDiff
	nShow := 16
	if evalRows < nShow {
		nShow = evalRows
	}
	rec.YFirst16F32 = yF32[:nShow]
	rec.YFirst16BF16 = yBF16[:nShow]

	outBytes, _ := json.MarshalIndent(rec, "", "  ")
	if *outPath != "" {
		if err := os.WriteFile(*outPath, outBytes, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "write %s: %v\n", *outPath, err)
			os.Exit(1)
		}
	}
	fmt.Println(string(outBytes))
}
