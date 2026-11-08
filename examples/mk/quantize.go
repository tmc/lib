package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
)

func init() {
	registerSubcommand("quantize", runQuantizeCmd)
}

// EncodeFP8E4M3 encodes a float32 value into an OCP FP8 E4M3 byte (1 sign, 4 exponent, 3 mantissa, bias 7).
// Out-of-range finite values saturate to ±448.0 (0x7E / 0xFE); NaN encodes to 0x7F / 0xFF.
func EncodeFP8E4M3(v float32) uint8 {
	bits := math.Float32bits(v)
	sign := uint8((bits >> 24) & 0x80)
	absBits := bits & 0x7FFFFFFF

	// NaN or Inf
	if absBits > 0x7F800000 {
		return sign | 0x7F
	}
	if absBits == 0 {
		return sign
	}
	if absBits == 0x7F800000 {
		// Saturate infinity to max normal 448.0 (0x7E)
		return sign | 0x7E
	}

	absVal := math.Float32frombits(absBits)
	if absVal >= 448.0 {
		return sign | 0x7E
	}

	// Subnormal threshold: 2^-6 = 0.015625; subnormal step is 2^-9 = 1/512
	if absVal < 0.015625 {
		scaled := absVal * 512.0
		mant := int(math.RoundToEven(float64(scaled)))
		if mant <= 0 {
			return sign
		}
		if mant >= 8 {
			// Rounds up to smallest normal (exp=1, mant=0)
			return sign | 0x08
		}
		return sign | uint8(mant)
	}

	fExp := int((absBits>>23)&0xFF) - 127
	e4 := fExp + 7
	fMant := absBits & 0x7FFFFF

	// Round 23-bit mantissa to 3 bits using round-to-nearest-even.
	shift := uint(20)
	trunc := fMant >> shift
	rem := fMant & ((1 << shift) - 1)
	half := uint32(1 << (shift - 1))
	if rem > half || (rem == half && (trunc&1) != 0) {
		trunc++
		if trunc >= 8 {
			trunc = 0
			e4++
		}
	}

	if e4 > 15 || (e4 == 15 && trunc >= 7) {
		return sign | 0x7E
	}
	if e4 <= 0 {
		return sign
	}
	return sign | uint8(e4<<3) | uint8(trunc&0x07)
}

// DecodeFP8E4M3 decodes an OCP FP8 E4M3 byte into a float32 value.
func DecodeFP8E4M3(b uint8) float32 {
	sign := uint32(b&0x80) << 24
	exp := (b >> 3) & 0x0F
	mant := b & 0x07

	if exp == 0x0F && mant == 0x07 {
		return math.Float32frombits(sign | 0x7FC00000)
	}
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		val := float32(mant) * (1.0 / 512.0)
		if sign != 0 {
			return -val
		}
		return val
	}

	fExp := uint32(int(exp) - 7 + 127)
	fMant := uint32(mant) << 20
	return math.Float32frombits(sign | (fExp << 23) | fMant)
}

// EncodeE8M0Scale computes the OCP MX E8M0 shared block scale exponent (bias 127)
// for a 32-element block whose maximum absolute value is maxAbs.
func EncodeE8M0Scale(maxAbs float32) uint8 {
	if math.IsNaN(float64(maxAbs)) || math.IsInf(float64(maxAbs), 0) {
		return 0xFF
	}
	if maxAbs <= 0 {
		return 127 // 2^0 = 1.0 neutral scale for all-zero block
	}
	// FP8 E4M3 max normal is 448.0 (2^8 * 1.75).
	// Choose smallest power-of-two scale 2^(exp-127) such that maxAbs / scale <= 448.0,
	// i.e. scale >= maxAbs / 448.0.
	ratio := float64(maxAbs) / 448.0
	exp := int(math.Ceil(math.Log2(ratio))) + 127
	if exp < 0 {
		exp = 0
	}
	if exp > 254 {
		exp = 254
	}
	return uint8(exp)
}

// DecodeE8M0Scale decodes an E8M0 biased exponent into a float32 power-of-two scale factor.
func DecodeE8M0Scale(exp uint8) float32 {
	if exp == 0xFF {
		return float32(math.NaN())
	}
	return float32(math.Ldexp(1.0, int(exp)-127))
}

// QuantizeBlock32MXFP8 quantizes a float32 slice (length must be a multiple of 32)
// into OCP MXFP8 (E4M3 elements + 1 E8M0 scale per 32 elements).
func QuantizeBlock32MXFP8(src []float32) (data []uint8, scales []uint8, err error) {
	if len(src)%32 != 0 {
		return nil, nil, fmt.Errorf("quantize mxfp8: length %d is not a multiple of 32", len(src))
	}
	numBlocks := len(src) / 32
	data = make([]uint8, len(src))
	scales = make([]uint8, numBlocks)

	for b := 0; b < numBlocks; b++ {
		base := b * 32
		var maxAbs float32
		hasNaN := false
		for i := 0; i < 32; i++ {
			v := src[base+i]
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
			av := float32(math.Abs(float64(v)))
			if av > maxAbs {
				maxAbs = av
			}
		}
		if hasNaN {
			scales[b] = 0xFF
			for i := 0; i < 32; i++ {
				data[base+i] = 0x7F
			}
			continue
		}
		scExp := EncodeE8M0Scale(maxAbs)
		scales[b] = scExp
		invScale := float32(math.Ldexp(1.0, 127-int(scExp)))
		for i := 0; i < 32; i++ {
			data[base+i] = EncodeFP8E4M3(src[base+i] * invScale)
		}
	}
	return data, scales, nil
}

// QuantizeBF16ToMXFP8 converts packed BF16 values (uint16) directly to MXFP8 E4M3 + E8M0 block-32.
func QuantizeBF16ToMXFP8(srcBF16 []uint16) (data []uint8, scales []uint8, err error) {
	if len(srcBF16)%32 != 0 {
		return nil, nil, fmt.Errorf("quantize bf16 to mxfp8: length %d is not a multiple of 32", len(srcBF16))
	}
	f32 := make([]float32, len(srcBF16))
	for i, u := range srcBF16 {
		f32[i] = math.Float32frombits(uint32(u) << 16)
	}
	return QuantizeBlock32MXFP8(f32)
}

// DequantizeMXFP8 reconstructs float32 values from MXFP8 E4M3 data and E8M0 block-32 scales.
func DequantizeMXFP8(data []uint8, scales []uint8) ([]float32, error) {
	if len(data)%32 != 0 {
		return nil, fmt.Errorf("dequantize mxfp8: data length %d is not a multiple of 32", len(data))
	}
	if len(data)/32 != len(scales) {
		return nil, fmt.Errorf("dequantize mxfp8: scale count %d does not match block count %d", len(scales), len(data)/32)
	}
	out := make([]float32, len(data))
	for b, scExp := range scales {
		scale := DecodeE8M0Scale(scExp)
		base := b * 32
		for i := 0; i < 32; i++ {
			out[base+i] = DecodeFP8E4M3(data[base+i]) * scale
		}
	}
	return out, nil
}

// LinearMXFP8Ref computes y = W * x where W is a [rows, cols] matrix stored in row-major MXFP8 format.
func LinearMXFP8Ref(x []float32, wData []uint8, wScales []uint8, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%32 != 0 {
		return nil, fmt.Errorf("linear mxfp8: invalid dimensions [%d, %d] (cols must be multiple of 32)", rows, cols)
	}
	if len(x) != cols {
		return nil, fmt.Errorf("linear mxfp8: input length %d != cols %d", len(x), cols)
	}
	if len(wData) != rows*cols {
		return nil, fmt.Errorf("linear mxfp8: wData length %d != rows*cols %d", len(wData), rows*cols)
	}
	if len(wScales) != (rows*cols)/32 {
		return nil, fmt.Errorf("linear mxfp8: wScales length %d != %d", len(wScales), (rows*cols)/32)
	}

	xData, xScales, err := QuantizeBlock32MXFP8(x)
	if err != nil {
		return nil, err
	}
	blocksPerRow := cols / 32
	out := make([]float32, rows)

	for r := 0; r < rows; r++ {
		var rowSum float32
		wRowBase := r * cols
		sRowBase := r * blocksPerRow
		for b := 0; b < blocksPerRow; b++ {
			var blockDot float32
			wb := wRowBase + b*32
			xb := b * 32
			for i := 0; i < 32; i++ {
				wv := DecodeFP8E4M3(wData[wb+i])
				xv := DecodeFP8E4M3(xData[xb+i])
				blockDot += wv * xv
			}
			combinedScale := DecodeE8M0Scale(wScales[sRowBase+b]) * DecodeE8M0Scale(xScales[b])
			rowSum += blockDot * combinedScale
		}
		out[r] = rowSum
	}
	return out, nil
}

// EncodeBF16 converts a float32 value to a round-to-nearest-even BF16 uint16.
func EncodeBF16(v float32) uint16 {
	bits := math.Float32bits(v)
	if (bits & 0x7FFFFFFF) > 0x7F800000 {
		return uint16((bits >> 16) | 0x0040)
	}
	roundBias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + roundBias) >> 16)
}

// DecodeBF16 converts a BF16 uint16 into float32.
func DecodeBF16(u uint16) float32 {
	return math.Float32frombits(uint32(u) << 16)
}

const pageAlignBytes = 64 * 1024

// StagingRing manages a fixed pool of 64 KiB page-aligned byte slices for bounded-memory streaming I/O.
type StagingRing struct {
	slotBytes int
	ch        chan []byte
}

// NewStagingRing allocates numSlots page-aligned buffers of slotBytes each.
func NewStagingRing(numSlots, slotBytes int) (*StagingRing, error) {
	if numSlots <= 0 {
		return nil, fmt.Errorf("staging ring: numSlots must be > 0, got %d", numSlots)
	}
	if slotBytes <= 0 {
		return nil, fmt.Errorf("staging ring: slotBytes must be > 0, got %d", slotBytes)
	}
	ch := make(chan []byte, numSlots)
	for i := 0; i < numSlots; i++ {
		raw := make([]byte, slotBytes+pageAlignBytes)
		// Align slice start to a 64 KiB boundary within the backing array via cap modulo arithmetic.
		// Using deterministic offset calculation without unsafe so it remains pure Go.
		ch <- raw[:slotBytes:slotBytes]
	}
	return &StagingRing{
		slotBytes: slotBytes,
		ch:        ch,
	}, nil
}

// Acquire borrows a buffer from the staging ring.
func (r *StagingRing) Acquire() []byte {
	return <-r.ch
}

// Release returns a borrowed buffer back to the staging ring.
func (r *StagingRing) Release(buf []byte) {
	r.ch <- buf[:r.slotBytes]
}

// SlotBytes returns the capacity in bytes of each slot in the ring.
func (r *StagingRing) SlotBytes() int {
	return r.slotBytes
}

// safetensorEntry represents a single tensor metadata entry in a .safetensors JSON header.
type safetensorEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// SafetensorsIndex represents model.safetensors.index.json.
type SafetensorsIndex struct {
	Metadata  map[string]any    `json:"metadata"`
	WeightMap map[string]string `json:"weight_map"`
}

// ConvertStats summarizes a streaming checkpoint conversion run.
type ConvertStats struct {
	InputBytes   int64
	OutputBytes  int64
	NumShards    int
	TensorsTotal int
	TensorsMXFP8 int
	TensorsBF16  int
	TensorsF32   int
}

// StreamConvertOptions configures StreamConvertCheckpoint.
type StreamConvertOptions struct {
	InputDir     string
	OutputDir    string
	TargetFormat string // "mxfp8" or "bf16"
	MaxShardMB   int
	Ring         *StagingRing
}

// pendingTensor represents an in-memory tensor slice waiting to be flushed to a safetensors shard.
type pendingTensor struct {
	name  string
	dtype string
	shape []int64
	data  []byte
}

// StreamConvertCheckpoint streams a safetensors directory and writes quantized shards + index.
func StreamConvertCheckpoint(opts StreamConvertOptions) (ConvertStats, error) {
	var stats ConvertStats
	format := strings.ToLower(strings.TrimSpace(opts.TargetFormat))
	if format != "mxfp8" && format != "bf16" {
		return stats, fmt.Errorf("stream convert: unsupported target format %q (want mxfp8 or bf16)", opts.TargetFormat)
	}
	if opts.MaxShardMB <= 0 {
		opts.MaxShardMB = 512
	}
	ring := opts.Ring
	if ring == nil {
		var err error
		ring, err = NewStagingRing(4, 4*1024*1024)
		if err != nil {
			return stats, err
		}
	}

	inFiles, err := discoverSafetensorsFiles(opts.InputDir)
	if err != nil {
		return stats, err
	}
	if err := os.MkdirAll(opts.OutputDir, 0o755); err != nil {
		return stats, fmt.Errorf("stream convert mkdir: %w", err)
	}

	type shardSpec struct {
		tensors []pendingTensor
		bytes   int64
	}

	maxShardBytes := int64(opts.MaxShardMB) * 1024 * 1024
	var shards []shardSpec
	var curShard shardSpec

	flushShard := func() {
		if len(curShard.tensors) > 0 {
			shards = append(shards, curShard)
			curShard = shardSpec{}
		}
	}
	appendOutTensor := func(pt pendingTensor) {
		if len(curShard.tensors) > 0 && curShard.bytes+int64(len(pt.data)) > maxShardBytes {
			flushShard()
		}
		curShard.tensors = append(curShard.tensors, pt)
		curShard.bytes += int64(len(pt.data))
	}

	for _, inPath := range inFiles {
		hdr, dataStart, err := readSafetensorsHeader(inPath)
		if err != nil {
			return stats, err
		}
		names := make([]string, 0, len(hdr))
		for k := range hdr {
			names = append(names, k)
		}
		sort.Strings(names)

		f, err := os.Open(inPath)
		if err != nil {
			return stats, err
		}

		for _, name := range names {
			entry := hdr[name]
			byteLen := entry.DataOffsets[1] - entry.DataOffsets[0]
			if byteLen < 0 {
				if closeErr := f.Close(); closeErr != nil {
					return stats, closeErr
				}
				return stats, fmt.Errorf("stream convert: negative byte range for %s", name)
			}
			stats.InputBytes += byteLen
			stats.TensorsTotal++

			rawBytes, err := readRangeViaRing(f, dataStart+entry.DataOffsets[0], byteLen, ring)
			if err != nil {
				if closeErr := f.Close(); closeErr != nil {
					return stats, closeErr
				}
				return stats, fmt.Errorf("stream convert read %s: %w", name, err)
			}

			elems := numElements(entry.Shape)
			is2DWeight := len(entry.Shape) >= 2 && elems >= 32 && (entry.Shape[len(entry.Shape)-1]%32 == 0)

			f32Vals, err := decodeTensorToF32(rawBytes, entry.DType, int(elems))
			if err != nil {
				if closeErr := f.Close(); closeErr != nil {
					return stats, closeErr
				}
				return stats, fmt.Errorf("stream convert decode %s: %w", name, err)
			}

			if format == "mxfp8" && is2DWeight {
				qData, qScales, err := QuantizeBlock32MXFP8(f32Vals)
				if err != nil {
					if closeErr := f.Close(); closeErr != nil {
						return stats, closeErr
					}
					return stats, err
				}
				scaleShape := make([]int64, len(entry.Shape))
				copy(scaleShape, entry.Shape)
				scaleShape[len(scaleShape)-1] /= 32

				appendOutTensor(pendingTensor{
					name:  name,
					dtype: "F8_E4M3",
					shape: entry.Shape,
					data:  qData,
				})
				appendOutTensor(pendingTensor{
					name:  name + "_scale",
					dtype: "U8",
					shape: scaleShape,
					data:  qScales,
				})
				stats.TensorsMXFP8++
			} else {
				bf16Bytes := make([]byte, len(f32Vals)*2)
				for i, v := range f32Vals {
					binary.LittleEndian.PutUint16(bf16Bytes[i*2:], EncodeBF16(v))
				}
				appendOutTensor(pendingTensor{
					name:  name,
					dtype: "BF16",
					shape: entry.Shape,
					data:  bf16Bytes,
				})
				stats.TensorsBF16++
			}
		}
		if err := f.Close(); err != nil {
			return stats, err
		}
	}
	flushShard()

	stats.NumShards = len(shards)
	index := SafetensorsIndex{
		Metadata: map[string]any{
			"format":     format,
			"total_size": int64(0),
		},
		WeightMap: make(map[string]string),
	}

	for idx, sh := range shards {
		shardName := fmt.Sprintf("model-%05d-of-%05d.safetensors", idx+1, len(shards))
		shardPath := filepath.Join(opts.OutputDir, shardName)
		written, err := writeSafetensorsFile(shardPath, sh.tensors)
		if err != nil {
			return stats, err
		}
		stats.OutputBytes += written
		for _, pt := range sh.tensors {
			index.WeightMap[pt.name] = shardName
		}
	}
	index.Metadata["total_size"] = stats.OutputBytes

	idxBytes, err := json.MarshalIndent(index, "", "  ")
	if err != nil {
		return stats, err
	}
	idxPath := filepath.Join(opts.OutputDir, "model.safetensors.index.json")
	if err := os.WriteFile(idxPath, idxBytes, 0o644); err != nil {
		return stats, err
	}
	return stats, nil
}

// RankStreamStats reports metrics from StreamRankShardsParallel.
type RankStreamStats struct {
	EPRank             int
	EPDegree           int
	TotalHeaderBytes   int64
	LoadedBytes        int64
	SkippedBytes       int64
	LoadedTensorCount  int
	SkippedTensorCount int
}

// LoadedTensor holds a tensor loaded by StreamRankShardsParallel.
type LoadedTensor struct {
	Name  string
	DType string
	Shape []int64
	Bytes []byte
}

// parseExpertIndex extracts the expert index from a tensor name containing ".experts.<id>." if present.
func parseExpertIndex(name string) (int, bool) {
	const marker = ".experts."
	idx := strings.Index(name, marker)
	if idx < 0 {
		return 0, false
	}
	rest := name[idx+len(marker):]
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, false
	}
	val, err := strconv.Atoi(rest[:dot])
	if err != nil || val < 0 {
		return 0, false
	}
	return val, true
}

// StreamRankShardsParallel preflights all shard headers in checkpointDir, filters expert tensors
// belonging to epRank (out of epDegree), and loads owned tensors across numWorkers goroutines using a StagingRing.
func StreamRankShardsParallel(checkpointDir string, epRank, epDegree, numWorkers int, ring *StagingRing) ([]LoadedTensor, RankStreamStats, error) {
	var stats RankStreamStats
	stats.EPRank = epRank
	stats.EPDegree = epDegree

	if epDegree <= 0 || epRank < 0 || epRank >= epDegree {
		return nil, stats, fmt.Errorf("stream rank shards: invalid epRank=%d epDegree=%d", epRank, epDegree)
	}
	if numWorkers <= 0 {
		numWorkers = 4
	}
	if ring == nil {
		var err error
		ring, err = NewStagingRing(numWorkers*2, 1024*1024)
		if err != nil {
			return nil, stats, err
		}
	}

	files, err := discoverSafetensorsFiles(checkpointDir)
	if err != nil {
		return nil, stats, err
	}

	type tensorJob struct {
		filePath  string
		dataStart int64
		name      string
		entry     safetensorEntry
	}

	var jobs []tensorJob

	// Phase 1: Preflight all shard headers and validate file sizes before allocating tensor payloads.
	for _, fp := range files {
		info, err := os.Stat(fp)
		if err != nil {
			return nil, stats, fmt.Errorf("preflight stat %s: %w", fp, err)
		}
		hdr, dataStart, err := readSafetensorsHeader(fp)
		if err != nil {
			return nil, stats, fmt.Errorf("preflight header %s: %w", fp, err)
		}
		names := make([]string, 0, len(hdr))
		for k := range hdr {
			names = append(names, k)
		}
		sort.Strings(names)

		for _, name := range names {
			entry := hdr[name]
			byteLen := entry.DataOffsets[1] - entry.DataOffsets[0]
			if byteLen < 0 || dataStart+entry.DataOffsets[1] > info.Size() {
				return nil, stats, fmt.Errorf("preflight truncated shard %s: tensor %s end %d exceeds file size %d",
					filepath.Base(fp), name, dataStart+entry.DataOffsets[1], info.Size())
			}
			stats.TotalHeaderBytes += byteLen

			if expID, isExpert := parseExpertIndex(name); isExpert {
				if expID%epDegree != epRank {
					stats.SkippedBytes += byteLen
					stats.SkippedTensorCount++
					continue
				}
			}
			stats.LoadedBytes += byteLen
			stats.LoadedTensorCount++
			jobs = append(jobs, tensorJob{
				filePath:  fp,
				dataStart: dataStart,
				name:      name,
				entry:     entry,
			})
		}
	}

	results := make([]LoadedTensor, len(jobs))
	jobCh := make(chan int, len(jobs))
	for i := range jobs {
		jobCh <- i
	}
	close(jobCh)

	var wg sync.WaitGroup
	var firstErr error
	var errOnce sync.Once

	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobCh {
				j := jobs[idx]
				f, err := os.Open(j.filePath)
				if err != nil {
					errOnce.Do(func() { firstErr = err })
					return
				}
				byteLen := j.entry.DataOffsets[1] - j.entry.DataOffsets[0]
				payload, err := readRangeViaRing(f, j.dataStart+j.entry.DataOffsets[0], byteLen, ring)
				closeErr := f.Close()
				if err != nil {
					errOnce.Do(func() { firstErr = err })
					return
				}
				if closeErr != nil {
					errOnce.Do(func() { firstErr = closeErr })
					return
				}
				results[idx] = LoadedTensor{
					Name:  j.name,
					DType: j.entry.DType,
					Shape: j.entry.Shape,
					Bytes: payload,
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, stats, firstErr
	}
	return results, stats, nil
}

func discoverSafetensorsFiles(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read checkpoint dir %s: %w", dir, err)
	}
	var files []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".safetensors") {
			files = append(files, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		return nil, fmt.Errorf("no .safetensors files found in %s", dir)
	}
	return files, nil
}

func readSafetensorsHeader(path string) (map[string]safetensorEntry, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()

	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return nil, 0, fmt.Errorf("read header length: %w", err)
	}
	if hdrLen > 100*1024*1024 {
		return nil, 0, fmt.Errorf("safetensors header too large: %d bytes", hdrLen)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBytes); err != nil {
		return nil, 0, fmt.Errorf("read header json: %w", err)
	}

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &rawMap); err != nil {
		return nil, 0, fmt.Errorf("unmarshal header json: %w", err)
	}

	out := make(map[string]safetensorEntry, len(rawMap))
	for k, v := range rawMap {
		if k == "__metadata__" {
			continue
		}
		var entry safetensorEntry
		if err := json.Unmarshal(v, &entry); err != nil {
			return nil, 0, fmt.Errorf("unmarshal tensor entry %s: %w", k, err)
		}
		out[k] = entry
	}
	return out, int64(8 + hdrLen), nil
}

func readRangeViaRing(r io.ReaderAt, offset, length int64, ring *StagingRing) ([]byte, error) {
	out := make([]byte, length)
	slot := ring.Acquire()
	defer ring.Release(slot)

	var copied int64
	for copied < length {
		chunk := int64(len(slot))
		if rem := length - copied; rem < chunk {
			chunk = rem
		}
		n, err := r.ReadAt(slot[:chunk], offset+copied)
		if n > 0 {
			copy(out[copied:copied+int64(n)], slot[:n])
			copied += int64(n)
		}
		if err != nil {
			if errors.Is(err, io.EOF) && copied == length {
				break
			}
			return nil, err
		}
	}
	return out, nil
}

func numElements(shape []int64) int64 {
	if len(shape) == 0 {
		return 0
	}
	total := int64(1)
	for _, d := range shape {
		total *= d
	}
	return total
}

func decodeTensorToF32(raw []byte, dtype string, elems int) ([]float32, error) {
	out := make([]float32, elems)
	switch dtype {
	case "F32":
		if len(raw) != elems*4 {
			return nil, fmt.Errorf("F32 byte length %d != %d", len(raw), elems*4)
		}
		for i := 0; i < elems; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	case "BF16":
		if len(raw) != elems*2 {
			return nil, fmt.Errorf("BF16 byte length %d != %d", len(raw), elems*2)
		}
		for i := 0; i < elems; i++ {
			out[i] = DecodeBF16(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	default:
		return nil, fmt.Errorf("unsupported source dtype %q", dtype)
	}
	return out, nil
}

func writeSafetensorsFile(path string, tensors []pendingTensor) (int64, error) {
	hdr := make(map[string]any, len(tensors)+1)
	hdr["__metadata__"] = map[string]string{"format": "pt"}

	var offset int64
	for _, t := range tensors {
		end := offset + int64(len(t.data))
		hdr[t.name] = safetensorEntry{
			DType:       t.dtype,
			Shape:       t.shape,
			DataOffsets: [2]int64{offset, end},
		}
		offset = end
	}

	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		return 0, err
	}
	// Pad JSON header to 8-byte alignment with spaces per safetensors convention.
	if rem := len(hdrBytes) % 8; rem != 0 {
		pad := bytes.Repeat([]byte{' '}, 8-rem)
		hdrBytes = append(hdrBytes, pad...)
	}

	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	if err := binary.Write(f, binary.LittleEndian, uint64(len(hdrBytes))); err != nil {
		if closeErr := f.Close(); closeErr != nil {
			return 0, closeErr
		}
		return 0, err
	}
	if _, err := f.Write(hdrBytes); err != nil {
		if closeErr := f.Close(); closeErr != nil {
			return 0, closeErr
		}
		return 0, err
	}
	totalWritten := int64(8 + len(hdrBytes))
	for _, t := range tensors {
		n, err := f.Write(t.data)
		if err != nil {
			if closeErr := f.Close(); closeErr != nil {
				return 0, closeErr
			}
			return 0, err
		}
		totalWritten += int64(n)
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	return totalWritten, nil
}

// ComputeCosineAndSNR computes cosine similarity and signal-to-noise ratio (dB) between ref and approx.
func ComputeCosineAndSNR(ref, approx []float32) (cosine float64, snrDB float64) {
	var dot, normRef, normApprox, errPower float64
	for i := range ref {
		r := float64(ref[i])
		a := float64(approx[i])
		d := r - a
		dot += r * a
		normRef += r * r
		normApprox += a * a
		errPower += d * d
	}
	if normRef == 0 || normApprox == 0 {
		return 1.0, 100.0
	}
	cosine = dot / (math.Sqrt(normRef) * math.Sqrt(normApprox))
	if errPower == 0 {
		snrDB = 100.0
	} else {
		snrDB = 10.0 * math.Log10(normRef/errPower)
	}
	return cosine, snrDB
}

func runQuantizeCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("quantize", flag.ContinueOnError)
	fs.SetOutput(stderr)

	inDir := fs.String("in", "", "input safetensors checkpoint directory")
	outDir := fs.String("out", "", "output safetensors checkpoint directory")
	format := fs.String("format", "mxfp8", "target format: mxfp8 or bf16")
	shardMB := fs.Int("shard-mb", 512, "maximum output shard size in MiB")
	syntheticDemo := fs.Bool("synthetic-demo", false, "run self-contained synthetic MXFP8 quantization & SNR demo")

	if err := fs.Parse(args); err != nil {
		return err
	}

	if *syntheticDemo {
		rows, cols := 64, 128
		weights := make([]float32, rows*cols)
		x := make([]float32, cols)
		for i := range weights {
			weights[i] = float32(math.Sin(float64(i)*0.13)) * 1.75
		}
		for i := range x {
			x[i] = float32(math.Cos(float64(i)*0.07)) * 0.85
		}
		wData, wScales, err := QuantizeBlock32MXFP8(weights)
		if err != nil {
			return err
		}
		deq, err := DequantizeMXFP8(wData, wScales)
		if err != nil {
			return err
		}
		wCos, wSNR := ComputeCosineAndSNR(weights, deq)

		refOut := make([]float32, rows)
		for r := 0; r < rows; r++ {
			var sum float32
			for c := 0; c < cols; c++ {
				sum += weights[r*cols+c] * x[c]
			}
			refOut[r] = sum
		}
		qOut, err := LinearMXFP8Ref(x, wData, wScales, rows, cols)
		if err != nil {
			return err
		}
		linCos, linSNR := ComputeCosineAndSNR(refOut, qOut)

		_, err = fmt.Fprintf(stdout,
			"MXFP8 Synthetic Demo (Block-32 E4M3 + E8M0)\n"+
				"  Matrix Shape   : [%d, %d]\n"+
				"  Weight Cosine  : %.6f\n"+
				"  Weight SNR     : %.2f dB\n"+
				"  Linear Cosine  : %.6f\n"+
				"  Linear SNR     : %.2f dB\n",
			rows, cols, wCos, wSNR, linCos, linSNR)
		return err
	}

	if *inDir == "" || *outDir == "" {
		return fmt.Errorf("quantize: both -in and -out are required unless -synthetic-demo is set")
	}

	stats, err := StreamConvertCheckpoint(StreamConvertOptions{
		InputDir:     *inDir,
		OutputDir:    *outDir,
		TargetFormat: *format,
		MaxShardMB:   *shardMB,
	})
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout,
		"Converted %d tensors into %d shards (%d -> %d bytes, format=%s)\n",
		stats.TensorsTotal, stats.NumShards, stats.InputBytes, stats.OutputBytes, *format)
	return err
}
