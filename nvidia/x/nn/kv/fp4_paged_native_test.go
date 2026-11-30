//go:build linux && native

package kv

import (
	"bytes"
	"context"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

func pagedFP4Device(t testing.TB) *cuda.Device {
	t.Helper()
	owner, err := lock.Inherited(os.Getenv)
	if err != nil || os.Getenv("GPU_LOCK_DISABLED") != "" || os.Getenv("CUDATEST_NO_LOCK") != "" {
		t.Fatalf("paged FP4 native test requires inherited GPU lock: %v", err)
	}
	t.Cleanup(func() {
		after, err := lock.Inherited(os.Getenv)
		if err != nil || owner.PID != after.PID || owner.Host != after.Host || owner.Epoch != after.Epoch || !owner.At.Equal(after.At) {
			t.Errorf("paged FP4 GPU lock changed: %v", err)
		}
	})
	dev, _ := cudatest.RequireOwned(t.Context(), t)
	major, minor, err := dev.ComputeCapability()
	if err != nil || major != 12 || minor != 1 {
		t.Fatalf("need sm_121a device, got %d.%d: %v", major, minor, err)
	}
	return dev
}

func fp4Check(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func fp4Buffer[T any](t testing.TB, dev *cuda.Device, size int) cuda.Slice[T] {
	t.Helper()
	s, err := cuda.Alloc[T](dev, size)
	t.Cleanup(func() { fp4Check(t, s.Close()) })
	fp4Check(t, err)
	return s
}

func fp4Stream(t testing.TB, dev *cuda.Device) *cuda.Stream {
	t.Helper()
	s, err := dev.NewStream()
	fp4Check(t, err)
	t.Cleanup(func() { fp4Check(t, s.Close()) })
	return s
}

func fp4Kernels(t testing.TB, dev *cuda.Device, l FP4PagedLayout) *FP4PagedKernels {
	t.Helper()
	k, err := NewFP4PagedKernels(dev, l)
	t.Cleanup(func() { fp4Check(t, k.Close()) })
	fp4Check(t, err)
	return k
}

func fp4Quantize(t testing.TB, format kvquant.Format, x []float32) kvquant.Block {
	t.Helper()
	quantize := kvquant.QuantizeNVFP4
	if format == kvquant.MXFP4 {
		quantize = kvquant.QuantizeMXFP4
	}
	block, err := quantize(x)
	fp4Check(t, err)
	return block
}

func TestPagedFP4Native(t *testing.T) {
	dev := pagedFP4Device(t)
	for _, format := range []kvquant.Format{kvquant.NVFP4, kvquant.MXFP4} {
		t.Run(format.String(), func(t *testing.T) {
			const pageSize, count = 32, 3
			const rows, dim, tokens = pageSize * count, fp4HeadDim, 65
			l := FP4PagedLayout{Format: format, PageSize: pageSize, PageCount: count}
			k := fp4Kernels(t, dev, l)
			s := fp4Stream(t, dev)
			packedSize, scaleSize, err := l.Bytes()
			fp4Check(t, err)
			packedAlloc := fp4Buffer[byte](t, dev, packedSize+1)
			packed := packedAlloc.Slice(0, packedSize)
			scales := fp4Buffer[byte](t, dev, scaleSize)
			src := make([]float32, rows*dim*2)
			for i := range src {
				// Include zero and underflowing scale blocks, signs and ties.
				n := float32((i*131+i/16*17)%97-48) / 16
				switch i / format.BlockSize() % 11 {
				case 0:
					n = math.Float32frombits(0x80000000)
				case 1:
					n *= 1e-5
				}
				src[i] = n
			}
			writeMap := make([]int32, rows)
			for i := range writeMap {
				writeMap[i] = int32(rows - 1 - i)
			}
			dst := fp4Buffer[int32](t, dev, len(writeMap))
			srcGPU := fp4Buffer[float32](t, dev, len(src))
			fp4Check(t, dst.CopyFromHost(writeMap))
			fp4Check(t, srcGPU.CopyFromHost(src))
			if err := k.Append(s, packedAlloc.Slice(1, packedSize+1), scales, dst, srcGPU); err == nil {
				t.Fatal("misaligned packed cache accepted")
			}
			fp4Check(t, k.Append(s, packed, scales, dst, srcGPU))
			fp4Check(t, s.Synchronize(t.Context()))
			actualPacked := make([]byte, packedSize)
			actualScales := make([]byte, scaleSize)
			fp4Check(t, packed.CopyToHost(actualPacked))
			fp4Check(t, scales.CopyToHost(actualScales))
			ref := make([][]float32, rows)
			for i, row := range writeMap {
				block := fp4Quantize(t, format, src[i*dim*2:(i+1)*dim*2])
				p := int(row) * dim
				b := int(row) * (2 * dim / format.BlockSize())
				if !bytes.Equal(actualPacked[p:p+len(block.Packed)], block.Packed) {
					t.Fatalf("packed bytes differ at row %d", row)
				}
				if !bytes.Equal(actualScales[b:b+len(block.Scales)], block.Scales) {
					t.Fatalf("scale bytes differ at row %d", row)
				}
				ref[row], err = block.Dequantize()
				fp4Check(t, err)
			}
			const queries = 2
			query := make([]float32, queries*dim)
			for i := range query {
				query[i] = float32((i+i/dim*3)%19-9) / 7
			}
			queryGPU := fp4Buffer[float32](t, dev, len(query))
			outputGPU := fp4Buffer[float32](t, dev, len(query))
			fp4Check(t, queryGPU.CopyFromHost(query))
			for _, length := range []int{1, tokens} {
				pagesPerQuery := (length + pageSize - 1) / pageSize
				pageIDs := append([]int32{2, 0, 1}[:pagesPerQuery:pagesPerQuery], []int32{0, 1, 2}[:pagesPerQuery]...)
				pagesGPU := fp4Buffer[int32](t, dev, len(pageIDs))
				fp4Check(t, pagesGPU.CopyFromHost(pageIDs))
				scratchSize, err := FP4DecodeScratch(queries, pagesPerQuery)
				fp4Check(t, err)
				launch := func() error { return k.Decode(s, packed, scales, pagesGPU, queryGPU, outputGPU, length) }
				if scratchSize > 0 {
					scratch := fp4Buffer[float32](t, dev, scratchSize)
					launch = func() error {
						return k.DecodeSplit(s, packed, scales, pagesGPU, queryGPU, outputGPU, scratch, length, pagesPerQuery)
					}
				}
				fp4Check(t, launch())
				fp4Check(t, s.Synchronize(t.Context()))
				output := make([]float32, len(query))
				fp4Check(t, outputGPU.CopyToHost(output))
				var maxError float64
				for q := range queries {
					var keys, values []float32
					for token := range length {
						p := int(pageIDs[q*pagesPerQuery+token/pageSize])
						row := p*pageSize + token%pageSize
						keys = append(keys, ref[row][:dim]...)
						values = append(values, ref[row][dim:]...)
					}
					want, err := kvquant.AttentionFP64(query[q*dim:(q+1)*dim], keys, values, length, dim)
					fp4Check(t, err)
					for i, v := range want {
						got := output[q*dim+i]
						diff := math.Abs(v - float64(got))
						if math.IsNaN(diff) || diff > 1.2e-7 {
							t.Fatalf("length %d query %d output[%d] = %g, want %g, abs error %g", length, q, i, got, v, diff)
						}
						maxError = max(maxError, diff)
					}
				}
				t.Logf("tokens=%d queries=%d max_abs_error=%g", length, queries, maxError)
				if length == tokens {
					pageIDs[1] = -1
					fp4Check(t, pagesGPU.CopyFromHost(pageIDs))
					fp4Check(t, launch())
					fp4Check(t, s.Synchronize(t.Context()))
					corrupt := make([]float32, len(query))
					fp4Check(t, outputGPU.CopyToHost(corrupt))
					for _, f := range corrupt[:dim] {
						if !math.IsNaN(float64(f)) {
							t.Fatalf("invalid physical page did not produce NaNs: %v", corrupt[:8])
						}
					}
					if !slices.Equal(output[dim:], corrupt[dim:]) {
						t.Fatal("invalid page in one query affected another query")
					}
				}
			}
			t.Logf("byte-identical packed=%d scales=%d rows=%d", packedSize, scaleSize, rows)
		})
	}
}

const pagedBF16Baseline = `
extern "C" __global__ void DecodePagedBF16(
    const float* q, const void* data, const unsigned char* unused, const int* pages,
    float* out, int tokens, int pageSize, int pagesPerQuery, int pageCount
) {
    decodePaged<0>(q, data, unused, pages, out, tokens, pageSize, pagesPerQuery, pageCount);
}
`

func TestPagedFP4NativeABBA(t *testing.T) {
	dev := pagedFP4Device(t)
	compiled, err := nvrtc.Compile(fp4PagedSource+pagedBF16Baseline, nvrtc.WithName("fp4_paged_benchmark.cu"), nvrtc.WithPhysicalArchTarget("sm_121a"))
	fp4Check(t, err)
	module, err := compiled.LoadModule(dev)
	fp4Check(t, err)
	t.Cleanup(func() { fp4Check(t, module.Close()) })
	bf16Kernel, err := module.Function("DecodePagedBF16")
	fp4Check(t, err)

	for _, c := range []int{1, 8, 16} {
		for _, format := range []kvquant.Format{kvquant.NVFP4, kvquant.MXFP4} {
			name := format.String() + "/C=" + strconv.Itoa(c)
			t.Run(name, func(t *testing.T) { measureFP4ABBA(t, dev, bf16Kernel, format, c) })
		}
	}
}

func measureFP4ABBA(t *testing.T, dev *cuda.Device, bf16Kernel *cuda.Kernel, format kvquant.Format, c int) {
	const tokens, pageSize, heads, dim = 8192, 64, 8, fp4HeadDim
	const pagesPerQuery = tokens / pageSize
	queries := c * heads
	l := FP4PagedLayout{Format: format, PageSize: pageSize, PageCount: queries * pagesPerQuery}
	k := fp4Kernels(t, dev, l)
	s := fp4Stream(t, dev)
	packedSize, scaleSize, err := l.Bytes()
	fp4Check(t, err)
	rows := l.PageCount * pageSize
	bf16 := fp4Buffer[uint16](t, dev, rows*dim*2)
	packed := fp4Buffer[byte](t, dev, packedSize)
	scales := fp4Buffer[byte](t, dev, scaleSize)
	pages := fp4Buffer[int32](t, dev, l.PageCount)
	q := fp4Buffer[float32](t, dev, queries*dim)
	out := fp4Buffer[float32](t, dev, q.Len())

	// All formats store the same fixed source rows. The append path is
	// measured by parity separately, and is outside the timed decode region.
	cacheRows, cacheScales := make([]byte, packedSize), make([]byte, scaleSize)
	bf16Rows := make([]uint16, bf16.Len())
	var inputs [17][dim * 2]float32
	var plain [17][dim * 2]uint16
	var compressed [17]kvquant.Block
	for i := range inputs {
		for j := range inputs[i] {
			f := float32((i*29+j*11)%127-63) / 64
			inputs[i][j] = f // exactly representable in BF16
			plain[i][j] = uint16(math.Float32bits(f) >> 16)
		}
		compressed[i] = fp4Quantize(t, format, inputs[i][:])
	}
	for r := range rows {
		i := r % len(inputs)
		copy(bf16Rows[r*dim*2:], plain[i][:])
		copy(cacheRows[r*dim:], compressed[i].Packed)
		copy(cacheScales[r*len(compressed[i].Scales):], compressed[i].Scales)
	}
	fp4Check(t, bf16.CopyFromHost(bf16Rows))
	fp4Check(t, packed.CopyFromHost(cacheRows))
	fp4Check(t, scales.CopyFromHost(cacheScales))
	pageIDs := make([]int32, pages.Len())
	for i := range pageIDs {
		pageIDs[i] = int32(len(pageIDs) - 1 - i)
	}
	fp4Check(t, pages.CopyFromHost(pageIDs))
	query := make([]float32, q.Len())
	for i := range query {
		query[i] = float32(i%13-6) / 8
	}
	fp4Check(t, q.CopyFromHost(query))

	baseline := func() error {
		return bf16Kernel.Grid(uint32(queries), 1, 1).Block(128, 1, 1).On(s).
			Launch(q, bf16, scales, pages, out, int32(tokens), int32(pageSize), int32(pagesPerQuery), int32(l.PageCount))
	}
	fused := func() error { return k.Decode(s, packed, scales, pages, q, out, tokens) }
	scratchBytes := 0
	if c > 1 {
		const parts = 8
		workspace, err := FP4DecodeScratch(queries, parts)
		fp4Check(t, err)
		scratch := fp4Buffer[float32](t, dev, workspace)
		scratchBytes = workspace * 4
		fused = func() error {
			return k.DecodeSplit(s, packed, scales, pages, q, out, scratch, tokens, parts)
		}
	}
	for range 3 {
		fp4Check(t, baseline())
		fp4Check(t, fused())
	}
	fp4Check(t, s.Synchronize(t.Context()))
	// Check the actual timed algorithm for one full-length query.
	keys, values := make([]float32, 0, tokens*dim), make([]float32, 0, tokens*dim)
	var decoded [len(compressed)][]float32
	for i, block := range compressed {
		decoded[i], err = block.Dequantize()
		fp4Check(t, err)
	}
	for i := range tokens {
		row := int(pageIDs[i/pageSize])*pageSize + i%pageSize
		data := decoded[row%len(decoded)]
		keys, values = append(keys, data[:dim]...), append(values, data[dim:]...)
	}
	want, err := kvquant.AttentionFP64(query[:dim], keys, values, tokens, dim)
	fp4Check(t, err)
	got := make([]float32, dim)
	fp4Check(t, out.Slice(0, dim).CopyToHost(got))
	maxError := 0.0
	for i, v := range want {
		diff := math.Abs(v - float64(got[i]))
		if math.IsNaN(diff) || diff > 1.2e-7 {
			t.Fatalf("long-context column %d: got %g want %g, abs error %g", i, got[i], v, diff)
		}
		maxError = max(maxError, diff)
	}
	t.Logf("long_context_max_abs_error=%g", maxError)
	baselineTimes, fusedTimes := make([]time.Duration, 0, 12), make([]time.Duration, 0, 12)
	for cycle := range 6 {
		a1 := fp4Measure(t, dev, s, baseline)
		b1 := fp4Measure(t, dev, s, fused)
		b2 := fp4Measure(t, dev, s, fused)
		a2 := fp4Measure(t, dev, s, baseline)
		baselineTimes = append(baselineTimes, a1, a2)
		fusedTimes = append(fusedTimes, b1, b2)
		t.Logf("cycle=%d ABBA=[%v,%v,%v,%v]", cycle, a1, b1, b2, a2)
	}
	slices.Sort(baselineTimes)
	slices.Sort(fusedTimes)
	median := func(x []time.Duration) time.Duration { return (x[len(x)/2-1] + x[len(x)/2]) / 2 }
	bf16Bytes := bf16.Len()*2 + pages.Len()*4
	fp4Bytes := packed.Len() + scales.Len() + pages.Len()*4
	t.Logf("C=%d context=%d heads=%d format=%s bf16_median=%v fp4_median=%v bf16_cache_bytes=%d fp4_cache_bytes=%d fp4_scratch_bytes=%d",
		c, tokens, heads, format, median(baselineTimes), median(fusedTimes), bf16Bytes, fp4Bytes, scratchBytes)
}

func fp4Measure(t *testing.T, dev *cuda.Device, stream *cuda.Stream, launch func() error) time.Duration {
	t.Helper()
	start, err := dev.NewEvent()
	fp4Check(t, err)
	defer func() { fp4Check(t, start.Close()) }()
	end, err := dev.NewEvent()
	fp4Check(t, err)
	defer func() { fp4Check(t, end.Close()) }()
	const iterations = 16
	fp4Check(t, start.Record(stream))
	for range iterations {
		fp4Check(t, launch())
	}
	fp4Check(t, end.Record(stream))
	fp4Check(t, end.Synchronize(context.Background()))
	elapsed, err := end.ElapsedSince(start)
	fp4Check(t, err)
	return elapsed / iterations
}

// TestGatedFP4Native covers reversed serving slots, distinct prefix lengths,
// GQA fanout, and a nonzero layer using the independent CPU attention oracle.
func TestGatedFP4Native(t *testing.T) {
	dev := pagedFP4Device(t)
	for _, format := range []kvquant.Format{kvquant.NVFP4, kvquant.MXFP4} {
		t.Run(format.String(), func(t *testing.T) {
			const dim, batch, qHeads, layer = 256, 2, 4, 1
			view := FP4GatedView{Slots: batch, Layers: 2, KVHeads: 2, MaxSequence: 19}
			layout, err := view.Layout(format)
			fp4Check(t, err)
			k := fp4Kernels(t, dev, layout)
			stream := fp4Stream(t, dev)
			packedBytes, scaleBytes, err := layout.Bytes()
			fp4Check(t, err)
			pack := make([]byte, packedBytes)
			scale := make([]byte, scaleBytes)
			decoded := make([][]float32, layout.PageCount*2)
			scalesPerRow := fp4HeadDim * 2 / format.BlockSize()
			for row := range decoded {
				source := make([]float32, dim)
				for i := range source {
					source[i] = float32((row*11+i*3)%97-48) / 32
				}
				block := fp4Quantize(t, format, source)
				copy(pack[row*fp4HeadDim:], block.Packed)
				copy(scale[row*scalesPerRow:], block.Scales)
				decoded[row], err = block.Dequantize()
				fp4Check(t, err)
			}
			slots, positions := []int32{1, 0}, []int32{18, 2}
			dSlots := fp4Buffer[int32](t, dev, batch)
			dPositions := fp4Buffer[int32](t, dev, batch)
			dPack := fp4Buffer[byte](t, dev, len(pack))
			dScale := fp4Buffer[byte](t, dev, len(scale))
			fp4Check(t, dSlots.CopyFromHost(slots))
			fp4Check(t, dPositions.CopyFromHost(positions))
			fp4Check(t, dPack.CopyFromHost(pack))
			n := batch * qHeads * dim
			query, gate := make([]float32, n), make([]float32, n)
			for i := range query {
				query[i] = float32((i*13+i/dim*3)%19-9) / 11
				gate[i] = float32((i*11)%29-14) / 17
			}
			dQuery := fp4Buffer[float32](t, dev, n)
			dGate := fp4Buffer[float32](t, dev, n)
			dOut := fp4Buffer[float32](t, dev, n)
			fp4Check(t, dQuery.CopyFromHost(query))
			fp4Check(t, dGate.CopyFromHost(gate))
			launch := func() {
				fp4Check(t, k.DecodeGated(stream, dPack, dScale, dSlots, dPositions, dQuery, dGate, dOut, view, layer, qHeads))
				fp4Check(t, stream.Synchronize(t.Context()))
			}
			launch()
			got := make([]float32, n)
			fp4Check(t, dOut.CopyToHost(got))
			maxError := 0.0
			for b, slot := range slots {
				tokens := int(positions[b]) + 1
				for h := range qHeads {
					kvHead := h / (qHeads / view.KVHeads)
					first := ((int(slot)*view.Layers+layer)*view.KVHeads + kvHead) * view.MaxSequence * 2
					keys, values := make([]float32, 0, tokens*dim), make([]float32, 0, tokens*dim)
					for i := range tokens {
						for half := range 2 {
							row := decoded[first+i*2+half]
							keys = append(keys, row[:fp4HeadDim]...)
							values = append(values, row[fp4HeadDim:]...)
						}
					}
					start := (b*qHeads + h) * dim
					want, err := kvquant.AttentionFP64(query[start:start+dim], keys, values, tokens, dim)
					fp4Check(t, err)
					for i := range want {
						want[i] /= 1 + math.Exp(-float64(gate[start+i]))
						diff := math.Abs(want[i] - float64(got[start+i]))
						if math.IsNaN(diff) || diff > 1e-6 {
							t.Fatalf("slot %d head %d column %d: got %g want %g", slot, h, i, got[start+i], want[i])
						}
						maxError = max(maxError, diff)
					}
				}
			}
			t.Logf("gated ragged GQA max_abs_error=%g", maxError)
			positions[0] = -1
			fp4Check(t, dPositions.CopyFromHost(positions))
			launch()
			bad := make([]float32, n)
			fp4Check(t, dOut.CopyToHost(bad))
			for _, v := range bad[:qHeads*dim] {
				if !math.IsNaN(float64(v)) {
					t.Fatal("invalid position did not produce NaNs")
				}
			}
			if !slices.Equal(bad[qHeads*dim:], got[qHeads*dim:]) {
				t.Fatal("invalid position affected another slot")
			}
		})
	}
}
