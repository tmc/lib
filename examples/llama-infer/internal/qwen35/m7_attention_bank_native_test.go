//go:build linux && !tpu

package qwen35

import (
	"context"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// testM7AttentionBanks uses production QK normalization, RoPE, gated decode
// and the packed B8 projection arithmetic with independent tentative KV.
func testM7AttentionBanks(t *testing.T, e *Engine, pair *cuda.Kernel) {
	const batch, slots, maxSeq = 7, 8, 16
	const h, heads, kvHeads, headDim = 256, 2, 1, 256
	const attnSize, kvSize = heads * headDim, kvHeads * headDim
	const rotDim, theta, eps = 64, float32(10000), float32(1e-6)
	dev, stream := e.dev, e.stream
	rng := rand.New(rand.NewPCG(257, 47))
	values := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32() - .5) / 2
		}
		return v
	}
	floats := func(v []float32) cuda.Slice[float32] {
		d := invariantAllocation[float32](t, dev, len(v))
		invariantCheck(t, d.CopyFromHost(v))
		return d
	}
	fp8 := func(rows, cols int) GPUWeight {
		data := make([]byte, rows*cols)
		for i := range data {
			data[i] = EncodeFP8E4M3((rng.Float32() - .5) / 2)
		}
		scales := make([]float32, (rows+127)/128*(cols/128))
		for i := range scales {
			scales[i] = .12 + float32(i)/29
		}
		d := invariantAllocation[byte](t, dev, len(data))
		invariantCheck(t, d.CopyFromHost(data))
		return GPUWeight{Format: QuantFP8Block, Rows: rows, Cols: cols, ScaleCols: cols / 128,
			Data: d, BlockScales: floats(scales)}
	}
	lw := GPULayerWeights{
		QProj: fp8(2*attnSize, h), KProj: fp8(kvSize, h), VProj: fp8(kvSize, h),
		OProj: fp8(h, attnSize), QNorm: floats(values(headDim)), KNorm: floats(values(headDim)),
	}
	type wave struct {
		input, qgate, k, v, q, gate, attn, output cuda.Slice[float32]
		packed                                    cuda.Slice[uint16]
	}
	makeWave := func(input []float32) wave {
		alloc := func(n int) cuda.Slice[float32] { return invariantAllocation[float32](t, dev, batch*n) }
		return wave{
			input: floats(input), qgate: alloc(2 * attnSize), k: alloc(kvSize), v: alloc(kvSize),
			q: alloc(attnSize), gate: alloc(attnSize), attn: alloc(attnSize), output: alloc(h),
			packed: invariantAllocation[uint16](t, dev, 8*attnSize),
		}
	}
	type bank struct{ k, v cuda.Slice[uint16] }
	const cacheSize = slots * maxSeq * kvSize
	initialK, initialV := make([]uint16, cacheSize), make([]uint16, cacheSize)
	for i, val := range values(cacheSize) {
		initialK[i] = F32ToBF16(val)
	}
	for i, val := range values(cacheSize) {
		initialV[i] = F32ToBF16(val)
	}
	upload := func(b bank, k, v []uint16) {
		invariantCheck(t, b.k.CopyFromHost(k))
		invariantCheck(t, b.v.CopyFromHost(v))
	}
	makeBank := func() bank {
		b := bank{invariantAllocation[uint16](t, dev, cacheSize), invariantAllocation[uint16](t, dev, cacheSize)}
		upload(b, initialK, initialV)
		return b
	}
	clone := func(dst, src bank) {
		invariantCheck(t, dst.k.CopyDeviceToDeviceAsync(src.k, stream))
		invariantCheck(t, dst.v.CopyDeviceToDeviceAsync(src.v, stream))
	}
	slotIDs := []int32{5, 3, 0, 7, 6, 1, 2}
	pos0 := []int32{1, 4, 7, 3, 8, 5, 9}
	pos1 := make([]int32, batch)
	for i, pos := range pos0 {
		pos1[i] = pos + 1
	}
	dSlots, dPositions := invariantAllocation[int32](t, dev, batch), invariantAllocation[int32](t, dev, batch)
	invariantCheck(t, dSlots.CopyFromHost(slotIDs))
	advance := func(w wave, b bank, positions []int32) {
		invariantCheck(t, dPositions.CopyFromHostAsync(positions, stream))
		invariantCheck(t, e.k.attnQKNormRoPEKV.Grid(heads+kvHeads, batch, 1).Block(256, 1, 1).On(stream).Launch(
			w.qgate.Ptr(), w.k.Ptr(), w.v.Ptr(), lw.QNorm.Ptr(), lw.KNorm.Ptr(), w.q.Ptr(), w.gate.Ptr(),
			b.k.Ptr(), b.v.Ptr(), dSlots.Ptr(), dPositions.Ptr(), int32(heads), int32(kvHeads),
			int32(1), int32(0), int32(maxSeq), int32(rotDim), theta, eps))
		invariantCheck(t, e.k.attnDecodeGated.Grid(heads, batch, 1).Block(256, 1, 1).On(stream).Launch(
			w.q.Ptr(), w.gate.Ptr(), b.k.Ptr(), b.v.Ptr(), w.attn.Ptr(), dSlots.Ptr(), dPositions.Ptr(),
			int32(heads), int32(kvHeads), int32(1), int32(0), int32(maxSeq)))
	}
	ordinary := func(w wave, b bank, positions []int32) {
		e.dXF16 = w.packed
		invariantCheck(t, e.launchLinear(&lw.QProj, w.input, w.qgate, batch, false))
		invariantCheck(t, e.launchLinear(&lw.KProj, w.input, w.k, batch, true))
		invariantCheck(t, e.launchLinear(&lw.VProj, w.input, w.v, batch, true))
		advance(w, b, positions)
		invariantCheck(t, e.launchLinear(&lw.OProj, w.attn, w.output, batch, false))
	}
	dual := func(w *GPUWeight, first, second wave, y0, y1 cuda.Slice[float32]) {
		invariantCheck(t, pair.Grid(uint32((w.Rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), first.packed.Ptr(), second.packed.Ptr(),
			y0.Ptr(), y1.Ptr(), int32(w.Rows), int32(w.Cols), int32(w.ScaleCols)))
	}
	pad := func(w wave, input cuda.Slice[float32], cols int) {
		e.dXF16 = w.packed
		invariantCheck(t, e.convertXF32ToF16Pad8(input, cols, batch))
	}
	x0, x1, x2 := values(batch*h), values(batch*h), values(batch*h)
	want0, want1, got0, got1 := makeWave(x0), makeWave(x1), makeWave(x0), makeWave(x1)
	wantKV0, wantKV1, gotKV0, gotKV1 := makeBank(), makeBank(), makeBank(), makeBank()
	ordinary(want0, wantKV0, pos0)
	clone(wantKV1, wantKV0)
	ordinary(want1, wantKV1, pos1)
	pad(got0, got0.input, h)
	pad(got1, got1.input, h)
	dual(&lw.QProj, got0, got1, got0.qgate, got1.qgate)
	dual(&lw.KProj, got0, got1, got0.k, got1.k)
	dual(&lw.VProj, got0, got1, got0.v, got1.v)
	advance(got0, gotKV0, pos0)
	clone(gotKV1, gotKV0)
	advance(got1, gotKV1, pos1)
	pad(got0, got0.attn, attnSize)
	pad(got1, got1.attn, attnSize)
	dual(&lw.OProj, got0, got1, got0.output, got1.output)
	invariantCheck(t, stream.Synchronize(context.Background()))

	checkOutput := func(got, want wave) {
		a, b := make([]float32, batch*h), make([]float32, batch*h)
		invariantCheck(t, got.output.CopyToHost(a))
		invariantCheck(t, want.output.CopyToHost(b))
		for row := range batch {
			compareProjectionRow(t, a[row*h:(row+1)*h], b[row*h:(row+1)*h], batch, row)
		}
	}
	read := func(b bank) ([]uint16, []uint16) {
		k, v := make([]uint16, cacheSize), make([]uint16, cacheSize)
		invariantCheck(t, b.k.CopyToHost(k))
		invariantCheck(t, b.v.CopyToHost(v))
		return k, v
	}
	checkBank := func(got bank, wantK, wantV []uint16) {
		k, v := read(got)
		if !slices.Equal(k, wantK) || !slices.Equal(v, wantV) {
			t.Fatal("full KV banks differ")
		}
	}
	checkOutput(got0, want0)
	checkOutput(got1, want1)
	k0, v0 := read(wantKV0)
	k1, v1 := read(wantKV1)
	checkBank(gotKV0, k0, v0)
	checkBank(gotKV1, k1, v1)

	// A rejected slot retains its tentative-position canary, and accepts
	// its next ordinary replacement there. An accepted slot moves on.
	pos2 := slices.Clone(pos1)
	accepted := []bool{true, false, false, true, false, false, true}
	for row, slot := range slotIDs {
		start := (int(slot)*maxSeq + int(pos1[row])) * kvSize
		end := start + kvSize
		if !slices.Equal(k0[start:end], initialK[start:end]) || !slices.Equal(v0[start:end], initialV[start:end]) ||
			slices.Equal(k1[start:end], k0[start:end]) || slices.Equal(v1[start:end], v0[start:end]) {
			t.Fatalf("slot %d fixture did not distinguish tentative K and V", slot)
		}
		if accepted[row] {
			pos2[row]++
			copy(k0[start:end], k1[start:end])
			copy(v0[start:end], v1[start:end])
			invariantCheck(t, gotKV0.k.Slice(start, end).CopyDeviceToDeviceAsync(gotKV1.k.Slice(start, end), stream))
			invariantCheck(t, gotKV0.v.Slice(start, end).CopyDeviceToDeviceAsync(gotKV1.v.Slice(start, end), stream))
		}
	}
	idle := 4 * maxSeq * kvSize
	if !slices.Equal(k0[idle:idle+maxSeq*kvSize], initialK[idle:idle+maxSeq*kvSize]) ||
		!slices.Equal(v0[idle:idle+maxSeq*kvSize], initialV[idle:idle+maxSeq*kvSize]) {
		t.Fatal("idle cache slot changed")
	}
	invariantCheck(t, stream.Synchronize(context.Background()))
	checkBank(gotKV0, k0, v0)
	upload(wantKV0, k0, v0)
	ref2, got2 := makeWave(x2), makeWave(x2)
	ordinary(ref2, wantKV0, pos2)
	ordinary(got2, gotKV0, pos2)
	invariantCheck(t, stream.Synchronize(context.Background()))
	checkOutput(got2, ref2)
	k2, v2 := read(wantKV0)
	checkBank(gotKV0, k2, v2)
}
