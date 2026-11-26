//go:build linux && !tpu

package qwen35

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// testM7DeltaBanks composes three dual packed projections with the
// production B8 small BF16 pair and DeltaNet state transitions.
func testM7DeltaBanks(t *testing.T, e *Engine, pair *cuda.Kernel) {
	const batch, slots = 7, 8
	const h, qkv, z = 128, 384, 128
	const convSlot, ssmSlot = qkv * 3, 128 * 128 * 2
	dev, stream := e.dev, e.stream
	rng := rand.New(rand.NewPCG(185, 19))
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
	fp8 := func(rows int) GPUWeight {
		w, sc := make([]byte, rows*h), make([]float32, (rows+127)/128)
		for i := range w {
			w[i] = EncodeFP8E4M3((rng.Float32() - .5) / 2)
		}
		for i := range sc {
			sc[i] = .1 + float32(i)/31
		}
		d := invariantAllocation[byte](t, dev, len(w))
		invariantCheck(t, d.CopyFromHost(w))
		return GPUWeight{Format: QuantFP8Block, Rows: rows, Cols: h, ScaleCols: 1,
			Data: d, BlockScales: floats(sc)}
	}
	bf16 := func() GPUWeight {
		w := make([]byte, 2*h)
		for i, v := range values(h) {
			binary.LittleEndian.PutUint16(w[2*i:], F32ToBF16(v))
		}
		d := invariantAllocation[byte](t, dev, len(w))
		invariantCheck(t, d.CopyFromHost(w))
		return GPUWeight{Format: QuantBF16, Rows: 1, Cols: h, Data: d}
	}
	lw := GPULayerWeights{
		InProjQKV: fp8(qkv), InProjZ: fp8(z), OutProj: fp8(h),
		InProjA: bf16(), InProjB: bf16(),
		Conv1DW: floats(values(qkv * 4)),
		ALog:    floats([]float32{0.1}), DtBias: floats([]float32{0.03}), LinearNorm: floats(values(z)),
	}
	type wave struct {
		input, qkv, z, a, b, recurrent, output cuda.Slice[float32]
		activation                             cuda.Slice[uint16]
	}
	makeWave := func(input []float32) wave {
		return wave{
			input: floats(input), qkv: invariantAllocation[float32](t, dev, batch*qkv),
			z: invariantAllocation[float32](t, dev, batch*z),
			a: invariantAllocation[float32](t, dev, batch), b: invariantAllocation[float32](t, dev, batch),
			recurrent:  invariantAllocation[float32](t, dev, batch*z),
			output:     invariantAllocation[float32](t, dev, batch*h),
			activation: invariantAllocation[uint16](t, dev, 8*h),
		}
	}
	type bank struct {
		conv cuda.Slice[float32]
		ssm  cuda.Slice[byte]
	}
	initialConv, initialSSM := values(slots*convSlot), make([]byte, slots*ssmSlot)
	for i, v := range values(len(initialSSM) / 2) {
		binary.LittleEndian.PutUint16(initialSSM[2*i:], F32ToBF16(v))
	}
	makeBank := func() bank {
		ssm := invariantAllocation[byte](t, dev, len(initialSSM))
		invariantCheck(t, ssm.CopyFromHost(initialSSM))
		return bank{floats(initialConv), ssm}
	}
	clone := func(dst, src bank) {
		invariantCheck(t, dst.conv.CopyDeviceToDeviceAsync(src.conv, stream))
		invariantCheck(t, dst.ssm.CopyDeviceToDeviceAsync(src.ssm, stream))
	}
	// Map wave rows into noncontiguous physical slots and leave slot 4 idle.
	slotIDs := []int32{5, 3, 0, 7, 6, 1, 2}
	e.dSlotIDs = invariantAllocation[int32](t, dev, batch)
	invariantCheck(t, e.dSlotIDs.CopyFromHost(slotIDs))
	eps := float32(1e-6)
	advance := func(w wave, b bank) {
		e.dXF16, e.dA, e.dB, e.dNormed = w.activation, w.a, w.b, w.input
		invariantCheck(t, e.launchDeltaProjections(&lw, batch))
		invariantCheck(t, e.k.gdnConv1DSiLU.Grid((qkv+255)/256, batch, 1).Block(256, 1, 1).On(stream).Launch(
			w.qkv.Ptr(), b.conv.Ptr(), lw.Conv1DW.Ptr(), e.dSlotIDs.Ptr(),
			int32(1), int32(0), int32(qkv), int32(batch)))
		invariantCheck(t, e.k.gdnRecurrenceNorm.Grid(1, batch, 1).Block(128, 1, 1).On(stream).Launch(
			w.qkv.Ptr(), w.z.Ptr(), w.a.Ptr(), w.b.Ptr(), lw.ALog.Ptr(), lw.DtBias.Ptr(), lw.LinearNorm.Ptr(),
			b.ssm.Ptr(), w.recurrent.Ptr(), e.dSlotIDs.Ptr(), int32(1), int32(0), int32(1), int32(1), eps))
	}
	ordinary := func(w wave, b bank) {
		e.dXF16 = w.activation
		invariantCheck(t, e.launchLinear(&lw.InProjQKV, w.input, w.qkv, batch, false))
		invariantCheck(t, e.launchLinear(&lw.InProjZ, w.input, w.z, batch, true))
		advance(w, b)
		invariantCheck(t, e.launchLinear(&lw.OutProj, w.recurrent, w.output, batch, false))
	}
	dual := func(w *GPUWeight, first, second wave, y0, y1 cuda.Slice[float32]) {
		invariantCheck(t, pair.Grid(uint32((w.Rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), first.activation.Ptr(), second.activation.Ptr(),
			y0.Ptr(), y1.Ptr(), int32(w.Rows), int32(w.Cols), int32(w.ScaleCols)))
	}
	pad := func(w wave, input cuda.Slice[float32]) {
		e.dXF16 = w.activation
		invariantCheck(t, e.convertXF32ToF16Pad8(input, h, batch))
	}
	x0, x1, x2 := values(batch*h), values(batch*h), values(batch*h)
	ref0, ref1, got0, got1 := makeWave(x0), makeWave(x1), makeWave(x0), makeWave(x1)
	want0, want1, gotBank0, gotBank1 := makeBank(), makeBank(), makeBank(), makeBank()
	ordinary(ref0, want0)
	clone(want1, want0)
	ordinary(ref1, want1)
	pad(got0, got0.input)
	pad(got1, got1.input)
	dual(&lw.InProjQKV, got0, got1, got0.qkv, got1.qkv)
	dual(&lw.InProjZ, got0, got1, got0.z, got1.z)
	advance(got0, gotBank0)
	clone(gotBank1, gotBank0)
	advance(got1, gotBank1)
	pad(got0, got0.recurrent)
	pad(got1, got1.recurrent)
	dual(&lw.OutProj, got0, got1, got0.output, got1.output)
	invariantCheck(t, stream.Synchronize(context.Background()))

	checkOutput := func(got, want wave) {
		a, b := make([]float32, batch*h), make([]float32, batch*h)
		invariantCheck(t, got.output.CopyToHost(a))
		invariantCheck(t, want.output.CopyToHost(b))
		for row := range batch {
			compareProjectionRow(t, a[row*h:(row+1)*h], b[row*h:(row+1)*h], batch, row)
		}
	}
	checkOutput(got0, ref0)
	checkOutput(got1, ref1)
	readBank := func(b bank) ([]float32, []byte) {
		conv, ssm := make([]float32, slots*convSlot), make([]byte, slots*ssmSlot)
		invariantCheck(t, b.conv.CopyToHost(conv))
		invariantCheck(t, b.ssm.CopyToHost(ssm))
		return conv, ssm
	}
	checkConv := func(got, want []float32) {
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("conv %d differs: %g vs %g", i, v, want[i])
			}
		}
	}
	checkBank := func(got, want bank) {
		c0, s0 := readBank(got)
		c1, s1 := readBank(want)
		checkConv(c0, c1)
		if !bytes.Equal(s0, s1) {
			t.Fatal("SSM bank bytes differ")
		}
	}
	checkBank(gotBank0, want0)
	checkBank(gotBank1, want1)

	// Accept only rows 0, 3 and 6. Compacting would change the B8 wave
	// shape. Instead choose post-first or post-second state by slot.
	wantConv, wantSSM := readBank(want0)
	secondConv, secondSSM := readBank(want1)
	for slot := range slots {
		c, s := slot*convSlot, slot*ssmSlot
		if slot == 4 {
			checkConv(wantConv[c:c+convSlot], initialConv[c:c+convSlot])
			if !bytes.Equal(wantSSM[s:s+ssmSlot], initialSSM[s:s+ssmSlot]) {
				t.Fatal("idle slot changed")
			}
			continue
		}
		if bytes.Equal(wantSSM[s:s+ssmSlot], secondSSM[s:s+ssmSlot]) ||
			slices.Equal(wantConv[c:c+convSlot], secondConv[c:c+convSlot]) {
			t.Fatalf("slot %d fixture did not distinguish first and tentative state", slot)
		}
		if slot != 5 && slot != 7 && slot != 2 {
			continue
		}
		copy(wantConv[c:c+convSlot], secondConv[c:c+convSlot])
		copy(wantSSM[s:s+ssmSlot], secondSSM[s:s+ssmSlot])
		invariantCheck(t, gotBank0.conv.Slice(c, c+convSlot).CopyDeviceToDeviceAsync(gotBank1.conv.Slice(c, c+convSlot), stream))
		invariantCheck(t, gotBank0.ssm.Slice(s, s+ssmSlot).CopyDeviceToDeviceAsync(gotBank1.ssm.Slice(s, s+ssmSlot), stream))
	}
	invariantCheck(t, stream.Synchronize(context.Background()))
	selectedConv, selectedSSM := readBank(gotBank0)
	checkConv(selectedConv, wantConv)
	if !bytes.Equal(selectedSSM, wantSSM) {
		t.Fatal("mixed per-slot commit selected incorrect recurrence state")
	}
	invariantCheck(t, want0.conv.CopyFromHost(wantConv))
	invariantCheck(t, want0.ssm.CopyFromHost(wantSSM))
	ref2, got2 := makeWave(x2), makeWave(x2)
	ordinary(ref2, want0)
	ordinary(got2, gotBank0)
	invariantCheck(t, stream.Synchronize(context.Background()))
	checkOutput(got2, ref2)
	checkBank(gotBank0, want0)
}
