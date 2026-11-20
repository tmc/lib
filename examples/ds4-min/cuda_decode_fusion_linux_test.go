//go:build linux

package main

import (
	"bytes"
	"math"
	"math/rand"
	"strconv"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/sampler"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestCUDAArgmaxF32Bits(t *testing.T) {
	r := cudaSynthFoundation(t)
	blockVal := cudaTestAlloc(t, r, cudaArgmaxBlocks)
	blockIdx, err := cuda.Alloc[int32](r.device, 2*cudaArgmaxBlocks)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = blockIdx.Close() })
	out, err := cuda.Alloc[int32](r.device, 2)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = out.Close() })

	run := func(vals []float32) (int, int32) {
		t.Helper()
		in := cudaSynthUpload(t, r, vals)
		if err := out.CopyFromHost([]int32{-1, -1}); err != nil {
			t.Fatal(err)
		}
		if err := r.encodeArgmaxF32(in, blockVal, blockIdx, out); err != nil {
			t.Fatal(err)
		}
		if err := syncStream(r.stream()); err != nil {
			t.Fatal(err)
		}
		res := make([]int32, 2)
		if err := out.CopyToHost(res); err != nil {
			t.Fatal(err)
		}
		return int(res[0]), res[1]
	}

	t.Run("vocab129280", func(t *testing.T) {
		rng := rand.New(rand.NewSource(42))
		vals := make([]float32, 129280)
		for i := range vals {
			vals[i] = float32(rng.NormFloat64())
		}
		vals[73912] = 17.25
		got, bad := run(vals)
		want := sampler.Argmax(vals)
		if bad != 0 || got != want || got != 73912 {
			t.Fatalf("got (%d, bad=%d), want (%d, bad=0)", got, bad, want)
		}
		// Positive control: raising a later index must move the winner.
		vals[129279] = 18.0
		got2, bad2 := run(vals)
		if bad2 != 0 || got2 != 129279 {
			t.Fatalf("positive control: got (%d, bad=%d), want (129279, bad=0)", got2, bad2)
		}
	})

	t.Run("tieBreakLowestIndex", func(t *testing.T) {
		vals := make([]float32, 10000)
		for i := range vals {
			vals[i] = -5.0
		}
		vals[3111] = 4.5
		vals[8765] = 4.5
		got, bad := run(vals)
		if bad != 0 || got != 3111 || got != sampler.Argmax(vals) {
			t.Fatalf("tie-break: got (%d, bad=%d), want (3111, bad=0)", got, bad)
		}
	})

	t.Run("allBelowSentinel", func(t *testing.T) {
		vals := make([]float32, 1024)
		for i := range vals {
			vals[i] = -1.0e30
		}
		got, bad := run(vals)
		if bad != 0 || got != 0 || got != sampler.Argmax(vals) {
			t.Fatalf("below sentinel: got (%d, bad=%d), want (0, bad=0)", got, bad)
		}
	})

	t.Run("detectsNonFinite", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			val  float32
		}{
			{"nan", float32(math.NaN())},
			{"posInf", float32(math.Inf(1))},
			{"negInf", float32(math.Inf(-1))},
		} {
			t.Run(tc.name, func(t *testing.T) {
				vals := make([]float32, 4096)
				for i := range vals {
					vals[i] = float32(i%17 - 8)
				}
				vals[2999] = tc.val
				_, bad := run(vals)
				if bad == 0 {
					t.Fatalf("%s: expected non-finite flag, got 0", tc.name)
				}
			})
		}
	})
}

func TestCUDAHCSplitCollapseRMSQ81Bits(t *testing.T) {
	r := cudaSynthFoundation(t)
	if err := r.loadMathKernels(); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(101))
	stateHost := make([]float32, 16384)
	for i := range stateHost {
		stateHost[i] = float32(rng.NormFloat64()) * 0.5
	}
	mixHost := make([]float32, 24)
	for i := range mixHost {
		mixHost[i] = float32(rng.NormFloat64()) * 0.25
	}
	scaleHost := []float32{0.125, 0.25, 0.125}
	baseHost := make([]float32, 24)
	for i := range baseHost {
		baseHost[i] = float32(i%7-3) / 16
	}
	normHost := make([]float32, 4096)
	for i := range normHost {
		normHost[i] = 1 + float32(i%11-5)/32
	}

	dState := cudaSynthUpload(t, r, stateHost)
	dMix := cudaSynthUpload(t, r, mixHost)
	dScale := cudaCompressedTensor(t, r, "hc-scale", scaleHost)
	dBase := cudaCompressedTensor(t, r, "hc-base", baseHost)
	dNorm := cudaCompressedTensor(t, r, "hc-norm", normHost)

	for _, head := range []bool{false, true} {
		name := "layer"
		if head {
			name = "head"
		}
		t.Run(name, func(t *testing.T) {
			headArg := uint32(0)
			splitCount := 24
			if head {
				headArg = 1
				splitCount = 4
			}

			// Reference unfused sequence: split -> collapse -> rms -> quant_q8_1.
			refSplit := cudaTestAlloc(t, r, 24)
			refOut := cudaTestAlloc(t, r, 8192)
			refQ81 := cudaExpertAllocBytes(t, r, 4096/32*36)
			if err := r.withContext(func() error {
				s := r.stream()
				if err := cuda.RawKernel(r.hcSplitFn).Grid(1, 1, 1).Block(32, 1, 1).On(s).Launch(
					dMix, dScale.device, dBase.device, refSplit, headArg); err != nil {
					return err
				}
				return cuda.RawKernel(r.hcCollapseFn).Grid(16, 1, 1).Block(256, 1, 1).On(s).Launch(
					dState, refSplit, refOut)
			}); err != nil {
				t.Fatal(err)
			}
			if err := r.encodeRMS(refOut.Slice(0, 4096), dNorm, refOut.Slice(4096, 8192), 1, true); err != nil {
				t.Fatal(err)
			}
			if !head {
				if err := r.encodeQuantQ81(refOut.Slice(4096, 8192), refQ81, 4096); err != nil {
					t.Fatal(err)
				}
			}

			// Fused single launch.
			gotSplit := cudaTestAlloc(t, r, 24)
			gotOut := cudaTestAlloc(t, r, 8192)
			gotQ81 := cudaExpertAllocBytes(t, r, 4096/32*36)
			var q81Ptr driver.DevicePtr
			if !head {
				q81Ptr = gotQ81.Ptr()
			}
			if err := r.withContext(func() error {
				return cuda.RawKernel(r.hcSplitCollapseRMSQ81Fn).Grid(1, 1, 1).Block(1024, 1, 1).On(r.stream()).Launch(
					dMix, dScale.device, dBase.device, dState, dNorm.device, gotSplit, gotOut, q81Ptr, headArg)
			}); err != nil {
				t.Fatal(err)
			}
			if err := syncStream(r.stream()); err != nil {
				t.Fatal(err)
			}

			if d := cudaQ81AlignedBitDiff(cudaTestRead(t, gotSplit.Slice(0, splitCount)), cudaTestRead(t, refSplit.Slice(0, splitCount))); d >= 0 {
				t.Fatalf("split differs at %d", d)
			}
			if d := cudaQ81AlignedBitDiff(cudaTestRead(t, gotOut), cudaTestRead(t, refOut)); d >= 0 {
				t.Fatalf("out differs at %d", d)
			}
			if !head {
				gotBytes := make([]byte, gotQ81.Len())
				refBytes := make([]byte, refQ81.Len())
				if err := gotQ81.CopyToHost(gotBytes); err != nil {
					t.Fatal(err)
				}
				if err := refQ81.CopyToHost(refBytes); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(gotBytes, refBytes) {
					t.Fatalf("fused Q8_1 bytes differ from unfused sequence")
				}
			}
		})
	}
}

func TestCUDAQ80MatvecAlignedHCExpandBits(t *testing.T) {
	for _, shape := range []struct {
		name      string
		rows, col int
		routed    bool
	}{
		{"attnOutB_4096x8192", 4096, 8192, false},
		{"sharedDown_4096x2048_routed", 4096, 2048, true},
	} {
		t.Run(shape.name, func(t *testing.T) {
			r := cudaSynthFoundation(t)
			rows, cols := shape.rows, shape.col
			rng := rand.New(rand.NewSource(int64(rows*cols + 7)))
			weights := cudaSynthQ80(rng, rows, cols, -8)
			tensor := cudaSynthTensor(t, r, shape.name, 8, []uint64{uint64(cols), uint64(rows)}, weights)

			x := make([]float32, cols)
			for i := range x {
				x[i] = float32((i*37+i/17)%257-128) / 128
			}
			in := cudaSynthUpload(t, r, x)
			q := cudaExpertAllocBytes(t, r, len(x)/32*36)
			if err := r.encodeQuantQ80(in, q, cols); err != nil {
				t.Fatal(err)
			}

			alignedBytes := denseQ8AlignedBytes(rows, cols)
			aligned := cudaExpertAllocBytes(t, r, alignedBytes)
			nblk := uint64(rows) * uint64(cols/32)
			if err := r.repackQ80(aligned, tensor.device, nblk); err != nil {
				t.Fatal(err)
			}

			stateHost := make([]float32, 4*rows)
			for i := range stateHost {
				stateHost[i] = float32(rng.NormFloat64()) * 0.5
			}
			splitHost := make([]float32, 24)
			for i := range splitHost {
				splitHost[i] = 0.25 + float32(i%7)/16
			}
			dState := cudaSynthUpload(t, r, stateHost)
			dSplit := cudaSynthUpload(t, r, splitHost)

			var dExperts cuda.Slice[float32]
			if shape.routed {
				expHost := make([]float32, 6*rows)
				for i := range expHost {
					expHost[i] = float32(rng.NormFloat64()) * 0.25
				}
				dExperts = cudaSynthUpload(t, r, expHost)
			}

			// Reference unfused path.
			refMat := cudaTestAlloc(t, r, rows)
			refOut := cudaTestAlloc(t, r, 4*rows)
			if err := r.encodeQ80MatvecQuantizedAligned(aligned, uint64(cols), uint64(rows), q, refMat); err != nil {
				t.Fatal(err)
			}
			refBlock := refMat
			if shape.routed {
				refBlock = cudaTestAlloc(t, r, rows)
				if err := r.encodeSumRoutedShared(dExperts, refMat, refBlock, rows); err != nil {
					t.Fatal(err)
				}
			}
			if err := r.withContext(func() error {
				return cuda.RawKernel(r.hcExpandFn).Grid(64, 1, 1).Block(256, 1, 1).On(r.stream()).Launch(
					dState, refBlock, dSplit, refOut)
			}); err != nil {
				t.Fatal(err)
			}

			// Fused path.
			gotOut := cudaTestAlloc(t, r, 4*rows)
			if shape.routed {
				if err := r.encodeQ80MatvecQuantizedAlignedRoutedHCExpand(aligned, uint64(cols), uint64(rows), q, dExperts, dState, dSplit, gotOut); err != nil {
					t.Fatal(err)
				}
			} else {
				if err := r.encodeQ80MatvecQuantizedAlignedHCExpand(aligned, uint64(cols), uint64(rows), q, dState, dSplit, gotOut); err != nil {
					t.Fatal(err)
				}
			}
			if err := syncStream(r.stream()); err != nil {
				t.Fatal(err)
			}

			want := cudaTestRead(t, refOut)
			got := cudaTestRead(t, gotOut)
			if d := cudaQ81AlignedBitDiff(got, want); d >= 0 {
				t.Fatalf("fused expand differs from unfused at %d: got %v (0x%08x), want %v (0x%08x)",
					d, got[d], math.Float32bits(got[d]), want[d], math.Float32bits(want[d]))
			}
		})
	}
}

func TestCUDAIQ2PairSwiGLUQ81AlignedBits(t *testing.T) {
	for _, tc := range []struct{ cols, rows int }{
		{256, 32},
		{4096, 64},
	} {
		t.Run(strconv.Itoa(tc.cols)+"x"+strconv.Itoa(tc.rows), func(t *testing.T) {
			r := cudaSynthFoundation(t)
			cols, rows, experts := tc.cols, tc.rows, 9
			ids := []int32{8, 2, 5, 0, 2, 7}
			weights := []float32{0.35, 0.25, 0.2, 0.15, 0.3, 0.25}

			dIDs, err := cuda.Alloc[int32](r.device, len(ids))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = dIDs.Close() })
			if err := dIDs.CopyFromHost(ids); err != nil {
				t.Fatal(err)
			}
			dWeights := cudaSynthUpload(t, r, weights)

			x := make([]float32, cols)
			for i := range x {
				x[i] = float32((i*37+i/17)%257-128) / 128
			}
			q := cudaExpertQ81Upload(t, r, x, cols)

			gBytes := cudaExpertFixture(16, cols, rows, experts, 17)
			uBytes := cudaExpertFixture(16, cols, rows, experts, 29)
			dims := []uint64{uint64(cols), uint64(rows), uint64(experts)}
			gate := cudaSynthTensor(t, r, "IQ2 fused gate", 16, dims, gBytes)
			up := cudaSynthTensor(t, r, "IQ2 fused up", 16, dims, uBytes)

			nblk := uint64(experts) * uint64(rows) * uint64(cols/256)
			dqBytes := (nblk*2 + 63) &^ 63
			planeBytes := int(dqBytes + nblk*64)
			art := cudaMoEArtifact{
				gate: cudaExpertAllocBytes(t, r, planeBytes),
				up:   cudaExpertAllocBytes(t, r, planeBytes),
			}
			if err := r.repackIQ2(art.gate, gate.device, nblk); err != nil {
				t.Fatal(err)
			}
			if err := r.repackIQ2(art.up, up.device, nblk); err != nil {
				t.Fatal(err)
			}

			// Reference unfused: aligned pair -> swiglu_quant_q8_1.
			refGate := cudaTestAlloc(t, r, rows*len(ids))
			refUp := cudaTestAlloc(t, r, rows*len(ids))
			refQ81 := cudaExpertAllocBytes(t, r, (rows*len(ids)/32)*36)
			if err := r.encodeMatvecIQ2SelectedQ81Aligned(gate, up, &art, dIDs, q, refGate, refUp); err != nil {
				t.Fatal(err)
			}
			if err := r.encodeSwiGLUQuantQ81(refGate, refUp, dWeights, refQ81, rows, len(ids)); err != nil {
				t.Fatal(err)
			}

			// Fused single launch.
			gotQ81 := cudaExpertAllocBytes(t, r, (rows*len(ids)/32)*36)
			if err := r.encodeMatvecIQ2SelectedSwiGLUQ81Aligned(gate, up, &art, dIDs, dWeights, q, gotQ81); err != nil {
				t.Fatal(err)
			}
			if err := syncStream(r.stream()); err != nil {
				t.Fatal(err)
			}

			gotBytes := make([]byte, gotQ81.Len())
			refBytes := make([]byte, refQ81.Len())
			if err := gotQ81.CopyToHost(gotBytes); err != nil {
				t.Fatal(err)
			}
			if err := refQ81.CopyToHost(refBytes); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(gotBytes, refBytes) {
				t.Fatalf("fused IQ2+SwiGLU+Q8_1 differs from unfused sequence")
			}
		})
	}
}
