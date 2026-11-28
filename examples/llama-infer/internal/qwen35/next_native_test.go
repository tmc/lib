//go:build linux && !tpu

package qwen35

import (
	"context"
	"math"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func TestNativeNextRoutedFP8(t *testing.T) {
	if os.Getenv("QWEN35_NEXT_NATIVE") != "1" {
		t.Skip("set QWEN35_NEXT_NATIVE=1 under gpu-lock")
	}
	_, err := lock.Inherited(os.Getenv)
	invariantCheck(t, err)
	invariantCheck(t, cuda.Init())
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+MoEKernelSourceCUDA+NextMoEKernelSourceCUDA,
		nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) > 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	e := &Engine{cfg: &Config{ModelType: "qwen3_next"}, dev: dev, stream: stream, mod: mod}
	invariantCheck(t, e.resolveKernels())

	const experts, top, inter, hidden, maxTok = 512, 10, 128, 256, 17
	// Use shared hot experts across tokens to exercise len=1, 2..8, and >8 tiling.
	logits := make([]float32, maxTok*experts)
	for tok := range maxTok {
		for ex := range experts {
			// Tokens share top experts with slight per-token variation.
			logits[tok*experts+ex] = float32((ex+tok/4)%experts) / 512
		}
	}
	gateW := make([]byte, experts*inter*hidden)
	upW := make([]byte, experts*inter*hidden)
	downW := make([]byte, experts*hidden*inter)
	gateS := make([]uint16, experts*(inter/128)*(hidden/128))
	upS := make([]uint16, experts*(inter/128)*(hidden/128))
	downS := make([]uint16, experts*(hidden/128)*(inter/128))
	input := make([]float32, maxTok*hidden)
	for i := range input {
		input[i] = float32((i%11)-5) * 0.25
	}
	vals := []byte{0x38, 0xb8, 0x40, 0xc0}
	for i := range gateW {
		gateW[i] = vals[(i+i/17+i/(inter*hidden))%4]
		upW[i] = vals[(i*3+i/13+i/(inter*hidden))%4]
	}
	for i := range downW {
		downW[i] = vals[(i*5+i/19+i/(hidden*inter))%4]
	}
	scales := []uint16{0x3f80, 0x3f00, 0x4000}
	for i := range gateS {
		gateS[i] = scales[i%3]
		upS[i] = scales[(i+1)%3]
	}
	for i := range downS {
		downS[i] = scales[(i+2)%3]
	}

	dGateW := invariantAllocation[byte](t, dev, len(gateW))
	dUpW := invariantAllocation[byte](t, dev, len(upW))
	dDownW := invariantAllocation[byte](t, dev, len(downW))
	dGateS := invariantAllocation[uint16](t, dev, len(gateS))
	dUpS := invariantAllocation[uint16](t, dev, len(upS))
	dDownS := invariantAllocation[uint16](t, dev, len(downS))
	invariantCheck(t, dGateW.CopyFromHost(gateW))
	invariantCheck(t, dUpW.CopyFromHost(upW))
	invariantCheck(t, dDownW.CopyFromHost(downW))
	invariantCheck(t, dGateS.CopyFromHost(gateS))
	invariantCheck(t, dUpS.CopyFromHost(upS))
	invariantCheck(t, dDownS.CopyFromHost(downS))

	runBatch := func(nTok int) ([]int32, []float32, []float32, []float32) {
		routes := nTok * top
		dLogits := invariantAllocation[float32](t, dev, nTok*experts)
		dExperts := invariantAllocation[int32](t, dev, routes)
		dProb := invariantAllocation[float32](t, dev, routes)
		dSorted := invariantAllocation[int32](t, dev, routes)
		dTileEx := invariantAllocation[int32](t, dev, routes)
		dTileStart := invariantAllocation[int32](t, dev, routes)
		dTileLen := invariantAllocation[int32](t, dev, routes)
		dTileCnt := invariantAllocation[int32](t, dev, 1)
		dX := invariantAllocation[float32](t, dev, nTok*hidden)
		dMid := invariantAllocation[float32](t, dev, routes*inter)
		dOut := invariantAllocation[float32](t, dev, routes*hidden)
		invariantCheck(t, dLogits.CopyFromHost(logits[:nTok*experts]))
		invariantCheck(t, dX.CopyFromHost(input[:nTok*hidden]))

		invariantCheck(t, e.k.nextRoute.Grid(uint32(nTok), 1, 1).Block(experts, 1, 1).On(stream).Launch(
			dLogits.Ptr(), dExperts.Ptr(), dProb.Ptr(), int32(experts), int32(top)))
		invariantCheck(t, e.k.nextMoEGroup.Grid(1, 1, 1).Block(512, 1, 1).On(stream).Launch(
			dExperts.Ptr(), dSorted.Ptr(), dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(), int32(routes)))
		maxTiles := min(routes, experts+routes/4)
		invariantCheck(t, e.k.nextMoEGateUpFP8.Grid(uint32(inter/4), uint32(maxTiles), 1).Block(128, 1, 1).On(stream).Launch(
			dGateW.Ptr(), dGateS.Ptr(), dUpW.Ptr(), dUpS.Ptr(),
			dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(),
			dSorted.Ptr(), dX.Ptr(), dMid.Ptr(), int32(inter), int32(hidden), int32(top)))
		invariantCheck(t, e.k.nextMoEDownFP8.Grid(uint32((hidden+7)/8), uint32(maxTiles), 1).Block(128, 1, 1).On(stream).Launch(
			dDownW.Ptr(), dDownS.Ptr(),
			dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(),
			dSorted.Ptr(), dMid.Ptr(), dOut.Ptr(), int32(hidden), int32(inter)))
		invariantCheck(t, stream.Synchronize(context.Background()))

		gotEx := make([]int32, routes)
		gotProb := make([]float32, routes)
		gotMid := make([]float32, routes*inter)
		gotOut := make([]float32, routes*hidden)
		invariantCheck(t, dExperts.CopyToHost(gotEx))
		invariantCheck(t, dProb.CopyToHost(gotProb))
		invariantCheck(t, dMid.CopyToHost(gotMid))
		invariantCheck(t, dOut.CopyToHost(gotOut))
		return gotEx, gotProb, gotMid, gotOut
	}

	// Verify token 0 against scalar reference at nTok=1, then check bitwise
	// invariance against nTok=8 and nTok=17 (which exercise grouped tiles).
	ex1, prob1, mid1, out1 := runBatch(1)
	var denom float64
	for i := range top {
		denom += math.Exp(-float64(i) / 512)
	}
	decodeFP8 := map[byte]float32{0x38: 1, 0xb8: -1, 0x40: 2, 0xc0: -2}
	for i, route := range ex1 {
		expert := experts - 1 - i
		if int(route) != expert {
			t.Fatalf("route %d: got expert %d, want %d", i, route, expert)
		}
		if want := math.Exp(-float64(i)/512) / denom; !(math.Abs(float64(prob1[i])-want) < 1e-7) {
			t.Fatalf("probability %d: got %g, want %g", i, prob1[i], want)
		}
		for r := range inter {
			var g, u float32
			for k := range hidden {
				gw := decodeFP8[gateW[(expert*inter+r)*hidden+k]]
				uw := decodeFP8[upW[(expert*inter+r)*hidden+k]]
				gs := math.Float32frombits(uint32(gateS[(expert*(inter/128)+r/128)*(hidden/128)+k/128]) << 16)
				us := math.Float32frombits(uint32(upS[(expert*(inter/128)+r/128)*(hidden/128)+k/128]) << 16)
				g += gw * input[k] * gs
				u += uw * input[k] * us
			}
			want := (g / (1 + float32(math.Exp(float64(-g))))) * u
			if math.Abs(float64(mid1[i*inter+r]-want)) > 1e-4 {
				t.Fatalf("gate_up route %d row %d: got %g, want %g", i, r, mid1[i*inter+r], want)
			}
		}
	}

	for _, nTok := range []int{8, maxTok} {
		exN, probN, midN, outN := runBatch(nTok)
		for i := range top {
			if exN[i] != ex1[i] {
				t.Fatalf("nTok=%d route %d expert %d != %d", nTok, i, exN[i], ex1[i])
			}
			if math.Float32bits(probN[i]) != math.Float32bits(prob1[i]) {
				t.Fatalf("nTok=%d route %d prob %08x != %08x", nTok, i, math.Float32bits(probN[i]), math.Float32bits(prob1[i]))
			}
		}
		for i := range mid1 {
			if math.Float32bits(midN[i]) != math.Float32bits(mid1[i]) {
				t.Fatalf("nTok=%d mid[%d] %08x != %08x", nTok, i, math.Float32bits(midN[i]), math.Float32bits(mid1[i]))
			}
		}
		for i := range out1 {
			if math.Float32bits(outN[i]) != math.Float32bits(out1[i]) {
				t.Fatalf("nTok=%d out[%d] %08x != %08x", nTok, i, math.Float32bits(outN[i]), math.Float32bits(out1[i]))
			}
		}
	}
	t.Logf("bitwise grouped FP8 MoE exact across nTok=1,8,%d (%d mid + %d down words)", maxTok, len(mid1), len(out1))
}

func TestBenchNextMoE(t *testing.T) {
	if os.Getenv("QWEN35_NEXT_BENCH") != "1" {
		t.Skip("set QWEN35_NEXT_BENCH=1 under gpu-lock")
	}
	_, err := lock.Inherited(os.Getenv)
	invariantCheck(t, err)
	invariantCheck(t, cuda.Init())
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+MoEKernelSourceCUDA+NextMoEKernelSourceCUDA,
		nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithDeviceArch(dev))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) > 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	e := &Engine{cfg: &Config{ModelType: "qwen3_next"}, dev: dev, stream: stream, mod: mod}
	invariantCheck(t, e.resolveKernels())

	const experts, top, inter, hidden, nTok = 512, 10, 512, 2048, 8
	const routes = nTok * top
	for _, mode := range []string{"device", "managed", "managed+advise"} {
		t.Run(mode, func(t *testing.T) {
			alloc := func(n int) cuda.Slice[byte] {
				var s cuda.Slice[byte]
				var err error
				if mode == "device" {
					s, err = cuda.Alloc[byte](dev, n)
				} else {
					s, err = cuda.AllocManaged[byte](dev, n)
				}
				invariantCheck(t, err)
				t.Cleanup(func() { _ = s.Close() })
				if mode == "managed+advise" {
					_ = s.Ptr().MemAdvise(uint(n), driver.MemAdviseSetReadMostly, 0)
					_ = s.Ptr().MemAdvise(uint(n), driver.MemAdviseSetPreferredLocation, 0)
					_ = s.Ptr().MemAdvise(uint(n), driver.MemAdviseSetAccessedBy, 0)
				}
				return s
			}
			wBytes := experts * inter * hidden
			sBytes := experts * (inter / 128) * (hidden / 128) * 2
			dGateW := alloc(wBytes)
			dUpW := alloc(wBytes)
			dDownW := alloc(wBytes)
			dGateS := alloc(sBytes)
			dUpS := alloc(sBytes)
			dDownS := alloc(sBytes)
			// Touch pages on device.
			invariantCheck(t, dGateW.MemsetAsync(0x38, stream))
			invariantCheck(t, dUpW.MemsetAsync(0x38, stream))
			invariantCheck(t, dDownW.MemsetAsync(0x38, stream))
			invariantCheck(t, dGateS.MemsetAsync(0x3f, stream))
			invariantCheck(t, dUpS.MemsetAsync(0x3f, stream))
			invariantCheck(t, dDownS.MemsetAsync(0x3f, stream))

			// 60 unique experts across 80 routes (typical C=8 skew).
			exHost := make([]int32, routes)
			for i := range routes {
				exHost[i] = int32((i * 7) % 60)
			}
			dExperts := invariantAllocation[int32](t, dev, routes)
			invariantCheck(t, dExperts.CopyFromHost(exHost))
			dSorted := invariantAllocation[int32](t, dev, routes)
			dTileEx := invariantAllocation[int32](t, dev, routes)
			dTileStart := invariantAllocation[int32](t, dev, routes)
			dTileLen := invariantAllocation[int32](t, dev, routes)
			dTileCnt := invariantAllocation[int32](t, dev, 1)
			dX := invariantAllocation[float32](t, dev, nTok*hidden)
			dMid := invariantAllocation[float32](t, dev, routes*inter)
			dOut := invariantAllocation[float32](t, dev, routes*hidden)
			maxTiles := min(routes, experts+routes/4)

			runOnce := func() {
				invariantCheck(t, e.k.nextMoEGroup.Grid(1, 1, 1).Block(512, 1, 1).On(stream).Launch(
					dExperts.Ptr(), dSorted.Ptr(), dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(), int32(routes)))
				invariantCheck(t, e.k.nextMoEGateUpFP8.Grid(uint32(inter/4), uint32(maxTiles), 1).Block(128, 1, 1).On(stream).Launch(
					dGateW.Ptr(), dGateS.Ptr(), dUpW.Ptr(), dUpS.Ptr(),
					dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(),
					dSorted.Ptr(), dX.Ptr(), dMid.Ptr(), int32(inter), int32(hidden), int32(top)))
				invariantCheck(t, e.k.nextMoEDownFP8.Grid(uint32((hidden+7)/8), uint32(maxTiles), 1).Block(128, 1, 1).On(stream).Launch(
					dDownW.Ptr(), dDownS.Ptr(),
					dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(),
					dSorted.Ptr(), dMid.Ptr(), dOut.Ptr(), int32(hidden), int32(inter)))
			}
			for range 5 {
				runOnce()
			}
			invariantCheck(t, stream.Synchronize(context.Background()))
			const iters = 48
			t0 := time.Now()
			for range iters {
				runOnce()
			}
			invariantCheck(t, stream.Synchronize(context.Background()))
			total := time.Since(t0)
			// 60 unique experts * 3 MiB * 48 layers = 8.64 GB
			gb := float64(60*3*1024*1024*iters) / 1e9
			t.Logf("48 layers (60 unique experts/layer, nTok=8): %.2f ms (%.1f GB/s effective)", float64(total.Microseconds())/1000.0, gb/total.Seconds())

			// Also time gate_up and down separately.
			t1 := time.Now()
			for range iters {
				invariantCheck(t, e.k.nextMoEGateUpFP8.Grid(uint32(inter/4), uint32(maxTiles), 1).Block(128, 1, 1).On(stream).Launch(
					dGateW.Ptr(), dGateS.Ptr(), dUpW.Ptr(), dUpS.Ptr(),
					dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(),
					dSorted.Ptr(), dX.Ptr(), dMid.Ptr(), int32(inter), int32(hidden), int32(top)))
			}
			invariantCheck(t, stream.Synchronize(context.Background()))
			dGU := time.Since(t1)
			t2 := time.Now()
			for range iters {
				invariantCheck(t, e.k.nextMoEDownFP8.Grid(uint32((hidden+7)/8), uint32(maxTiles), 1).Block(128, 1, 1).On(stream).Launch(
					dDownW.Ptr(), dDownS.Ptr(),
					dTileEx.Ptr(), dTileStart.Ptr(), dTileLen.Ptr(), dTileCnt.Ptr(),
					dSorted.Ptr(), dMid.Ptr(), dOut.Ptr(), int32(hidden), int32(inter)))
			}
			invariantCheck(t, stream.Synchronize(context.Background()))
			dDn := time.Since(t2)
			t.Logf("  gate_up=%.2f ms (%.1f GB/s), down=%.2f ms (%.1f GB/s)",
				float64(dGU.Microseconds())/1000.0, (gb*2/3)/dGU.Seconds(),
				float64(dDn.Microseconds())/1000.0, (gb/3)/dDn.Seconds())
		})
	}
}
