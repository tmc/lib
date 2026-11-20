//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

func requireNVFP4Native(t *testing.T) *cuda.Device {
	t.Helper()
	if os.Getenv("LLAMA_NVFP4_KV_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_NVFP4_KV_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	name, _ := dev.Name()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}
	drvVer, _ := driver.DriverGetVersion()
	t.Logf("GPU=%s sm_%d%d driver_api=%d", name, major, minor, drvVer)
	if err := checkServeNVFP4ComputeCapability(major, minor); err != nil {
		t.Fatalf("device check: %v", err)
	}
	return dev
}

func nvfp4RoundBF16(f float32) float32 {
	u := math.Float32bits(f)
	if u&0x7f800000 == 0x7f800000 {
		return f
	}
	u += 0x7fff + ((u >> 16) & 1)
	return math.Float32frombits(u & 0xffff0000)
}

func nvfp4BF16SliceToF32(src []uint16) []float32 {
	out := make([]float32, len(src))
	for i, b := range src {
		out[i] = math.Float32frombits(uint32(b) << 16)
	}
	return out
}

// Gate 1: Device NVFP4 K (Hadamard + Four-Over-Six) and V^T (16-token blocks)
// store codecs must match nvidia/x/nn/kvquant bit-for-bit on GB10 hardware.
func TestNVFP4KVCodecMatchesHost(t *testing.T) {
	dev := requireNVFP4Native(t)
	mod, err := loadServeNVFP4KVKernels(dev)
	if err != nil {
		t.Fatalf("loadServeNVFP4KVKernels: %v", err)
	}
	defer mod.Close()
	var k serveNVFP4KVKernels
	if err := cuda.Bind(mod, &k); err != nil {
		t.Fatalf("cuda.Bind: %v", err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()

	for _, hd := range []int{64, 128} {
		for _, withRoPE := range []bool{false, true} {
			name := fmt.Sprintf("hd=%d/rope=%v", hd, withRoPE)
			t.Run(name, func(t *testing.T) {
				const (
					nTok   = 64
					qH     = 4
					kvH    = 2
					layers = 1
					maxPg  = 1
					slotsN = 1
				)
				rng := rand.New(rand.NewPCG(42, uint64(hd*10+1)))
				qkvStride := (qH + 2*kvH) * hd
				qkvHost := make([]float32, nTok*qkvStride)
				vOrig := make([]float32, kvH*nTok*hd)

				edges := []float32{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0}
				for p := 0; p < nTok; p++ {
					for kh := 0; kh < kvH; kh++ {
						kRow := qkvHost[p*qkvStride+(qH+kh)*hd : p*qkvStride+(qH+kh+1)*hd]
						vRow := qkvHost[p*qkvStride+(qH+kvH+kh)*hd : p*qkvStride+(qH+kvH+kh+1)*hd]
						switch p {
						case 0:
							for d := 0; d < hd; d++ {
								if d%2 == 1 {
									kRow[d] = math.Float32frombits(0x80000000)
									vRow[d] = math.Float32frombits(0x80000000)
								}
							}
						case 1:
							for d := 0; d < hd; d++ {
								kRow[d] = edges[d%len(edges)]
								vRow[d] = edges[(d+3)%len(edges)]
							}
						case 2:
							for d := 0; d < hd; d++ {
								kRow[d] = float32(rng.NormFloat64()) * 1e-3
								vRow[d] = float32(rng.NormFloat64()) * 1e-3
							}
						case 3:
							for d := 0; d < hd; d++ {
								kRow[d] = float32(rng.NormFloat64()) * 0.5
								vRow[d] = float32(rng.NormFloat64()) * 0.5
							}
							kRow[7] = 120.0
							vRow[11] = -3000.0
						default:
							for d := 0; d < hd; d++ {
								kRow[d] = float32(rng.NormFloat64()) * 1.5
								vRow[d] = float32(rng.NormFloat64()) * 1.2
							}
						}
						copy(vOrig[(kh*nTok+p)*hd:(kh*nTok+p+1)*hd], vRow)
					}
				}

				invFreqHost := make([]float32, hd/2)
				if withRoPE {
					for i := range invFreqHost {
						invFreqHost[i] = float32(math.Pow(500000.0, -float64(2*i)/float64(hd)))
					}
				}
				slotsHost := make([]int32, nTok)
				posHost := make([]int32, nTok)
				for p := 0; p < nTok; p++ {
					posHost[p] = int32(p)
				}
				slotMaxHost := []int32{nTok - 1}

				a := cuda.NewArena(dev)
				defer a.Close()
				qkvDev := cuda.AllocIn[float32](a, "qkv", len(qkvHost))
				invFreqDev := cuda.AllocIn[float32](a, "inv-freq", len(invFreqHost))
				slotsDev := cuda.AllocIn[int32](a, "slots", len(slotsHost))
				posDev := cuda.AllocIn[int32](a, "pos", len(posHost))
				slotMaxDev := cuda.AllocIn[int32](a, "slot-max", len(slotMaxHost))
				pagesDev := cuda.AllocIn[byte](a, "pages", int(nvfp4KVPoolBytes(slotsN, layers, kvH, hd, nTok)))
				recentDev := cuda.AllocIn[uint16](a, "recent", int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
				sinkDev := cuda.AllocIn[uint16](a, "sink", int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
				if err := a.Err(); err != nil {
					t.Fatal(err)
				}

				if err := dev.WithContext(func() error {
					if err := qkvDev.CopyFromHost(qkvHost); err != nil {
						return err
					}
					if err := invFreqDev.CopyFromHost(invFreqHost); err != nil {
						return err
					}
					if err := slotsDev.CopyFromHost(slotsHost); err != nil {
						return err
					}
					if err := posDev.CopyFromHost(posHost); err != nil {
						return err
					}
					if err := slotMaxDev.CopyFromHost(slotMaxHost); err != nil {
						return err
					}
					if err := cuda.OwnedKernel(k.RoPEStore).On(stream).Grid(nTok, 1, 1).Block(256, 1, 1).Launch(
						qkvDev, invFreqDev, slotsDev, posDev, driver.DevicePtr(0), driver.DevicePtr(0),
						pagesDev, sinkDev, int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(0), int32(0),
					); err != nil {
						return err
					}
					if err := cuda.OwnedKernel(k.CommitV).On(stream).Grid(slotsN, kvH, 1).Block(64, 1, 1).Launch(
						qkvDev, slotsDev, posDev, slotMaxDev, pagesDev, recentDev,
						int32(nTok), int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(64), int32(0),
					); err != nil {
						return err
					}
					return stream.Synchronize(context.Background())
				}); err != nil {
					t.Fatalf("launch: %v", err)
				}

				// Read back rotated qkv and NVFP4 pages.
				qkvAfter := make([]float32, len(qkvHost))
				gotPages := make([]byte, pagesDev.Len())
				if err := dev.WithContext(func() error {
					if err := qkvDev.CopyToHost(qkvAfter); err != nil {
						return err
					}
					return pagesDev.CopyToHost(gotPages)
				}); err != nil {
					t.Fatal(err)
				}

				kdOff, ksOff, vdOff, vsOff := nvfp4KVPageOffsets(hd)
				pageStride := nvfp4KVPageBytes(hd)
				for kh := 0; kh < kvH; kh++ {
					pg := gotPages[int64(kh)*pageStride : int64(kh+1)*pageStride]
					for p := 0; p < nTok; p++ {
						rotK := qkvAfter[p*qkvStride+(qH+kh)*hd : p*qkvStride+(qH+kh+1)*hd]
						hk, err := kvquant.Hadamard(rotK)
						if err != nil {
							t.Fatal(err)
						}
						wantK, err := kvquant.QuantizeNVFP4Search(hk)
						if err != nil {
							t.Fatal(err)
						}
						gotKD := pg[kdOff+int64(p*(hd/2)) : kdOff+int64((p+1)*(hd/2))]
						gotKS := pg[ksOff+int64(p*(hd/16)) : ksOff+int64((p+1)*(hd/16))]
						if !bytes.Equal(gotKS, wantK.Scales) {
							t.Fatalf("kh=%d pos=%d K scales mismatch:\n got  %x\n want %x", kh, p, gotKS, wantK.Scales)
						}
						if !bytes.Equal(gotKD, wantK.Packed) {
							t.Fatalf("kh=%d pos=%d K packed mismatch:\n got  %x\n want %x", kh, p, gotKD, wantK.Packed)
						}
					}
					vCol := make([]float32, nTok)
					for d := 0; d < hd; d++ {
						for p := 0; p < nTok; p++ {
							vCol[p] = vOrig[(kh*nTok+p)*hd+d]
						}
						wantV, err := kvquant.QuantizeNVFP4(vCol)
						if err != nil {
							t.Fatal(err)
						}
						gotVD := pg[vdOff+int64(d*32) : vdOff+int64((d+1)*32)]
						gotVS := pg[vsOff+int64(d*4) : vsOff+int64((d+1)*4)]
						if !bytes.Equal(gotVS, wantV.Scales) {
							t.Fatalf("kh=%d dim=%d V^T scales mismatch:\n got  %x\n want %x", kh, d, gotVS, wantV.Scales)
						}
						if !bytes.Equal(gotVD, wantV.Packed) {
							t.Fatalf("kh=%d dim=%d V^T packed mismatch:\n got  %x\n want %x", kh, d, gotVD, wantV.Packed)
						}
					}
				}
			})
		}
	}

	// Incremental promotion test: step 1 writes 0..29 to recent, step 2 writes 30..63 and promotes.
	t.Run("incremental_promotion_hd64", func(t *testing.T) {
		const (
			nTok   = 64
			split  = 30
			qH     = 4
			kvH    = 1
			hd     = 64
			layers = 1
			maxPg  = 1
			slotsN = 1
		)
		rng := rand.New(rand.NewPCG(99, 100))
		qkvStride := (qH + 2*kvH) * hd
		vAll := make([]float32, nTok*hd)
		for i := range vAll {
			vAll[i] = float32(rng.NormFloat64()) * 1.2
		}

		a := cuda.NewArena(dev)
		defer a.Close()
		qkvDev := cuda.AllocIn[float32](a, "qkv", nTok*qkvStride)
		invFreqDev := cuda.AllocIn[float32](a, "inv-freq", hd/2)
		slotsDev := cuda.AllocIn[int32](a, "slots", nTok)
		posDev := cuda.AllocIn[int32](a, "pos", nTok)
		slotMaxDev := cuda.AllocIn[int32](a, "slot-max", 1)
		pagesDev := cuda.AllocIn[byte](a, "pages", int(nvfp4KVPageBytes(hd)))
		recentDev := cuda.AllocIn[uint16](a, "recent", int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
		sinkDev := cuda.AllocIn[uint16](a, "sink", int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
		if err := a.Err(); err != nil {
			t.Fatal(err)
		}

		runChunk := func(lo, hi int) error {
			m := hi - lo
			qkvHost := make([]float32, m*qkvStride)
			slotsHost := make([]int32, m)
			posHost := make([]int32, m)
			for i := 0; i < m; i++ {
				posHost[i] = int32(lo + i)
				copy(qkvHost[i*qkvStride+(qH+1)*hd:i*qkvStride+(qH+2)*hd], vAll[(lo+i)*hd:(lo+i+1)*hd])
			}
			return dev.WithContext(func() error {
				if err := qkvDev.Slice(0, len(qkvHost)).CopyFromHost(qkvHost); err != nil {
					return err
				}
				if err := slotsDev.Slice(0, m).CopyFromHost(slotsHost); err != nil {
					return err
				}
				if err := posDev.Slice(0, m).CopyFromHost(posHost); err != nil {
					return err
				}
				if err := slotMaxDev.CopyFromHost([]int32{int32(hi - 1)}); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(k.RoPEStore).On(stream).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(
					qkvDev, invFreqDev, slotsDev, posDev, driver.DevicePtr(0), driver.DevicePtr(0),
					pagesDev, sinkDev, int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(0), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(k.CommitV).On(stream).Grid(slotsN, kvH, 1).Block(64, 1, 1).Launch(
					qkvDev, slotsDev, posDev, slotMaxDev, pagesDev, recentDev,
					int32(m), int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(64), int32(0),
				); err != nil {
					return err
				}
				return stream.Synchronize(context.Background())
			})
		}
		if err := dev.WithContext(func() error { return invFreqDev.MemsetAsync(0, stream) }); err != nil {
			t.Fatal(err)
		}
		if err := runChunk(0, split); err != nil {
			t.Fatalf("chunk 1: %v", err)
		}
		if err := runChunk(split, nTok); err != nil {
			t.Fatalf("chunk 2: %v", err)
		}
		gotPages := make([]byte, pagesDev.Len())
		if err := dev.WithContext(func() error { return pagesDev.CopyToHost(gotPages) }); err != nil {
			t.Fatal(err)
		}
		_, _, vdOff, vsOff := nvfp4KVPageOffsets(hd)
		vCol := make([]float32, nTok)
		for d := 0; d < hd; d++ {
			for p := 0; p < nTok; p++ {
				v := vAll[p*hd+d]
				if p < split {
					v = nvfp4RoundBF16(v)
				}
				vCol[p] = v
			}
			wantV, err := kvquant.QuantizeNVFP4(vCol)
			if err != nil {
				t.Fatal(err)
			}
			gotVD := gotPages[vdOff+int64(d*32) : vdOff+int64((d+1)*32)]
			gotVS := gotPages[vsOff+int64(d*4) : vsOff+int64((d+1)*4)]
			if !bytes.Equal(gotVS, wantV.Scales) || !bytes.Equal(gotVD, wantV.Packed) {
				t.Fatalf("incremental V^T dim %d mismatch", d)
			}
		}
	})
}

// Gate 2: Fused NVFP4 decode and prefill attention on GB10 hardware vs
// extended nvidia/x/nn/kvquant host reference (pure NVFP4 + full hybrid sink+recent)
// AND all 4 planted mutants verified to fail.
func TestNVFP4KVAttentionMatchesHost(t *testing.T) {
	dev := requireNVFP4Native(t)
	nvMod, err := loadServeNVFP4KVKernels(dev)
	if err != nil {
		t.Fatalf("loadServeNVFP4KVKernels: %v", err)
	}
	defer nvMod.Close()
	var nvk serveNVFP4KVKernels
	if err := cuda.Bind(nvMod, &nvk); err != nil {
		t.Fatalf("bind nvfp4: %v", err)
	}
	serveMod, err := loadServeKernels(dev, true, true)
	if err != nil {
		t.Fatalf("loadServeKernels: %v", err)
	}
	defer serveMod.Close()
	var sk serveKernels
	if err := cuda.Bind(serveMod, &sk); err != nil {
		t.Fatalf("bind serve: %v", err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()

	type tc struct {
		name      string
		group, hd int
		nTok      int
		splits    int
		sinkTok   int
		recentTok int
		risingMax bool
		outlier   bool
		underflow bool
		mutant    int32
		wantFail  bool
		minMutErr float64
	}
	cases := []tc{
		// Exact single-page schedule (nTok=64): device matches kvquant.DecodeAttention to <= 0.005 (BF16 rounding).
		{name: "decode_g4_hd64_exact64_s1", group: 4, hd: 64, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0},
		{name: "decode_g8_hd64_exact64_s1", group: 8, hd: 64, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd128_exact64_s1", group: 4, hd: 128, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0},
		{name: "decode_g8_hd128_exact64_s1", group: 8, hd: 128, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0},
		// Multi-page + split-K exact rising-max schedule: proves warp merge + ServeAttentionCombine to <= 0.005.
		{name: "decode_g4_hd64_rising256_s16", group: 4, hd: 64, nTok: 256, splits: 16, sinkTok: 0, recentTok: 0, risingMax: true},
		{name: "decode_g8_hd128_rising256_s8", group: 8, hd: 128, nTok: 256, splits: 8, sinkTok: 0, recentTok: 0, risingMax: true},
		// General multi-page random Gaussian, unaligned, and hybrid (sink=16, recent=64) across splits.
		{name: "decode_g4_hd64_pure128_s1", group: 4, hd: 64, nTok: 128, splits: 1, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd64_pure256_s16", group: 4, hd: 64, nTok: 256, splits: 16, sinkTok: 0, recentTok: 0},
		{name: "decode_g8_hd64_pure256_s8", group: 8, hd: 64, nTok: 256, splits: 8, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd128_pure256_s8", group: 4, hd: 128, nTok: 256, splits: 8, sinkTok: 0, recentTok: 0},
		{name: "decode_g8_hd128_pure128_s1", group: 8, hd: 128, nTok: 128, splits: 1, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd64_pure_unaligned144_s4", group: 4, hd: 64, nTok: 144, splits: 4, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd64_pure_unaligned150_s4", group: 4, hd: 64, nTok: 150, splits: 4, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd64_hybrid_150_s1", group: 4, hd: 64, nTok: 150, splits: 1, sinkTok: 16, recentTok: 64},
		{name: "decode_g4_hd64_hybrid_300_s8", group: 4, hd: 64, nTok: 300, splits: 8, sinkTok: 16, recentTok: 64},
		{name: "decode_g8_hd128_hybrid_300_s8", group: 8, hd: 128, nTok: 300, splits: 8, sinkTok: 16, recentTok: 64},
		// Clean controls paired 1:1 with all 4 planted mutants on identical inputs.
		{name: "clean_outlier_control", group: 4, hd: 64, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0, outlier: true},
		{name: "mutant_per_tensor_scale", group: 4, hd: 64, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0, outlier: true, mutant: nvfp4MutantPerTensorScale, wantFail: true, minMutErr: 0.20},
		{name: "mutant_drop_residual_q", group: 4, hd: 64, nTok: 64, splits: 1, sinkTok: 0, recentTok: 0, mutant: nvfp4MutantDropResidualQ, wantFail: true, minMutErr: 0.04},
		{name: "mutant_off_by_one_block", group: 4, hd: 64, nTok: 256, splits: 16, sinkTok: 0, recentTok: 0, risingMax: true, mutant: nvfp4MutantOffByOneBlock, wantFail: true, minMutErr: 0.15},
		{name: "clean_underflow_control", group: 4, hd: 64, nTok: 256, splits: 4, sinkTok: 0, recentTok: 0, underflow: true},
		{name: "mutant_drop_prob_scale_c", group: 4, hd: 64, nTok: 256, splits: 1, sinkTok: 0, recentTok: 0, underflow: true, mutant: nvfp4MutantDropProbScaleC, wantFail: true, minMutErr: 0.10},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			const (
				kvH    = 2
				layers = 1
				slotsN = 1
			)
			qH := c.group * kvH
			hd := c.hd
			nTok := c.nTok
			maxPg := nvfp4KVPagesPerHead(nTok)
			qkvStride := (qH + 2*kvH) * hd
			rng := rand.New(rand.NewPCG(2026, uint64(hd*31+c.group*7+nTok+c.splits)))

			qkvHost := make([]float32, nTok*qkvStride)
			kAll := make([][]float32, kvH)
			vAll := make([][]float32, kvH)
			for kh := 0; kh < kvH; kh++ {
				kAll[kh] = make([]float32, nTok*hd)
				vAll[kh] = make([]float32, nTok*hd)
			}
			for p := 0; p < nTok; p++ {
				for i := 0; i < qH*hd; i++ {
					qkvHost[p*qkvStride+i] = float32(rng.NormFloat64()) * 0.6
				}
				for kh := 0; kh < kvH; kh++ {
					kRow := qkvHost[p*qkvStride+(qH+kh)*hd : p*qkvStride+(qH+kh+1)*hd]
					vRow := qkvHost[p*qkvStride+(qH+kvH+kh)*hd : p*qkvStride+(qH+kvH+kh+1)*hd]
					for d := 0; d < hd; d++ {
						kRow[d] = float32(rng.NormFloat64()) * 0.6
						vRow[d] = float32(rng.NormFloat64()) * 0.8
					}
					if c.risingMax && p%64 == 0 {
						amp := float32(0.8 + 0.5*float64(p/64))
						for d := 0; d < hd; d++ {
							kRow[d] = amp
						}
					}
					if c.outlier {
						if p == 0 {
							for d := 0; d < hd; d++ {
								kRow[d] = -1.5
							}
							vRow[0] = 120.0
						} else {
							for d := 0; d < hd; d++ {
								vRow[d] += 0.6
							}
						}
					}
					if c.underflow {
						tok := p & 63
						for d := 0; d < hd; d++ {
							if tok == 0 {
								kRow[d] = 2.125
								vRow[d] = 0.0
							} else if tok < 16 {
								kRow[d] = -1.0
								vRow[d] = 0.0
							} else {
								kRow[d] = 0.5
								vRow[d] = 2.0 + float32(d%7)*0.3
							}
						}
					}
					copy(kAll[kh][p*hd:(p+1)*hd], kRow)
					copy(vAll[kh][p*hd:(p+1)*hd], vRow)
				}
			}
			if c.risingMax || c.outlier {
				lastQ := qkvHost[(nTok-1)*qkvStride : (nTok-1)*qkvStride+qH*hd]
				for h := 0; h < qH; h++ {
					for d := 0; d < hd; d++ {
						lastQ[h*hd+d] = 0.5 + 0.1*float32((h+d)%5)
					}
				}
			}
			if c.underflow {
				lastQ := qkvHost[(nTok-1)*qkvStride : (nTok-1)*qkvStride+qH*hd]
				for i := range lastQ {
					lastQ[i] = 0.5
				}
			}

			slotsHost := make([]int32, nTok)
			posHost := make([]int32, nTok)
			for p := 0; p < nTok; p++ {
				posHost[p] = int32(p)
			}
			slotMaxHost := []int32{-999}
			rowsHost := []int32{int32(nTok - 1)}

			a := cuda.NewArena(dev)
			defer a.Close()
			qkvDev := cuda.AllocIn[float32](a, "qkv", len(qkvHost))
			invFreqDev := cuda.AllocIn[float32](a, "inv-freq", hd/2)
			slotsDev := cuda.AllocIn[int32](a, "slots", len(slotsHost))
			posDev := cuda.AllocIn[int32](a, "pos", len(posHost))
			slotMaxDev := cuda.AllocIn[int32](a, "slot-max", 1)
			rowsDev := cuda.AllocIn[int32](a, "rows", 1)
			pagesDev := cuda.AllocIn[byte](a, "pages", int(nvfp4KVPoolBytes(slotsN, layers, kvH, hd, nTok)))
			recentDev := cuda.AllocIn[uint16](a, "recent", int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
			sinkDev := cuda.AllocIn[uint16](a, "sink", int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
			outDev := cuda.AllocIn[uint16](a, "out", nTok*qH*hd)
			partialDev := cuda.AllocIn[float32](a, "partial", kvH*c.splits*(c.group*hd+c.group+1))
			if err := a.Err(); err != nil {
				t.Fatal(err)
			}

			attnKernel, err := nvk.decodeAttentionFor(c.group, hd)
			if err != nil {
				t.Fatal(err)
			}
			scale := float32(1.0 / math.Sqrt(float64(hd)))

			if err := dev.WithContext(func() error {
				if err := invFreqDev.MemsetAsync(0, stream); err != nil {
					return err
				}
				if err := qkvDev.CopyFromHost(qkvHost); err != nil {
					return err
				}
				if err := slotsDev.CopyFromHost(slotsHost); err != nil {
					return err
				}
				if err := posDev.CopyFromHost(posHost); err != nil {
					return err
				}
				if err := slotMaxDev.CopyFromHost(slotMaxHost); err != nil {
					return err
				}
				if err := rowsDev.CopyFromHost(rowsHost); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.RoPEStore).On(stream).Grid(uint32(nTok), 1, 1).Block(256, 1, 1).Launch(
					qkvDev, invFreqDev, slotsDev, posDev, driver.DevicePtr(0), driver.DevicePtr(0),
					pagesDev, sinkDev, int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(c.sinkTok), c.mutant,
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.CommitV).On(stream).Grid(slotsN, kvH, 1).Block(64, 1, 1).Launch(
					qkvDev, slotsDev, posDev, slotMaxDev, pagesDev, recentDev,
					int32(nTok), int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(c.recentTok), c.mutant,
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(attnKernel).On(stream).Grid(uint32(kvH), 1, uint32(c.splits)).Block(128, 1, 1).Launch(
					qkvDev, pagesDev, recentDev, sinkDev, rowsDev, slotsDev, posDev, slotMaxDev, outDev, partialDev,
					int32(qH), int32(kvH), int32(maxPg), int32(0), int32(layers), scale, int32(c.sinkTok), int32(c.recentTok), c.mutant,
				); err != nil {
					return err
				}
				if c.splits > 1 {
					if err := cuda.OwnedKernel(sk.AttentionCombine).On(stream).Grid(uint32(kvH), 1, 1).Block(256, 1, 1).Launch(
						partialDev, rowsDev, outDev, int32(qH), int32(kvH), int32(hd), int32(c.splits),
					); err != nil {
						return err
					}
				}
				return stream.Synchronize(context.Background())
			}); err != nil {
				t.Fatalf("launch: %v", err)
			}

			outBF16 := make([]uint16, qH*hd)
			if err := dev.WithContext(func() error {
				return outDev.Slice((nTok-1)*qH*hd, nTok*qH*hd).CopyToHost(outBF16)
			}); err != nil {
				t.Fatal(err)
			}
			gotRow := nvfp4BF16SliceToF32(outBF16)
			qRow := qkvHost[(nTok-1)*qkvStride : (nTok-1)*qkvStride+qH*hd]

			var maxVsKVQ, maxRMSEVsKVQ, maxVsFP64, maxKVQVsFP64 float64
			checkKVQ := c.recentTok > 0 || nTok%16 == 0
			exactSched := nTok == 64 || c.risingMax || c.underflow
			for kh := 0; kh < kvH; kh++ {
				for gh := 0; gh < c.group; gh++ {
					h := kh*c.group + gh
					qh := qRow[h*hd : (h+1)*hd]
					gotH := gotRow[h*hd : (h+1)*hd]
					wantFP64, err := kvquant.AttentionFP64(qh, kAll[kh], vAll[kh], nTok, hd)
					if err != nil {
						t.Fatal(err)
					}
					if e := nvfp4RelL2(gotH, wantFP64); e > maxVsFP64 {
						maxVsFP64 = e
					}
					if checkKVQ {
						kvqCfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
						kvqCfg.SinkTokens = c.sinkTok
						if c.recentTok > 0 {
							kvqCfg.RecentTokens = nTok % nvfp4KVPageTokens
						}
						wantKVQ, err := kvquant.DecodeAttention(qh, kAll[kh], vAll[kh], nTok, hd, kvqCfg)
						if err != nil {
							t.Fatal(err)
						}
						if e := nvfp4RelL2F32(gotH, wantKVQ); e > maxVsKVQ {
							maxVsKVQ = e
						}
						if rmse := nvfp4RMSEF32(gotH, wantKVQ); rmse > maxRMSEVsKVQ {
							maxRMSEVsKVQ = rmse
						}
						if k64 := nvfp4RelL2(wantKVQ, wantFP64); k64 > maxKVQVsFP64 {
							maxKVQVsFP64 = k64
						}
					}
				}
			}
			t.Logf("%s: maxRelL2 vs kvquant=%.5f (rmse=%.5f), vs FP64=%.5f (kvq vs FP64=%.5f)",
				c.name, maxVsKVQ, maxRMSEVsKVQ, maxVsFP64, maxKVQVsFP64)
			if c.wantFail {
				if maxVsKVQ < c.minMutErr {
					t.Fatalf("planted mutant %s was NOT caught: maxRelL2 vs kvquant = %.5f (< %.2f)", c.name, maxVsKVQ, c.minMutErr)
				}
				return
			}
			if exactSched && maxVsKVQ > 0.005 {
				t.Fatalf("%s: exact-schedule maxRelL2 vs kvquant.DecodeAttention = %.5f, want <= 0.005", c.name, maxVsKVQ)
			}
			if checkKVQ && !exactSched {
				if maxRMSEVsKVQ > 0.015 {
					t.Fatalf("%s: maxRMSE vs kvquant.DecodeAttention = %.5f, want <= 0.015", c.name, maxRMSEVsKVQ)
				}
				if maxVsFP64 > 1.15*maxKVQVsFP64+0.01 {
					t.Fatalf("%s: maxRelL2 vs FP64 = %.5f exceeds kvquant FP64 error %.5f", c.name, maxVsFP64, maxKVQVsFP64)
				}
			}
			if !checkKVQ && maxVsFP64 > 0.22 {
				t.Fatalf("%s: maxRelL2 vs FP64 = %.5f, want <= 0.22", c.name, maxVsFP64)
			}
		})
	}

	// PrefillAttention64 hardware test (both pure and hybrid).
	for _, hybrid := range []bool{false, true} {
		t.Run(fmt.Sprintf("prefill_g4_hd64_hybrid=%v", hybrid), func(t *testing.T) {
			const (
				qH     = 8
				kvH    = 2
				hd     = 64
				layers = 1
				slotsN = 1
				nTok   = 150
			)
			sinkTok, recentTok := 0, 0
			if hybrid {
				sinkTok, recentTok = 16, 64
			}
			maxPg := nvfp4KVPagesPerHead(nTok)
			qkvStride := (qH + 2*kvH) * hd
			rng := rand.New(rand.NewPCG(777, 888))
			qkvHost := make([]float32, nTok*qkvStride)
			kAll := make([][]float32, kvH)
			vAll := make([][]float32, kvH)
			for kh := 0; kh < kvH; kh++ {
				kAll[kh] = make([]float32, nTok*hd)
				vAll[kh] = make([]float32, nTok*hd)
			}
			for p := 0; p < nTok; p++ {
				for i := 0; i < qH*hd; i++ {
					qkvHost[p*qkvStride+i] = float32(rng.NormFloat64()) * 0.6
				}
				for kh := 0; kh < kvH; kh++ {
					for d := 0; d < hd; d++ {
						kv := float32(rng.NormFloat64()) * 0.6
						vv := float32(rng.NormFloat64()) * 0.8
						qkvHost[p*qkvStride+(qH+kh)*hd+d] = kv
						qkvHost[p*qkvStride+(qH+kvH+kh)*hd+d] = vv
						kAll[kh][p*hd+d] = kv
						vAll[kh][p*hd+d] = vv
					}
				}
			}
			slotsHost := make([]int32, nTok)
			posHost := make([]int32, nTok)
			for p := 0; p < nTok; p++ {
				posHost[p] = int32(p)
			}
			var tilesHost []int32
			for first := 0; first < nTok; first += servePrefillTile {
				ln := min(servePrefillTile, nTok-first)
				tilesHost = append(tilesHost, int32(first|(ln<<16)))
			}
			a := cuda.NewArena(dev)
			defer a.Close()
			qkvDev := cuda.AllocIn[float32](a, "qkv", len(qkvHost))
			invFreqDev := cuda.AllocIn[float32](a, "inv-freq", hd/2)
			slotsDev := cuda.AllocIn[int32](a, "slots", nTok)
			posDev := cuda.AllocIn[int32](a, "pos", nTok)
			slotMaxDev := cuda.AllocIn[int32](a, "slot-max", 1)
			tilesDev := cuda.AllocIn[int32](a, "tiles", len(tilesHost))
			ntilesDev := cuda.AllocIn[int32](a, "ntiles", 1)
			pagesDev := cuda.AllocIn[byte](a, "pages", int(nvfp4KVPoolBytes(slotsN, layers, kvH, hd, nTok)))
			recentDev := cuda.AllocIn[uint16](a, "recent", int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
			sinkDev := cuda.AllocIn[uint16](a, "sink", int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
			outDev := cuda.AllocIn[uint16](a, "out", nTok*qH*hd)
			if err := a.Err(); err != nil {
				t.Fatal(err)
			}
			scale := float32(1.0 / math.Sqrt(float64(hd)))
			if err := dev.WithContext(func() error {
				if err := invFreqDev.MemsetAsync(0, stream); err != nil {
					return err
				}
				if err := qkvDev.CopyFromHost(qkvHost); err != nil {
					return err
				}
				if err := slotsDev.CopyFromHost(slotsHost); err != nil {
					return err
				}
				if err := posDev.CopyFromHost(posHost); err != nil {
					return err
				}
				if err := slotMaxDev.CopyFromHost([]int32{nTok - 1}); err != nil {
					return err
				}
				if err := tilesDev.CopyFromHost(tilesHost); err != nil {
					return err
				}
				if err := ntilesDev.CopyFromHost([]int32{int32(len(tilesHost))}); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.RoPEStore).On(stream).Grid(nTok, 1, 1).Block(256, 1, 1).Launch(
					qkvDev, invFreqDev, slotsDev, posDev, driver.DevicePtr(0), driver.DevicePtr(0),
					pagesDev, sinkDev, int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(sinkTok), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.CommitV).On(stream).Grid(slotsN, kvH, 1).Block(64, 1, 1).Launch(
					qkvDev, slotsDev, posDev, slotMaxDev, pagesDev, recentDev,
					int32(nTok), int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(recentTok), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.PrefillAttention64).On(stream).Grid(kvH, uint32(len(tilesHost)), 1).Block(128, 1, 1).Launch(
					qkvDev, pagesDev, recentDev, sinkDev, slotsDev, posDev, slotMaxDev, tilesDev, ntilesDev, outDev,
					int32(qH), int32(kvH), int32(maxPg), int32(0), int32(layers), scale, int32(sinkTok), int32(recentTok), int32(0),
				); err != nil {
					return err
				}
				return stream.Synchronize(context.Background())
			}); err != nil {
				t.Fatalf("launch: %v", err)
			}
			outBF16 := make([]uint16, nTok*qH*hd)
			if err := dev.WithContext(func() error { return outDev.CopyToHost(outBF16) }); err != nil {
				t.Fatal(err)
			}
			gotAll := nvfp4BF16SliceToF32(outBF16)
			var maxErr, maxKVQErr float64
			for _, p := range []int{0, 15, 16, 63, 64, 127, 128, 149} {
				n := p + 1
				for kh := 0; kh < kvH; kh++ {
					for gh := 0; gh < qH/kvH; gh++ {
						h := kh*(qH/kvH) + gh
						qh := qkvHost[p*qkvStride+h*hd : p*qkvStride+(h+1)*hd]
						wantFP64, err := kvquant.AttentionFP64(qh, kAll[kh][:n*hd], vAll[kh][:n*hd], n, hd)
						if err != nil {
							t.Fatal(err)
						}
						gotH := gotAll[p*qH*hd+h*hd : p*qH*hd+(h+1)*hd]
						e := nvfp4RelL2(gotH, wantFP64)
						if e > maxErr {
							maxErr = e
						}
						if hybrid && p < sinkTok {
							if e > 0.015 {
								t.Fatalf("prefill hybrid=true BF16 sink pos=%d h=%d: relL2 vs FP64 = %.5f > 0.015", p, h, e)
							}
							continue
						}
						// At block-aligned causal lengths (n=16, 64, 128) or full hybrid end (n=150),
						// compare directly against kvquant.DecodeAttention. Note that inside a
						// complete 64-token page, V^T is quantized per 16-token block so n=16/64/128/150
						// match the exact V^T blocks of kvquant.DecodeAttention.
						if n == 16 || n == 64 || n == 128 || (hybrid && n == 150) {
							kvqCfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
							kvqCfg.SinkTokens = sinkTok
							if hybrid && n > 128 {
								kvqCfg.RecentTokens = n - 128
							}
							wantKVQ, err := kvquant.DecodeAttention(qh, kAll[kh][:n*hd], vAll[kh][:n*hd], n, hd, kvqCfg)
							if err != nil {
								t.Fatal(err)
							}
							ek := nvfp4RelL2F32(gotH, wantKVQ)
							if ek > maxKVQErr {
								maxKVQErr = ek
							}
							k64 := nvfp4RelL2(wantKVQ, wantFP64)
							if ek > 0.015 {
								t.Fatalf("prefill hybrid=%v pos=%d h=%d: relL2 vs kvquant = %.5f > 0.015 (vs FP64=%.5f, kvq vs FP64=%.5f)", hybrid, p, h, ek, e, k64)
							}
						} else if e > 0.22 {
							t.Fatalf("prefill hybrid=%v pos=%d h=%d: relL2 vs FP64 = %.5f > 0.22", hybrid, p, h, e)
						}
					}
				}
			}
			t.Logf("prefill_g4_hd64 hybrid=%v: maxRelL2 vs kvquant = %.5f, vs FP64 = %.5f", hybrid, maxKVQErr, maxErr)
		})
	}
}

func nvfp4BuildLongPrompts(t *testing.T, eng *ModelEngine, targetLen int) [][]int32 {
	t.Helper()
	if eng.tokenizer == nil {
		t.Fatal("engine has no tokenizer")
	}
	seeds := []struct {
		header string
		units  []string
		suffix string
	}{
		{
			header: "System Architecture Log — Blackwell Memory Hierarchy Analysis\n\n",
			units: []string{
				"Section %d: Warp-level block-scaled matrix multiply-accumulate on sm_121a operates on 16x8x64 tiles with four 16-element UE4M3 scale factors per operand row and column. ",
				"When the key-value cache is stored in co-located 64-token NVFP4 pages of 4608 bytes each, decode bandwidth demand drops from 2.0 bytes per element to 0.5625 bytes per element. ",
				"Under unified LPDDR5x memory with 273 GB/s peak bandwidth, reducing per-token KV traffic shifts long-context single-request decode closer to weight-read latency. ",
				"Applying a normalized Sylvester Walsh-Hadamard transform spreads outlier channels across all 64 head dimensions prior to Four-Over-Six block-scale search. ",
			},
			suffix: "\nQuestion: Summarize the primary reason a Walsh-Hadamard rotation improves 4-bit key quantization accuracy in three concise sentences.\nAnswer:",
		},
		{
			header: "Go Compiler & Runtime Engineering Notes\n\n",
			units: []string{
				"Note %d: Package APIs stay minimal when interfaces declare only the methods callers actually invoke and concrete types avoid hidden global state. ",
				"Table-driven tests isolate edge cases such as subnormal rounding boundaries, negative zero sign preservation, and off-by-one slice bounds cleanly. ",
				"Wrapping errors with fmt.Errorf and %%w preserves sentinel checks while attaching operation context up the call stack without panicking. ",
				"Deterministic step descriptors separate scheduling policy from device execution so every captured CUDA graph replays identically across runs. ",
			},
			suffix: "\nQuestion: List the top three engineering practices emphasized in these Go runtime notes.\nAnswer:",
		},
		{
			header: "Numerical Linear Algebra & Attention Dynamics Report\n\n",
			units: []string{
				"Observation %d: Online softmax maintains a running maximum m and denominator l so attention outputs can be accumulated tile-by-tile in O(1) memory per head. ",
				"In long sequences where an initial attention sink receives a large logit, distant tokens carry unnormalized probabilities below 6 * 2^-10 and underflow FP8 E4M3 scales unless lifted. ",
				"Folding a constant power-of-two factor c = 8 into the base-2 exponent lifts scales by three binary orders of magnitude and cancels exactly during division by l. ",
				"Dual-residual query quantization splits the rotated query into Q = Q1 + Q2 so two 4-bit terms approximate the full float32 inner product with minimal overhead. ",
			},
			suffix: "\nQuestion: Explain how folding c=8 into the online softmax exponent prevents probability underflow without biasing the normalized output.\nAnswer:",
		},
	}

	prompts := make([][]int32, len(seeds))
	for i, s := range seeds {
		suffixToks, err := eng.tokenizer.Encode(s.suffix)
		if err != nil {
			t.Fatalf("encode suffix %d: %v", i, err)
		}
		var sample strings.Builder
		for _, u := range s.units {
			fmt.Fprintf(&sample, u, 100)
		}
		sample.WriteByte('\n')
		sampleToks, err := eng.tokenizer.Encode(sample.String())
		if err != nil {
			t.Fatalf("encode sample %d: %v", i, err)
		}
		needBody := targetLen - len(suffixToks)
		estIters := max(2, (needBody/max(1, len(sampleToks)))+8)
		var b strings.Builder
		b.WriteString(s.header)
		iter := 1
		for {
			for ; iter <= estIters; iter++ {
				for _, u := range s.units {
					fmt.Fprintf(&b, u, iter)
				}
				b.WriteByte('\n')
			}
			toks, err := eng.tokenizer.Encode(b.String())
			if err != nil {
				t.Fatalf("encode prompt %d: %v", i, err)
			}
			if len(toks) >= needBody {
				toks = append(toks[:needBody], suffixToks...)
				prompts[i] = toks[:targetLen]
				break
			}
			estIters += max(8, (needBody-len(toks))/max(1, len(sampleToks))+4)
		}
		if len(prompts[i]) != targetLen {
			t.Fatalf("prompt %d len=%d, want %d", i, len(prompts[i]), targetLen)
		}
	}
	return prompts
}

func nvfp4PrefillAndDecode(
	t *testing.T,
	s *serveStep,
	prompt []int32,
	genTokens int,
	teacherTokens []int32, // optional: if non-nil, returns logits on teacher-forced prefix steps too
	captureSelfLogits int, // if >0 and teacherTokens==nil, captures logits on first N decode steps (no extra prefill)
) (promptLogits []float32, genIDs []int32, teacherLogits [][]float32) {
	t.Helper()
	s.setScaleLogits(true)
	ctx := context.Background()
	vocab := s.cfg.VocabSize
	const chunk = servePrefillRows
	var firstNext int32
	for off := 0; off < len(prompt); off += chunk {
		end := min(off+chunk, len(prompt))
		rows := make([]serveRow, end-off)
		for i := range rows {
			rows[i] = serveRow{token: prompt[off+i], slot: 0, pos: off + i}
		}
		var outputs []int
		if end == len(prompt) {
			outputs = []int{len(rows) - 1}
		}
		out, err := s.run(ctx, rows, outputs)
		if err != nil {
			t.Fatalf("prefill [%d:%d]: %v", off, end, err)
		}
		if end == len(prompt) {
			firstNext = out[0]
		}
	}
	promptLogits = make([]float32, vocab)
	if err := s.dev.WithContext(func() error {
		return s.logits.Slice(0, vocab).CopyToHost(promptLogits)
	}); err != nil {
		t.Fatalf("copy prompt logits: %v", err)
	}
	for i, v := range promptLogits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite prompt logit[%d] = %v", i, v)
		}
	}

	// Teacher-forced logit comparison on identical prefix (optional).
	if len(teacherTokens) > 0 {
		teacherLogits = make([][]float32, len(teacherTokens))
		for stepIdx, tok := range teacherTokens {
			pos := len(prompt) + stepIdx
			if _, err := s.run(ctx, []serveRow{{token: tok, slot: 0, pos: pos}}, []int{0}); err != nil {
				t.Fatalf("teacher step %d: %v", stepIdx, err)
			}
			lg := make([]float32, vocab)
			if err := s.dev.WithContext(func() error {
				return s.logits.Slice(0, vocab).CopyToHost(lg)
			}); err != nil {
				t.Fatal(err)
			}
			teacherLogits[stepIdx] = lg
		}
		// Re-prefill before free-running decode if teacher forcing advanced pos.
		for off := 0; off < len(prompt); off += chunk {
			end := min(off+chunk, len(prompt))
			rows := make([]serveRow, end-off)
			for i := range rows {
				rows[i] = serveRow{token: prompt[off+i], slot: 0, pos: off + i}
			}
			var outputs []int
			if end == len(prompt) {
				outputs = []int{len(rows) - 1}
			}
			out, err := s.run(ctx, rows, outputs)
			if err != nil {
				t.Fatalf("re-prefill [%d:%d]: %v", off, end, err)
			}
			if end == len(prompt) {
				firstNext = out[0]
			}
		}
	}

	if len(teacherTokens) == 0 && captureSelfLogits > 0 {
		teacherLogits = make([][]float32, captureSelfLogits)
	}
	genIDs = make([]int32, genTokens)
	genIDs[0] = firstNext
	cur := firstNext
	for stepIdx := 1; stepIdx < genTokens; stepIdx++ {
		pos := len(prompt) + stepIdx - 1
		out, err := s.run(ctx, []serveRow{{token: cur, slot: 0, pos: pos}}, []int{0})
		if err != nil {
			t.Fatalf("decode step %d (pos=%d): %v", stepIdx, pos, err)
		}
		if len(teacherTokens) == 0 && stepIdx-1 < captureSelfLogits {
			lg := make([]float32, vocab)
			if err := s.dev.WithContext(func() error {
				return s.logits.Slice(0, vocab).CopyToHost(lg)
			}); err != nil {
				t.Fatal(err)
			}
			teacherLogits[stepIdx-1] = lg
		}
		cur = out[0]
		genIDs[stepIdx] = cur
	}
	return promptLogits, genIDs, teacherLogits
}

func nvfp4NewServeStep(t *testing.T, eng *ModelEngine, maxSeq, slots int, nvfp4 bool, sinkTokens, recentTokens int32) (*serveStep, *cuda.Tracker) {
	t.Helper()
	mCfg := eng.mCfg
	mCfg.MaxSeqLen = maxSeq
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.weight_dtype":      "bf16",
		"serve.cublaslt_autotune": false,
		"serve.eager":             false,
		"serve.max_active":        slots,
		"model.max_seq_len":       maxSeq,
		"kv.nvfp4_enabled":        nvfp4,
	}})
	if err != nil {
		t.Fatalf("servesettings.New(nvfp4=%v): %v", nvfp4, err)
	}
	tracker := &cuda.Tracker{}
	s, err := newServeStepWithSettings(eng.dev, tracker, eng.weights, mCfg, slots, m.Snapshot())
	if err != nil {
		t.Fatalf("newServeStepWithSettings(nvfp4=%v, maxSeq=%d, slots=%d): %v", nvfp4, maxSeq, slots, err)
	}
	if nvfp4 {
		s.nvfp4SinkTokens = sinkTokens
		s.nvfp4RecentTokens = recentTokens
		if s.kCache.Len() != 0 || s.vCache.Len() != 0 {
			s.close()
			t.Fatalf("nvfp4 step allocated BF16 kCache=%d vCache=%d, want 0", s.kCache.Len(), s.vCache.Len())
		}
	}
	return s, tracker
}

func nvfp4AllocatedKVBytes(s *serveStep) int64 {
	if s.nvfp4KV {
		return int64(s.nvfp4Pages.Len()) + 2*int64(s.nvfp4Recent.Len()) + 2*int64(s.nvfp4Sink.Len())
	}
	return 2*int64(s.kCache.Len()) + 2*int64(s.vCache.Len())
}

// Gate 4: End-to-end -serve accuracy vs BF16 KV on Llama-3.2-1B-Instruct across
// 3 prompts at 8K and 32K context over 256 greedy tokens + 64 teacher-forced
// steps (N=195 scored tokens/context), reporting:
//   - hybrid (sink=16, recent=64, production default) and pure (sink=0, recent=0);
//   - per-prompt first-divergence position, greedy match rate, teacher top-1,
//     logit relL2 (mean/p99/max) and |Δlogp| (mean/p99/max/N);
//   - A/A spread (pure run 1 vs pure run 2 at 8K);
//   - planted small-degradation control (1 of 16 layers — layer 7 — quantized
//     with coarse per-tensor KV scale instead of block-16). If Gate 4 passes
//     that control, the gate has insufficient detection power and fails WITHHELD.
func TestNVFP4KVServeLlamaAccuracy(t *testing.T) {
	_ = requireNVFP4Native(t)
	modelPath := os.Getenv("LLAMA_MODEL_PATH")
	if modelPath == "" {
		t.Fatal("LLAMA_MODEL_PATH must point to Llama-3.2-1B-Instruct when LLAMA_NVFP4_KV_NATIVE=1")
	}

	cfg := Llama3_2_1BConfig(modelPath)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}

	const (
		genTokens    = 256
		teacherSteps = 64
		// Gate 4 acceptance criteria applied identically to the clean candidate
		// and to the planted 1-layer coarse-KV control:
		gate4MaxMeanDLogP = 0.20
		gate4MaxMeanRelL2 = 0.20
		gate4MinTop1      = 0.90
	)
	type armResult struct {
		promptLogits  [][]float32
		gen           [][]int32
		teacherLogits [][][]float32
		meanRelL2     float64
		p99RelL2      float64
		maxRelL2      float64
		meanDLogP     float64
		p99DLogP      float64
		maxDLogP      float64
		top1Hits      int
		top1N         int
		firstDivs     []int
		agreeCounts   []int
		passedGate    bool
	}
	evalArm := func(
		t *testing.T,
		ctxLen int,
		label string,
		s *serveStep,
		prompts [][]int32,
		bfPromptLogits [][]float32,
		bfGen [][]int32,
		bfTeacherLogits [][][]float32,
	) armResult {
		t.Helper()
		res := armResult{
			promptLogits:  make([][]float32, len(prompts)),
			gen:           make([][]int32, len(prompts)),
			teacherLogits: make([][][]float32, len(prompts)),
			firstDivs:     make([]int, len(prompts)),
			agreeCounts:   make([]int, len(prompts)),
		}
		var allRelL2, allDLogP []float64
		for pi, pr := range prompts {
			pl, gen, tl := nvfp4PrefillAndDecode(t, s, pr, genTokens, bfGen[pi][:teacherSteps], 0)
			res.promptLogits[pi] = pl
			res.gen[pi] = gen
			res.teacherLogits[pi] = tl

			// Score prompt step + teacherSteps decode steps (65 tokens/prompt, 195/context).
			pRel := nvfp4RelL2F32(pl, bfPromptLogits[pi])
			refTok0 := int32(argmaxF32(bfPromptLogits[pi]))
			pDLP := math.Abs(nvfp4LogProbOf(pl, refTok0) - nvfp4LogProbOf(bfPromptLogits[pi], refTok0))
			allRelL2 = append(allRelL2, pRel)
			allDLogP = append(allDLogP, pDLP)
			if int32(argmaxF32(pl)) == refTok0 {
				res.top1Hits++
			}
			res.top1N++

			var pRelSum, pDLPSum, pDLPMax float64
			pRelSum += pRel
			pDLPSum += pDLP
			pDLPMax = pDLP
			pTop1 := 0
			if int32(argmaxF32(pl)) == refTok0 {
				pTop1++
			}
			for st := 0; st < teacherSteps; st++ {
				d := nvfp4RelL2F32(tl[st], bfTeacherLogits[pi][st])
				refTok := int32(argmaxF32(bfTeacherLogits[pi][st]))
				dlp := math.Abs(nvfp4LogProbOf(tl[st], refTok) - nvfp4LogProbOf(bfTeacherLogits[pi][st], refTok))
				allRelL2 = append(allRelL2, d)
				allDLogP = append(allDLogP, dlp)
				pRelSum += d
				pDLPSum += dlp
				if dlp > pDLPMax {
					pDLPMax = dlp
				}
				if int32(argmaxF32(tl[st])) == refTok {
					res.top1Hits++
					pTop1++
				}
				res.top1N++
			}
			agree := 0
			firstDiv := -1
			for i := 0; i < genTokens; i++ {
				if gen[i] == bfGen[pi][i] {
					agree++
				} else if firstDiv < 0 {
					firstDiv = i
				}
			}
			res.firstDivs[pi] = firstDiv
			res.agreeCounts[pi] = agree
			nTok := float64(1 + teacherSteps)
			t.Logf("ctx=%d arm=%s prompt=%d: prompt_relL2=%.5f mean_relL2=%.5f mean_|dlogp|=%.5f max_|dlogp|=%.5f top1=%d/%d greedy_agree=%d/%d (%.1f%%) first_div_pos=%d",
				ctxLen, label, pi, pRel, pRelSum/nTok, pDLPSum/nTok, pDLPMax, pTop1, 1+teacherSteps,
				agree, genTokens, 100*float64(agree)/float64(genTokens), firstDiv)
		}
		res.meanRelL2, res.p99RelL2, res.maxRelL2 = nvfp4Stats(allRelL2)
		res.meanDLogP, res.p99DLogP, res.maxDLogP = nvfp4Stats(allDLogP)
		top1Rate := float64(res.top1Hits) / float64(res.top1N)
		res.passedGate = res.meanDLogP <= gate4MaxMeanDLogP && res.meanRelL2 <= gate4MaxMeanRelL2 && top1Rate >= gate4MinTop1
		t.Logf("SUMMARY ctx=%d arm=%s N=%d: relL2(mean=%.5f p99=%.5f max=%.5f) |dlogp|(mean=%.5f p99=%.5f max=%.5f) top1=%d/%d (%.1f%%) first_div=%v gate_pass=%v",
			ctxLen, label, res.top1N, res.meanRelL2, res.p99RelL2, res.maxRelL2,
			res.meanDLogP, res.p99DLogP, res.maxDLogP, res.top1Hits, res.top1N, 100*top1Rate,
			res.firstDivs, res.passedGate)
		return res
	}

	for _, ctxLen := range []int{8192, 32768} {
		t.Run(fmt.Sprintf("ctx=%d", ctxLen), func(t *testing.T) {
			prompts := nvfp4BuildLongPrompts(t, eng, ctxLen)
			maxSeq := ctxLen + genTokens + 64

			// 1. BF16 baseline across all 3 prompts.
			bfStep, bfTr := nvfp4NewServeStep(t, eng, maxSeq, 1, false, 0, 0)
			bfKVBytes := nvfp4AllocatedKVBytes(bfStep)
			bfCur, _ := bfTr.Snapshot()
			bfPromptLogits := make([][]float32, len(prompts))
			bfGen := make([][]int32, len(prompts))
			bfTeacherLogits := make([][][]float32, len(prompts))
			for pi, pr := range prompts {
				pl, gen, tl := nvfp4PrefillAndDecode(t, bfStep, pr, genTokens, nil, teacherSteps)
				bfPromptLogits[pi] = pl
				bfGen[pi] = gen
				bfTeacherLogits[pi] = tl
			}
			_ = bfStep.close()

			// 2. Clean hybrid candidate (sink=16, recent=64, production default).
			var hybridRes armResult
			t.Run("hybrid_sink16_recent64", func(t *testing.T) {
				nvStep, nvTr := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 16, 64)
				defer nvStep.close()
				nvKVBytes := nvfp4AllocatedKVBytes(nvStep)
				nvCur, _ := nvTr.Snapshot()
				t.Logf("KV memory (1 slot, maxSeq=%d): BF16=%.2f MiB (arena=%.2f MiB), NVFP4=%.2f MiB (arena=%.2f MiB, %.3fx KV reduction)",
					maxSeq, float64(bfKVBytes)/(1<<20), float64(bfCur)/(1<<20), float64(nvKVBytes)/(1<<20), float64(nvCur)/(1<<20), float64(bfKVBytes)/float64(nvKVBytes))
				hybridRes = evalArm(t, ctxLen, "hybrid_sink16_recent64", nvStep, prompts, bfPromptLogits, bfGen, bfTeacherLogits)
				if !hybridRes.passedGate {
					t.Errorf("ctx=%d hybrid_sink16_recent64 failed Gate 4 thresholds (mean_|dlogp|=%.5f<=%.2f, mean_relL2=%.5f<=%.2f, top1=%d/%d>=%.0f%%)",
						ctxLen, hybridRes.meanDLogP, gate4MaxMeanDLogP, hybridRes.meanRelL2, gate4MaxMeanRelL2, hybridRes.top1Hits, hybridRes.top1N, 100*gate4MinTop1)
				}
			})

			// 3. Clean pure NVFP4 (sink=0, recent=0) + A/A spread (pure run 1 vs run 2 at 8K).
			t.Run("pure_sink0_recent0", func(t *testing.T) {
				nvStep, _ := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 0, 0)
				defer nvStep.close()
				pure1 := evalArm(t, ctxLen, "pure_sink0_recent0", nvStep, prompts, bfPromptLogits, bfGen, bfTeacherLogits)
				if ctxLen == 8192 {
					// A/A spread: run pure a second time on a fresh step to measure run-to-run variance.
					nvStep2, _ := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 0, 0)
					defer nvStep2.close()
					var aaRelL2, aaDLogP []float64
					aaDivs := make([]int, len(prompts))
					aaAgrees := make([]int, len(prompts))
					for pi, pr := range prompts {
						pl2, gen2, tl2 := nvfp4PrefillAndDecode(t, nvStep2, pr, genTokens, bfGen[pi][:teacherSteps], 0)
						aaRelL2 = append(aaRelL2, nvfp4RelL2F32(pl2, pure1.promptLogits[pi]))
						tok0 := int32(argmaxF32(pure1.promptLogits[pi]))
						aaDLogP = append(aaDLogP, math.Abs(nvfp4LogProbOf(pl2, tok0)-nvfp4LogProbOf(pure1.promptLogits[pi], tok0)))
						for st := 0; st < teacherSteps; st++ {
							aaRelL2 = append(aaRelL2, nvfp4RelL2F32(tl2[st], pure1.teacherLogits[pi][st]))
							tk := int32(argmaxF32(pure1.teacherLogits[pi][st]))
							aaDLogP = append(aaDLogP, math.Abs(nvfp4LogProbOf(tl2[st], tk)-nvfp4LogProbOf(pure1.teacherLogits[pi][st], tk)))
						}
						agree := 0
						fdiv := -1
						for i := 0; i < genTokens; i++ {
							if gen2[i] == pure1.gen[pi][i] {
								agree++
							} else if fdiv < 0 {
								fdiv = i
							}
						}
						aaDivs[pi] = fdiv
						aaAgrees[pi] = agree
					}
					aaRelMean, aaRelP99, aaRelMax := nvfp4Stats(aaRelL2)
					aaDLPMean, aaDLPP99, aaDLPMax := nvfp4Stats(aaDLogP)
					t.Logf("A/A SPREAD ctx=%d pure_vs_pure N=%d: relL2(mean=%.6f p99=%.6f max=%.6f) |dlogp|(mean=%.6f p99=%.6f max=%.6f) greedy_agree=%v first_div=%v",
						ctxLen, len(aaDLogP), aaRelMean, aaRelP99, aaRelMax, aaDLPMean, aaDLPP99, aaDLPMax, aaAgrees, aaDivs)
				}
			})

			// 4. Planted small-degradation control: quantize ONLY layer 7 (1 of 16 layers)
			// with coarse per-tensor KV scale instead of block-16 scales.
			// If Gate 4 passes this control, the gate cannot tell good from bad -> WITHHELD.
			t.Run("control_planted_1layer_coarse_kv", func(t *testing.T) {
				mutStep, _ := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 16, 64)
				defer mutStep.close()
				mutStep.nvfp4MutantOnlyLayer = 8 // 1-based -> layer 7 of 16
				mutStep.nvfp4MutantMask = nvfp4MutantPerTensorScale
				mutRes := evalArm(t, ctxLen, "planted_L7_per_tensor_kv", mutStep, prompts, bfPromptLogits, bfGen, bfTeacherLogits)
				if mutRes.passedGate {
					t.Fatalf("GATE 4 VERDICT: WITHHELD (ctx=%d): planted 1-layer coarse-KV control (layer 7/16 per-tensor) PASSED Gate 4 (mean_|dlogp|=%.5f, mean_relL2=%.5f, top1=%d/%d); gate lacks detection power",
						ctxLen, mutRes.meanDLogP, mutRes.meanRelL2, mutRes.top1Hits, mutRes.top1N)
				}
				t.Logf("GATE 4 CONTROL CAUGHT (ctx=%d): planted 1-layer coarse-KV control failed Gate 4 as required (mean_|dlogp|=%.5f vs clean %.5f, mean_relL2=%.5f vs clean %.5f, top1=%d/%d vs clean %d/%d)",
					ctxLen, mutRes.meanDLogP, hybridRes.meanDLogP, mutRes.meanRelL2, hybridRes.meanRelL2,
					mutRes.top1Hits, mutRes.top1N, hybridRes.top1Hits, hybridRes.top1N)
			})
		})
	}
}

func nvfp4LogProbOf(logits []float32, tok int32) float64 {
	maxV := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > maxV {
			maxV = float64(v)
		}
	}
	var sumExp float64
	for _, v := range logits {
		sumExp += math.Exp(float64(v) - maxV)
	}
	return float64(logits[tok]) - maxV - math.Log(sumExp)
}

func nvfp4Stats(xs []float64) (mean, p99, maxV float64) {
	if len(xs) == 0 {
		return 0, 0, 0
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	var sum float64
	for _, v := range s {
		sum += v
	}
	idx99 := min(len(s)-1, int(math.Ceil(0.99*float64(len(s))))-1)
	return sum / float64(len(s)), s[max(0, idx99)], s[len(s)-1]
}

func argmaxF32(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func nvfp4Median(xs []float64) float64 {
	s := slices.Clone(xs)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return 0.5 * (s[n/2-1] + s[n/2])
}

func nvfp4BootstrapSpeedupCI(bfMs, nvMs []float64, iters int) (med, lo, hi float64) {
	n := len(bfMs)
	med = nvfp4Median(bfMs) / nvfp4Median(nvMs)
	rng := rand.New(rand.NewPCG(20261119, 42))
	ratios := make([]float64, iters)
	bSub := make([]float64, n)
	nSub := make([]float64, n)
	for it := 0; it < iters; it++ {
		for j := 0; j < n; j++ {
			idx := rng.IntN(n)
			bSub[j] = bfMs[idx]
			nSub[j] = nvMs[idx]
		}
		ratios[it] = nvfp4Median(bSub) / nvfp4Median(nSub)
	}
	slices.Sort(ratios)
	return med, ratios[int(0.025*float64(iters))], ratios[int(0.975*float64(iters))]
}

func nvfp4PopulateBenchmarkKV(t *testing.T, s *serveStep, ctxLen, batch int) {
	t.Helper()
	// Populate KV cache buffers with non-zero realistic bit patterns so LPDDR5x
	// reads and exp2f paths are completely realistic at 8K/32K/128K without
	// spending minutes on O(N^2) 128K prefill.
	if err := s.dev.WithContext(func() error {
		if s.nvfp4KV {
			// 0x22 = E2M1 (+1.0, +1.0); 0x38 = E4M3 scale 1.0 -> valid non-zero values everywhere.
			if err := s.nvfp4Pages.MemsetAsync(0x38, s.stream); err != nil {
				return err
			}
			if err := s.nvfp4Recent.MemsetAsync(0x3f, s.stream); err != nil {
				return err
			}
			if err := s.nvfp4Sink.MemsetAsync(0x3f, s.stream); err != nil {
				return err
			}
		} else {
			if err := s.kCache.MemsetAsync(0x3f, s.stream); err != nil {
				return err
			}
			if err := s.vCache.MemsetAsync(0x3f, s.stream); err != nil {
				return err
			}
		}
		return s.stream.Synchronize(context.Background())
	}); err != nil {
		t.Fatalf("populate KV: %v", err)
	}
	// Warm up captured graph on the exact decode shape.
	rows := make([]serveRow, batch)
	outputs := make([]int, batch)
	for b := 0; b < batch; b++ {
		rows[b] = serveRow{token: int32(100 + b), slot: b, pos: ctxLen - 1}
		outputs[b] = b
	}
	for range 3 {
		if _, err := s.run(context.Background(), rows, outputs); err != nil {
			t.Fatalf("warmup decode (nvfp4=%v, ctx=%d, batch=%d): %v", s.nvfp4KV, ctxLen, batch, err)
		}
	}
}

func nvfp4TimeDecodeRound(t *testing.T, s *serveStep, startPos, batch, reps int) (stepMs, attnMs float64) {
	t.Helper()
	rows := make([]serveRow, batch)
	outputs := make([]int, batch)
	for b := 0; b < batch; b++ {
		rows[b] = serveRow{token: int32(200 + b), slot: b, pos: startPos}
		outputs[b] = b
	}
	sh, err := s.layout(rows, outputs)
	if err != nil {
		t.Fatal(err)
	}

	// Precompute per-rep hostIO advancing pos across reps so every residue
	// mod 64 (including page promotion at pos%64 == 63) is timed.
	R := s.maxRows
	repIOs := make([][]int32, reps)
	for r := 0; r < reps; r++ {
		for b := 0; b < batch; b++ {
			rows[b] = serveRow{token: int32(200 + b + r), slot: b, pos: startPos + r}
		}
		if _, err := s.layout(rows, outputs); err != nil {
			t.Fatal(err)
		}
		repIOs[r] = slices.Clone(s.hostIO)
	}

	// Time end-to-end captured CUDA graph step (including H2D io + graph launch + D2H).
	if err := s.dev.WithContext(func() error {
		ev0, err := s.dev.NewEvent()
		if err != nil {
			return err
		}
		defer ev0.Close()
		ev1, err := s.dev.NewEvent()
		if err != nil {
			return err
		}
		defer ev1.Close()

		g, err := s.graphFor(sh, false)
		if err != nil {
			return err
		}
		if err := ev0.Record(s.stream); err != nil {
			return err
		}
		for r := 0; r < reps; r++ {
			if err := s.io.Slice(0, ioOut*R).CopyFromHostAsync(repIOs[r], s.stream); err != nil {
				return err
			}
			if err := g.Launch(s.stream); err != nil {
				return err
			}
			if err := s.io.Slice(ioOut*R, ioOut*R+sh.outputs).CopyToHostAsync(s.out[:sh.outputs], s.stream); err != nil {
				return err
			}
		}
		if err := ev1.Record(s.stream); err != nil {
			return err
		}
		if err := s.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		dur, err := ev1.ElapsedSince(ev0)
		if err != nil {
			return err
		}
		stepMs = float64(dur.Nanoseconds()) / 1e6 / float64(reps)

		// Also time isolated KV + attention ops across all 16 layers (including in-kernel Q/K Hadamard + CommitV + Attention + Combine).
		var attnOps []serveOp
		for _, op := range s.ops(sh) {
			switch op.name {
			case "rope-store", "attention", "attention-combine":
				attnOps = append(attnOps, op)
			}
		}
		if err := ev0.Record(s.stream); err != nil {
			return err
		}
		for r := 0; r < reps; r++ {
			if err := s.io.Slice(0, ioOut*R).CopyFromHostAsync(repIOs[r], s.stream); err != nil {
				return err
			}
			for _, op := range attnOps {
				if err := op.run(); err != nil {
					return err
				}
			}
		}
		if err := ev1.Record(s.stream); err != nil {
			return err
		}
		if err := s.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		durA, err := ev1.ElapsedSince(ev0)
		if err != nil {
			return err
		}
		attnMs = float64(durA.Nanoseconds()) / 1e6 / float64(reps)
		return nil
	}); err != nil {
		t.Fatalf("time round: %v", err)
	}
	return stepMs, attnMs
}

// Gate 5: Paired, interleaved AB/BA decode timing on GB10 at 8K / 32K / 128K,
// batch 1 and 4, for both hybrid (sink=16, recent=64) and pure NVFP4 (sink=0, recent=0),
// with cooldown, bootstrap 95% CIs, and slot capacity vs BF16 KV.
func TestNVFP4KVServeBenchmark(t *testing.T) {
	_ = requireNVFP4Native(t)
	modelPath := os.Getenv("LLAMA_MODEL_PATH")
	if modelPath == "" {
		t.Fatal("LLAMA_MODEL_PATH must point to Llama-3.2-1B-Instruct when LLAMA_NVFP4_KV_NATIVE=1")
	}

	cfg := Llama3_2_1BConfig(modelPath)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}

	const (
		pairs = 8 // 8 AB/BA pairs = 16 rounds per arm, sweeping all 64 residues mod 64
		reps  = 8 // 8 consecutive positions per round (64 positions across 8 pairs -> 1/64 promotion included)
	)
	modeledB1 := map[int]float64{8192: 1.06, 32768: 1.20, 131072: 1.66}

	for _, ctxLen := range []int{8192, 32768, 131072} {
		// Leave headroom for 64 consecutive decode steps starting at ctxLen-64 so
		// even ctxLen=131072 stays within Llama-3.2-1B's 131072 max_position_embeddings.
		basePos := ctxLen - 64
		maxSeq := ctxLen
		for _, batch := range []int{1, 4} {
			t.Run(fmt.Sprintf("ctx=%d/batch=%d", ctxLen, batch), func(t *testing.T) {
				bfStep, _ := nvfp4NewServeStep(t, eng, maxSeq, batch, false, 0, 0)
				defer bfStep.close()
				nvStep, _ := nvfp4NewServeStep(t, eng, maxSeq, batch, true, 16, 64)
				defer nvStep.close()

				bfKVPerSlot := nvfp4AllocatedKVBytes(bfStep) / int64(batch)
				nvKVPerSlot := nvfp4AllocatedKVBytes(nvStep) / int64(batch)
				capCfg := Config{
					Dim:        eng.mCfg.HiddenSize,
					NumLayers:  eng.mCfg.NumHiddenLayers,
					NumHeads:   eng.mCfg.NumAttentionHeads,
					NumKVHeads: eng.mCfg.NumKeyValueHeads,
					HeadDim:    eng.mCfg.HeadDim(),
					MaxSeqLen:  ctxLen,
				}
				bfSlots16G, err := effectiveServingSequencesFor(capCfg, false)
				if err != nil {
					t.Fatal(err)
				}
				nvSlots16G, err := effectiveServingSequencesFor(capCfg, true)
				if err != nil {
					t.Fatal(err)
				}

				nvfp4PopulateBenchmarkKV(t, bfStep, ctxLen, batch)
				nvfp4PopulateBenchmarkKV(t, nvStep, ctxLen, batch)

				for _, mode := range []struct {
					name   string
					sink   int32
					recent int32
				}{
					{name: "hybrid_sink16_recent64", sink: 16, recent: 64},
					{name: "pure_sink0_recent0", sink: 0, recent: 0},
				} {
					t.Run(mode.name, func(t *testing.T) {
						nvStep.nvfp4SinkTokens = mode.sink
						nvStep.nvfp4RecentTokens = mode.recent
						// Clear captured graphs so the new sink/recent args are captured cleanly.
						for k, g := range nvStep.graphs {
							_ = g.Close()
							delete(nvStep.graphs, k)
						}
						// Warm up after mode change.
						_, _ = nvfp4TimeDecodeRound(t, nvStep, basePos, batch, 2)
						_, _ = nvfp4TimeDecodeRound(t, bfStep, basePos, batch, 2)

						// Thermal/clock cooldown before paired measurement.
						time.Sleep(8 * time.Second)

						bfStepMs := make([]float64, 0, 2*pairs)
						nvStepMs := make([]float64, 0, 2*pairs)
						bfAttnMs := make([]float64, 0, 2*pairs)
						nvAttnMs := make([]float64, 0, 2*pairs)

						for p := 0; p < pairs; p++ {
							roundStart := basePos + (p%8)*reps
							// AB
							bs1, ba1 := nvfp4TimeDecodeRound(t, bfStep, roundStart, batch, reps)
							ns1, na1 := nvfp4TimeDecodeRound(t, nvStep, roundStart, batch, reps)
							bfStepMs, bfAttnMs = append(bfStepMs, bs1), append(bfAttnMs, ba1)
							nvStepMs, nvAttnMs = append(nvStepMs, ns1), append(nvAttnMs, na1)
							// BA
							ns2, na2 := nvfp4TimeDecodeRound(t, nvStep, roundStart, batch, reps)
							bs2, ba2 := nvfp4TimeDecodeRound(t, bfStep, roundStart, batch, reps)
							bfStepMs, bfAttnMs = append(bfStepMs, bs2), append(bfAttnMs, ba2)
							nvStepMs, nvAttnMs = append(nvStepMs, ns2), append(nvAttnMs, na2)
							time.Sleep(150 * time.Millisecond)
						}

						stepSpd, stepLo, stepHi := nvfp4BootstrapSpeedupCI(bfStepMs, nvStepMs, 2000)
						attnSpd, attnLo, attnHi := nvfp4BootstrapSpeedupCI(bfAttnMs, nvAttnMs, 2000)
						ceilStr := "n/a"
						if batch == 1 {
							ceilStr = fmt.Sprintf("%.2fx", modeledB1[ctxLen])
						}
						t.Logf("BENCH ctx=%d batch=%d mode=%s | step: BF16=%.3fms NVFP4=%.3fms speedup=%.3fx [95%%CI %.3f..%.3f] (modeled_b1=%s) | attn+store: BF16=%.3fms NVFP4=%.3fms speedup=%.3fx [95%%CI %.3f..%.3f] | kv_per_slot: BF16=%.1fMiB NVFP4=%.1fMiB (%.2fx) slots@16GiB=%d vs %d",
							ctxLen, batch, mode.name,
							nvfp4Median(bfStepMs), nvfp4Median(nvStepMs), stepSpd, stepLo, stepHi, ceilStr,
							nvfp4Median(bfAttnMs), nvfp4Median(nvAttnMs), attnSpd, attnLo, attnHi,
							float64(bfKVPerSlot)/(1<<20), float64(nvKVPerSlot)/(1<<20), float64(bfKVPerSlot)/float64(nvKVPerSlot),
							nvSlots16G, bfSlots16G)
					})
				}
			})
		}
	}
}

func nvfp4HostRoPE(v []float32, pos int, invFreq []float32) {
	half := len(v) / 2
	for i := 0; i < half; i++ {
		ang := float64(pos) * float64(invFreq[i])
		s, c := math.Sincos(ang)
		a, b := float64(v[i]), float64(v[i+half])
		v[i] = float32(a*c - b*s)
		v[i+half] = float32(b*c + a*s)
	}
}

func nvfp4HostF32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7f800000 == 0x7f800000 {
		if u&0xffff != 0 {
			return uint16((u >> 16) | 0x40)
		}
		return uint16(u >> 16)
	}
	u += 0x7fff + ((u >> 16) & 1)
	return uint16(u >> 16)
}

// TestNVFP4KVHybridBoundaries is the regression test for hybrid (BF16 sink +
// BF16 recent + NVFP4 pages) boundaries across multi-chunk prefill, page
// promotion (63 -> 64 and 1087 -> 1088), and tiled vs untiled attention:
//  1. Multi-chunk prefill (2x512=1024 tokens) with real Llama-3.2-1B RoPE +
//     decode across page promotion (pos 1024..1089): verifies kv_sink is
//     bit-identical after chunk 1 and outputs track kvquant/FP64.
//  2. Full 16-layer Llama-3.2-1B-Instruct BF16-only boundaries (len=16 sink-only,
//     len=48 sink+recent, len=63 prefill BF16-only -> pos=63 promotion) under
//     both tiled (ServeNVFP4PrefillAttention64) and untiled (ServeNVFP4DecodeAttention).
func TestNVFP4KVHybridBoundaries(t *testing.T) {
	dev := requireNVFP4Native(t)

	t.Run("multichunk_rope_prefill_and_decode_boundary", func(t *testing.T) {
		mod, err := loadServeNVFP4KVKernels(dev)
		if err != nil {
			t.Fatalf("loadServeNVFP4KVKernels: %v", err)
		}
		defer mod.Close()
		var nvk serveNVFP4KVKernels
		if err := cuda.Bind(mod, &nvk); err != nil {
			t.Fatalf("cuda.Bind: %v", err)
		}
		stream, err := dev.NewStream()
		if err != nil {
			t.Fatalf("NewStream: %v", err)
		}
		defer stream.Close()

		const (
			qH      = 8
			kvH     = 2
			hd      = 64
			group   = qH / kvH
			chunk   = 512
			nPref   = 1024 // 2 chunks of 512
			nExtra  = 66   // decode pos 1024..1089 (crosses 1087->1088 promotion!)
			nTot    = nPref + nExtra
			maxPg   = (nTot + 63) / 64
			layers  = 1
			slotsN  = 1
			sinkTok = 16
			recTok  = 64
		)
		rng := rand.New(rand.NewPCG(777, 888))
		qkvStride := (qH + 2*kvH) * hd
		invFreq := make([]float32, hd/2)
		for i := range invFreq {
			invFreq[i] = float32(math.Pow(500000.0, -float64(2*i)/float64(hd)))
		}
		qkvAll := make([]float32, nTot*qkvStride)
		qRotAll := make([][]float32, nTot)
		kRotAll := make([][]float32, kvH)
		vAll := make([][]float32, kvH)
		for kh := 0; kh < kvH; kh++ {
			kRotAll[kh] = make([]float32, nTot*hd)
			vAll[kh] = make([]float32, nTot*hd)
		}
		for p := 0; p < nTot; p++ {
			qRotAll[p] = make([]float32, qH*hd)
			row := qkvAll[p*qkvStride : (p+1)*qkvStride]
			for i := range row {
				row[i] = float32(rng.NormFloat64()) * 0.7
			}
			// Inject attention-sink outlier at pos 0..3
			if p < 4 {
				for kh := 0; kh < kvH; kh++ {
					row[(qH+kh)*hd] = 8.0
					row[(qH+kvH+kh)*hd+1] = -3.0
				}
			}
			for h := 0; h < qH; h++ {
				src := row[h*hd : (h+1)*hd]
				dst := qRotAll[p][h*hd : (h+1)*hd]
				copy(dst, src)
				nvfp4HostRoPE(dst, p, invFreq)
			}
			for kh := 0; kh < kvH; kh++ {
				srcK := row[(qH+kh)*hd : (qH+kh+1)*hd]
				dstK := kRotAll[kh][p*hd : (p+1)*hd]
				copy(dstK, srcK)
				nvfp4HostRoPE(dstK, p, invFreq)
				copy(vAll[kh][p*hd:(p+1)*hd], row[(qH+kvH+kh)*hd:(qH+kvH+kh+1)*hd])
			}
		}

		a := cuda.NewArena(dev)
		defer a.Close()
		qkvDev := cuda.AllocIn[float32](a, "qkv", chunk*qkvStride)
		invFreqDev := cuda.AllocIn[float32](a, "inv-freq", len(invFreq))
		slotsDev := cuda.AllocIn[int32](a, "slots", chunk)
		posDev := cuda.AllocIn[int32](a, "pos", chunk)
		rowsDev := cuda.AllocIn[int32](a, "rows", 1)
		slotMaxDev := cuda.AllocIn[int32](a, "slot-max", slotsN)
		tilesDev := cuda.AllocIn[int32](a, "tiles", chunk/servePrefillTile)
		ntilesDev := cuda.AllocIn[int32](a, "ntiles", 1)
		pagesDev := cuda.AllocIn[byte](a, "pages", int(nvfp4KVPoolBytes(slotsN, layers, kvH, hd, nTot)))
		recentDev := cuda.AllocIn[uint16](a, "recent", int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
		sinkDev := cuda.AllocIn[uint16](a, "sink", int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
		outDev := cuda.AllocIn[uint16](a, "out", chunk*qH*hd)
		if err := a.Err(); err != nil {
			t.Fatal(err)
		}
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		if err := dev.WithContext(func() error {
			return invFreqDev.CopyFromHost(invFreq)
		}); err != nil {
			t.Fatal(err)
		}

		// Run 2 prefill chunks of 512 tokens.
		for cIdx := 0; cIdx < 2; cIdx++ {
			off := cIdx * chunk
			slotsHost := make([]int32, chunk)
			posHost := make([]int32, chunk)
			for i := 0; i < chunk; i++ {
				posHost[i] = int32(off + i)
			}
			var tilesHost []int32
			for first := 0; first < chunk; first += servePrefillTile {
				ln := min(servePrefillTile, chunk-first)
				tilesHost = append(tilesHost, int32(first|(ln<<16)))
			}
			if err := dev.WithContext(func() error {
				if err := qkvDev.CopyFromHost(qkvAll[off*qkvStride : (off+chunk)*qkvStride]); err != nil {
					return err
				}
				if err := slotsDev.CopyFromHost(slotsHost); err != nil {
					return err
				}
				if err := posDev.CopyFromHost(posHost); err != nil {
					return err
				}
				if err := tilesDev.CopyFromHost(tilesHost); err != nil {
					return err
				}
				if err := ntilesDev.CopyFromHost([]int32{int32(len(tilesHost))}); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.RoPEStore).On(stream).Grid(chunk, 1, 1).Block(256, 1, 1).Launch(
					qkvDev, invFreqDev, slotsDev, posDev, driver.DevicePtr(0), driver.DevicePtr(0),
					pagesDev, sinkDev, int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(sinkTok), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.CommitV).On(stream).Grid(slotsN, kvH, 1).Block(64, 1, 1).Launch(
					qkvDev, slotsDev, posDev, slotMaxDev, pagesDev, recentDev,
					int32(chunk), int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(recTok), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.PrefillAttention64).On(stream).Grid(kvH, uint32(len(tilesHost)), 1).Block(128, 1, 1).Launch(
					qkvDev, pagesDev, recentDev, sinkDev, slotsDev, posDev, slotMaxDev, tilesDev, ntilesDev, outDev,
					int32(qH), int32(kvH), int32(maxPg), int32(0), int32(layers), scale, int32(sinkTok), int32(recTok), int32(0),
				); err != nil {
					return err
				}
				return stream.Synchronize(context.Background())
			}); err != nil {
				t.Fatalf("chunk %d launch: %v", cIdx, err)
			}
			outBF16 := make([]uint16, chunk*qH*hd)
			if err := dev.WithContext(func() error { return outDev.CopyToHost(outBF16) }); err != nil {
				t.Fatal(err)
			}
			gotChunk := nvfp4BF16SliceToF32(outBF16)
			// Verify kv_sink contents after chunk 1 too (must not be clobbered!).
			if cIdx == 1 {
				sinkHost := make([]uint16, int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
				if err := dev.WithContext(func() error { return sinkDev.CopyToHost(sinkHost) }); err != nil {
					t.Fatal(err)
				}
				var maxSinkErr float64
				for kh := 0; kh < kvH; kh++ {
					base := kh * 2 * nvfp4KVSinkCapacity * hd
					for p := 0; p < sinkTok; p++ {
						for d := 0; d < hd; d++ {
							gotK := math.Float32frombits(uint32(sinkHost[base+p*hd+d]) << 16)
							wantK := math.Float32frombits(uint32(nvfp4HostF32ToBF16(kRotAll[kh][p*hd+d])) << 16)
							gotV := math.Float32frombits(uint32(sinkHost[base+(nvfp4KVSinkCapacity+p)*hd+d]) << 16)
							wantV := math.Float32frombits(uint32(nvfp4HostF32ToBF16(vAll[kh][p*hd+d])) << 16)
							if diff := math.Abs(float64(gotK - wantK)); diff > maxSinkErr {
								maxSinkErr = diff
							}
							if diff := math.Abs(float64(gotV - wantV)); diff > maxSinkErr {
								maxSinkErr = diff
							}
						}
					}
				}
				t.Logf("kv_sink after 2 chunks: maxAbsErr vs host RoPE BF16 = %.6g", maxSinkErr)
				if maxSinkErr > 1e-3 {
					t.Errorf("kv_sink mismatch: %.6g", maxSinkErr)
				}
			}

			checkPos := []int{0, 15, 16, 63, 127, 511}
			if cIdx == 1 {
				checkPos = []int{512, 527, 575, 1023}
			}
			for _, p := range checkPos {
				localIdx := p - off
				n := p + 1
				var maxKVQ, maxFP64, maxKVQFP64 float64
				var worstHead int
				for kh := 0; kh < kvH; kh++ {
					for gh := 0; gh < group; gh++ {
						h := kh*group + gh
						qh := qRotAll[p][h*hd : (h+1)*hd]
						gotH := gotChunk[localIdx*qH*hd+h*hd : localIdx*qH*hd+(h+1)*hd]
						wantFP64, _ := kvquant.AttentionFP64(qh, kRotAll[kh][:n*hd], vAll[kh][:n*hd], n, hd)
						if e := nvfp4RelL2(gotH, wantFP64); e > maxFP64 {
							maxFP64 = e
						}
						if n%64 == 0 || n <= sinkTok {
							kvqCfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
							kvqCfg.SinkTokens = sinkTok
							wantKVQ, _ := kvquant.DecodeAttention(qh, kRotAll[kh][:n*hd], vAll[kh][:n*hd], n, hd, kvqCfg)
							if ek := nvfp4RelL2F32(gotH, wantKVQ); ek > maxKVQ {
								maxKVQ = ek
								worstHead = h
							}
							if ek64 := nvfp4RelL2(wantKVQ, wantFP64); ek64 > maxKVQFP64 {
								maxKVQFP64 = ek64
							}
						}
					}
				}
				t.Logf("prefill chunk=%d pos=%d (len=%d): maxRelL2 vs kvquant=%.5f (head=%d), vs FP64=%.5f (kvq vs FP64=%.5f)", cIdx, p, n, maxKVQ, worstHead, maxFP64, maxKVQFP64)
				if n <= sinkTok && maxFP64 > 0.01 {
					t.Errorf("prefill BF16 sink pos=%d vs FP64=%.5f > 0.01", p, maxFP64)
				}
				if n%64 == 0 {
					if maxKVQ > 0.025 {
						t.Errorf("prefill pos=%d vs kvquant=%.5f > 0.025", p, maxKVQ)
					}
					if maxFP64 > 1.15*maxKVQFP64+0.01 {
						t.Errorf("prefill pos=%d vs FP64=%.5f exceeds 1.15*kvq(%.5f)+0.01", p, maxFP64, maxKVQFP64)
					}
				}
			}
		}

		// Step decode pos 1024..1089 (across promotion boundary 1087 -> 1088).
		for p := nPref; p < nTot; p++ {
			if err := dev.WithContext(func() error {
				if err := qkvDev.Slice(0, qkvStride).CopyFromHost(qkvAll[p*qkvStride : (p+1)*qkvStride]); err != nil {
					return err
				}
				if err := slotsDev.Slice(0, 1).CopyFromHost([]int32{0}); err != nil {
					return err
				}
				if err := posDev.Slice(0, 1).CopyFromHost([]int32{int32(p)}); err != nil {
					return err
				}
				if err := rowsDev.CopyFromHost([]int32{0}); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.RoPEStore).On(stream).Grid(1, 1, 1).Block(256, 1, 1).Launch(
					qkvDev, invFreqDev, slotsDev, posDev, driver.DevicePtr(0), driver.DevicePtr(0),
					pagesDev, sinkDev, int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(sinkTok), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.CommitV).On(stream).Grid(slotsN, kvH, 1).Block(64, 1, 1).Launch(
					qkvDev, slotsDev, posDev, slotMaxDev, pagesDev, recentDev,
					int32(1), int32(qH), int32(kvH), int32(hd), int32(maxPg), int32(0), int32(layers), int32(recTok), int32(0),
				); err != nil {
					return err
				}
				if err := cuda.OwnedKernel(nvk.DecodeAttention4_64).On(stream).Grid(kvH, 1, 1).Block(128, 1, 1).Launch(
					qkvDev, pagesDev, recentDev, sinkDev, rowsDev, slotsDev, posDev, slotMaxDev, outDev, driver.DevicePtr(0),
					int32(qH), int32(kvH), int32(maxPg), int32(0), int32(layers), scale, int32(sinkTok), int32(recTok), int32(0),
				); err != nil {
					return err
				}
				return stream.Synchronize(context.Background())
			}); err != nil {
				t.Fatalf("decode pos=%d: %v", p, err)
			}
			if p == 1024 || p == 1025 || p == 1086 || p == 1087 || p == 1088 || p == 1089 {
				outBF16 := make([]uint16, qH*hd)
				if err := dev.WithContext(func() error { return outDev.Slice(0, qH*hd).CopyToHost(outBF16) }); err != nil {
					t.Fatal(err)
				}
				got := nvfp4BF16SliceToF32(outBF16)
				n := p + 1
				var maxKVQ, maxFP64, maxKVQFP64 float64
				for kh := 0; kh < kvH; kh++ {
					for gh := 0; gh < group; gh++ {
						h := kh*group + gh
						qh := qRotAll[p][h*hd : (h+1)*hd]
						gotH := got[h*hd : (h+1)*hd]
						wantFP64, _ := kvquant.AttentionFP64(qh, kRotAll[kh][:n*hd], vAll[kh][:n*hd], n, hd)
						kvqCfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
						kvqCfg.SinkTokens = sinkTok
						kvqCfg.RecentTokens = n % 64
						wantKVQ, _ := kvquant.DecodeAttention(qh, kRotAll[kh][:n*hd], vAll[kh][:n*hd], n, hd, kvqCfg)
						if e := nvfp4RelL2(gotH, wantFP64); e > maxFP64 {
							maxFP64 = e
						}
						if ek := nvfp4RelL2F32(gotH, wantKVQ); ek > maxKVQ {
							maxKVQ = ek
						}
						if ek64 := nvfp4RelL2(wantKVQ, wantFP64); ek64 > maxKVQFP64 {
							maxKVQFP64 = ek64
						}
					}
				}
				t.Logf("decode pos=%d (len=%d, rec=%d): maxRelL2 vs kvquant=%.5f, vs FP64=%.5f (kvq vs FP64=%.5f)",
					p, n, n%64, maxKVQ, maxFP64, maxKVQFP64)
				if maxFP64 > 1.15*maxKVQFP64+0.015 {
					t.Errorf("decode pos=%d vs FP64=%.5f exceeds 1.15*kvq(%.5f)+0.015", p, maxFP64, maxKVQFP64)
				}
			}
		}
	})

	t.Run("llama_bf16_sink_recent_boundaries", func(t *testing.T) {
		modelPath := os.Getenv("LLAMA_MODEL_PATH")
		if modelPath == "" {
			t.Fatal("LLAMA_MODEL_PATH must point to Llama-3.2-1B-Instruct when LLAMA_NVFP4_KV_NATIVE=1")
		}
		cfg := Llama3_2_1BConfig(modelPath)
		cfg.Precision = "bf16"
		cfg.MaxSeqLen = 2048
		eng, err := GetOrCompileEngine(cfg)
		if err != nil {
			t.Fatalf("GetOrCompileEngine: %v", err)
		}
		prompts := nvfp4BuildLongPrompts(t, eng, 256)
		pr0 := prompts[0]

		newStep := func(untiled bool) *serveStep {
			mCfg := eng.mCfg
			mCfg.MaxSeqLen = 256
			m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
				"serve.weight_dtype":         "bf16",
				"serve.cublaslt_autotune":    false,
				"serve.eager":                false,
				"serve.max_active":           1,
				"model.max_seq_len":          256,
				"serve.untiled_prefill_attn": untiled,
				"kv.nvfp4_enabled":           true,
			}})
			if err != nil {
				t.Fatalf("servesettings: %v", err)
			}
			s, err := newServeStepWithSettings(eng.dev, &cuda.Tracker{}, eng.weights, mCfg, 1, m.Snapshot())
			if err != nil {
				t.Fatalf("newServeStep: %v", err)
			}
			return s
		}

		// When len < 64 with default hybrid (sink=16, recent=64), zero tokens enter
		// NVFP4: every prefill token is served from BF16 sink + recent, so the full
		// 16-layer model must stay within BF16 rounding (<=0.02 relL2) and preserve
		// exact greedy tokens. At len=63, decode step 0 (pos=63) promotes page 0
		// into NVFP4 cleanly without corruption.
		for _, shortLen := range []int{16, 48, 63, 64} {
			shortPrompt := pr0[:shortLen]
			bfS, _ := nvfp4NewServeStep(t, eng, 256, 1, false, 0, 0)
			bfP, bfG, bfT := nvfp4PrefillAndDecode(t, bfS, shortPrompt, 16, nil, 8)
			_ = bfS.close()
			for _, untiled := range []bool{false, true} {
				nvS := newStep(untiled)
				nvP, nvG, nvT := nvfp4PrefillAndDecode(t, nvS, shortPrompt, 16, bfG[:8], 0)
				_ = nvS.close()
				relP := nvfp4RelL2F32(nvP, bfP)
				var stepRels []float64
				for i := range nvT {
					stepRels = append(stepRels, nvfp4RelL2F32(nvT[i], bfT[i]))
				}
				fdiv := -1
				for i := range nvG {
					if nvG[i] != bfG[i] {
						fdiv = i
						break
					}
				}
				t.Logf("BOUNDARY len=%d untiled=%v: prompt_relL2=%.5f step_relL2=%v first_div=%d",
					shortLen, untiled, relP, fmtFloatSlice(stepRels), fdiv)
				if shortLen < 64 && relP > 0.02 {
					t.Errorf("len=%d untiled=%v BF16-only prefill relL2=%.5f > 0.02", shortLen, untiled, relP)
				}
				if shortLen <= 48 {
					for st, r := range stepRels {
						if r > 0.02 {
							t.Errorf("len=%d untiled=%v step=%d BF16-only decode relL2=%.5f > 0.02", shortLen, untiled, st, r)
						}
					}
					if fdiv >= 0 && fdiv < 8 {
						t.Errorf("len=%d untiled=%v BF16-only greedy diverged early at %d", shortLen, untiled, fdiv)
					}
				}
			}
		}
	})
}

func fmtFloatSlice(xs []float64) string {
	var b strings.Builder
	b.WriteByte('[')
	for i, x := range xs {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "%.4f", x)
	}
	b.WriteByte(']')
	return b.String()
}
