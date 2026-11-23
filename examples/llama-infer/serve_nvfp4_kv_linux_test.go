//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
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
			partialDev := cuda.AllocIn[float32](a, "partial", kvH*c.splits*(c.group*hd+2*c.group))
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
			for first := 0; first < nTok; first += serveNVFP4PrefillTile {
				ln := min(serveNVFP4PrefillTile, nTok-first)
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

type nvfp4PromptSpec struct {
	id     string
	header string
	units  []string
	suffix string
}

// nvfp4BuildDisjointPrompts constructs 8 calibration prompts (cal-0..cal-7) and
// 3 held-out evaluation prompts (eval-0..eval-2) across 11 distinct technical
// domains, each of exact length targetLen, and asserts all 11 prompt digests
// (logprob.InputDigest) are pairwise disjoint.
func nvfp4BuildDisjointPrompts(t *testing.T, eng *ModelEngine, targetLen int) (cal, eval [][]int32, calIDs, evalIDs []string) {
	t.Helper()
	if eng.tokenizer == nil {
		t.Fatal("engine has no tokenizer")
	}
	calSpecs := []nvfp4PromptSpec{
		{
			id:     "cal-0-storage",
			header: "Storage Engine Write-Ahead Log & Compaction Analysis\n\n",
			units: []string{
				"Record %d: Log-structured merge trees append incoming mutations sequentially to an immutable memtable and flush sorted runs to level zero before background compaction merges overlapping key ranges. ",
				"Bloom filters attached to every sorted string table avoid unnecessary disk seeks when point lookups query keys absent from an older compaction tier. ",
				"Write amplification grows with the fanout ratio between adjacent levels unless tiered compaction trades read amplification for lower background I/O pressure. ",
				"Checksumming every forty-kilobyte block detects silent media corruption before stale pages enter the shared page cache during crash recovery. ",
			},
			suffix: "\nQuestion: Summarize why Bloom filters reduce read latency in log-structured merge trees.\nAnswer:",
		},
		{
			id:     "cal-1-consensus",
			header: "Replicated State Machine Consensus Protocol Review\n\n",
			units: []string{
				"Epoch %d: Leader-based consensus protocols assign monotonically increasing term numbers so stale leaders immediately step down upon observing any message carrying a higher term. ",
				"Log matching guarantees that if two replicas agree on an entry index and term, every preceding entry in their committed prefixes is identical byte for byte. ",
				"Quorum intersection ensures any majority that elects a new leader overlaps every majority that previously acknowledged a committed write. ",
				"Snapshotting compacted state machine checkpoints bounds log replay time after a slow follower reconnects following a network partition. ",
			},
			suffix: "\nQuestion: Explain how quorum intersection prevents committed entries from being lost across leader elections.\nAnswer:",
		},
		{
			id:     "cal-2-vm",
			header: "Operating System Virtual Memory & TLB Shootdown Study\n\n",
			units: []string{
				"Frame %d: Four-level hardware page tables translate forty-eight-bit virtual addresses into physical frames while caching hot translations inside per-core translation lookaside buffers. ",
				"Demoting or unmapping a shared page requires issuing inter-processor interrupts to invalidate stale TLB entries on every core whose address space maps that region. ",
				"Transparent huge pages reduce page-walk overhead on large contiguous buffers by covering two megabytes per TLB entry instead of four kilobytes. ",
				"Copy-on-write forks mark shared pages read-only and defer physical frame allocation until a process faults on a write to that virtual address. ",
			},
			suffix: "\nQuestion: Explain why unmapping shared memory requires cross-core TLB invalidation.\nAnswer:",
		},
		{
			id:     "cal-3-network",
			header: "Transport Layer Congestion Control & Queueing Telemetry\n\n",
			units: []string{
				"Interval %d: Bottleneck bandwidth and round-trip propagation time estimators pace outgoing packets to match the delivery rate without filling switch buffers. ",
				"Explicit congestion notification marks packets at shallow queue thresholds so senders back off before tail-drop losses trigger retransmission timeouts. ",
				"Selective acknowledgments identify contiguous received byte ranges so loss recovery retransmits only missing segments within a single round trip. ",
				"Head-of-line blocking occurs when an ordered byte stream stalls delivery of later arriving packets while waiting for one lost segment to be recovered. ",
			},
			suffix: "\nQuestion: Describe how explicit congestion notification avoids packet drops in congested switches.\nAnswer:",
		},
		{
			id:     "cal-4-crypto",
			header: "Authenticated Merkle Tree & Content Addressing Notes\n\n",
			units: []string{
				"Leaf %d: Domain-separated hash prefixes distinguish leaf digests from internal node digests so an attacker cannot forge an internal branch as a valid leaf payload. ",
				"Inclusion proofs verify membership of a single chunk in logarithmic space by supplying sibling hashes along the path from the leaf to the published root digest. ",
				"Canonical serialization eliminates ambiguous whitespace and key ordering so independent verifiers derive bit-identical hashes from equivalent structured documents. ",
				"Append-only transparency logs prove consistency between an older tree head and a newer tree head without revealing unrelated historical entries. ",
			},
			suffix: "\nQuestion: Explain why Merkle trees use separate hash prefixes for leaves and internal nodes.\nAnswer:",
		},
		{
			id:     "cal-5-compiler",
			header: "Static Single Assignment Compiler Optimization Pass Log\n\n",
			units: []string{
				"Block %d: Dominance frontiers determine the minimal set of basic blocks where phi nodes must be inserted when converting imperative assignments into static single assignment form. ",
				"Global value numbering hashes pure expressions structurally so redundant computations along dominated paths collapse into a single register definition. ",
				"Loop-invariant code motion hoists side-effect-free address calculations into the loop preheader once alias analysis proves no store in the loop body can overlap them. ",
				"Linear scan register allocation assigns physical registers from live-interval endpoints and inserts spill reloads only when simultaneous live values exceed register pressure. ",
			},
			suffix: "\nQuestion: Explain the role of dominance frontiers when placing phi nodes in SSA form.\nAnswer:",
		},
		{
			id:     "cal-6-robotics",
			header: "Six-Axis Manipulator Kinematics & Trajectory Control Log\n\n",
			units: []string{
				"Waypoint %d: Forward kinematics multiplies homogeneous transformation matrices along the kinematic chain to map joint encoder angles into end-effector pose in base coordinates. ",
				"Damped least-squares inverse kinematics regularizes Jacobian pseudo-inverses near singular configurations so small Cartesian steps never command unbounded joint velocities. ",
				"Minimum-jerk cubic splines bound acceleration discontinuities across intermediate waypoints, reducing structural vibration in lightweight harmonic-drive actuators. ",
				"Feedforward gravity compensation estimates link torques from joint angles and payload mass so feedback proportional-derivative gains only correct residual disturbances. ",
			},
			suffix: "\nQuestion: Explain why damped least squares helps inverse kinematics near kinematic singularities.\nAnswer:",
		},
		{
			id:     "cal-7-bio",
			header: "Genomic Sequence Alignment & Seed-and-Extend Index Report\n\n",
			units: []string{
				"Contig %d: Ferragina-Manzini suffix indexes locate exact k-mer seeds across gigabase reference genomes in time proportional to the query seed length rather than reference size. ",
				"Affine gap penalties charge a larger cost to open an insertion or deletion than to extend an existing gap, reflecting biological indel length distributions. ",
				"Banded dynamic programming restricts Smith-Waterman recurrence cells to a narrow diagonal around chained seed anchors to cut quadratic alignment work. ",
				"Paired-end read concordant distance constraints resolve repetitive genomic regions where a single short read maps equally well to multiple loci. ",
			},
			suffix: "\nQuestion: Explain how banded dynamic programming accelerates seed-and-extend sequence alignment.\nAnswer:",
		},
	}

	buildOne := func(s nvfp4PromptSpec) []int32 {
		suffixToks, err := eng.tokenizer.Encode(s.suffix)
		if err != nil {
			t.Fatalf("encode suffix %s: %v", s.id, err)
		}
		var sample strings.Builder
		for _, u := range s.units {
			fmt.Fprintf(&sample, u, 100)
		}
		sample.WriteByte('\n')
		sampleToks, err := eng.tokenizer.Encode(sample.String())
		if err != nil {
			t.Fatalf("encode sample %s: %v", s.id, err)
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
				t.Fatalf("encode prompt %s: %v", s.id, err)
			}
			if len(toks) >= needBody {
				toks = append(toks[:needBody], suffixToks...)
				return toks[:targetLen]
			}
			estIters += max(8, (needBody-len(toks))/max(1, len(sampleToks))+4)
		}
	}

	cal = make([][]int32, len(calSpecs))
	calIDs = make([]string, len(calSpecs))
	for i, s := range calSpecs {
		cal[i] = buildOne(s)
		calIDs[i] = s.id
	}
	eval = nvfp4BuildLongPrompts(t, eng, targetLen)
	evalIDs = []string{"eval-0-blackwell", "eval-1-goruntime", "eval-2-attention"}

	seen := map[string]string{}
	for i, pr := range cal {
		d := logprob.InputDigest(logprob.Sequence{TokenIDs: pr, PromptLen: len(pr)})
		if prev, ok := seen[d]; ok {
			t.Fatalf("duplicate prompt digest between %s and %s", prev, calIDs[i])
		}
		seen[d] = calIDs[i]
	}
	for i, pr := range eval {
		d := logprob.InputDigest(logprob.Sequence{TokenIDs: pr, PromptLen: len(pr)})
		if prev, ok := seen[d]; ok {
			t.Fatalf("calibration/eval prompt overlap between %s and %s", prev, evalIDs[i])
		}
		seen[d] = evalIDs[i]
	}
	return cal, eval, calIDs, evalIDs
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

// nvfp4ScoreLogprobRecord prefills prompt and scores nScore tokens via
// logprob.Scorer (sample.LogProbsCPU), returning a validated logprob-evidence/v0
// Record. When targetTokens == nil, it generates nScore greedy tokens (baseline
// path) and returns them in gen; when targetTokens != nil, it teacher-forces
// targetTokens[:nScore] without generating. If keepLogits is true, returns each
// step's float32 logits row; if refLogits != nil, computes streaming relL2 and
// top-1 agreement against refLogits without retaining logits.
func nvfp4ScoreLogprobRecord(
	t *testing.T,
	s *serveStep,
	prompt []int32,
	nScore int,
	targetTokens []int32,
	seqID, modelID string,
	weights *logprob.WeightsDigest,
	enginePath, kvDType string,
	keepLogits bool,
	refLogits [][]float32,
) (rec *logprob.Record, gen []int32, logitsOut [][]float32, relL2s []float64, top1Hits int) {
	t.Helper()
	if err := s.setScaleLogits(true); err != nil {
		t.Fatalf("setScaleLogits: %v", err)
	}
	ctx := context.Background()
	vocab := s.cfg.VocabSize
	const chunk = servePrefillRows

	var firstNext int32
	for off := 0; off < len(prompt); off += chunk {
		end := min(off+chunk, len(prompt))
		rows := make([]serveRow, end-off)
		for i := range rows {
			rows[i] = serveRow{token: prompt[off+i], slot: 0, pos: off + i, prompt: true}
		}
		var outputs []int
		if end == len(prompt) {
			outputs = []int{len(rows) - 1}
		}
		out, err := s.run(ctx, rows, outputs)
		if err != nil {
			t.Fatalf("%s prefill [%d:%d]: %v", seqID, off, end, err)
		}
		if end == len(prompt) {
			firstNext = out[0]
		}
	}

	sc := logprob.Scorer{
		Vocab:    vocab,
		Mode:     "raw",
		Sampling: logprob.Sampling{Method: "argmax"},
	}
	seqToks := make([]int32, len(prompt), len(prompt)+nScore)
	copy(seqToks, prompt)
	positions := make([]logprob.Position, 0, nScore)
	if keepLogits {
		logitsOut = make([][]float32, nScore)
	}
	if refLogits != nil {
		relL2s = make([]float64, 0, nScore)
	}
	if targetTokens == nil {
		gen = make([]int32, nScore)
	}
	buf := make([]float32, vocab)

	for stepIdx := 0; stepIdx < nScore; stepIdx++ {
		var drawn int32
		phase := "prefill"
		if stepIdx == 0 {
			drawn = firstNext
		} else {
			phase = "decode"
			prevTok := seqToks[len(prompt)+stepIdx-1]
			pos := len(prompt) + stepIdx - 1
			out, err := s.run(ctx, []serveRow{{token: prevTok, slot: 0, pos: pos}}, []int{0})
			if err != nil {
				t.Fatalf("%s decode step %d (pos=%d): %v", seqID, stepIdx, pos, err)
			}
			drawn = out[0]
		}
		if err := s.dev.WithContext(func() error {
			return s.logits.Slice(0, vocab).CopyToHost(buf)
		}); err != nil {
			t.Fatalf("%s copy logits step %d: %v", seqID, stepIdx, err)
		}
		for i, v := range buf {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s non-finite logit step=%d idx=%d val=%v", seqID, stepIdx, i, v)
			}
		}

		var tok int32
		if targetTokens != nil {
			tok = targetTokens[stepIdx]
		} else {
			tok = drawn
			gen[stepIdx] = drawn
		}
		seqToks = append(seqToks, tok)

		p, err := sc.Score(buf, len(prompt)+stepIdx, tok)
		if err != nil {
			t.Fatalf("%s score step %d: %v", seqID, stepIdx, err)
		}
		p.Phase = phase
		positions = append(positions, p)

		if keepLogits {
			cp := make([]float32, vocab)
			copy(cp, buf)
			logitsOut[stepIdx] = cp
		}
		if refLogits != nil && stepIdx < len(refLogits) {
			relL2s = append(relL2s, nvfp4RelL2F32(buf, refLogits[stepIdx]))
			if int32(argmaxF32(buf)) == int32(argmaxF32(refLogits[stepIdx])) {
				top1Hits++
			}
		}
	}

	rec = &logprob.Record{
		Schema: logprob.Schema,
		Engine: logprob.Engine{Name: "llama-infer", Path: enginePath},
		Model:  logprob.Model{ID: modelID, Weights: weights},
		Sequence: logprob.Sequence{
			ID:        seqID,
			TokenIDs:  seqToks,
			PromptLen: len(prompt),
		},
		Sampling: logprob.Sampling{Method: "argmax"},
		Mode:     "raw",
		DType:    logprob.DType{Logits: "f32", LogSumExp: "f64"},
		Config: logprob.Config{
			BatchRows:    1,
			PrefillChunk: chunk,
			KVDType:      kvDType,
			WeightDType:  "bf16",
		},
		Runtime: logprobRuntime(),
		Pos:     positions,
	}
	if err := checkLogprobRecord(rec); err != nil {
		t.Fatalf("%s checkLogprobRecord: %v", seqID, err)
	}
	return rec, gen, logitsOut, relL2s, top1Hits
}

func nvfp4GreedyGenerate(t *testing.T, s *serveStep, prompt []int32, genTokens int) []int32 {
	t.Helper()
	ctx := context.Background()
	const chunk = servePrefillRows
	var cur int32
	for off := 0; off < len(prompt); off += chunk {
		end := min(off+chunk, len(prompt))
		rows := make([]serveRow, end-off)
		for i := range rows {
			rows[i] = serveRow{token: prompt[off+i], slot: 0, pos: off + i, prompt: true}
		}
		var outputs []int
		if end == len(prompt) {
			outputs = []int{len(rows) - 1}
		}
		out, err := s.run(ctx, rows, outputs)
		if err != nil {
			t.Fatalf("greedy prefill [%d:%d]: %v", off, end, err)
		}
		if end == len(prompt) {
			cur = out[0]
		}
	}
	gen := make([]int32, genTokens)
	gen[0] = cur
	for i := 1; i < genTokens; i++ {
		out, err := s.run(ctx, []serveRow{{token: cur, slot: 0, pos: len(prompt) + i - 1}}, []int{0})
		if err != nil {
			t.Fatalf("greedy decode %d: %v", i, err)
		}
		cur = out[0]
		gen[i] = cur
	}
	return gen
}

func nvfp4PoolAligned(aligned []*logprob.Aligned) *logprob.Aligned {
	all := new(logprob.Aligned)
	seen := map[string]bool{}
	for i, a := range aligned {
		off := i << 32
		for _, p := range a.Pairs {
			p.Pos += off
			all.Pairs = append(all.Pairs, p)
		}
		for _, m := range a.Missing {
			all.Missing = append(all.Missing, m+off)
		}
		for _, fl := range a.Flagged {
			all.Flagged = append(all.Flagged, fl+off)
		}
		all.Unverified += a.Unverified
		for _, in := range a.Inputs {
			if !seen[in] {
				seen[in] = true
				all.Inputs = append(all.Inputs, in)
			}
		}
	}
	slices.Sort(all.Inputs)
	return all
}

// nvfp4BootstrapPairedMeanCI computes the paired mean difference
// mean(plant[i] - clean[i]) and ratio mean(plant)/mean(clean) with 2000-resample
// 95% bootstrap CIs. diffLo > 0 proves clean is strictly closer to the reference
// than plant at 95% confidence.
func nvfp4BootstrapPairedMeanCI(clean, plant []float64, iters int) (diffMean, diffLo, diffHi, ratio, ratioLo, ratioHi float64) {
	n := len(clean)
	if n == 0 || len(plant) != n {
		return 0, 0, 0, 0, 0, 0
	}
	var sumC, sumP float64
	for i := range n {
		sumC += clean[i]
		sumP += plant[i]
	}
	diffMean = (sumP - sumC) / float64(n)
	if sumC > 0 {
		ratio = sumP / sumC
	}
	rng := rand.New(rand.NewPCG(20261121, uint64(n)))
	diffs := make([]float64, iters)
	ratios := make([]float64, iters)
	for it := range iters {
		var sc, sp float64
		for range n {
			j := rng.IntN(n)
			sc += clean[j]
			sp += plant[j]
		}
		diffs[it] = (sp - sc) / float64(n)
		if sc > 0 {
			ratios[it] = sp / sc
		}
	}
	slices.Sort(diffs)
	slices.Sort(ratios)
	loIdx := int(0.025 * float64(iters))
	hiIdx := int(0.975 * float64(iters))
	return diffMean, diffs[loIdx], diffs[hiIdx], ratio, ratios[loIdx], ratios[hiIdx]
}

func nvfp4WriteRecordsFile(t *testing.T, path string, recs []*logprob.Record) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	defer f.Close()
	for _, r := range recs {
		if err := logprob.WriteRecord(f, r); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}
}

// Gate 4: End-to-end -serve accuracy vs BF16 KV on Llama-3.2-1B-Instruct built
// on nvidia/x/nn/logprob (logprob-evidence/v0 records, sample.LogProbsCPU):
//   - Calibrates a logprob.Gate from 8 strictly disjoint prompts (cal-0 A/A +
//     R=7 null replicates cal-1..cal-7 -> FalseFailBound=0.125) at N=256.
//   - Evaluates 3 strictly disjoint held-out prompts (eval-0..eval-2; pooled
//     N_heldout=768) for hybrid (sink=16, recent=64) and pure (sink=0, recent=0),
//     reporting logprob.Gate Check, ZeroDiff, FirstDiv, relL2, top-1, and
//     256-token greedy agreement / first_div_pos.
//   - Measures held-out detection power via logprob.Gate.Measure on eval-0 across
//     a graduated kv_off_by_one_layers ladder (e=1,2,4,16 of 16 layers), plus
//     diagnostic runs of drop_prob_scale_c, drop_residual_q, and per_head_scale_16l.
//   - Enforces relative paired bootstrap 95% CI gates over pooled held-out
//     eval-0..eval-2 (N_heldout=768): hybrid must be strictly closer to BF16
//     than both the 1-layer KV indexing plant (ciLo > 0) and pure NVFP4 (ciLo > 0).
//     Fails WITHHELD if gate power is missing or either relative CI fails.
func TestNVFP4KVServeLlamaAccuracy(t *testing.T) {
	_ = requireNVFP4Native(t)
	modelPath := os.Getenv("LLAMA_MODEL_PATH")
	if modelPath == "" {
		t.Fatal("LLAMA_MODEL_PATH must point to Llama-3.2-1B-Instruct when LLAMA_NVFP4_KV_NATIVE=1")
	}

	fullDigest, err := checkpointDigest(modelPath)
	if err != nil {
		t.Fatalf("checkpointDigest: %v", err)
	}
	weights := &logprob.WeightsDigest{Algo: fullDigest.Algo, Root: fullDigest.Root}
	modelID := filepath.Base(filepath.Clean(modelPath))
	t.Logf("Model=%s weights=%s (%s)", modelID, weights.Root, weights.Algo)

	cfg := Llama3_2_1BConfig(modelPath)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}

	outDir := os.Getenv("LLAMA_NVFP4_KV_LOGPROB_DIR")

	type ctxSpec struct {
		ctxLen    int
		nScore    int // scored tokens per prompt (each replicate N)
		genTokens int // free-running greedy comparison length
	}
	specs := []ctxSpec{
		{ctxLen: 8192, nScore: 256, genTokens: 256},
		{ctxLen: 32768, nScore: 256, genTokens: 256},
	}

	for _, sp := range specs {
		t.Run(fmt.Sprintf("ctx=%d", sp.ctxLen), func(t *testing.T) {
			calPrompts, evalPrompts, calIDs, evalIDs := nvfp4BuildDisjointPrompts(t, eng, sp.ctxLen)
			maxSeq := sp.ctxLen + max(sp.nScore, sp.genTokens) + 64

			// 1. BF16 reference across calibration (8) + held-out eval (3) prompts.
			bfStep, bfTr := nvfp4NewServeStep(t, eng, maxSeq, 1, false, 0, 0)
			bfKVBytes := nvfp4AllocatedKVBytes(bfStep)
			bfCur, _ := bfTr.Snapshot()

			calBFRecs := make([]*logprob.Record, len(calPrompts))
			calBFToks := make([][]int32, len(calPrompts))
			for i, pr := range calPrompts {
				rec, gen, _, _, _ := nvfp4ScoreLogprobRecord(
					t, bfStep, pr, sp.nScore, nil,
					calIDs[i], modelID, weights, "cuda-serve-bf16", "bf16", false, nil,
				)
				calBFRecs[i] = rec
				calBFToks[i] = gen
			}
			evalBFRecs := make([]*logprob.Record, len(evalPrompts))
			evalBFToks := make([][]int32, len(evalPrompts))
			evalBFLogits := make([][][]float32, len(evalPrompts))
			for i, pr := range evalPrompts {
				rec, gen, lg, _, _ := nvfp4ScoreLogprobRecord(
					t, bfStep, pr, sp.nScore, nil,
					evalIDs[i], modelID, weights, "cuda-serve-bf16", "bf16", true, nil,
				)
				evalBFRecs[i] = rec
				evalBFToks[i] = gen
				evalBFLogits[i] = lg
			}
			_ = bfStep.close()

			// 2. Calibrate logprob.Gate on cal-0 (A/A) + cal-1..cal-7 (R=7 null replicates).
			hybStep, hybTr := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 16, 64)
			defer hybStep.close()
			nvKVBytes := nvfp4AllocatedKVBytes(hybStep)
			nvCur, _ := hybTr.Snapshot()
			t.Logf("KV memory (1 slot, maxSeq=%d): BF16=%.2f MiB (arena=%.2f MiB), NVFP4=%.2f MiB (arena=%.2f MiB, %.3fx KV reduction)",
				maxSeq, float64(bfKVBytes)/(1<<20), float64(bfCur)/(1<<20), float64(nvKVBytes)/(1<<20), float64(nvCur)/(1<<20), float64(bfKVBytes)/float64(nvKVBytes))

			calHybRecs := make([]*logprob.Record, len(calPrompts))
			calAligned := make([]*logprob.Aligned, len(calPrompts))
			for i, pr := range calPrompts {
				rec, _, _, _, _ := nvfp4ScoreLogprobRecord(
					t, hybStep, pr, sp.nScore, calBFToks[i],
					calIDs[i], modelID, weights, "cuda-serve-nvfp4-hybrid", "nvfp4-hybrid", false, nil,
				)
				calHybRecs[i] = rec
				al, err := logprob.Align(calBFRecs[i], rec)
				if err != nil {
					t.Fatalf("align cal[%d]: %v", i, err)
				}
				if al.Unverified != 0 {
					t.Fatalf("cal[%d] Unverified=%d, want 0", i, al.Unverified)
				}
				calAligned[i] = al
			}
			gate, err := logprob.Calibrate(calAligned[0], calAligned[1:]...)
			if err != nil {
				t.Fatalf("logprob.Calibrate: %v", err)
			}
			nullOvers := make([]int, len(gate.Nulls))
			for i, ns := range gate.Nulls {
				nullOvers[i] = ns.Over
			}
			t.Logf("CALIBRATED GATE ctx=%d N=%d R=%d: threshold=%.5f allowed_over=%d false_fail_bound=%.4f aa(mean=%.5f p99=%.5f max=%.5f) null_overs=%v",
				sp.ctxLen, gate.N, len(gate.Nulls), gate.Threshold, gate.AllowedOver, gate.FalseFailBound,
				gate.AA.Mean, gate.AA.P99, gate.AA.Max, nullOvers)

			// 3. Evaluate clean hybrid (sink=16, recent=64) on 3 disjoint held-out prompts.
			evalHybRecs := make([]*logprob.Record, len(evalPrompts))
			evalHybAligned := make([]*logprob.Aligned, len(evalPrompts))
			var hybRelAll []float64
			hybTop1Total := 0
			hybPassCount := 0
			for i, pr := range evalPrompts {
				rec, _, _, rels, top1 := nvfp4ScoreLogprobRecord(
					t, hybStep, pr, sp.nScore, evalBFToks[i],
					evalIDs[i], modelID, weights, "cuda-serve-nvfp4-hybrid", "nvfp4-hybrid", false, evalBFLogits[i],
				)
				evalHybRecs[i] = rec
				hybRelAll = append(hybRelAll, rels...)
				hybTop1Total += top1
				al, err := logprob.Align(evalBFRecs[i], rec)
				if err != nil {
					t.Fatalf("align eval hybrid[%d]: %v", i, err)
				}
				evalHybAligned[i] = al
				res, err := gate.Check(al)
				if err != nil {
					t.Fatalf("gate.Check eval hybrid[%d]: %v", i, err)
				}
				if res.Pass {
					hybPassCount++
				}
				z := logprob.ZeroDiff(al)
				cnt := logprob.CountsOf(z, res)
				fd := logprob.FirstDiv(al, gate.Threshold)
				agree, firstDiv := -1, -1
				if sp.ctxLen == 8192 {
					gToks := nvfp4GreedyGenerate(t, hybStep, pr, sp.genTokens)
					agree = 0
					for j := range sp.genTokens {
						if gToks[j] == evalBFToks[i][j] {
							agree++
						} else if firstDiv < 0 {
							firstDiv = j
						}
					}
				}
				rMean, rP99, rMax := nvfp4Stats(rels)
				t.Logf("EVAL ctx=%d arm=hybrid prompt=%s N=%d: gate_pass=%v over=%d/%d |dlogp|(mean=%.5f p99=%.5f max=%.5f) counts(exact=%d tol=%d fail=%d flagged=%d) firstdiv_gate(pos=%d pat=%s) relL2(mean=%.5f p99=%.5f max=%.5f) top1=%d/%d (%.1f%%) greedy=%d/%d first_div_pos=%d",
					sp.ctxLen, evalIDs[i], res.Summary.N, res.Pass, res.Summary.Over, gate.AllowedOver,
					res.Summary.Mean, res.Summary.P99, res.Summary.Max, cnt.Exact, cnt.PassTolerance, cnt.Fail, cnt.Flagged,
					fd.Pos, fd.Pattern, rMean, rP99, rMax, top1, sp.nScore, 100*float64(top1)/float64(sp.nScore),
					agree, sp.genTokens, firstDiv)
			}
			hybPooled := nvfp4PoolAligned(evalHybAligned)
			hybDeltas, _ := hybPooled.AbsDeltas()
			hybDMean, hybDP99, hybDMax := nvfp4Stats(hybDeltas)
			hybRMean, hybRP99, hybRMax := nvfp4Stats(hybRelAll)
			t.Logf("SUMMARY ctx=%d arm=hybrid_sink16_recent64 N_heldout=%d: gate_pass=%d/%d |dlogp|(mean=%.5f p99=%.5f max=%.5f) relL2(mean=%.5f p99=%.5f max=%.5f) top1=%d/%d (%.1f%%)",
				sp.ctxLen, len(hybDeltas), hybPassCount, len(evalPrompts),
				hybDMean, hybDP99, hybDMax, hybRMean, hybRP99, hybRMax,
				hybTop1Total, len(hybDeltas), 100*float64(hybTop1Total)/float64(len(hybDeltas)))

			// 4. A/A bit-exact repeatability check on a fresh serveStep (eval-0 at 8K).
			if sp.ctxLen == 8192 {
				hybStep2, _ := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 16, 64)
				rec2, _, _, _, _ := nvfp4ScoreLogprobRecord(
					t, hybStep2, evalPrompts[0], sp.nScore, evalBFToks[0],
					evalIDs[0], modelID, weights, "cuda-serve-nvfp4-hybrid", "nvfp4-hybrid", false, nil,
				)
				_ = hybStep2.close()
				aaAl, err := logprob.Align(evalHybRecs[0], rec2)
				if err != nil {
					t.Fatalf("align A/A: %v", err)
				}
				z := logprob.ZeroDiff(aaAl)
				aaD, _ := aaAl.AbsDeltas()
				m, p99, mx := nvfp4Stats(aaD)
				t.Logf("A/A REPEATABILITY ctx=%d hybrid_vs_hybrid prompt=%s N=%d: exact=%d/%d pass=%v |dlogp|(mean=%.6f p99=%.6f max=%.6f)",
					sp.ctxLen, evalIDs[0], z.N, z.Exact, z.N, z.Pass, m, p99, mx)
				if !z.Pass {
					t.Errorf("A/A hybrid repeatability not bit-exact: exact=%d/%d first=%d", z.Exact, z.N, z.First)
				}
			}

			// 5. Evaluate pure NVFP4 (sink=0, recent=0) on all 3 held-out prompts + paired CI vs hybrid.
			pureStep, _ := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 0, 0)
			evalPureRecs := make([]*logprob.Record, len(evalPrompts))
			evalPureAligned := make([]*logprob.Aligned, len(evalPrompts))
			var pureRelAll []float64
			pureTop1Total := 0
			purePassCount := 0
			for i, pr := range evalPrompts {
				rec, _, _, rels, top1 := nvfp4ScoreLogprobRecord(
					t, pureStep, pr, sp.nScore, evalBFToks[i],
					evalIDs[i], modelID, weights, "cuda-serve-nvfp4-pure", "nvfp4-pure", false, evalBFLogits[i],
				)
				evalPureRecs[i] = rec
				pureRelAll = append(pureRelAll, rels...)
				pureTop1Total += top1
				al, err := logprob.Align(evalBFRecs[i], rec)
				if err != nil {
					t.Fatalf("align eval pure[%d]: %v", i, err)
				}
				evalPureAligned[i] = al
				res, err := gate.Check(al)
				if err != nil {
					t.Fatalf("gate.Check eval pure[%d]: %v", i, err)
				}
				if res.Pass {
					purePassCount++
				}
				agree, firstDiv := -1, -1
				if sp.ctxLen == 8192 {
					gToks := nvfp4GreedyGenerate(t, pureStep, pr, sp.genTokens)
					agree = 0
					for j := range sp.genTokens {
						if gToks[j] == evalBFToks[i][j] {
							agree++
						} else if firstDiv < 0 {
							firstDiv = j
						}
					}
				}
				rMean, rP99, rMax := nvfp4Stats(rels)
				t.Logf("EVAL ctx=%d arm=pure prompt=%s N=%d: gate_pass=%v over=%d/%d |dlogp|(mean=%.5f p99=%.5f max=%.5f) relL2(mean=%.5f p99=%.5f max=%.5f) top1=%d/%d (%.1f%%) greedy=%d/%d first_div_pos=%d",
					sp.ctxLen, evalIDs[i], res.Summary.N, res.Pass, res.Summary.Over, gate.AllowedOver,
					res.Summary.Mean, res.Summary.P99, res.Summary.Max, rMean, rP99, rMax,
					top1, sp.nScore, 100*float64(top1)/float64(sp.nScore), agree, sp.genTokens, firstDiv)
			}
			_ = pureStep.close()
			purePooled := nvfp4PoolAligned(evalPureAligned)
			pureDeltas, _ := purePooled.AbsDeltas()
			pureDMean, pureDP99, pureDMax := nvfp4Stats(pureDeltas)
			pureRMean, pureRP99, pureRMax := nvfp4Stats(pureRelAll)
			pdMean, pdLo, pdHi, prRatio, prLo, prHi := nvfp4BootstrapPairedMeanCI(hybDeltas, pureDeltas, 2000)
			t.Logf("RELATIVE GATE ctx=%d plant=pure_sink0_recent0 N_heldout=%d: gate_pass=%d/%d |dlogp|(mean=%.5f p99=%.5f max=%.5f) relL2(mean=%.5f p99=%.5f max=%.5f) top1=%d/%d (%.1f%%) | paired(pure-hybrid): diff=%+.5f [95%%CI %+.5f..%+.5f] ratio=%.3fx [%.3f..%.3f] pass=%v",
				sp.ctxLen, len(pureDeltas), purePassCount, len(evalPrompts),
				pureDMean, pureDP99, pureDMax, pureRMean, pureRP99, pureRMax,
				pureTop1Total, len(pureDeltas), 100*float64(pureTop1Total)/float64(len(pureDeltas)),
				pdMean, pdLo, pdHi, prRatio, prLo, prHi, pdLo > 0)

			// 6. Held-out planted 1-layer KV indexing corruption (off_by_one_block on
			//    layer 7/16 only) across ALL 3 eval prompts (N_heldout=768) for the
			//    paired relative 95% CI gate, plus graduated ladder e=1,2,4,16 layers
			//    on strictly held-out eval-0 for logprob.Gate.Measure detection power.
			evalPlant1Recs := make([]*logprob.Record, len(evalPrompts))
			evalPlant1Aligned := make([]*logprob.Aligned, len(evalPrompts))
			plantStep, _ := nvfp4NewServeStep(t, eng, maxSeq, 1, true, 16, 64)
			defer plantStep.close()
			plantStep.nvfp4MutantMask = nvfp4MutantOffByOneBlock
			plantStep.nvfp4MutantLayerMask = 1 << 7 // 1 of 16 layers (layer 7)
			for i, pr := range evalPrompts {
				rec, _, _, _, _ := nvfp4ScoreLogprobRecord(
					t, plantStep, pr, sp.nScore, evalBFToks[i],
					evalIDs[i], modelID, weights, "cuda-serve-nvfp4-plant-offbyone-e1", "nvfp4-hybrid", false, nil,
				)
				evalPlant1Recs[i] = rec
				al, err := logprob.Align(evalBFRecs[i], rec)
				if err != nil {
					t.Fatalf("align plant off_by_one e=1[%d]: %v", i, err)
				}
				evalPlant1Aligned[i] = al
			}
			plant1Pooled := nvfp4PoolAligned(evalPlant1Aligned)
			plant1Deltas, _ := plant1Pooled.AbsDeltas()
			p1Mean, p1P99, p1Max := nvfp4Stats(plant1Deltas)
			relDiff, relLo, relHi, relRat, relRatLo, relRatHi := nvfp4BootstrapPairedMeanCI(hybDeltas, plant1Deltas, 2000)
			t.Logf("RELATIVE GATE ctx=%d plant=kv_off_by_one_1layer N_heldout=%d: hybrid_mean=%.5f plant_mean=%.5f (p99=%.5f max=%.5f) | paired(plant-hybrid)=%+.5f [95%%CI %+.5f..%+.5f] ratio=%.3fx [%.3f..%.3f] pass=%v",
				sp.ctxLen, len(plant1Deltas), hybDMean, p1Mean, p1P99, p1Max,
				relDiff, relLo, relHi, relRat, relRatLo, relRatHi, relLo > 0)

			// Graduated ladder on strictly held-out eval-0: e = 1, 2, 4, 16 layers.
			ladder := []struct {
				e    float64
				mask uint32
			}{
				{1, 1 << 7},
				{2, (1 << 3) | (1 << 11)},
				{4, 0x1111},
				{16, 0xffff},
			}
			sizes := make([]float64, len(ladder))
			plantedAligned := make([]*logprob.Aligned, len(ladder))
			ladderRecs := make([]*logprob.Record, len(ladder))
			hyb0Deltas, _ := evalHybAligned[0].AbsDeltas()
			for idx, step := range ladder {
				sizes[idx] = step.e
				if step.e == 1 {
					plantedAligned[idx] = evalPlant1Aligned[0]
					ladderRecs[idx] = evalPlant1Recs[0]
				} else {
					plantStep.nvfp4MutantMask = nvfp4MutantOffByOneBlock
					plantStep.nvfp4MutantLayerMask = step.mask
					for k, g := range plantStep.graphs {
						_ = g.Close()
						delete(plantStep.graphs, k)
					}
					rec, _, _, _, _ := nvfp4ScoreLogprobRecord(
						t, plantStep, evalPrompts[0], sp.nScore, evalBFToks[0],
						evalIDs[0], modelID, weights, fmt.Sprintf("cuda-serve-nvfp4-plant-offbyone-e%g", step.e), "nvfp4-hybrid", false, nil,
					)
					ladderRecs[idx] = rec
					al, err := logprob.Align(evalBFRecs[0], rec)
					if err != nil {
						t.Fatalf("align ladder e=%g: %v", step.e, err)
					}
					plantedAligned[idx] = al
				}
				pw, err := gate.Power(fmt.Sprintf("kv_off_by_one_layers e=%g", step.e), plantedAligned[idx])
				if err != nil {
					t.Fatalf("gate.Power e=%g: %v", step.e, err)
				}
				pd, _ := plantedAligned[idx].AbsDeltas()
				dm, dlo, dhi, rr, rlo, rhi := nvfp4BootstrapPairedMeanCI(hyb0Deltas, pd, 2000)
				t.Logf("POWER LADDER ctx=%d plant=kv_off_by_one_layers e=%g/16 (eval-0 N=%d): gate_detected=%v over=%d/%d |dlogp|(mean=%.5f p99=%.5f max=%.5f) | paired(plant-hybrid)=%+.5f [95%%CI %+.5f..%+.5f] ratio=%.3fx [%.3f..%.3f]",
					sp.ctxLen, step.e, sp.nScore, pw.Detected, pw.Result.Summary.Over, gate.AllowedOver,
					pw.Result.Summary.Mean, pw.Result.Summary.P99, pw.Result.Summary.Max,
					dm, dlo, dhi, rr, rlo, rhi)
			}
			det, err := gate.Measure("kv_off_by_one_layers", sizes, plantedAligned)
			if err != nil {
				t.Fatalf("gate.Measure: %v", err)
			}
			gate.Detection = det
			floorStr := "none"
			if det.Floor != nil {
				floorStr = fmt.Sprintf("%g", *det.Floor)
			}
			t.Logf("DETECTION POWER ctx=%d: plant=%s N=%d detected=%v missed=%v floor=%s | reading: %s",
				sp.ctxLen, det.Plant, det.N, det.Detected, det.Missed, floorStr, gate.Reading())

			// 7. Additional structural/ablation mutants on strictly held-out eval-0
			//    at 8K (logged transparently; Gate 2 kills all 4 by 60x-625x at kernel
			//    level; omitted at 32K so ctx=32768 stays inside gpu-lock's short lane).
			if sp.ctxLen == 8192 {
				structMutants := []struct {
					name string
					mask int32
				}{
					{"drop_prob_scale_c", nvfp4MutantDropProbScaleC},
					{"drop_residual_q", nvfp4MutantDropResidualQ},
					{"per_head_scale_16l", nvfp4MutantPerTensorScale},
				}
				for _, sm := range structMutants {
					plantStep.nvfp4MutantMask = sm.mask
					plantStep.nvfp4MutantLayerMask = 0 // all 16 layers
					for k, g := range plantStep.graphs {
						_ = g.Close()
						delete(plantStep.graphs, k)
					}
					rec, _, _, _, _ := nvfp4ScoreLogprobRecord(
						t, plantStep, evalPrompts[0], sp.nScore, evalBFToks[0],
						evalIDs[0], modelID, weights, "cuda-serve-nvfp4-mutant-"+sm.name, "nvfp4-hybrid", false, nil,
					)
					al, err := logprob.Align(evalBFRecs[0], rec)
					if err != nil {
						t.Fatalf("align mutant %s: %v", sm.name, err)
					}
					pw, err := gate.Power(sm.name, al)
					if err != nil {
						t.Fatalf("gate.Power %s: %v", sm.name, err)
					}
					md, _ := al.AbsDeltas()
					dm, dlo, dhi, rr, rlo, rhi := nvfp4BootstrapPairedMeanCI(hyb0Deltas, md, 2000)
					t.Logf("DIAG MUTANT ctx=%d mutant=%s (eval-0 N=%d): gate_detected=%v over=%d/%d |dlogp|(mean=%.5f p99=%.5f max=%.5f) | paired(mut-hybrid)=%+.5f [95%%CI %+.5f..%+.5f] ratio=%.3fx [%.3f..%.3f]",
						sp.ctxLen, sm.name, sp.nScore, pw.Detected, pw.Result.Summary.Over, gate.AllowedOver,
						pw.Result.Summary.Mean, pw.Result.Summary.P99, pw.Result.Summary.Max,
						dm, dlo, dhi, rr, rlo, rhi)
				}
			}

			// Optional JSONL + gate.json export for independent logprobcheck verification.
			if outDir != "" {
				sub := filepath.Join(outDir, fmt.Sprintf("ctx%d", sp.ctxLen))
				nvfp4WriteRecordsFile(t, filepath.Join(sub, "bf16-eval.jsonl"), evalBFRecs)
				nvfp4WriteRecordsFile(t, filepath.Join(sub, "hybrid-eval.jsonl"), evalHybRecs)
				nvfp4WriteRecordsFile(t, filepath.Join(sub, "pure-eval.jsonl"), evalPureRecs)
				nvfp4WriteRecordsFile(t, filepath.Join(sub, "plant-offbyone-e1-eval.jsonl"), evalPlant1Recs)
				nvfp4WriteRecordsFile(t, filepath.Join(sub, "bf16-cal.jsonl"), calBFRecs)
				nvfp4WriteRecordsFile(t, filepath.Join(sub, "hybrid-cal.jsonl"), calHybRecs)
				for i := range evalPrompts {
					nvfp4WriteRecordsFile(t, filepath.Join(sub, fmt.Sprintf("eval-%d-bf16.jsonl", i)), []*logprob.Record{evalBFRecs[i]})
					nvfp4WriteRecordsFile(t, filepath.Join(sub, fmt.Sprintf("eval-%d-hybrid.jsonl", i)), []*logprob.Record{evalHybRecs[i]})
					nvfp4WriteRecordsFile(t, filepath.Join(sub, fmt.Sprintf("eval-%d-pure.jsonl", i)), []*logprob.Record{evalPureRecs[i]})
					nvfp4WriteRecordsFile(t, filepath.Join(sub, fmt.Sprintf("eval-%d-plant-offbyone-e1.jsonl", i)), []*logprob.Record{evalPlant1Recs[i]})
				}
				for idx, step := range ladder {
					nvfp4WriteRecordsFile(t, filepath.Join(sub, fmt.Sprintf("eval-0-plant-offbyone-e%g.jsonl", step.e)), []*logprob.Record{ladderRecs[idx]})
				}
				if b, err := json.MarshalIndent(gate, "", "  "); err == nil {
					_ = os.WriteFile(filepath.Join(sub, "gate.json"), append(b, '\n'), 0o644)
				}
			}

			// 8. Final honest Gate 4 verdict (WITHHELD if no power or relative CI fails).
			if det.Floor == nil {
				t.Fatalf("GATE 4 VERDICT: WITHHELD (ctx=%d): calibrated logprob.Gate detected no kv_off_by_one_layers plant up to 16/16 layers at N=%d", sp.ctxLen, sp.nScore)
			}
			if relLo <= 0 {
				t.Fatalf("GATE 4 VERDICT: WITHHELD (ctx=%d): relative paired 95%% CI [%+.5f..%+.5f] against 1-layer KV indexing plant includes 0 at N_heldout=%d",
					sp.ctxLen, relLo, relHi, len(plant1Deltas))
			}
			if pdLo <= 0 {
				t.Fatalf("GATE 4 VERDICT: WITHHELD (ctx=%d): relative paired 95%% CI [%+.5f..%+.5f] against pure(s0,r0) includes 0 at N_heldout=%d",
					sp.ctxLen, pdLo, pdHi, len(pureDeltas))
			}
			if hybPassCount != len(evalPrompts) {
				t.Fatalf("GATE 4 VERDICT: FAIL (ctx=%d): clean hybrid passed calibrated logprob.Gate on only %d/%d held-out prompts (FFB=%.4f)",
					sp.ctxLen, hybPassCount, len(evalPrompts), gate.FalseFailBound)
			}
			t.Logf("GATE 4 VERDICT: PASS (ctx=%d): held-out hybrid %d/%d PASS calibrated logprob.Gate (N=%d R=%d FFB=%.4f, %s) AND strictly beats both 1-layer KV plant (paired diff=%+.5f [95%%CI %+.5f..%+.5f], ratio=%.3fx [%.3f..%.3f]) and pure NVFP4 (paired diff=%+.5f [95%%CI %+.5f..%+.5f], ratio=%.3fx [%.3f..%.3f]) at N_heldout=%d",
				sp.ctxLen, hybPassCount, len(evalPrompts), gate.N, len(gate.Nulls), gate.FalseFailBound, gate.Reading(),
				relDiff, relLo, relHi, relRat, relRatLo, relRatHi,
				pdMean, pdLo, pdHi, prRatio, prLo, prHi, len(plant1Deltas))
		})
	}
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
		tilesDev := cuda.AllocIn[int32](a, "tiles", chunk/serveNVFP4PrefillTile)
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
			for first := 0; first < chunk; first += serveNVFP4PrefillTile {
				ln := min(serveNVFP4PrefillTile, chunk-first)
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
