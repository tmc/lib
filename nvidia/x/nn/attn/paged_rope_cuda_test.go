package attn_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// llama3InvFreq returns the headDim/2 llama3-scaled inverse frequencies of
// transformers' _compute_llama3_parameters, computed in float64 and rounded
// to float32, and how many pairs fall in each band: kept, smoothed and
// divided by factor.
func llama3InvFreq(theta float64, headDim int, factor, low, high, oldMax float64) ([]float32, [3]int) {
	inv := make([]float32, headDim/2)
	var bands [3]int
	for i := range inv {
		f := math.Pow(theta, -2*float64(i)/float64(headDim))
		wavelen := 2 * math.Pi / f
		switch {
		case wavelen < oldMax/high:
			bands[0]++
		case wavelen > oldMax/low:
			f /= factor
			bands[2]++
		default:
			smooth := (oldMax/wavelen - low) / (high - low)
			f = (1-smooth)*f/factor + smooth*f
			bands[1]++
		}
		inv[i] = float32(f)
	}
	return inv, bands
}

// ropeTolerance bounds the difference between a kernel's rotation and the
// float64 one for inputs in [-1, 1]. sincos_2pi's sine and cosine are each
// within 2^-20 (PTX sin/cos.approx.2pi), and rope_turns reduces the angle
// to within about 2^-24 turns, so a rotated element a*c - b*s is within
// 2*2^-20 plus a few float32 roundings of it. The measured error is near
// 4e-7. An angle rounded to float32 before cosf and sinf loses half an ulp
// of pos*inv_freq instead, up to 2.4e-4 at position 8000 and 3e-5 at 1000.
const ropeTolerance = 0x1p-19

// TestPagedRoPEStoreKVScaledTable rotates by a llama3-scaled table with
// Llama-3.2-1B's rotary parameters at positions where the scaling moves
// the angles, through both paged store kernels, and compares the rotated
// queries and stored keys with a float64 rotation by the same table.
func TestPagedRoPEStoreKVScaledTable(t *testing.T) {
	const (
		theta     = 500000
		qHeads    = 4
		kvHeads   = 2
		headDim   = 64
		blockSize = 4096
		maxBlocks = 2
		slots     = 2
	)
	table, bands := llama3InvFreq(theta, headDim, 32, 1, 4, 8192)
	if bands[0] == 0 || bands[1] == 0 || bands[2] == 0 {
		t.Fatalf("pairs per band (kept, smoothed, divided) = %v; the table does not exercise all three", bands)
	}
	positions := []int32{0, 1000, 8000}
	tokens := len(positions)
	blockTable := []int32{1, 0}

	series := func(n, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i*7 + seed)))
		}
		return out
	}
	q := series(tokens*qHeads*headDim, 1)
	k := series(tokens*kvHeads*headDim, 2)
	v := series(tokens*kvHeads*headDim, 3)
	wantQR := ropeAll(q, positions, qHeads, headDim, table)
	wantK := ropeAll(k, positions, kvHeads, headDim, table)

	dev := cudatest.Require(t)
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := cudaattn.CompilePaged(major, minor)
	if err != nil {
		t.Fatalf("CompilePaged: %v", err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer mod.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	dq := deviceSlice(t, dev, q)
	dk := deviceSlice(t, dev, k)
	dv := deviceSlice(t, dev, v)
	dfreq := deviceSlice(t, dev, table)
	dtable := deviceSlice(t, dev, blockTable)
	dpos := deviceSlice(t, dev, positions)
	for _, free := range []func() error{dq.Close, dk.Close, dv.Close, dfreq.Close, dtable.Close, dpos.Close} {
		defer free()
	}
	const threads = 32
	gridX := uint32((max(qHeads, kvHeads)*headDim + threads - 1) / threads)

	for _, entry := range []string{"PagedRoPEStoreKV", "PackedPagedRoPEStoreKV"} {
		t.Run(entry, func(t *testing.T) {
			fn, err := mod.Function(entry)
			if err != nil {
				t.Fatal(err)
			}
			dqr := deviceZeros[float32](t, dev, len(q))
			dkb := deviceZeros[float32](t, dev, slots*blockSize*kvHeads*headDim)
			dvb := deviceZeros[float32](t, dev, slots*blockSize*kvHeads*headDim)
			dstatus := deviceSlice(t, dev, []int32{0})
			dseq := deviceZeros[int32](t, dev, tokens) // every token is sequence (row) 0
			dlens := deviceSlice(t, dev, []int32{positions[tokens-1] + 1})
			dgen := deviceSlice(t, dev, []uint64{1})
			dtokgen := deviceSlice(t, dev, []uint64{1, 1, 1})
			for _, free := range []func() error{dqr.Close, dkb.Close, dvb.Close, dstatus.Close, dseq.Close, dlens.Close, dgen.Close, dtokgen.Close} {
				defer free()
			}
			l := cuda.RawKernel(fn).Grid(gridX, uint32(tokens), 1).Block(threads, 1, 1).On(stream)
			if entry == "PagedRoPEStoreKV" {
				err = l.Launch(dq, dk, dv, dqr, dkb, dvb, dtable, dseq, dpos,
					int32(tokens), int32(maxBlocks), int32(blockSize), int32(qHeads), int32(kvHeads), int32(headDim),
					int32(1), int32(slots), dfreq, dstatus)
			} else {
				err = l.Launch(dq, dk, dv, dqr, dkb, dvb, dtable, dlens, dgen, dseq, dpos, dtokgen,
					int32(tokens), int32(1), int32(maxBlocks), int32(blockSize), int32(qHeads), int32(kvHeads), int32(headDim),
					int32(slots), dfreq, dstatus)
			}
			if err != nil {
				t.Fatalf("launch: %v", err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			if err := stream.Synchronize(ctx); err != nil {
				t.Fatalf("synchronize: %v", err)
			}
			checkStatus(t, dev, dstatus)

			gotQR := make([]float32, len(q))
			gotKB := make([]float32, dkb.Len())
			gotVB := make([]float32, dvb.Len())
			if err := dev.WithContext(func() error {
				if err := dqr.CopyToHost(gotQR); err != nil {
					return err
				}
				if err := dkb.CopyToHost(gotKB); err != nil {
					return err
				}
				return dvb.CopyToHost(gotVB)
			}); err != nil {
				t.Fatal(err)
			}
			qDim, kvDim := qHeads*headDim, kvHeads*headDim
			for token, pos := range positions {
				dst := (int(blockTable[int(pos)/blockSize])*blockSize + int(pos)%blockSize) * kvDim
				var worst float64
				for _, c := range []struct {
					what      string
					got, want []float32
				}{
					{"q", gotQR[token*qDim : (token+1)*qDim], wantQR[token*qDim : (token+1)*qDim]},
					{"k", gotKB[dst : dst+kvDim], wantK[token*kvDim : (token+1)*kvDim]},
				} {
					for i := range c.want {
						d := math.Abs(float64(c.got[i]) - float64(c.want[i]))
						if !(d <= ropeTolerance) {
							t.Errorf("pos %d %s[%d] (pair %d) = %g, want %g (difference %.3g > 2^-19)",
								pos, c.what, i, i%headDim%(headDim/2), c.got[i], c.want[i], d)
						}
						worst = max(worst, d)
					}
				}
				for i, want := range v[token*kvDim : (token+1)*kvDim] {
					if gotVB[dst+i] != want {
						t.Errorf("pos %d v[%d] = %g, want %g", pos, i, gotVB[dst+i], want)
					}
				}
				t.Logf("pos %d: max abs error %.3g", pos, worst)
			}
		})
	}
}
