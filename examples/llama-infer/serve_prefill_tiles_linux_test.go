//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestServePrefillTilesParity checks each kernel of servePrefillTiles, at
// the tile rows servePrefillTileRows gives each group, against causal
// attention computed on the host in float64. A tile attends a prefix
// already in the cache and its own rows, across several key chunks and
// with a short last tile. Two mutants must fail: the head dim 64 kernel
// on head dim 128 data, and tiles of 16 rows at group 8, which hold more
// queries than the kernel's 64.
func TestServePrefillTilesParity(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()
	compiled, err := compileServeKernels(dev, true)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	var k serveKernels
	if err := cuda.Bind(mod, &k); err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	// tol bounds the error of bfloat16 queries, weights and outputs on
	// values of magnitude about 1.
	const tol = 0.03
	for _, hd := range []int{64, 128} {
		for _, group := range []int{1, 2, 4, 8} {
			rows, kern, err := servePrefillTileRows(hd, group, false)
			if err != nil {
				t.Fatalf("hd %d group %d: %v", hd, group, err)
			}
			name := fmt.Sprintf("hd%d-g%d", hd, group)
			t.Run(name, func(t *testing.T) {
				p := newPrefillTileProblem(hd, group, 1)
				got := p.run(t, dev, stream, k.prefillAttention(kern.name), rows)
				if d := p.maxDiff(got); d > tol {
					t.Errorf("%s with %d-row tiles: max difference %.4f from the host, above %.2f", kern.name, rows, d, tol)
				} else {
					t.Logf("%s with %d-row tiles: max difference %.4f", kern.name, rows, d)
				}
				if hd == 128 {
					if d := p.maxDiff(p.run(t, dev, stream, k.PrefillAttention, rows)); d <= tol {
						t.Errorf("mutant survived: ServePrefillAttention on head dim 128 is within %.4f of the host", d)
					}
				}
				if group == 8 {
					if d := p.maxDiff(p.run(t, dev, stream, k.prefillAttention(kern.name), 16)); d <= tol {
						t.Errorf("mutant survived: 16-row tiles at group 8 are within %.4f of the host", d)
					}
				}
			})
		}
	}
}

// A prefillTileProblem is one slot's prefill of n rows after a prefix of
// prefix positions already in the cache, with two key heads.
type prefillTileProblem struct {
	hd, group, kvH, qH int
	prefix, n, maxSeq  int
	qkv                []float32 // [n, (qH+2kvH)*hd], of which the kernel reads q
	kc, vc             []uint16  // bf16 [maxSeq, kvH*hd]
	want               []float64 // [n, qH*hd]
}

func newPrefillTileProblem(hd, group int, seed uint64) *prefillTileProblem {
	p := &prefillTileProblem{hd: hd, group: group, kvH: 2, prefix: 137, n: 150, maxSeq: 384}
	p.qH = p.kvH * group
	r := rand.New(rand.NewPCG(seed, uint64(hd*100+group)))
	stride := (p.qH + 2*p.kvH) * hd
	kvDim := p.kvH * hd
	p.qkv = make([]float32, p.n*stride)
	for i := range p.qkv {
		p.qkv[i] = float32(r.NormFloat64())
	}
	p.kc = make([]uint16, p.maxSeq*kvDim)
	p.vc = make([]uint16, p.maxSeq*kvDim)
	for i := range (p.prefix + p.n) * kvDim {
		p.kc[i] = bf16Bits(float32(r.NormFloat64()))
		p.vc[i] = bf16Bits(float32(r.NormFloat64()))
	}
	scale := 1 / math.Sqrt(float64(hd))
	p.want = make([]float64, p.n*p.qH*hd)
	scores := make([]float64, p.prefix+p.n)
	for i := range p.n {
		last := p.prefix + i
		for h := range p.qH {
			kh := h / group
			q := p.qkv[i*stride+h*hd : i*stride+(h+1)*hd]
			mx := math.Inf(-1)
			for pos := 0; pos <= last; pos++ {
				var s float64
				for d := range hd {
					qd := float64(bf16Float(bf16Bits(q[d] * float32(scale))))
					s += qd * float64(bf16Float(p.kc[pos*kvDim+kh*hd+d]))
				}
				scores[pos] = s
				mx = max(mx, s)
			}
			var sum float64
			for pos := 0; pos <= last; pos++ {
				scores[pos] = math.Exp(scores[pos] - mx)
				sum += scores[pos]
			}
			out := p.want[(i*p.qH+h)*hd : (i*p.qH+h+1)*hd]
			for pos := 0; pos <= last; pos++ {
				w := scores[pos] / sum
				for d := range hd {
					out[d] += w * float64(bf16Float(p.vc[pos*kvDim+kh*hd+d]))
				}
			}
		}
	}
	return p
}

// run launches kern on p in tiles of up to rows rows and returns its
// output.
func (p *prefillTileProblem) run(t *testing.T, dev *cuda.Device, stream *cuda.Stream, kern *cuda.Kernel, rows int) []float32 {
	t.Helper()
	if kern == nil {
		t.Fatal("kernel not bound")
	}
	slots := make([]int32, p.n)
	pos := make([]int32, p.n)
	for i := range p.n {
		pos[i] = int32(p.prefix + i)
	}
	var tiles []int32
	for first := 0; first < p.n; first += rows {
		tiles = append(tiles, int32(first|min(rows, p.n-first)<<16))
	}
	out := make([]uint16, p.n*p.qH*p.hd)
	err := dev.WithContext(func() error {
		a := cuda.NewArena(dev)
		defer a.Close()
		qkv := cuda.AllocIn[float32](a, "qkv", len(p.qkv))
		kc := cuda.AllocIn[uint16](a, "k", len(p.kc))
		vc := cuda.AllocIn[uint16](a, "v", len(p.vc))
		dslots := cuda.AllocIn[int32](a, "slots", len(slots))
		dpos := cuda.AllocIn[int32](a, "pos", len(pos))
		dtiles := cuda.AllocIn[int32](a, "tiles", len(tiles))
		ntiles := cuda.AllocIn[int32](a, "ntiles", 1)
		dout := cuda.AllocIn[uint16](a, "out", len(out))
		if err := a.Err(); err != nil {
			return err
		}
		for _, c := range []error{
			qkv.CopyFromHost(p.qkv), kc.CopyFromHost(p.kc), vc.CopyFromHost(p.vc),
			dslots.CopyFromHost(slots), dpos.CopyFromHost(pos), dtiles.CopyFromHost(tiles),
			ntiles.CopyFromHost([]int32{int32(len(tiles))}), dout.MemsetAsync(0, stream),
		} {
			if c != nil {
				return c
			}
		}
		scale := float32(1 / math.Sqrt(float64(p.hd)))
		if err := cuda.OwnedKernel(kern).On(stream).Grid(uint32(p.kvH), uint32(len(tiles)), 1).Block(128, 1, 1).
			Launch(qkv, kc, vc, dslots, dpos, dtiles, ntiles, dout, int32(p.qH), int32(p.kvH), int32(p.maxSeq), int32(0), int32(1), scale); err != nil {
			return err
		}
		if err := dout.CopyToHostAsync(out, stream); err != nil {
			return err
		}
		return stream.Synchronize(context.Background())
	})
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(out))
	for i, b := range out {
		got[i] = bf16Float(b)
	}
	return got
}

// maxDiff returns the largest absolute difference of got from p.want.
func (p *prefillTileProblem) maxDiff(got []float32) float64 {
	var d float64
	for i, w := range p.want {
		d = max(d, math.Abs(float64(got[i])-w))
	}
	return d
}

// bf16Bits rounds f to bfloat16, to nearest even.
func bf16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	b += 0x7fff + (b>>16)&1
	return uint16(b >> 16)
}

func bf16Float(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }
