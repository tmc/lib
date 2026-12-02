package lower

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestGB10ReductionTree(t *testing.T) {
	dev, _ := cudatest.RequireOwned(t.Context(), t, func(dev *cuda.Device) error {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			return err
		}
		if major != 12 || minor != 1 {
			return fmt.Errorf("need SM 12.1, got %d.%d", major, minor)
		}
		return nil
	})
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device=%s sm=121", name)
	for _, shape := range [][3]int{{17, 128, 64}, {65, 256, 128}, {129, 128, 256}} {
		m, n, k := shape[0], shape[1], shape[2]
		t.Run(fmt.Sprintf("%dx%dx%d", m, n, k), func(t *testing.T) {
			cols := make([]int, bits.Len(uint(k))-1)
			for i := range cols {
				cols[i] = 1 << i
			}
			makeLayout := func() layout.Layout {
				l, err := layout.NewLayout(layout.IntShape(k), layout.F2Stride(cols...))
				if err != nil {
					t.Fatal(err)
				}
				return l
			}
			a := makeLayout()
			cols[0], cols[1] = cols[1], cols[0]
			b := makeLayout()
			cols[0], cols[1] = cols[1], cols[0]
			cols[0], cols[4] = cols[4], cols[0]
			control := makeLayout()
			levels := []int{4}
			for range len(cols) - 4 {
				levels = append(levels, 1)
			}
			if !layout.SameReductionTree(a, b, levels...) || layout.SameReductionTree(a, control, levels...) {
				t.Fatal("unexpected reduction-tree classification")
			}

			baseline := TileGEMM{Name: "redtree", N: n, K: k, Weight: WeightBF16, Out: F32, BM: 64, BN: 64, Stages: 2}
			candidate := baseline
			candidate.BM, candidate.BN = 128, 128
			permute := func(t *testing.T, in []uint16, l layout.Layout) []uint16 {
				t.Helper()
				p := make([]uint16, len(in))
				for i := range k {
					j, err := l.Index(i)
					if err != nil {
						t.Fatal(err)
					}
					for row := 0; row < len(in); row += k {
						p[row+i] = in[row+j]
					}
				}
				return p
			}
			check := func(t *testing.T, x, w []uint16, positiveControl bool) {
				t.Helper()
				ref := runGB10ReductionTree(t, dev, baseline, m, x, w)
				equal := runGB10ReductionTree(t, dev, candidate, m, permute(t, x, b), permute(t, w, b))
				different := runGB10ReductionTree(t, dev, candidate, m, permute(t, x, control), permute(t, w, control))
				eq, neq := reductionTreeDiff(ref, equal), reductionTreeDiff(ref, different)
				t.Logf("outputs=%d equivalent_diffs=%d control_diffs=%d SHA256(baseline,candidate,control)=%x,%x,%x",
					m*n, eq, neq, sha256.Sum256(ref), sha256.Sum256(equal), sha256.Sum256(different))
				if eq != 0 {
					t.Errorf("equivalent configurations differ in %d outputs", eq)
				}
				if positiveControl && neq == 0 {
					t.Error("positive control did not discriminate")
				}
			}
			t.Run("cancellation", func(t *testing.T) {
				x, w := make([]uint16, m*k), make([]uint16, n*k)
				for i := range m {
					scale := float32(int(1) << (i % 4))
					x[i*k] = cuda.BF16bits(scale * (1 << 30))
					x[i*k+1] = cuda.BF16bits(scale)
					x[i*k+16] = cuda.BF16bits(-scale * (1 << 30))
				}
				for i := range w {
					w[i] = cuda.BF16bits(float32(int(1) << ((i / k) % 4)))
				}
				check(t, x, w, true)
			})
			for seed := uint64(1); seed <= 5; seed++ {
				t.Run(fmt.Sprintf("random/seed=%d", seed), func(t *testing.T) {
					x, w := randomReductionTreeInputs(m, n, k, seed)
					check(t, x, w, false)
				})
			}
			t.Run("split-k/seed=1", func(t *testing.T) {
				x, w := randomReductionTreeInputs(m, n, k, 1)
				unsplit := runGB10ReductionTree(t, dev, baseline, m, x, w)
				split := runGB10ReductionTreeSplitK(t, dev, baseline, m, x, w)
				t.Logf("split_k=%d+%d outputs=%d split_diffs=%d", k/2, k/2, m*n, reductionTreeDiff(unsplit, split))
			})
		})
	}
}

// Both operands sample the finite BF16 exponent range. At each K position
// they draw from complementary bands so that products and sums fit in FP32.
// An unrestricted independent draw would mostly test FP32 overflow.
func randomReductionTreeInputs(m, n, k int, seed uint64) (x, w []uint16) {
	rng := rand.New(rand.NewPCG(seed, 0))
	x, w = make([]uint16, m*k), make([]uint16, n*k)
	for col, band := range rng.Perm(k) {
		lo, hi := band*255/k, (band+1)*255/k-1
		if lo > hi {
			hi = lo
		}
		for row := range m {
			exponent := lo + rng.IntN(hi-lo+1)
			x[row*k+col] = uint16(exponent)<<7 | uint16(rng.IntN(128)) | uint16(rng.IntN(2))<<15
		}
		for row := range n {
			exponent := 254 - hi + rng.IntN(hi-lo+1)
			w[row*k+col] = uint16(exponent)<<7 | uint16(rng.IntN(128)) | uint16(rng.IntN(2))<<15
		}
	}
	return x, w
}

func reductionTreeDiff(ref, out []byte) int {
	count := 0
	for i := 0; i < len(ref); i += 4 {
		if binary.LittleEndian.Uint32(ref[i:]) != binary.LittleEndian.Uint32(out[i:]) {
			count++
		}
	}
	return count
}

// runGB10ReductionTreeSplitK adds two independent FP32 partials on the host
// in increasing K order. The unsplit kernel carries its accumulator across
// the midpoint instead, so bit equality is observational.
func runGB10ReductionTreeSplitK(t *testing.T, dev *cuda.Device, g TileGEMM, m int, x, w []uint16) []byte {
	t.Helper()
	k := g.K
	half := k / 2
	// TileGEMM requires K to be a multiple of 64.
	g.K = max(64, half)
	chunk := func(in []uint16, start int) []uint16 {
		rows := len(in) / k
		part := make([]uint16, rows*g.K)
		for row := range rows {
			offset := row*k + start
			copy(part[row*g.K:], in[offset:offset+half])
		}
		return part
	}
	left := runGB10ReductionTree(t, dev, g, m, chunk(x, 0), chunk(w, 0))
	right := runGB10ReductionTree(t, dev, g, m, chunk(x, half), chunk(w, half))
	for i := 0; i < len(left); i += 4 {
		a := math.Float32frombits(binary.LittleEndian.Uint32(left[i:]))
		b := math.Float32frombits(binary.LittleEndian.Uint32(right[i:]))
		binary.LittleEndian.PutUint32(left[i:], math.Float32bits(a+b))
	}
	return left
}

func runGB10ReductionTree(t *testing.T, dev *cuda.Device, g TileGEMM, m int, x, w []uint16) []byte {
	t.Helper()
	src, err := g.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	cm, err := nvrtc.Compile(Prelude+"\n"+src,
		nvrtc.WithName("redtree.cu"), nvrtc.WithPhysicalArch(12, 1),
		nvrtc.WithNameExpressions(g.Name), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	name, ok := cm.LoweredName(g.Name)
	if !ok {
		t.Fatal("missing lowered kernel name")
	}
	out := make([]byte, 4*m*g.N)
	for i := 0; i < len(out); i += 4 {
		binary.LittleEndian.PutUint32(out[i:], math.MaxUint32)
	}
	err = dev.WithContext(func() error {
		mod, err := cm.Load(dev)
		if err != nil {
			return err
		}
		defer mod.Close()
		fn, err := mod.Function(name)
		if err != nil {
			return err
		}
		stream, err := dev.NewStream()
		if err != nil {
			return err
		}
		defer stream.Close()
		dx, err := cuda.Alloc[uint16](dev, len(x))
		if err != nil {
			return err
		}
		defer dx.Close()
		dw, err := cuda.Alloc[uint16](dev, len(w))
		if err != nil {
			return err
		}
		defer dw.Close()
		do, err := cuda.Alloc[byte](dev, len(out))
		if err != nil {
			return err
		}
		defer do.Close()
		if err := dx.CopyFromHost(x); err != nil {
			return err
		}
		if err := dw.CopyFromHost(w); err != nil {
			return err
		}
		if err := do.CopyFromHost(out); err != nil {
			return err
		}
		grid, block := g.Grid(m, 1)
		launch := cuda.RawKernel(fn).On(stream).Grid(uint32(grid[0]), uint32(grid[1]), 1).
			Block(uint32(block[0]), 1, 1).SharedMem(uint32(g.SharedBytes()))
		if err := launch.Launch(int32(m), dx, dw, do); err != nil {
			return err
		}
		if err := stream.Synchronize(t.Context()); err != nil {
			return err
		}
		return do.CopyToHost(out)
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < len(out); i += 4 {
		if binary.LittleEndian.Uint32(out[i:])&0x7f800000 == 0x7f800000 {
			t.Fatalf("non-finite or unwritten output %d", i/4)
		}
	}
	return out
}
