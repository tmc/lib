// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

// abLine formats v with the range of each arm's samples in ab.
func abLine(v pairedtiming.Verdict, ab []pairedtiming.Block) string {
	var a, b []float64
	for _, blk := range ab {
		a = append(a, blk.A1, blk.A2)
		b = append(b, blk.B1, blk.B2)
	}
	return fmt.Sprintf("A median=%.3fus [%.3f,%.3f] B median=%.3fus [%.3f,%.3f] speedup=%.3fx delta=%+.2f%% wins=%d losses=%d sign_p=%.3g aa_delta=%+.2f%% aa_floor=%.2f%% verdict=%v %s",
		v.MedianA, slices.Min(a), slices.Max(a), v.MedianB, slices.Min(b), slices.Max(b), 1/(1+v.Delta),
		100*v.Delta, v.Wins, v.Losses, v.P, 100*v.AADelta, 100*v.Floor, v.Outcome, v.Reason)
}

func envInt(t *testing.T, name string, def int) int {
	t.Helper()
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 0 {
		t.Fatalf("%s=%q: want a positive integer", name, s)
	}
	return n
}

// An abArm is one way of running an activation kernel: a function, a block
// size and its own output buffers.
type abArm struct {
	name   string
	fn     *cuda.Kernel
	block  uint32
	values cudamem.Slice[byte]
	scales cudamem.Slice[byte]
}

// TestNativeActivationQuantAB times main's activation kernels (A, from
// testdata/main-47587fb3a, one warp per row as main launches them)
// against this branch's (B, launched as LaunchDeviceActivationQuant does,
// and B32, the same kernel with one warp per row, which isolates the
// kernel from the launch shape). For each shape and format it first
// requires every arm to match QuantizeActivation bit for bit, discards 20
// launches of each, then runs CUDAQUANT_AB_PAIRS rounds (default 20); each
// round runs one A1 B1 B2 A2 block for A/B, A/B32 and A/A, in an order
// that rotates by round. A sample is the CUDA event span around
// CUDAQUANT_AB_LAUNCHES back-to-back launches (default 10), divided by
// that count. pairedtiming.Judge judges each candidate against the A/A blocks of
// the same case. The test fails if an arm mismatches or B is slower;
// CUDAQUANT_AB_OUT names a file for the raw blocks in cmd/pairedtiming's
// input format.
func TestNativeActivationQuantAB(t *testing.T) {
	r := newNativeRig(t, "CUDAQUANT_AB", "A/B timing of main's activation kernels against this branch's (runbook S4)")
	pairs := envInt(t, "CUDAQUANT_AB_PAIRS", 20)
	launches := envInt(t, "CUDAQUANT_AB_LAUNCHES", 10)
	const warm = 20
	schema, err := OwnedActivationSchema()
	if err != nil {
		t.Fatal(err)
	}
	start, err := r.dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(start.Close)
	end, err := r.dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(end.Close)
	t.Logf("design: %d rounds of ABBA blocks for A/B, A/B32 and A/A, rotated; %d launches per sample; %d warm launches per arm discarded", pairs, launches, warm)

	type series struct {
		Name   string       `json:"name"`
		Load   string       `json:"load"`
		Weight float64      `json:"weight"`
		Blocks [][4]float64 `json:"blocks"`
	}
	var out []series
	for _, shape := range []struct{ rows, cols int }{{64, 2048}, {1024, 4096}} {
		for _, format := range []ActivationFormat{ActFormatBF16, ActFormatFP8PerToken, ActFormatMXFP8Block32} {
			name := fmt.Sprintf("%s/%dx%d", format, shape.rows, shape.cols)
			layout, err := NewActivationLayout(format, shape.rows, shape.cols, RoundNearestEven)
			if err != nil {
				t.Fatal(err)
			}
			input := emuActivationInput(shape.rows, shape.cols, uint64(shape.cols))
			ref, err := QuantizeActivation(input, layout)
			if err != nil {
				t.Fatal(err)
			}
			wantScales := ownedActivationScaleBytes(ref)
			newSrc, entry, err := OwnedActivationKernelSource(format)
			if err != nil {
				t.Fatal(err)
			}
			oldSrc, err := os.ReadFile(filepath.Join("testdata", "main-47587fb3a", entry+".cu"))
			if err != nil {
				t.Fatal(err)
			}
			oldFn, _ := r.kernel(string(oldSrc), entry, schema)
			newFn, _ := r.kernel(newSrc, entry, schema)
			inDev, err := cudamem.Alloc[float32](r.dev, len(input))
			if err != nil {
				t.Fatal(err)
			}
			r.onCleanup(inDev.Free)
			if err := inDev.CopyFromHost(input); err != nil {
				t.Fatal(err)
			}
			arm := func(name string, fn *cuda.Kernel, block uint32) *abArm {
				a := &abArm{name: name, fn: fn, block: block}
				var err error
				if a.values, err = cudamem.Alloc[byte](r.dev, len(ref.Values)); err != nil {
					t.Fatal(err)
				}
				r.onCleanup(a.values.Free)
				if len(wantScales) > 0 {
					if a.scales, err = cudamem.Alloc[byte](r.dev, len(wantScales)); err != nil {
						t.Fatal(err)
					}
					r.onCleanup(a.scales.Free)
				}
				return a
			}
			armA := arm("A", oldFn, 32)
			armB := arm("B", newFn, ownedActivationBlockSize(shape.cols))
			armB32 := arm("B32", newFn, 32)
			launch := func(a *abArm) {
				var scales any = uintptr(0)
				if a.scales.Len() > 0 {
					scales = a.scales
				}
				if err := cudalaunch.OwnedKernel(a.fn).Grid(uint32(layout.Rows), 1, 1).Block(a.block, 1, 1).On(r.stream).
					Launch(inDev, a.values, scales, uint32(layout.Rows), uint32(layout.Cols), uint32(layout.RowStrideBytes), uint32(layout.ScaleStride)); err != nil {
					t.Fatalf("%s %s: %v", name, a.name, err)
				}
			}
			for _, a := range []*abArm{armA, armB, armB32} {
				launch(a)
				if err := r.stream.Synchronize(t.Context()); err != nil {
					t.Fatal(err)
				}
				values := make([]byte, a.values.Len())
				if err := a.values.CopyToHost(values); err != nil {
					t.Fatal(err)
				}
				scales := make([]byte, a.scales.Len())
				if len(scales) > 0 {
					if err := a.scales.CopyToHost(scales); err != nil {
						t.Fatal(err)
					}
				}
				want := wantScales
				if a == armA {
					want = mainZeroBlockScales(input, layout, wantScales)
				}
				if !bytes.Equal(values, ref.Values) || !bytes.Equal(scales, want) {
					t.Fatalf("%s: arm %s output differs from QuantizeActivation; timing a wrong kernel measures nothing", name, a.name)
				}
				for range warm {
					launch(a)
				}
			}
			sample := func(a *abArm) float64 {
				if err := start.Record(r.stream); err != nil {
					t.Fatal(err)
				}
				for range launches {
					launch(a)
				}
				if err := end.Record(r.stream); err != nil {
					t.Fatal(err)
				}
				if err := end.Synchronize(t.Context()); err != nil {
					t.Fatal(err)
				}
				d, err := end.ElapsedSince(start)
				if err != nil {
					t.Fatal(err)
				}
				return float64(d.Nanoseconds()) / 1e3 / float64(launches)
			}
			candidates := []*abArm{armB, armB32, armA}
			blocks := make(map[string][]pairedtiming.Block)
			for i := range pairs {
				for j := range candidates {
					c := candidates[(i+j)%len(candidates)]
					var blk pairedtiming.Block
					blk.A1 = sample(armA)
					blk.B1 = sample(c)
					blk.B2 = sample(c)
					blk.A2 = sample(armA)
					blocks[c.name] = append(blocks[c.name], blk)
				}
			}
			for _, c := range []*abArm{armB, armB32} {
				v, err := pairedtiming.Judge(blocks[c.name], blocks["A"], 0.05)
				if err != nil {
					t.Fatalf("%s %s: %v", name, c.name, err)
				}
				t.Logf("%s A=main(block 32) %s(block %d): %s", name, c.name, c.block, abLine(v, blocks[c.name]))
				if c == armB && v.Outcome == pairedtiming.Slower {
					t.Errorf("%s: B is slower than main", name)
				}
				s := series{Name: name + "/" + c.name, Load: string(format), Weight: 1}
				for _, blk := range blocks[c.name] {
					s.Blocks = append(s.Blocks, [4]float64{blk.A1, blk.B1, blk.B2, blk.A2})
				}
				out = append(out, s)
			}
		}
	}
	t.Log(r.state)
	if path := os.Getenv("CUDAQUANT_AB_OUT"); path != "" {
		data, err := json.MarshalIndent(map[string]any{"series": out}, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// mainZeroBlockScales returns scales as main at 47587fb3a writes them for
// input: its MXFP8 scale rule floored amax at 1e-12, giving an all-zero
// block exponent 79 where the OCP rule gives 0. The block's codes are the
// same zeros either way.
func mainZeroBlockScales(input []float32, layout ActivationLayout, scales []byte) []byte {
	if layout.Format != ActFormatMXFP8Block32 {
		return scales
	}
	out := bytes.Clone(scales)
	for r := range layout.Rows {
		for b := range layout.Cols / 32 {
			blk := input[r*layout.Cols+b*32:][:32]
			if !slices.ContainsFunc(blk, func(v float32) bool { return v != 0 }) {
				out[r*layout.ScaleStride+b] = 79
			}
		}
	}
	return out
}
