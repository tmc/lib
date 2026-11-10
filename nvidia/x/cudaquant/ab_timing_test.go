// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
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

// abAlpha is the sign-test level below which a paired difference counts.
const abAlpha = 0.05

// Verdicts of an A/B comparison. Only abFaster and abSlower are claims.
const (
	abFaster         = "B faster"
	abSlower         = "B slower"
	abWithinFloor    = "no claim: |delta| within the A/A floor"
	abNotSignificant = "no claim: sign test p >= 0.05"
)

// An abReport is the paired comparison of candidate B with baseline A,
// judged against an A/A run of the same design.
type abReport struct {
	MedianA, MedianB float64 // median sample of each arm
	MinA, MaxA       float64
	MinB, MaxB       float64
	Delta            float64 // median over blocks of (B-A)/A; negative means B is faster
	Wins, Losses     int     // blocks in which B was faster, slower; ties excluded
	P                float64 // two-sided sign test over Wins and Losses
	AADelta          float64 // median A/A block delta
	Floor            float64 // largest |A/A block delta|
	Verdict          string
}

// abDelta returns the relative paired difference of one ABBA block.
func abDelta(b pairedtiming.Block) float64 {
	a := (b.A1 + b.A2) / 2
	return ((b.B1+b.B2)/2 - a) / a
}

// analyzeAB compares ab, blocks of baseline A and candidate B, using aa,
// blocks of A against itself, as the noise floor. It claims B faster or
// slower only when the median delta lies outside the floor, the largest
// difference seen between identical arms, and the sign test rejects at
// abAlpha. Every sample must be positive and finite.
func analyzeAB(ab, aa []pairedtiming.Block) (abReport, error) {
	if len(ab) == 0 || len(aa) == 0 {
		return abReport{}, errors.New("need A/B and A/A blocks")
	}
	var a, b []float64
	for _, blk := range slices.Concat(ab, aa) {
		for _, v := range []float64{blk.A1, blk.B1, blk.B2, blk.A2} {
			if !(v > 0) || math.IsInf(v, 1) {
				return abReport{}, fmt.Errorf("invalid sample %v", v)
			}
		}
	}
	var r abReport
	deltas := make([]float64, len(ab))
	for i, blk := range ab {
		a = append(a, blk.A1, blk.A2)
		b = append(b, blk.B1, blk.B2)
		deltas[i] = abDelta(blk)
		switch {
		case deltas[i] < 0:
			r.Wins++
		case deltas[i] > 0:
			r.Losses++
		}
	}
	aaDeltas := make([]float64, len(aa))
	for i, blk := range aa {
		aaDeltas[i] = abDelta(blk)
		r.Floor = max(r.Floor, math.Abs(aaDeltas[i]))
	}
	r.MedianA, r.MinA, r.MaxA = medianOf(a), slices.Min(a), slices.Max(a)
	r.MedianB, r.MinB, r.MaxB = medianOf(b), slices.Min(b), slices.Max(b)
	r.Delta = medianOf(deltas)
	r.AADelta = medianOf(aaDeltas)
	r.P = pairedtiming.SignTest(r.Wins, r.Losses)
	switch {
	case math.Abs(r.Delta) <= r.Floor:
		r.Verdict = abWithinFloor
	case r.P >= abAlpha:
		r.Verdict = abNotSignificant
	case r.Delta < 0:
		r.Verdict = abFaster
	default:
		r.Verdict = abSlower
	}
	return r, nil
}

func (r abReport) String() string {
	return fmt.Sprintf("A median=%.3fus [%.3f,%.3f] B median=%.3fus [%.3f,%.3f] speedup=%.3fx delta=%+.2f%% wins=%d losses=%d sign_p=%.3g aa_delta=%+.2f%% aa_floor=%.2f%% verdict=%q",
		r.MedianA, r.MinA, r.MaxA, r.MedianB, r.MinB, r.MaxB, 1/(1+r.Delta),
		100*r.Delta, r.Wins, r.Losses, r.P, 100*r.AADelta, 100*r.Floor, r.Verdict)
}

func medianOf(x []float64) float64 {
	s := slices.Sorted(slices.Values(x))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func TestAnalyzeAB(t *testing.T) {
	// blocks returns n blocks with A at a and B at b, alternating a small
	// jitter so deltas are not all equal.
	blocks := func(n int, a, b float64) []pairedtiming.Block {
		out := make([]pairedtiming.Block, n)
		for i := range out {
			j := 1 + 0.001*float64(i%3)
			out[i] = pairedtiming.Block{A1: a * j, B1: b * j, B2: b, A2: a}
		}
		return out
	}
	noise := func(n int, a, eps float64) []pairedtiming.Block {
		out := make([]pairedtiming.Block, n)
		for i := range out {
			s := eps
			if i%2 == 1 {
				s = -eps
			}
			out[i] = pairedtiming.Block{A1: a, B1: a * (1 + s), B2: a * (1 + s), A2: a}
		}
		return out
	}
	flat := func(n int, a, b float64) []pairedtiming.Block {
		return slices.Repeat([]pairedtiming.Block{{A1: a, B1: b, B2: b, A2: a}}, n)
	}
	tests := []struct {
		name    string
		ab, aa  []pairedtiming.Block
		verdict string
	}{
		{"faster beyond floor", blocks(20, 10, 5), noise(20, 10, 0.01), abFaster},
		{"slower beyond floor", blocks(20, 10, 12), noise(20, 10, 0.01), abSlower},
		{"faster within floor", blocks(20, 10, 9.5), noise(20, 10, 0.06), abWithinFloor},
		// -2/10 and ±2/10 are the same float: a delta exactly at the floor.
		{"at the floor", flat(20, 10, 8), slices.Concat(flat(10, 10, 12), flat(10, 10, 8)), abWithinFloor},
		{"too few blocks", blocks(5, 10, 5), noise(5, 10, 0.01), abNotSignificant},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := analyzeAB(tt.ab, tt.aa)
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tt.verdict {
				t.Errorf("verdict = %q, want %q\n%v", r.Verdict, tt.verdict, r)
			}
		})
	}

	// Drift within a block cancels: A averages 10 here.
	if d := abDelta(pairedtiming.Block{A1: 9, B1: 4, B2: 6, A2: 11}); d != -0.5 {
		t.Errorf("abDelta = %v, want -0.5", d)
	}

	r, err := analyzeAB(blocks(20, 10, 5), noise(20, 10, 0.01))
	if err != nil {
		t.Fatal(err)
	}
	if r.Wins != 20 || r.Losses != 0 || r.P >= 1e-5 {
		t.Errorf("wins=%d losses=%d p=%g, want 20, 0, < 1e-5", r.Wins, r.Losses, r.P)
	}
	if math.Abs(r.Delta+0.5) > 0.01 || math.Abs(r.Floor-0.01) > 1e-9 || r.MedianA < 10 || r.MedianB < 5 || r.MedianB > 5.01 {
		t.Errorf("unexpected report %v", r)
	}

	for _, bad := range [][]pairedtiming.Block{nil, {{A1: 0, B1: 1, B2: 1, A2: 1}}, {{A1: 1, B1: math.NaN(), B2: 1, A2: 1}}, {{A1: 1, B1: math.Inf(1), B2: 1, A2: 1}}} {
		if _, err := analyzeAB(bad, noise(4, 1, 0.01)); err == nil {
			t.Errorf("analyzeAB(%v) succeeded, want error", bad)
		}
	}
	if _, err := analyzeAB(blocks(4, 1, 1), nil); err == nil {
		t.Error("analyzeAB without A/A blocks succeeded, want error")
	}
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
// that count. analyzeAB judges each candidate against the A/A blocks of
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
				if !bytes.Equal(values, ref.Values) || !bytes.Equal(scales, wantScales) {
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
				rep, err := analyzeAB(blocks[c.name], blocks["A"])
				if err != nil {
					t.Fatalf("%s %s: %v", name, c.name, err)
				}
				t.Logf("%s A=main(block 32) %s(block %d): %v", name, c.name, c.block, rep)
				if c == armB && rep.Verdict == abSlower {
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
