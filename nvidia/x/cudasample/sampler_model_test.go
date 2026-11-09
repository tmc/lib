package cudasample_test

import (
	"math"
	"math/rand/v2"
	"regexp"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasample"
)

// Scratch word offsets of sampler.cu.
const (
	srPMass   = 0
	srPCount  = 512
	srKCount  = 768
	srBest    = 1024
	srPAbove  = 1026
	srPLimit  = 1028
	srArrived = 1030
	srVMax    = 1031
	srKPrefix = 1032
	srPPrefix = 1033
	srKAbove  = 1034
	srFlags   = 1035
	// The draw pass zeroes srState through srState+srStateWords-1.
	srState      = 1024
	srStateWords = 64
)

// srOffsets names each constant above by the #define of sampler.cu it
// copies.
var srOffsets = map[string]int{
	"SR_PMASS":       srPMass,
	"SR_PCOUNT":      srPCount,
	"SR_KCOUNT":      srKCount,
	"SR_BEST":        srBest,
	"SR_PABOVE":      srPAbove,
	"SR_PLIMIT":      srPLimit,
	"SR_ARRIVED":     srArrived,
	"SR_VMAX":        srVMax,
	"SR_KPREFIX":     srKPrefix,
	"SR_PPREFIX":     srPPrefix,
	"SR_KABOVE":      srKAbove,
	"SR_FLAGS":       srFlags,
	"SR_STATE":       srState,
	"SR_STATE_WORDS": srStateWords,
}

// TestSamplerModelScratchLayout checks that the model's scratch offsets are
// sampler.cu's, define for define, and that the layout fits: the histograms
// end where the state begins, 64-bit fields are 8-byte aligned, no two
// fields overlap, and the state the draw pass zeroes ends the row.
func TestSamplerModelScratchLayout(t *testing.T) {
	defines := map[string]int{}
	for _, m := range regexp.MustCompile(`(?m)^#define (SR_[A-Z_]+) (\d+)`).FindAllStringSubmatch(cudasample.SamplerKernelSource, -1) {
		v, _ := strconv.Atoi(m[2])
		defines[m[1]] = v
	}
	if len(defines) == 0 {
		t.Fatal("sampler.cu defines no SR_ offsets")
	}
	for name, v := range defines {
		got, ok := srOffsets[name]
		switch {
		case !ok:
			t.Errorf("sampler.cu defines %s %d, which the model does not copy", name, v)
		case got != v:
			t.Errorf("%s = %d in sampler.cu, %d in the model", name, v, got)
		}
	}
	for name := range srOffsets {
		if _, ok := defines[name]; !ok {
			t.Errorf("the model copies %s, which sampler.cu does not define", name)
		}
	}

	type field struct {
		name        string
		start, size int // in 32-bit words
	}
	fields := []field{
		{"pmass", srPMass, 512}, {"pcount", srPCount, 256}, {"kcount", srKCount, 256},
		{"best", srBest, 2}, {"pabove", srPAbove, 2}, {"plimit", srPLimit, 2},
		{"arrived", srArrived, 1}, {"vmax", srVMax, 1}, {"kprefix", srKPrefix, 1},
		{"pprefix", srPPrefix, 1}, {"kabove", srKAbove, 1}, {"flags", srFlags, 1},
	}
	used := make([]string, cudasample.SampleScratchWords)
	for _, f := range fields {
		if f.size == 2 && f.start%2 != 0 {
			t.Errorf("u64 %s at word %d is not 8-byte aligned", f.name, f.start)
		}
		for w := f.start; w < f.start+f.size; w++ {
			if w >= len(used) {
				t.Fatalf("%s ends past the %d-word row", f.name, len(used))
			}
			if used[w] != "" {
				t.Errorf("%s and %s share word %d", used[w], f.name, w)
			}
			used[w] = f.name
		}
		if f.start >= srState && f.start+f.size > srState+srStateWords {
			t.Errorf("%s ends past the state the draw pass zeroes", f.name)
		}
	}
	if srPCount+256 > srState || srKCount+256 > srState {
		t.Error("a histogram overlaps the state")
	}
	if srState+srStateWords != cudasample.SampleScratchWords {
		t.Errorf("state ends at word %d, row at %d", srState+srStateWords, cudasample.SampleScratchWords)
	}
}

func get64(st []uint32, w int) uint64    { return uint64(st[w]) | uint64(st[w+1])<<32 }
func set64(st []uint32, w int, v uint64) { st[w], st[w+1] = uint32(v), uint32(v>>32) }

func sampleKey(v float32) uint32 {
	b := math.Float32bits(v)
	if b&0x80000000 != 0 {
		return ^b
	}
	return b | 0x80000000
}

func sampleValue(k uint32) float32 {
	if k&0x80000000 != 0 {
		return math.Float32frombits(k & 0x7fffffff)
	}
	return math.Float32frombits(^k)
}

func expf(x float32) float32 { return float32(math.Exp(float64(x))) }
func logf(x float32) float32 { return float32(math.Log(float64(x))) }

// modelSampleRows runs SampleRows, pass by pass, on the host: a line for
// line model of sampler.cu in which each block's threads run as one loop
// and the blocks of a row run in the order order returns. It tests the
// kernel's algorithm, not the kernel; the GPU tests compare the kernel
// itself with SampleSeededCPU.
func modelSampleRows(logits, xScale, wScale []float32, params []cudasample.SampleRowParams, scratch []uint32, tokens []int32, vocab int, order func(n int) []int) {
	nb := cudasample.SampleBlocks(vocab)
	for pass := range cudasample.SamplePasses {
		for r, p := range params {
			for _, b := range order(nb) {
				modelBlock(logits, xScale, wScale, p, scratch[r*cudasample.SampleScratchWords:(r+1)*cudasample.SampleScratchWords], tokens, r, b, nb, vocab, pass)
			}
		}
	}
}

func modelBlock(logits, xScale, wScale []float32, p cudasample.SampleRowParams, st []uint32, tokens []int32, r, block, nb, vocab, pass int) {
	t := p.Temperature
	if !(t > 0) {
		return
	}
	kOn := p.TopK > 0 && int(p.TopK) < vocab
	pOn := p.TopP > 0 && p.TopP < 1
	mOn := p.MinP > 0
	if pass >= 1 && pass <= 4 && !kOn && !pOn {
		return
	}
	row := logits[r*vocab : (r+1)*vocab]
	scaled := xScale != nil || wScale != nil
	sx := float32(1)
	if xScale != nil {
		sx = xScale[r]
	}
	load := func(i int) (float32, bool) {
		v := row[i]
		if scaled {
			w := float32(1)
			if wScale != nil {
				w = wScale[i]
			}
			v *= sx * w
		}
		if !(v > float32(math.Inf(-1))) {
			return 0, false
		}
		if v == 0 {
			v = 0
		}
		return v, true
	}
	begin := block * cudasample.SampleTile
	end := min(vocab, begin+cudasample.SampleTile)
	degenerate := pass > 0 && st[srFlags]&1 != 0
	var vmax float32
	if pass > 0 {
		vmax = sampleValue(st[srVMax])
	}

	switch {
	case pass == 0:
		var best uint32
		for i := begin; i < end; i++ {
			if v, ok := load(i); ok {
				best = max(best, sampleKey(v))
			}
		}
		if best != 0 {
			st[srVMax] = max(st[srVMax], best)
		}
	case pass <= 4:
		shift := 32 - 8*pass
		var hi uint32
		if pass != 1 {
			hi = 0xffffffff << (shift + 8)
		}
		var kcount, pcount [256]uint32
		var pmass [256]uint64
		if !degenerate {
			kprefix, pprefix := st[srKPrefix], st[srPPrefix]
			for i := begin; i < end; i++ {
				v, ok := load(i)
				if !ok {
					continue
				}
				key := sampleKey(v)
				d := key >> shift & 255
				if kOn && key&hi == kprefix {
					kcount[d]++
				}
				if pOn && key&hi == pprefix {
					pcount[d]++
					pmass[d] += uint64(expf((v-vmax)/t) * (1 << 40))
				}
			}
		}
		for b := range 256 {
			st[srKCount+b] += kcount[b]
			st[srPCount+b] += pcount[b]
			set64(st, srPMass+2*b, get64(st, srPMass+2*b)+pmass[b])
		}
	default:
		var best uint64
		if !degenerate {
			var kt, pt uint32
			if kOn {
				kt = st[srKPrefix]
			}
			if pOn {
				pt = st[srPPrefix]
			}
			thr := max(kt, pt)
			for i := begin; i < end; i++ {
				v, ok := load(i)
				if !ok || sampleKey(v) < thr {
					continue
				}
				x := (v - vmax) / t
				if mOn && expf(x) < p.MinP {
					continue
				}
				w := cudasample.Philox4x32_10(p.Seed, p.Step, uint64(i>>2))[i&3]
				u := (float32(w>>9) + 0.5) * (1.0 / 8388608.0)
				s := x + -logf(-logf(u))
				if s == 0 {
					s = 0
				}
				best = max(best, uint64(sampleKey(s))<<32|uint64(0xffffffff-uint32(i)))
			}
		}
		if best != 0 {
			set64(st, srBest, max(get64(st, srBest), best))
		}
	}

	st[srArrived]++
	if int(st[srArrived]) != nb {
		return
	}
	switch {
	case pass == 0:
		if k := st[srVMax]; k == 0 || math.IsInf(float64(sampleValue(k)), 1) {
			st[srFlags] = 1
		}
		st[srArrived] = 0
	case pass <= 4:
		shift := 32 - 8*pass
		if !degenerate {
			if kOn {
				above := uint64(st[srKAbove])
				d := modelSelect(st[srKCount:srKCount+256], nil, uint64(p.TopK-1), &above)
				st[srKPrefix] |= d << shift
				st[srKAbove] = uint32(above)
			}
			if pOn {
				var mass [256]uint64
				for b := range mass {
					mass[b] = get64(st, srPMass+2*b)
				}
				if pass == 1 {
					var z uint64
					for _, m := range mass {
						z += m
					}
					set64(st, srPLimit, uint64(float64(p.TopP)*float64(z)))
				}
				above := get64(st, srPAbove)
				d := modelSelect(st[srPCount:srPCount+256], mass[:], get64(st, srPLimit), &above)
				st[srPPrefix] |= d << shift
				set64(st, srPAbove, above)
			}
		}
		clear(st[:srState])
		st[srArrived] = 0
	default:
		if packed := get64(st, srBest); !degenerate && packed != 0 {
			tokens[r] = int32(0xffffffff - uint32(packed))
		}
		clear(st[srState : srState+srStateWords])
	}
}

func modelSelect(count []uint32, weight []uint64, limit uint64, above *uint64) uint32 {
	run := *above
	var chosen uint32
	chosenAbove := run
	for d := 255; d >= 0; d-- {
		if count[d] == 0 {
			continue
		}
		if run > limit {
			break
		}
		chosen, chosenAbove = uint32(d), run
		if weight != nil {
			run += weight[d]
		} else {
			run += uint64(count[d])
		}
	}
	*above = chosenAbove
	return chosen
}

// randomRow returns logits with ties, NaNs and infinities sprinkled in at
// the rates given in tenths of a percent.
func randomRow(rng *rand.Rand, vocab int, ties bool) []float32 {
	row := make([]float32, vocab)
	for i := range row {
		v := float32(rng.NormFloat64() * 3)
		if ties {
			v = float32(math.Round(float64(v)*2) / 2)
		}
		switch rng.IntN(1000) {
		case 0:
			v = nan
		case 1:
			v = negInf
		case 2:
			v = negZ
		}
		row[i] = v
	}
	return row
}

// TestSamplerModelMatchesReference checks that the algorithm of SampleRows
// draws the token SampleSeededCPU draws, for any order of its blocks, with
// and without the FP8 logit scales.
func TestSamplerModelMatchesReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	shuffled := func(n int) []int { return rng.Perm(n) }
	inOrder := func(n int) []int {
		o := make([]int, n)
		for i := range o {
			o[i] = i
		}
		return o
	}
	vocabs := []int{1, 3, 4, 5, 4095, 4096, 4097, 9001, 33000}
	paramSets := []cudasample.SampleRowParams{
		{Temperature: 1},
		{Temperature: 0.7, TopK: 1},
		{Temperature: 0.7, TopK: 40},
		{Temperature: 1.3, TopP: 0.9},
		{Temperature: 1, TopP: 0.3},
		{Temperature: 0.6, MinP: 0.05},
		{Temperature: 0.8, TopK: 50, TopP: 0.95, MinP: 0.01},
		{Temperature: 2, TopK: 5000, TopP: 0.999},
		{Temperature: 0}, // greedy: the token stays as written
	}
	cases := 0
	for _, vocab := range vocabs {
		for _, ties := range []bool{false, true} {
			for _, fp8 := range []bool{false, true} {
				rows := len(paramSets)
				logits := make([]float32, 0, rows*vocab)
				for range rows {
					logits = append(logits, randomRow(rng, vocab, ties)...)
				}
				var xScale, wScale []float32
				if fp8 {
					xScale = make([]float32, rows)
					for r := range xScale {
						xScale[r] = 0.01 + rng.Float32()
					}
					wScale = make([]float32, vocab)
					for i := range wScale {
						wScale[i] = 0.5 + rng.Float32()
					}
				}
				params := make([]cudasample.SampleRowParams, rows)
				for r, p := range paramSets {
					p.Seed, p.Step = rng.Uint64(), uint64(rng.IntN(1000))
					params[r] = p
				}
				for _, order := range []func(int) []int{inOrder, shuffled} {
					scratch := make([]uint32, rows*cudasample.SampleScratchWords)
					tokens := make([]int32, rows)
					for r := range tokens {
						tokens[r] = -7
					}
					modelSampleRows(logits, xScale, wScale, params, scratch, tokens, vocab, order)
					for w, x := range scratch {
						if x != 0 {
							t.Fatalf("vocab %d: scratch word %d = %d after the last pass, want 0", vocab, w, x)
						}
					}
					for r, p := range params {
						scaledRow := make([]float32, vocab)
						for i, l := range logits[r*vocab : (r+1)*vocab] {
							if fp8 {
								l *= xScale[r] * wScale[i]
							}
							scaledRow[i] = l
						}
						want := int32(-7)
						if p.Temperature > 0 {
							tok, _, err := cudasample.SampleSeededCPU(scaledRow, cudasample.SequenceSampleParams{
								SeqSeed: p.Seed, StepOffset: p.Step, Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP,
							})
							if err == nil {
								want = tok
							}
						}
						if tokens[r] != want {
							t.Fatalf("vocab %d ties %v fp8 %v row %d %+v: model drew %d, reference %d", vocab, ties, fp8, r, p, tokens[r], want)
						}
						cases++
					}
				}
			}
		}
	}
	t.Logf("%d rows agree", cases)
}

// TestSamplerModelDegenerate checks that a row with no finite largest value
// keeps the token the argmax wrote.
func TestSamplerModelDegenerate(t *testing.T) {
	rows := [][]float32{
		{nan, negInf, nan},
		{1, posInf, 2},
	}
	for _, row := range rows {
		scratch := make([]uint32, cudasample.SampleScratchWords)
		tokens := []int32{42}
		params := []cudasample.SampleRowParams{{Temperature: 1, TopK: 2, TopP: 0.5}}
		modelSampleRows(row, nil, nil, params, scratch, tokens, len(row), func(n int) []int { return []int{0} })
		if tokens[0] != 42 {
			t.Fatalf("%v: token %d, want the argmax's 42", row, tokens[0])
		}
		for w, x := range scratch {
			if x != 0 {
				t.Fatalf("%v: scratch word %d = %d, want 0", row, w, x)
			}
		}
	}
}

// TestSamplerModelBoundaries draws 300 seeds from rows built so that a
// filter's boundary falls on signed zeros, on a tie split across blocks,
// or below a digit bucket that has tokens above it in an earlier radix
// pass, and compares each draw with SampleSeededCPU.
func TestSamplerModelBoundaries(t *testing.T) {
	spread := func(n int, lo, hi float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = lo + (hi-lo)*float32(i)/float32(n)
		}
		return out
	}
	acrossBlocks := make([]float32, 3*cudasample.SampleTile)
	for i := range acrossBlocks {
		acrossBlocks[i] = -float32(i%97) / 10
	}
	acrossBlocks[5], acrossBlocks[cudasample.SampleTile+7], acrossBlocks[2*cudasample.SampleTile+9] = 3, 2, 2
	// 20 tokens in [16, 32) sit in a higher top-level digit than the 1000
	// in [8, 16), so top_k 40 must carry the 20 into the later passes.
	carried := append(spread(20, 16, 31), spread(1000, 8, 15.9)...)
	tests := []struct {
		name string
		row  []float32
		p    cudasample.SampleRowParams
	}{
		{"signed zeros top_k", []float32{negZ, 0, -1, negZ}, cudasample.SampleRowParams{Temperature: 1, TopK: 1}},
		{"signed zeros top_p", []float32{-1, negZ, 0, -3}, cudasample.SampleRowParams{Temperature: 1, TopP: 0.5}},
		{"tie across blocks top_k", acrossBlocks, cudasample.SampleRowParams{Temperature: 1, TopK: 2}},
		{"top_k carried above", carried, cudasample.SampleRowParams{Temperature: 1000, TopK: 40}},
		{"top_p carried above", carried, cudasample.SampleRowParams{Temperature: 1000, TopP: 0.04}},
		{"joint carried above", carried, cudasample.SampleRowParams{Temperature: 1000, TopK: 500, TopP: 0.04, MinP: 0.5}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			vocab := len(tt.row)
			seen := map[int32]bool{}
			for seed := range uint64(300) {
				p := tt.p
				p.Seed = seed
				scratch := make([]uint32, cudasample.SampleScratchWords)
				tokens := []int32{-7}
				modelSampleRows(tt.row, nil, nil, []cudasample.SampleRowParams{p}, scratch, tokens, vocab, func(n int) []int { return rand.New(rand.NewPCG(seed, 0)).Perm(n) })
				want, _, err := cudasample.SampleSeededCPU(tt.row, cudasample.SequenceSampleParams{SeqSeed: p.Seed, Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP})
				if err != nil {
					t.Fatal(err)
				}
				if tokens[0] != want {
					t.Fatalf("seed %d: model drew %d, reference %d", seed, tokens[0], want)
				}
				seen[want] = true
			}
			if len(seen) < 2 {
				t.Fatalf("300 seeds drew only %v; the row does not test a boundary", seen)
			}
		})
	}
}
