package sample_test

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"testing"
	"unsafe"

	nnsample "github.com/tmc/lib/nvidia/x/nn/sample"
)

func logs(ps ...float64) []float32 {
	out := make([]float32, len(ps))
	for i, p := range ps {
		out[i] = float32(math.Log(p))
	}
	return out
}

// kept returns the indices of the nonzero entries of probs.
func kept(probs []float32) []int {
	var out []int
	for i, p := range probs {
		if p != 0 {
			out = append(out, i)
		}
	}
	return out
}

// TestSampleSeededCPUFilters checks which tokens each filter keeps,
// including ties at its boundary, both through filteredProbs and through
// the tokens 4000 seeds draw.
func TestSampleSeededCPUFilters(t *testing.T) {
	tests := []struct {
		name   string
		logits []float32
		p      nnsample.SequenceSampleParams
		want   []int
	}{
		{"no filter", logs(0.5, 0.3, 0.2), nnsample.SequenceSampleParams{Temperature: 1}, []int{0, 1, 2}},
		{"top_k", []float32{5, 1, 3, 4}, nnsample.SequenceSampleParams{Temperature: 1, TopK: 2}, []int{0, 3}},
		{"top_k tie at boundary", []float32{5, 3, 3, 1}, nnsample.SequenceSampleParams{Temperature: 1, TopK: 2}, []int{0, 1, 2}},
		{"top_k 1 tie", []float32{2, 2, 0}, nnsample.SequenceSampleParams{Temperature: 1, TopK: 1}, []int{0, 1}},
		{"top_k vocab", []float32{2, 1, 0}, nnsample.SequenceSampleParams{Temperature: 1, TopK: 3}, []int{0, 1, 2}},
		{"top_p", logs(0.5, 0.3, 0.2), nnsample.SequenceSampleParams{Temperature: 1, TopP: 0.7}, []int{0, 1}},
		{"top_p keeps the top token", logs(0.5, 0.3, 0.2), nnsample.SequenceSampleParams{Temperature: 1, TopP: 0.01}, []int{0}},
		{"top_p tie at boundary", logs(0.4, 0.2, 0.2, 0.2), nnsample.SequenceSampleParams{Temperature: 1, TopP: 0.5}, []int{0, 1, 2, 3}},
		{"top_p below tie", logs(0.4, 0.2, 0.2, 0.2), nnsample.SequenceSampleParams{Temperature: 1, TopP: 0.3}, []int{0}},
		{"top_p after temperature", logs(0.5, 0.3, 0.2), nnsample.SequenceSampleParams{Temperature: 0.25, TopP: 0.9}, []int{0, 1}},
		{"min_p", logs(0.5, 0.3, 0.2), nnsample.SequenceSampleParams{Temperature: 1, MinP: 0.5}, []int{0, 1}},
		{"joint top_k top_p", logs(0.4, 0.3, 0.2, 0.1), nnsample.SequenceSampleParams{Temperature: 1, TopK: 3, TopP: 0.6}, []int{0, 1}},
		{"joint top_p is of the full distribution", logs(0.4, 0.3, 0.2, 0.1), nnsample.SequenceSampleParams{Temperature: 1, TopK: 2, TopP: 0.5}, []int{0, 1}},
		{"nan and -inf excluded", []float32{nan, 1, negInf, 1}, nnsample.SequenceSampleParams{Temperature: 1}, []int{1, 3}},
		{"signed zeros tie", []float32{negZ, 0, -1}, nnsample.SequenceSampleParams{Temperature: 1, TopK: 1}, []int{0, 1}},
		{"+inf", []float32{1, posInf, posInf}, nnsample.SequenceSampleParams{Temperature: 1}, []int{1}},
		{"mask", []float32{9, 1, 2}, nnsample.SequenceSampleParams{Temperature: 1, AllowedBitmask: []uint32{0b110}}, []int{1, 2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, probs, err := nnsample.SampleSeededCPU(tt.logits, tt.p)
			if err != nil {
				t.Fatal(err)
			}
			if got := kept(probs); !slices.Equal(got, tt.want) {
				t.Fatalf("filteredProbs %v keeps %v, want %v", probs, got, tt.want)
			}
			drawn := map[int]bool{}
			for seed := range uint64(4000) {
				p := tt.p
				p.SeqSeed = seed
				tok, _, err := nnsample.SampleSeededCPU(tt.logits, p)
				if err != nil {
					t.Fatal(err)
				}
				drawn[int(tok)] = true
			}
			got := make([]int, 0, len(drawn))
			for i := range drawn {
				got = append(got, i)
			}
			slices.Sort(got)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("4000 seeds drew %v, want %v", got, tt.want)
			}
		})
	}
}

func TestSampleSeededCPUErrors(t *testing.T) {
	tests := []struct {
		name   string
		logits []float32
		p      nnsample.SequenceSampleParams
	}{
		{"empty", nil, nnsample.SequenceSampleParams{}},
		{"all masked", []float32{1, 2}, nnsample.SequenceSampleParams{Temperature: 1, AllowedBitmask: []uint32{0}}},
		{"all nan", []float32{nan, negInf}, nnsample.SequenceSampleParams{Temperature: 1}},
		{"nan temperature", []float32{1}, nnsample.SequenceSampleParams{Temperature: nan}},
		{"top_p above 1", []float32{1}, nnsample.SequenceSampleParams{Temperature: 1, TopP: 1.5}},
		{"min_p below 0", []float32{1}, nnsample.SequenceSampleParams{Temperature: 1, MinP: -0.1}},
		{"short mask", make([]float32, 40), nnsample.SequenceSampleParams{AllowedBitmask: []uint32{1}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, err := nnsample.SampleSeededCPU(tt.logits, tt.p); err == nil {
				t.Fatal("no error")
			}
		})
	}
}

// TestSampleSeededCPUGreedyLimit checks that a temperature near zero takes
// the argmax, and that zero takes the lowest-index argmax.
func TestSampleSeededCPUGreedyLimit(t *testing.T) {
	for row := range uint64(200) {
		logits := make([]float32, 1000)
		for i := range logits {
			logits[i] = 8 * (nnsample.PhiloxUniformFloat32(row, 77, i) - 0.5)
		}
		// Make the maximum unique by at least 1e-3.
		want := nnsample.SampleArgmaxCPU(logits)
		logits[want] += 1e-3
		for _, temp := range []float32{1e-6, 1e-12} {
			for seed := range uint64(5) {
				p := nnsample.SequenceSampleParams{SeqSeed: seed, StepOffset: row, Temperature: temp, TopK: 50, TopP: 0.9}
				got, _, err := nnsample.SampleSeededCPU(logits, p)
				if err != nil {
					t.Fatal(err)
				}
				if got != want {
					t.Fatalf("row %d temperature %g seed %d: got %d, want argmax %d", row, temp, seed, got, want)
				}
			}
		}
	}
	got, _, err := nnsample.SampleSeededCPU([]float32{1, 3, 3}, nnsample.SequenceSampleParams{SeqSeed: 5})
	if err != nil || got != 1 {
		t.Fatalf("temperature 0: got %d, %v, want 1", got, err)
	}
}

// oracleProbs is an independent float64 statement of the sampling
// distribution: the softmax of logits/temperature, restricted to the tokens
// with fewer than topK larger tokens, whose larger tokens hold at most topP
// of the probability, and whose probability is at least minP of the
// largest.
func oracleProbs(logits []float32, temp float64, topK int, topP, minP float64) []float64 {
	n := len(logits)
	vmax := math.Inf(-1)
	for _, l := range logits {
		vmax = max(vmax, float64(l))
	}
	p := make([]float64, n)
	var z float64
	for i, l := range logits {
		p[i] = math.Exp((float64(l) - vmax) / temp)
		z += p[i]
	}
	keep := make([]bool, n)
	for i, l := range logits {
		var above int
		var mass float64
		for j, m := range logits {
			if m > l {
				above++
				mass += p[j] / z
			}
		}
		keep[i] = (topK <= 0 || above < topK) && (topP <= 0 || topP >= 1 || mass <= topP) && p[i] >= minP
	}
	var kz float64
	for i := range p {
		if keep[i] {
			kz += p[i]
		}
	}
	for i := range p {
		if keep[i] {
			p[i] /= kz
		} else {
			p[i] = 0
		}
	}
	return p
}

// chiSquareCritical approximates the chi-square quantile with df degrees of
// freedom whose upper tail is that of z standard deviations (Wilson and
// Hilferty).
func chiSquareCritical(df int, z float64) float64 {
	k := float64(df)
	c := 1 - 2/(9*k) + z*math.Sqrt(2/(9*k))
	return k * c * c * c
}

// chiSquare draws n tokens with draw and returns the chi-square statistic
// against want and its degrees of freedom.
func chiSquare(t *testing.T, n int, want []float64, draw func(i int) int32) (float64, int) {
	t.Helper()
	counts := make([]int, len(want))
	for i := range n {
		tok := draw(i)
		if want[tok] == 0 {
			t.Fatalf("draw %d: token %d has probability 0", i, tok)
		}
		counts[tok]++
	}
	var x2 float64
	df := -1
	for i, p := range want {
		if p == 0 {
			continue
		}
		e := p * float64(n)
		d := float64(counts[i]) - e
		x2 += d * d / e
		df++
	}
	return x2, df
}

// TestSampleSeededCPUDistribution checks the frequencies of tokens drawn
// over seeds, and over steps of one seed, against oracleProbs. A control
// checks that the test rejects a neighboring distribution.
func TestSampleSeededCPUDistribution(t *testing.T) {
	logits := []float32{2.1, 0.3, 1.7, -0.4, 1.2, 0.9, -1.5, 2.4, 0.1, 1.5}
	tests := []struct {
		name  string
		temp  float32
		topK  int
		topP  float32
		minP  float32
		vocab []float32
	}{
		{name: "temperature", temp: 0.8, vocab: logits},
		{name: "hot", temp: 1.7, vocab: logits},
		{name: "top_k", temp: 1, topK: 6, vocab: logits},
		{name: "top_p", temp: 0.9, topP: 0.8, vocab: logits},
		{name: "min_p", temp: 1.1, minP: 0.2, vocab: logits},
		{name: "joint", temp: 0.7, topK: 7, topP: 0.95, minP: 0.02, vocab: logits},
	}
	const n = 30000
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			want := oracleProbs(tt.vocab, float64(tt.temp), tt.topK, float64(tt.topP), float64(tt.minP))
			params := func(seed, step uint64) nnsample.SequenceSampleParams {
				return nnsample.SequenceSampleParams{SeqSeed: seed, StepOffset: step, Temperature: tt.temp, TopK: tt.topK, TopP: tt.topP, MinP: tt.minP}
			}
			_, probs, err := nnsample.SampleSeededCPU(tt.vocab, params(0, 0))
			if err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if math.Abs(float64(probs[i])-want[i]) > 1e-5 {
					t.Fatalf("filteredProbs[%d] = %v, oracle %v", i, probs[i], want[i])
				}
			}
			for _, axis := range []string{"seeds", "steps"} {
				x2, df := chiSquare(t, n, want, func(i int) int32 {
					p := params(uint64(i), 3)
					if axis == "steps" {
						p = params(0xfeed, uint64(i))
					}
					tok, _, err := nnsample.SampleSeededCPU(tt.vocab, p)
					if err != nil {
						t.Fatal(err)
					}
					return tok
				})
				if crit := chiSquareCritical(df, 3.719); x2 > crit { // upper tail 1e-4
					t.Errorf("over %d %s: chi-square %.1f > %.1f (df %d)", n, axis, x2, crit, df)
				}
			}
		})
	}
	t.Run("control", func(t *testing.T) {
		// Draws at temperature 0.8 against the distribution at 0.9.
		wrong := oracleProbs(logits, 0.9, 0, 0, 0)
		x2, df := chiSquare(t, n, wrong, func(i int) int32 {
			tok, _, err := nnsample.SampleSeededCPU(logits, nnsample.SequenceSampleParams{SeqSeed: uint64(i), StepOffset: 3, Temperature: 0.8})
			if err != nil {
				t.Fatal(err)
			}
			return tok
		})
		if crit := chiSquareCritical(df, 3.719); x2 <= crit {
			t.Fatalf("control: chi-square %.1f <= %.1f; the test cannot tell temperature 0.8 from 0.9", x2, crit)
		}
	})
}

// TestSamplerKernelLayout checks that the Go constants and SampleRowParams
// agree with the #defines and struct of SamplerKernelSource.
func TestSamplerKernelLayout(t *testing.T) {
	src := nnsample.SamplerKernelSource
	for name, want := range map[string]int{
		"SAMPLE_THREADS":   nnsample.SampleThreads,
		"SAMPLE_TILE":      nnsample.SampleTile,
		"SAMPLE_PASSES":    nnsample.SamplePasses,
		"SAMPLE_ROW_WORDS": nnsample.SampleScratchWords,
	} {
		m := regexp.MustCompile(`#define ` + name + ` (\d+)`).FindStringSubmatch(src)
		if m == nil {
			t.Fatalf("no #define %s", name)
		}
		if got, _ := strconv.Atoi(m[1]); got != want {
			t.Errorf("%s = %d in the kernel, %d in Go", name, got, want)
		}
	}
	if got := unsafe.Sizeof(nnsample.SampleRowParams{}); got != 32 {
		t.Errorf("SampleRowParams is %d bytes, want 32", got)
	}
	fields := regexp.MustCompile(`(?s)struct SampleRowParams \{(.*?)\};`).FindStringSubmatch(src)
	if fields == nil {
		t.Fatal("no struct SampleRowParams")
	}
	want := regexp.MustCompile(`\s+`).ReplaceAllString(`unsigned long long seed; unsigned long long step; float temperature; float top_p; float min_p; int top_k;`, " ")
	if got := regexp.MustCompile(`\s+`).ReplaceAllString(fields[1], " "); got != " "+want+" " {
		t.Errorf("struct SampleRowParams {%s}, want {%s}", got, want)
	}
	if got := nnsample.SampleBlocks(128256); got != 32 {
		t.Errorf("SampleBlocks(128256) = %d, want 32", got)
	}
}

func ExampleSampleSeededCPU_topK() {
	logits := []float32{5, 3, 3, 1}
	// top_k 2 keeps token 0 and both tokens tied for second.
	_, probs, _ := nnsample.SampleSeededCPU(logits, nnsample.SequenceSampleParams{SeqSeed: 1, Temperature: 1, TopK: 2})
	fmt.Println(kept(probs))
	// Output: [0 1 2]
}

// deviceFence matches a PTX instruction that orders global memory for
// the whole device, with or without a predicate guard.
var deviceFence = regexp.MustCompile(`(?m)^\s*(?:@!?%p\d+\s+)?(?:membar\.gl|fence\.(?:sc|acq_rel)\.gpu);`)

// deviceFences returns the device-scope fence instructions in ptx.
func deviceFences(ptx string) []string { return deviceFence.FindAllString(ptx, -1) }

func TestDeviceFences(t *testing.T) {
	tests := []struct {
		line string
		want bool
	}{
		{"\tmembar.gl;", true},
		{"\tfence.sc.gpu;", true},
		{"\tfence.acq_rel.gpu;", true},
		{"\t@%p1 membar.gl;", true},
		{"\t@!%p2 fence.sc.gpu;", true},
		{"\tmembar.gl; // c", true},
		{"\tmembar.cta;", false},
		{"\tmembar.sys;", false},
		{"\tfence.sc.cta;", false},
		{"\tfence.proxy.async;", false},
		{"\t// membar.gl;", false},
	}
	for _, tt := range tests {
		if got := len(deviceFences(tt.line)) == 1; got != tt.want {
			t.Errorf("deviceFences(%q) found a fence: %v, want %v", tt.line, got, tt.want)
		}
	}
	ptx := "\tld.global.u32 %r1, [%rd1];\n\t@%p3 membar.gl;\n\tatom.global.add.u32 %r2, [%rd2], 1;\n\tmembar.gl;\n"
	if got := deviceFences(ptx); len(got) != 2 {
		t.Errorf("deviceFences found %q in a two-fence listing", got)
	}
}

func TestDecodeSampleStats(t *testing.T) {
	key := func(v float32) uint32 {
		b := math.Float32bits(v)
		if b&0x80000000 != 0 {
			return ^b
		}
		return b | 0x80000000
	}
	for _, v := range []float32{0, 1.5, -2.25, 1e-30, -1e30} {
		s := nnsample.DecodeSampleStats([]uint32{key(v), key(v), 7, 2})
		if s.VMax != v || s.Threshold != v || s.Kept != 7 || !s.Written || s.KeptArgmax {
			t.Errorf("%v: %+v", v, s)
		}
	}
	if s := nnsample.DecodeSampleStats([]uint32{key(1), 0, 3, 3}); !math.IsInf(float64(s.Threshold), -1) || !s.KeptArgmax {
		t.Errorf("no threshold: %+v", s)
	}
}
