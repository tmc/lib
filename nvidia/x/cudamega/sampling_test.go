// SPDX-License-Identifier: Apache-2.0

package cudamega_test

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudasample"
	"github.com/tmc/lib/nvidia/x/parity"
)

// sampleLogits is the distribution the distribution tests draw from: no
// token dominates, and token 1 holds about a fifth of the mass at
// temperature 0.7, so dropping it moves the distribution well past the
// sampling noise.
var sampleLogits = []float32{1.2, 1.0, 0.7, 0.3, 0, -0.4, -0.9, -1.5}

const (
	sampleDraws = 20000
	sampleTemp  = 0.7
)

// softmaxAt returns softmax(logits/temp) in float64.
func softmaxAt(logits []float32, temp float64) []float64 {
	p := make([]float64, len(logits))
	var sum float64
	for i, x := range logits {
		if math.IsInf(float64(x), -1) {
			continue
		}
		p[i] = math.Exp(float64(x) / temp)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

// empirical returns the frequencies of draws over vocab tokens.
func empirical(t *testing.T, draws []int32, vocab int) []float64 {
	t.Helper()
	p := make([]float64, vocab)
	for i, tok := range draws {
		if tok < 0 || int(tok) >= vocab {
			t.Fatalf("draw %d: token %d outside [0, %d)", i, tok, vocab)
		}
		p[tok]++
	}
	for i := range p {
		p[i] /= float64(len(draws))
	}
	return p
}

// tvBound is the total-variation distance an empirical distribution of n
// draws over k tokens keeps from its own distribution except with
// probability 1e-6: the mean, at most sqrt(k/(2 pi n)), plus McDiarmid's
// deviation sqrt(ln(1e6)/(2n)), since one draw moves the distance by at
// most 1/n.
func tvBound(n, k int) float64 {
	return math.Sqrt(float64(k)/(2*math.Pi*float64(n))) + math.Sqrt(math.Log(1e6)/(2*float64(n)))
}

// hostDraws draws n tokens with the host reference, row i at seed
// seed0+i, request request, position position0+i.
func hostDraws(logits []float32, n int, seed0 uint64, request uint32, temp float32) []int32 {
	out := make([]int32, n)
	for i := range out {
		row := cudamega.SampleRow{Seed: seed0, Request: request, Temperature: temp}
		out[i] = cudamega.SampleGumbelMaxCPU(logits, row, uint32(i))
	}
	return out
}

// sampleFloor is the A/A floor of the distribution contract: the total
// variation between the empirical distributions of independent host
// reference runs of sampleDraws draws.
func sampleFloor(t *testing.T) parity.Spread {
	t.Helper()
	var aa []float64
	for k := range uint64(8) {
		a := empirical(t, hostDraws(sampleLogits, sampleDraws, 100+2*k, 0, sampleTemp), len(sampleLogits))
		b := empirical(t, hostDraws(sampleLogits, sampleDraws, 101+2*k, 0, sampleTemp), len(sampleLogits))
		tv, err := parity.TotalVariation(a, b)
		if err != nil {
			t.Fatal(err)
		}
		aa = append(aa, tv)
	}
	s, err := parity.SpreadOf(aa)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// checkDraws judges draws against softmax(logits/temp) with
// [parity.TVBound] and reports whether the verdict is want.
func checkDraws(t *testing.T, name string, draws []int32, logits []float32, temp float64, floor parity.Spread, want parity.Verdict) {
	t.Helper()
	got := empirical(t, draws, len(logits))
	r, err := parity.TVBound(softmaxAt(logits, temp), got, tvBound(len(draws), len(logits)), floor)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	if r.Verdict != want {
		t.Errorf("%s: %v, want %v", name, r, want)
	} else {
		t.Logf("%s: %v", name, r)
	}
}

func TestGumbelUniformKey(t *testing.T) {
	base := cudamega.SampleRow{Seed: 0x5eed, Request: 3, Temperature: 1}
	u := cudamega.GumbelUniform(base, 17, 5)
	if u <= 0 || u >= 1 {
		t.Fatalf("GumbelUniform = %g, want in (0, 1)", u)
	}
	if again := cudamega.GumbelUniform(base, 17, 5); again != u {
		t.Fatalf("replay drew %g, want %g", again, u)
	}
	// With request 0 the stream is cudasample's (seed, step) stream.
	r0 := base
	r0.Request = 0
	for tok := range 9 {
		if got, want := cudamega.GumbelUniform(r0, 17, tok), cudasample.PhiloxUniformFloat32(base.Seed, 17, tok); got != want {
			t.Errorf("request 0, token %d: %g, want cudasample's %g", tok, got, want)
		}
	}
	// Every component of the key moves the draw.
	tests := []struct {
		name string
		row  cudamega.SampleRow
		pos  uint32
		tok  int
	}{
		{"seed", cudamega.SampleRow{Seed: base.Seed + 1, Request: base.Request}, 17, 5},
		{"seed high word", cudamega.SampleRow{Seed: base.Seed + 1<<32, Request: base.Request}, 17, 5},
		{"request", cudamega.SampleRow{Seed: base.Seed, Request: base.Request + 1}, 17, 5},
		{"position", base, 18, 5},
		{"token in word", base, 17, 6},
		{"token in block", base, 17, 9},
	}
	for _, tt := range tests {
		if got := cudamega.GumbelUniform(tt.row, tt.pos, tt.tok); got == u {
			t.Errorf("%s: draw unchanged at %g", tt.name, got)
		}
	}
}

func TestSampleGumbelMaxCPUGreedy(t *testing.T) {
	logits := []float32{0.5, 2, -1, 2, 1}
	for _, temp := range []float32{0, -1} {
		row := cudamega.SampleRow{Seed: 9, Temperature: temp}
		for pos := range uint32(16) {
			if got := cudamega.SampleGumbelMaxCPU(logits, row, pos); got != 1 {
				t.Fatalf("temperature %g, position %d: token %d, want the lowest-index argmax 1", temp, pos, got)
			}
		}
	}
}

// TestSampleGumbelMaxCPUDistribution checks the host reference draws
// softmax(logits/T) over positions and over requests, and that the
// contract fails a wrong temperature and a dropped logit.
func TestSampleGumbelMaxCPUDistribution(t *testing.T) {
	floor := sampleFloor(t)
	if b := tvBound(sampleDraws, len(sampleLogits)); floor.Max > b {
		t.Fatalf("A/A floor %v exceeds the sampling bound %g", floor, b)
	}
	checkDraws(t, "positions", hostDraws(sampleLogits, sampleDraws, 7, 0, sampleTemp), sampleLogits, sampleTemp, floor, parity.Pass)

	requests := make([]int32, sampleDraws)
	for i := range requests {
		row := cudamega.SampleRow{Seed: 7, Request: uint32(i), Temperature: sampleTemp}
		requests[i] = cudamega.SampleGumbelMaxCPU(sampleLogits, row, 42)
	}
	checkDraws(t, "requests", requests, sampleLogits, sampleTemp, floor, parity.Pass)

	checkDraws(t, "control: temperature 1 judged at 0.7",
		hostDraws(sampleLogits, sampleDraws, 7, 0, 1), sampleLogits, sampleTemp, floor, parity.Fail)
	dropped := append([]float32(nil), sampleLogits...)
	dropped[1] = float32(math.Inf(-1))
	checkDraws(t, "control: token 1 dropped",
		hostDraws(dropped, sampleDraws, 7, 0, sampleTemp), sampleLogits, sampleTemp, floor, parity.Fail)
}

// TestSampleGumbelMaxCPURequestsIndependent checks that two requests
// sharing a seed and position draw independently: they agree about as
// often as two independent draws, sum p^2, not always.
func TestSampleGumbelMaxCPURequestsIndependent(t *testing.T) {
	var agree int
	for i := range sampleDraws {
		a := cudamega.SampleGumbelMaxCPU(sampleLogits, cudamega.SampleRow{Seed: 7, Request: 1, Temperature: sampleTemp}, uint32(i))
		b := cudamega.SampleGumbelMaxCPU(sampleLogits, cudamega.SampleRow{Seed: 7, Request: 2, Temperature: sampleTemp}, uint32(i))
		if a == b {
			agree++
		}
	}
	var want float64
	for _, p := range softmaxAt(sampleLogits, sampleTemp) {
		want += p * p
	}
	got := float64(agree) / sampleDraws
	if sd := math.Sqrt(want * (1 - want) / sampleDraws); math.Abs(got-want) > 5*sd {
		t.Fatalf("requests 1 and 2 agree on %.4f of draws, want %.4f +- %.4f", got, want, 5*sd)
	}
}

// drawsSource draws one token per thread with the device
// cudamega_gumbel_score: draw i ranks arm[i]'s logits with rows[i] at
// position pos[i].
const drawsSource = `
extern "C" __global__ void gumbel_draws(const float* logits, const cudamega_sample_row* rows,
        const unsigned* pos, const int* arm, int* out, int n, int vocab) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float* l = logits + (size_t)arm[i] * (size_t)vocab;
        float best_v = -1e30f;
        int best = 0;
        for (int v = 0; v < vocab; ++v) {
            float s = cudamega_gumbel_score(l[v], rows + i, pos[i], v);
            if (s > best_v) {
                best_v = s;
                best = v;
            }
        }
        out[i] = best;
    }
}
`

// A drawArm is one set of draws the device kernel makes.
type drawArm struct {
	name   string
	logits []float32
	rows   []cudamega.SampleRow
	pos    []uint32
}

// deviceDraws runs every arm's draws through the device
// cudamega_gumbel_score under cudahostemu, in one launch.
func deviceDraws(t *testing.T, arms []drawArm) [][]int32 {
	t.Helper()
	vocab := len(arms[0].logits)
	var logits, rows, pos, arm []byte
	n := 0
	for a, d := range arms {
		for _, x := range d.logits {
			logits = binary.LittleEndian.AppendUint32(logits, math.Float32bits(x))
		}
		for i, r := range d.rows {
			rows = binary.LittleEndian.AppendUint64(rows, r.Seed)
			rows = binary.LittleEndian.AppendUint32(rows, r.Request)
			rows = binary.LittleEndian.AppendUint32(rows, math.Float32bits(r.Temperature))
			pos = binary.LittleEndian.AppendUint32(pos, d.pos[i])
			arm = binary.LittleEndian.AppendUint32(arm, uint32(a))
		}
		n += len(d.rows)
	}
	dir := t.TempDir()
	res, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: cudamega.GumbelHeader + drawsSource,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(4), dim3(128), 0, gumbel_draws, logits, rows, pos, arm, out, %d, %d)", n, vocab),
		Buffers: []cudahostemu.Buffer{
			{Name: "logits", CType: "float", Data: logits},
			{Name: "rows", CType: "cudamega_sample_row", Data: rows},
			{Name: "pos", CType: "unsigned", Data: pos},
			{Name: "arm", CType: "int", Data: arm},
			{Name: "out", CType: "int", Data: cudahostemu.Poison(4 * n)},
		},
	})
	if err != nil {
		t.Fatalf("cudahostemu.Run: %v", err)
	}
	out := make([][]int32, len(arms))
	off := 0
	for a, d := range arms {
		out[a] = make([]int32, len(d.rows))
		for i := range out[a] {
			out[a][i] = int32(binary.LittleEndian.Uint32(res["out"][4*(off+i):]))
		}
		off += len(d.rows)
	}
	return out
}

// TestGumbelDeviceDistribution runs the device cudamega_gumbel_score
// under cudahostemu: every draw must equal the host reference's, and the
// draws must meet the distribution contract that a wrong temperature and
// a dropped logit fail.
func TestGumbelDeviceDistribution(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	arms := sampleArms()
	judgeArms(t, arms, deviceDraws(t, arms), 0)
}

// sampleArms are the draw sets the device distribution tests make: over
// positions and over requests, and the two controls the contract must
// fail.
func sampleArms() []drawArm {
	dropped := append([]float32(nil), sampleLogits...)
	dropped[1] = float32(math.Inf(-1))
	arm := func(name string, logits []float32, temp float32, byRequest bool) drawArm {
		d := drawArm{name: name, logits: logits}
		for i := range sampleDraws {
			r := cudamega.SampleRow{Seed: 7, Temperature: temp}
			p := uint32(i)
			if byRequest {
				r.Request, p = uint32(i), 42
			}
			d.rows = append(d.rows, r)
			d.pos = append(d.pos, p)
		}
		return d
	}
	return []drawArm{
		arm("positions", sampleLogits, sampleTemp, false),
		arm("requests", sampleLogits, sampleTemp, true),
		arm("control: temperature 1 judged at 0.7", sampleLogits, 1, false),
		arm("control: token 1 dropped", dropped, sampleTemp, false),
	}
}

// judgeArms checks the draws of [sampleArms] against the host reference
// and the distribution contract. A draw may differ from the host's only
// where the host's two best scores are within tieTol of each other, as
// a device logf one ulp from the host's can reorder; tieTol 0 demands
// every draw match.
func judgeArms(t *testing.T, arms []drawArm, draws [][]int32, tieTol float32) {
	t.Helper()
	for a, d := range arms {
		var ties, mismatch int
		for i, tok := range draws[a] {
			want := cudamega.SampleGumbelMaxCPU(d.logits, d.rows[i], d.pos[i])
			if tok == want {
				continue
			}
			got := cudamega.GumbelScore(d.logits[tok], d.rows[i], d.pos[i], int(tok))
			best := cudamega.GumbelScore(d.logits[want], d.rows[i], d.pos[i], int(want))
			gap := fmt.Sprintf("device token %d, host %d: score gap %g, logit gap %g",
				tok, want, best-got, d.logits[want]-d.logits[tok])
			if best-got <= tieTol*max(1, abs32(best)) {
				if ties < 3 {
					t.Logf("%s: draw %d at a near tie: %s", d.name, i, gap)
				}
				ties++
				continue
			}
			if mismatch < 3 {
				t.Errorf("%s: draw %d: %s", d.name, i, gap)
			}
			mismatch++
		}
		if mismatch > 0 {
			t.Errorf("%s: %d of %d draws differ from the host reference", d.name, mismatch, len(d.rows))
		}
		if ties > 0 {
			t.Logf("%s: %d of %d draws differ from the host at a near tie", d.name, ties, len(d.rows))
		}
	}
	floor := sampleFloor(t)
	want := []parity.Verdict{parity.Pass, parity.Pass, parity.Fail, parity.Fail}
	for a, d := range arms {
		checkDraws(t, d.name, draws[a], sampleLogits, sampleTemp, floor, want[a])
	}
}

func abs32(x float32) float32 { return float32(math.Abs(float64(x))) }

// TestLlamaDecodeHostEmuSampling runs the decode megakernel with
// per-row sampling under cudahostemu. Each row's token must be the host
// reference's draw from the logits the kernel produced, at the row's
// position; a replay must draw the same tokens; and a greedy row must
// stay greedy.
func TestLlamaDecodeHostEmuSampling(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers:       1,
		BatchM:          4,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       16,
		MaxSlots:        4,
		VocabSize:       48,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	w, err := cudamega.NewSyntheticLlamaWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaWeights: %v", err)
	}
	grid, err := cudamega.PrepareCooperativeGrid(4, 64, 256, 2, 2)
	if err != nil {
		t.Fatalf("PrepareCooperativeGrid: %v", err)
	}
	xIn := make([]float32, cfg.BatchM*cfg.HiddenDim)
	for i := range xIn {
		xIn[i] = float32((i*17)%29-14) * 0.05
	}
	slots := []int32{0, 1, 2, 3}
	pos := []int32{3, 5, 0, 9}
	// A high temperature flattens the synthetic logits, so the draws
	// leave the argmax; row 2 is greedy.
	sample := []cudamega.SampleRow{
		{Seed: 11, Request: 0, Temperature: 4},
		{Seed: 11, Request: 1, Temperature: 4},
		{Seed: 12, Request: 0, Temperature: 0},
		{Seed: 1<<40 | 13, Request: 7, Temperature: 2.5},
	}
	run := func(sample []cudamega.SampleRow) *cudamega.LlamaDecodeStepResult {
		t.Helper()
		got, _, err := cudamega.TraceLlamaDecodeHostEmu(context.Background(), cfg,
			cudamega.LlamaDecodeOptions{Sample: sample}, grid, w, xIn, slots, pos, nil, nil, nil, 1)
		if err != nil {
			t.Fatalf("TraceLlamaDecodeHostEmu: %v", err)
		}
		return got
	}
	got := run(sample)
	v := cfg.VocabSize
	var sampled int
	for m, row := range sample {
		logits := got.Logits[m*v : (m+1)*v]
		want := cudamega.SampleGumbelMaxCPU(logits, row, uint32(pos[m]))
		greedy := cudamega.SampleGumbelMaxCPU(logits, cudamega.SampleRow{}, 0)
		if got.Tokens[m] != want {
			t.Errorf("row %d: token %d, want the host draw %d (greedy %d)", m, got.Tokens[m], want, greedy)
		}
		if row.Temperature > 0 && want != greedy {
			sampled++
		}
		if row.Temperature <= 0 && got.Tokens[m] != greedy {
			t.Errorf("greedy row %d: token %d, want argmax %d", m, got.Tokens[m], greedy)
		}
	}
	if sampled == 0 {
		t.Fatalf("every sampled row drew its argmax; the test cannot tell sampling from greedy")
	}

	again := run(sample)
	for m := range sample {
		if again.Tokens[m] != got.Tokens[m] {
			t.Errorf("replay row %d: token %d, first run %d", m, again.Tokens[m], got.Tokens[m])
		}
	}

	// A batch of one row reproduces that row's token: the draw depends
	// on the row's key and position, not its place in the batch.
	solo := cfg
	solo.BatchM = 1
	one, _, err := cudamega.TraceLlamaDecodeHostEmu(context.Background(), solo,
		cudamega.LlamaDecodeOptions{Sample: sample[3:]}, grid, w, xIn[3*cfg.HiddenDim:], slots[3:], pos[3:], nil, nil, nil, 1)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeHostEmu(BatchM 1): %v", err)
	}
	if one.Tokens[0] != got.Tokens[3] {
		t.Errorf("row 3 alone drew %d, in the batch %d", one.Tokens[0], got.Tokens[3])
	}
}

func TestLlamaDecodeHostEmuSamplingInvalid(t *testing.T) {
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers: 1, BatchM: 2, HiddenDim: 32, IntermediateDim: 64, NumQHeads: 4, NumKVHeads: 2,
		HeadDim: 8, MaxSeqLen: 8, MaxSlots: 1, VocabSize: 32, RMSNormEps: 1e-5, RoPETheta: 10000,
	}
	w, err := cudamega.NewSyntheticLlamaWeights(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	grid, err := cudamega.PrepareCooperativeGrid(2, 64, 256, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name   string
		sample []cudamega.SampleRow
	}{
		{"short", []cudamega.SampleRow{{Temperature: 1}}},
		{"long", make([]cudamega.SampleRow, 3)},
		{"NaN temperature", []cudamega.SampleRow{{}, {Temperature: float32(math.NaN())}}},
		{"infinite temperature", []cudamega.SampleRow{{Temperature: float32(math.Inf(1))}, {}}},
	}
	for _, tt := range tests {
		_, _, err := cudamega.TraceLlamaDecodeHostEmu(context.Background(), cfg,
			cudamega.LlamaDecodeOptions{Sample: tt.sample}, grid, w,
			make([]float32, 2*32), []int32{0, 0}, []int32{0, 1}, nil, nil, nil, 1)
		if !errors.Is(err, cudamega.ErrInvalidConfig) {
			t.Errorf("%s: err = %v, want ErrInvalidConfig", tt.name, err)
		}
	}
}

func ExampleSampleGumbelMaxCPU() {
	logits := []float32{2, 1, 0.5}
	greedy := cudamega.SampleRow{}
	row := cudamega.SampleRow{Seed: 1, Request: 0, Temperature: 1}
	fmt.Println(cudamega.SampleGumbelMaxCPU(logits, greedy, 0))
	same := cudamega.SampleGumbelMaxCPU(logits, row, 5) == cudamega.SampleGumbelMaxCPU(logits, row, 5)
	fmt.Println(same)
	// Output:
	// 0
	// true
}
