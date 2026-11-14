//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"os"
	"slices"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudaroofline/streamread"
)

// TestDecodeFloor reports the device span of the serving step's decode at
// 1, 4 and 16 rows against its floor: the step's bytes at this host's
// measured streaming-read ceiling (see cudaroofline.BandwidthRecordDir;
// nvidia/x/cmd/streamceiling writes it), plus one graph launch and
// synchronize. The arms run interleaved over rounds, with a repeat of the
// 1-row arm as a null control and a doubled launch count as a positive
// one. It fails if the positive control does not double or if a step's
// device time is below its memory floor, which would mean the byte count
// or the ceiling is wrong. Run it with LLAMA_DECODE_FLOOR=1.
func TestDecodeFloor(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_DECODE_FLOOR") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_DECODE_FLOOR is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots, ctxLen = 16, 300
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	model := decodeFloorModel(t, step)
	launchSync := launchSyncTime(t, step)
	t.Logf("device %s, ceiling %.1f GB/s (%s), launch+sync %v", model.Ceiling.Device, model.Ceiling.PeakMemoryGBps, model.Ceiling.MemoryBasis(), launchSync)

	ctx := context.Background()
	prompt := make([]serveRow, ctxLen)
	for i := range prompt {
		prompt[i] = serveRow{token: int32(1000 + i), pos: i}
	}
	for slot := range slots {
		for i := range prompt {
			prompt[i].slot = slot
		}
		if _, err := step.run(ctx, prompt, []int{ctxLen - 1}); err != nil {
			t.Fatal(err)
		}
	}
	wb := 2
	if step.fp8 {
		wb = 1
	}
	// Each arm is a batch of rows timed over launches back-to-back graph
	// launches. b1-aa repeats b1 as a null control; b1-x2 doubles b1's
	// launches as a positive control: its span must double.
	const launches, rounds = 3, 12
	arms := []struct {
		name     string
		rows     int
		launches int
	}{
		{"b1", 1, launches},
		{"b1-aa", 1, launches},
		{"b4", 4, launches},
		{"b16", 16, launches},
		{"b1-x2", 1, 2 * launches},
	}
	span := make([][]float64, len(arms)) // ns per round
	for r := range rounds {
		for k := range arms {
			ai := (k + r) % len(arms)
			a := arms[ai]
			rows := make([]serveRow, a.rows)
			for i := range rows {
				rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			}
			span[ai] = append(span[ai], float64(graphSpan(t, step, rows, a.launches)))
		}
	}
	ratio := func(a, b int) (med float64, above, below int) {
		var rs []float64
		for r := range rounds {
			x := span[a][r] / span[b][r]
			rs = append(rs, x)
			switch {
			case x > 1:
				above++
			case x < 1:
				below++
			}
		}
		return medianOf(rs), above, below
	}
	aa, up, down := ratio(1, 0)
	t.Logf("A/A b1-aa/b1: median %.4f, %d above %d below, sign p %.3f", aa, up, down, signTestP(up, down))
	x2, _, _ := ratio(4, 0)
	t.Logf("positive control b1-x2/b1 span: median %.4f, want 2", x2)
	if x2 < 1.9 || x2 > 2.1 {
		t.Errorf("b1-x2/b1 span ratio %.4f, want 2: the span does not measure the launches", x2)
	}
	for ai, a := range arms[:4] {
		perStep := medianOf(span[ai]) / float64(a.launches)
		bytes, err := decodeStepBytes(eng.mCfg, decodeWork{Rows: a.rows, Context: ctxLen, WeightBytes: wb, HeadBytes: wb, KV: step.kvLayout.Codec})
		if err != nil {
			t.Fatal(err)
		}
		f, err := newDecodeFloor(model, bytes, float64(launchSync))
		if err != nil {
			t.Fatal(err)
		}
		lo, hi := slices.Min(span[ai]), slices.Max(span[ai])
		t.Logf("%s at context %d: device %.1f us/step (range %.1f-%.1f over %d rounds)", a.name, ctxLen, perStep/1e3, lo/float64(a.launches)/1e3, hi/float64(a.launches)/1e3, rounds)
		t.Logf("  %s", f.Report(perStep))
		j := model.Judge(cudaroofline.Operation{Name: "decode_step", Bytes: bytes}, uint64(perStep))
		if j.Verdict != cudaroofline.VerdictAccepted {
			t.Errorf("%s: device time %.0f ns judged %s: %s", a.name, perStep, j.Verdict, j.Reason)
		}
	}
}

// decodeFloorModel returns the roofline model of step's device at device
// residency, with this host's measured bandwidth record.
func decodeFloorModel(t *testing.T, step *serveStep) *cudaroofline.Model {
	t.Helper()
	name, err := step.dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	arch, err := streamread.Arch(step.dev.Raw())
	if err != nil {
		t.Fatal(err)
	}
	dir, err := cudaroofline.BandwidthRecordDir()
	if err != nil {
		t.Fatal(err)
	}
	records, err := cudaroofline.ReadBandwidthRecords(dir)
	if err != nil {
		t.Fatal(err)
	}
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	m, err := cudaroofline.NewHostModel(host, name, arch, cudaroofline.DeviceResident, records)
	if err != nil {
		t.Fatal(err)
	}
	if m.Ceiling.MemoryBasis() != cudaroofline.HostMeasuredCeiling {
		t.Fatalf("no device-resident bandwidth record for %s in %s; run nvidia/x/cmd/streamceiling", name, dir)
	}
	return m
}

// launchSyncTime returns the median wall time of launching an empty graph
// on step's stream and synchronizing the stream: the host cost every
// captured step pays at least once.
func launchSyncTime(t *testing.T, step *serveStep) time.Duration {
	t.Helper()
	var ds []time.Duration
	err := step.dev.WithContext(func() error {
		g, err := cudagraph.New(step.dev)
		if err != nil {
			return err
		}
		defer g.Destroy()
		e, err := g.Instantiate()
		if err != nil {
			return err
		}
		defer e.Destroy()
		for i := range 220 {
			start := time.Now()
			if err := e.Launch(step.stream); err != nil {
				return err
			}
			if err := step.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			if i >= 20 {
				ds = append(ds, time.Since(start))
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
	return ds[len(ds)/2]
}

// TestDecodeFloorOps attributes the decode step's device time to its op
// names at 1 and 4 rows, as opDeviceTimes measures them, against the
// step's graph time. A repeat of the 1-row arm is the null control.
// Run it with LLAMA_DECODE_FLOOR=1.
func TestDecodeFloorOps(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_DECODE_FLOOR") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_DECODE_FLOOR is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots, ctxLen, rounds = 16, 300, 8
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	prompt := make([]serveRow, ctxLen)
	for i := range prompt {
		prompt[i] = serveRow{token: int32(1000 + i), pos: i}
	}
	for slot := range 4 {
		for i := range prompt {
			prompt[i].slot = slot
		}
		if _, err := step.run(context.Background(), prompt, []int{ctxLen - 1}); err != nil {
			t.Fatal(err)
		}
	}
	arms := []struct {
		name string
		rows int
	}{{"b1", 1}, {"b1-aa", 1}, {"b4", 4}}
	opNs := make([]map[string][]float64, len(arms))
	graphNs := make([][]float64, len(arms))
	var names []string
	for r := range rounds {
		for k := range arms {
			ai := (k + r) % len(arms)
			rows := make([]serveRow, arms[ai].rows)
			outs := make([]int, len(rows))
			for i := range rows {
				rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
				outs[i] = i
			}
			ot := opDeviceTimes(t, step, rows, outs)
			if opNs[ai] == nil {
				opNs[ai] = map[string][]float64{}
			}
			for _, n := range ot.names {
				opNs[ai][n] = append(opNs[ai][n], float64(ot.totals[n]))
				if !slices.Contains(names, n) {
					names = append(names, n)
				}
			}
			graphNs[ai] = append(graphNs[ai], float64(graphTime(t, step, rows)))
		}
	}
	total := func(ai int) float64 {
		s := 0.0
		for _, xs := range opNs[ai] {
			s += medianOf(xs)
		}
		return s
	}
	for ai, a := range arms {
		g := medianOf(graphNs[ai])
		t.Logf("%s: graph %.1f us, eager op sum %.1f us (%.3fx)", a.name, g/1e3, total(ai)/1e3, total(ai)/g)
	}
	t.Logf("%-18s %10s %10s %10s %10s", "op", "b1 us", "b1-aa us", "b4 us", "b1-b4 us")
	for _, n := range names {
		b1, aa, b4 := medianOf(opNs[0][n]), medianOf(opNs[1][n]), medianOf(opNs[2][n])
		t.Logf("%-18s %10.1f %10.1f %10.1f %10.1f", n, b1/1e3, aa/1e3, b4/1e3, (b1-b4)/1e3)
	}
}

// TestDecodeFloorGEMMWidth compares bf16 steps whose projection multiplies
// run at gemmMinRows 2 against the same steps at gemmMinRows 0, at 1, 2
// and 4 decode rows and for a 64-row prefill with one output, on device
// spans of interleaved arms with an A/A repeat of the 1-row arm. It fails
// if width 2 changes the greedy tokens of any of them, or makes any of
// them slower than the A/A spread allows. Run it with LLAMA_DECODE_FLOOR=1.
func TestDecodeFloorGEMMWidth(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_DECODE_FLOOR") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_DECODE_FLOOR is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots, ctxLen, rounds, decode, prefillRows, prefillSlot = 16, 300, 12, 32, 64, 5
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if step.fp8 {
		t.Skip("gemmMinRows applies to bf16 steps")
	}
	if err := step.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	t.Logf("gemmMinRows as built: %d", step.gemmMinRows)
	ctx := context.Background()
	prompt := make([]serveRow, ctxLen)
	for i := range prompt {
		prompt[i] = serveRow{token: int32(1000 + i), pos: i}
	}
	for slot := range 4 {
		for i := range prompt {
			prompt[i].slot = slot
		}
		if _, err := step.run(ctx, prompt, []int{ctxLen - 1}); err != nil {
			t.Fatal(err)
		}
	}
	setWidth := func(w int) {
		step.gemmMinRows = w
		if err := step.dev.WithContext(func() error { step.resetCapturedGraphs(); return nil }); err != nil {
			t.Fatal(err)
		}
	}
	// prefill is a fresh 64-token prompt on a slot no decode arm reads,
	// with only its last row as output.
	prefill := make([]serveRow, prefillRows)
	for i := range prefill {
		prefill[i] = serveRow{token: int32(2000 + i), slot: prefillSlot, pos: i}
	}
	prefillOuts := []int{prefillRows - 1}

	// greedy decodes n slots together from the end of their prompts and
	// returns each slot's tokens, the first step's logits, and the token
	// the prefill step picks.
	vocab := eng.mCfg.VocabSize
	greedy := func(w, n int) ([][]int32, []float32, int32) {
		setWidth(w)
		toks := make([][]int32, n)
		cur := make([]int32, n)
		for i := range cur {
			cur[i] = 1234
		}
		logits := make([]float32, n*vocab)
		outs := make([]int, n)
		for i := range outs {
			outs[i] = i
		}
		for k := range decode {
			rows := make([]serveRow, n)
			for i := range rows {
				rows[i] = serveRow{token: cur[i], slot: i, pos: ctxLen + k}
			}
			out, err := step.run(ctx, rows, outs)
			if err != nil {
				t.Fatal(err)
			}
			if k == 0 {
				if err := step.dev.WithContext(func() error { return step.logits.Slice(0, n*vocab).CopyToHost(logits) }); err != nil {
					t.Fatal(err)
				}
			}
			for i := range n {
				cur[i] = out[i]
				toks[i] = append(toks[i], out[i])
			}
		}
		out, err := step.run(ctx, prefill, prefillOuts)
		if err != nil {
			t.Fatal(err)
		}
		return toks, logits, out[0]
	}
	for _, n := range []int{1, 2, 4} {
		baseToks, baseLogits, basePre := greedy(0, n)
		w2Toks, w2Logits, w2Pre := greedy(2, n)
		maxDiff := 0.0
		for i := range baseLogits {
			maxDiff = max(maxDiff, math.Abs(float64(baseLogits[i]-w2Logits[i])))
		}
		t.Logf("b%d: first-step max |logit diff| %.6g; prefill token %d, w2 %d", n, maxDiff, basePre, w2Pre)
		for i := range n {
			t.Logf("b%d slot %d greedy %d tokens: base %v", n, i, decode, baseToks[i])
			if !slices.Equal(baseToks[i], w2Toks[i]) {
				t.Logf("b%d slot %d greedy %d tokens: w2   %v", n, i, decode, w2Toks[i])
				t.Errorf("b%d slot %d: 2-row plans change the greedy tokens", n, i)
			}
		}
		if basePre != w2Pre {
			t.Errorf("prefill: 2-row plans change the token, %d to %d", basePre, w2Pre)
		}
	}

	type arm struct {
		name   string
		rows   []serveRow
		outs   []int
		width  int
		ns     []float64
		versus int // index of the arm this one is compared with, or -1
	}
	decodeRows := func(n int) ([]serveRow, []int) {
		rows, outs := make([]serveRow, n), make([]int, n)
		for i := range rows {
			rows[i], outs[i] = serveRow{token: 1234, slot: i, pos: ctxLen}, i
		}
		return rows, outs
	}
	var arms []*arm
	add := func(name string, rows []serveRow, outs []int, width, versus int) {
		arms = append(arms, &arm{name: name, rows: rows, outs: outs, width: width, versus: versus})
	}
	r1, o1 := decodeRows(1)
	r2, o2 := decodeRows(2)
	r4, o4 := decodeRows(4)
	add("b1", r1, o1, 0, -1)
	add("b1-aa", r1, o1, 0, -1)
	add("b1-w2", r1, o1, 2, 0)
	add("b2", r2, o2, 0, -1)
	add("b2-w2", r2, o2, 2, 3)
	add("b4", r4, o4, 0, -1)
	add("b4-w2", r4, o4, 2, 5)
	add("p64", prefill, prefillOuts, 0, -1)
	add("p64-w2", prefill, prefillOuts, 2, 7)
	const launches = 3
	for r := range rounds {
		for k := range arms {
			a := arms[(k+r)%len(arms)]
			setWidth(a.width)
			a.ns = append(a.ns, float64(graphSpanOutputs(t, step, a.rows, a.outs, launches))/launches)
		}
	}
	setWidth(0)
	for _, a := range arms {
		t.Logf("%-7s device %.1f us/step (range %.1f-%.1f over %d rounds)", a.name, medianOf(a.ns)/1e3, slices.Min(a.ns)/1e3, slices.Max(a.ns)/1e3, rounds)
	}
	ratio := func(a, b *arm) (med float64, up, down int) {
		var rs []float64
		for r := range rounds {
			x := a.ns[r] / b.ns[r]
			rs = append(rs, x)
			if x > 1 {
				up++
			} else if x < 1 {
				down++
			}
		}
		return medianOf(rs), up, down
	}
	aa, up, down := ratio(arms[1], arms[0])
	t.Logf("A/A    b1-aa/b1: median %.4f, %d above %d below, sign p %.4f", aa, up, down, signTestP(up, down))
	// Width 2 is slower if its median ratio exceeds the A/A spread (at
	// least 0.5%) and most rounds agree, at sign test p < 0.05.
	tol := max(0.005, math.Abs(aa-1))
	for _, a := range arms {
		if a.versus < 0 {
			continue
		}
		b := arms[a.versus]
		med, up, down := ratio(a, b)
		p := signTestP(up, down)
		t.Logf("w2     %s/%s: median %.4f, %d above %d below, sign p %.4f", a.name, b.name, med, up, down, p)
		if med > 1+tol && up > down && p < 0.05 {
			t.Errorf("%s is slower than %s: median ratio %.4f exceeds 1+%.4f at sign p %.4f", a.name, b.name, med, tol, p)
		}
	}
}
