//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestServeStepTiming reports the wall time of serving steps: a prefill of
// a 300-token prompt, and decode steps at several widths with 300 tokens of
// context. It asserts nothing; run it with LLAMA_SERVE_TIMING=1.
func TestServeStepTiming(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	if strings.EqualFold(os.Getenv("LLAMA_SERVE_DTYPE"), "fp8") {
		cfg.Precision = "fp8"
	}
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots, ctxLen = 64, 300
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	ctx := context.Background()
	median := func(f func() error, n int) time.Duration {
		var ds []time.Duration
		for range n {
			start := time.Now()
			if err := f(); err != nil {
				t.Fatal(err)
			}
			ds = append(ds, time.Since(start))
		}
		sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
		return ds[len(ds)/2]
	}
	prompt := make([]serveRow, ctxLen)
	for i := range prompt {
		prompt[i] = serveRow{token: int32(1000 + i), pos: i}
	}
	for slot := range slots {
		for i := range prompt {
			prompt[i].slot = slot
		}
		d := median(func() error { _, err := step.run(ctx, prompt, []int{ctxLen - 1}); return err }, 1)
		if slot == 0 {
			t.Logf("prefill %d rows: %v", ctxLen, d)
		}
	}
	d := median(func() error { _, err := step.run(ctx, prompt, []int{ctxLen - 1}); return err }, 9)
	t.Logf("prefill %d rows: median %v", ctxLen, d)
	for _, b := range []int{1, 4, 16, 64} {
		rows := make([]serveRow, b)
		outs := make([]int, b)
		for i := range rows {
			rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			outs[i] = i
		}
		d := median(func() error { _, err := step.run(ctx, rows, outs); return err }, 50)
		t.Logf("decode %d rows at context %d: median %v", b, ctxLen, d)
		if b == 1 || b == 16 {
			opTimes(t, step, rows, outs)
		}
	}
	// A mixed step, as at c=16: 16 decoding sequences and a prompt chunk.
	mixed := make([]serveRow, 0, 384)
	var mixedOuts []int
	for i := range 16 {
		mixed = append(mixed, serveRow{token: 1234, slot: i, pos: ctxLen})
		mixedOuts = append(mixedOuts, i)
	}
	for p := 0; len(mixed) < cap(mixed); p++ {
		mixed = append(mixed, serveRow{token: int32(1000 + p), slot: 16, pos: p})
	}
	mixedOuts = append(mixedOuts, len(mixed)-1)
	d = median(func() error { _, err := step.run(ctx, mixed, mixedOuts); return err }, 50)
	t.Logf("mixed 16 decode and %d prompt rows: median %v", len(mixed)-16, d)
	opTimes(t, step, mixed, mixedOuts)
	opTimes(t, step, prompt, []int{ctxLen - 1})
	for _, m := range []int{stepdesc.PadRows(16), stepdesc.PadRows(ctxLen)} {
		planTimes(t, step, m)
	}
}

// planTimes reports the time of each candidate algorithm of the layer
// multiplies at width m, marking the one the step uses.
func planTimes(t *testing.T, step *serveStep, m int) {
	t.Helper()
	normX, attn, act, resD := step.normX.Ptr(), step.attn.Ptr(), step.act.Ptr(), step.x.Ptr()
	if step.fp8 {
		normX, attn, act, resD = step.normXFP8.Ptr(), step.attnFP8.Ptr(), step.actFP8.Ptr(), step.qkv.Ptr()
	}
	err := step.dev.WithContext(func() error {
		for _, g := range []struct {
			name string
			p    *servePlan
			x, d driver.DevicePtr
			w    func(serveLayer) driver.DevicePtr
		}{
			{"qkv", step.qkvP[m], normX, step.qkv.Ptr(), func(l serveLayer) driver.DevicePtr { return l.qkv }},
			{"o", step.oP[m], attn, resD, func(l serveLayer) driver.DevicePtr { return l.o }},
			{"gate-up", step.guP[m], normX, step.gu.Ptr(), func(l serveLayer) driver.DevicePtr { return l.gateUp }},
			{"down", step.downP[m], act, resD, func(l serveLayer) driver.DevicePtr { return l.down }},
		} {
			times, err := step.timePlan(g.p, g.x, g.d, g.w)
			if err != nil {
				return err
			}
			var b strings.Builder
			for i, d := range times {
				mark := ""
				if g.p.candidates[i].Algo == g.p.algo {
					mark = "*"
				}
				fmt.Fprintf(&b, " %.3f%s", float64(d.Microseconds())/1000, mark)
			}
			t.Logf("%d rows %-8s ms:%s", m, g.name, b.String())
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// TestServePlanTimes compares heuristic first-choice (candidates[0]) vs
// top-16 tuned plan times across stepdesc.PadWidths in bf16 and fp8, and flags any
// non-monotonic width transitions where a smaller width m is slower than the
// next larger width. Run with LLAMA_SERVE_TIMING=1.
func TestServePlanTimes(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	for _, dtype := range []string{"bf16", "fp8"} {
		t.Run(dtype, func(t *testing.T) {
			t.Setenv("LLAMA_SERVE_DTYPE", dtype)
			cfg := Llama3_2_1BConfig(path)
			cfg.Precision = "bf16"
			cfg.MaxSeqLen = 2048
			eng, err := GetOrCompileEngine(cfg)
			if err != nil {
				t.Fatal(err)
			}
			step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
			if err != nil {
				t.Fatal(err)
			}
			defer step.close()

			normX, attn, act, resD := step.normX.Ptr(), step.attn.Ptr(), step.act.Ptr(), step.x.Ptr()
			if step.fp8 {
				normX, attn, act, resD = step.normXFP8.Ptr(), step.attnFP8.Ptr(), step.actFP8.Ptr(), step.qkv.Ptr()
			}
			widths := stepdesc.PadWidths(serveDecodeRows)
			err = step.dev.WithContext(func() error {
				for _, g := range []struct {
					name   string
					plans  map[int]*servePlan
					widths []int
					scale  int
					x, d   driver.DevicePtr
					w      func(serveLayer) driver.DevicePtr
				}{
					{"qkv", step.qkvP, widths, 1, normX, step.qkv.Ptr(), func(l serveLayer) driver.DevicePtr { return l.qkv }},
					{"o", step.oP, widths, 1, attn, resD, func(l serveLayer) driver.DevicePtr { return l.o }},
					{"gate-up", step.guP, widths, 1, normX, step.gu.Ptr(), func(l serveLayer) driver.DevicePtr { return l.gateUp }},
					{"down", step.downP, widths, 1, act, resD, func(l serveLayer) driver.DevicePtr { return l.down }},
					{"lm-head", step.headP, stepdesc.PadWidths(serveOutputRows), max(1, len(step.layers)), normX, step.logits.Ptr(), func(serveLayer) driver.DevicePtr { return step.lmHead }},
				} {
					tunedByWidth := map[int]time.Duration{}
					for _, m := range g.widths {
						p := g.plans[m]
						times, err := step.timePlan(p, g.x, g.d, g.w)
						if err != nil {
							return err
						}
						if len(times) == 0 {
							continue
						}
						cand0 := times[0] / time.Duration(g.scale)
						tuned := cand0
						tunedIdx := 0
						for i, c := range p.candidates {
							if c.Algo == p.algo {
								tuned = times[i] / time.Duration(g.scale)
								tunedIdx = i
								break
							}
						}
						tunedByWidth[m] = tuned
						t.Logf("dtype=%s op=%-8s m=%3d cands=%2d pick=%2d heuristic0=%.3fms tuned=%.3fms",
							dtype, g.name, m, len(times), tunedIdx,
							float64(cand0.Microseconds())/1000,
							float64(tuned.Microseconds())/1000)
					}
					for _, v := range servePlanMonotonicViolations(g.name, g.widths, tunedByWidth) {
						t.Logf("MONOTONICITY WARNING (%s): %s", dtype, v)
					}
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

// opTimes reports the device time of each op name of rows' step, as
// opDeviceTimes measures it.
//
// An op run alone at full load can run at lower clocks than in a step: on
// an L4 at its power limit, prefill gate-up reads up to 1.5x its time in a
// step. The report marks the multiplies wide enough to be compute-bound.
func opTimes(t *testing.T, step *serveStep, rows []serveRow, outs []int) {
	t.Helper()
	ot := opDeviceTimes(t, step, rows, outs)
	sh, names, totals, sum := ot.shape, ot.names, ot.totals, ot.sum
	// The width of each multiply, by op name.
	gemmRows := map[string]int{"qkv": sh.rows, "o": sh.rows, "gate-up": sh.rows, "down": sh.rows, "lm-head": sh.outputs}
	t.Logf("ops for %d rows (%d outputs), device time in a graph, total %v:", len(rows), len(outs), sum)
	for _, n := range names {
		launch := float64(totals[n].Nanoseconds()) / 1000 / float64(ot.launches[n])
		note := ""
		if gemmRows[n] > 64 {
			note = "  compute-bound GEMM: device clock-sensitive; use nsys or step wall"
		}
		t.Logf("  %-17s %8.3f ms %5.1f%% %7.2f us/launch%s", n, float64(totals[n].Microseconds())/1000, 100*float64(totals[n])/float64(sum), launch, note)
	}
}

// An opDeviceTime is the device time of each op name of a step, from
// opDeviceTimes.
type opDeviceTime struct {
	shape    serveShape
	names    []string // in launch order
	totals   map[string]time.Duration
	launches map[string]int
	sum      time.Duration
}

// opDeviceTimes runs one step over rows to set up its inputs, then returns
// the device time of each op name: its launches, a pass over all layers at
// a time so that as in a step each layer's weights come from memory rather
// than the L2 cache, are captured reps times into one graph, and a replay
// of the graph is timed with events. Timing launches from the host instead
// measures the host's launch rate, not the kernels.
func opDeviceTimes(t *testing.T, step *serveStep, rows []serveRow, outs []int) opDeviceTime {
	t.Helper()
	if _, err := step.run(context.Background(), rows, outs); err != nil {
		t.Fatal(err)
	}
	sh, lerr := step.layout(rows, outs)
	if lerr != nil {
		t.Fatal(lerr)
	}
	const reps = 5
	var names []string
	byName := map[string][]serveOp{}
	launches := map[string]int{}
	for _, op := range step.ops(sh) {
		if byName[op.name] == nil {
			names = append(names, op.name)
		}
		byName[op.name] = append(byName[op.name], op)
		launches[op.name]++
	}
	start, err := step.dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer start.Close()
	end, err := step.dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer end.Close()
	totals := map[string]time.Duration{}
	var sum time.Duration
	for _, n := range names {
		d, err := step.opGraphTime(byName[n], reps, start, end)
		if err != nil {
			t.Fatalf("time %s: %v", n, err)
		}
		totals[n] = d / reps
		sum += totals[n]
	}
	return opDeviceTime{shape: sh, names: names, totals: totals, launches: launches, sum: sum}
}

// opGraphTime captures reps passes of ops into one graph, replays it once to
// warm up, and returns the device time of a second replay.
func (s *serveStep) opGraphTime(ops []serveOp, reps int, start, end *cuda.Event) (time.Duration, error) {
	err := s.dev.WithContext(func() error {
		var err error
		g, cerr := cudagraph.CaptureWithMode(s.stream, driver.StreamCaptureModeThreadLocal, func() {
			for range reps {
				for _, op := range ops {
					if err = op.run(); err != nil {
						return
					}
				}
			}
		})
		if g != nil {
			defer g.Destroy()
		}
		if err = errors.Join(err, cerr); err != nil {
			return fmt.Errorf("capture: %w", err)
		}
		e, err := g.Instantiate()
		if err != nil {
			return fmt.Errorf("instantiate: %w", err)
		}
		defer e.Destroy()
		if err := e.Launch(s.stream); err != nil {
			return err
		}
		if err := start.Record(s.stream); err != nil {
			return err
		}
		if err := e.Launch(s.stream); err != nil {
			return err
		}
		if err := end.Record(s.stream); err != nil {
			return err
		}
		return s.stream.Synchronize(context.Background())
	})
	if err != nil {
		return 0, err
	}
	return end.ElapsedSince(start)
}

// timePlan times each of p's candidate algorithms over every layer's
// weights, after a warm-up pass, and leaves p's algorithm unchanged.
// The caller holds the device context.
func (s *serveStep) timePlan(p *servePlan, x, d driver.DevicePtr, weight func(serveLayer) driver.DevicePtr) ([]time.Duration, error) {
	algo, workspace := p.algo, p.workspace
	defer func() { p.algo, p.workspace = algo, workspace }()
	times := make([]time.Duration, len(p.candidates))
	for i, c := range p.candidates {
		p.algo, p.workspace = c.Algo, c.WorkspaceSize
		for range 2 {
			start := time.Now()
			for _, l := range s.layers {
				if err := s.gemm(p, x, weight(l), d); err != nil {
					return nil, err
				}
			}
			if err := s.stream.Synchronize(context.Background()); err != nil {
				return nil, err
			}
			times[i] = time.Since(start)
		}
	}
	return times, nil
}

// TestServeDecodeIdle reports the device idle per decode step of the
// serving backend under the continuous scheduler: the wall time of a run of
// decode steps less the device time of the same steps, replayed with their
// rows and positions and timed with events between launches queued back to
// back. A control run adds a known host delay to each step, which the idle
// must show. It asserts nothing; run it with LLAMA_SERVE_TIMING=1.
func TestServeDecodeIdle(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := newTestServeBackend(t, eng, cfg, servingSequences)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	const delay = 200 * time.Microsecond
	for range 2 {
		for _, c := range []int{1, 4, 16} {
			for _, d := range []time.Duration{0, delay} {
				wall, dev, steps := decodeIdle(t, b, c, d)
				t.Logf("decode %d rows, host delay %v: %d steps, wall %v/step, device %v/step, idle %v/step",
					c, d, steps, wall, dev, wall-dev)
				if d == 0 && b.step.hostTiming {
					if summary := b.step.hostTimingSummary(c); summary != "" {
						t.Logf("  %s", summary)
					}
				}
			}
		}
	}
}

// decodeIdle generates from c prompts on b and returns the wall and device
// time per step of the decode steps carrying all c sequences, delaying the
// host by delay before each.
func decodeIdle(t *testing.T, b *serveBackend, c int, delay time.Duration) (wall, dev time.Duration, steps int) {
	t.Helper()
	const prompt, n = 300, 200
	b.step.resetHostTimings()
	b.lastStepEnd = time.Time{}
	tb := &timedBackend{serveBackend: b, delay: delay}
	sched, err := continuousbatch.New(tb, continuousbatch.Config{MaxActive: servingSequences, MaxQueue: 4 * servingSequences, MaxBatch: servingSequences, BatchWait: servingBatchWait, TokenBuffer: 1024, PrefillWorkers: 4})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := range c {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ids := make([]int32, prompt)
			for j := range ids {
				ids[j] = int32(1000 + i + j)
			}
			resp, err := sched.Submit(context.Background(), continuousbatch.Request{ID: fmt.Sprint("p", i), PromptTokenIDs: ids, MaxTokens: n, MinTokens: n})
			if err != nil {
				t.Error(err)
				return
			}
			for range resp.Tokens {
			}
			if err := <-resp.Done; err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if err := sched.Close(); err != nil {
		t.Fatal(err)
	}
	// Snapshot the host timings captured during the scheduler run before
	// graphTime replays steps on b.step.
	b.step.mu.Lock()
	capturedTimings := append([]serveHostTiming(nil), b.step.hostTimings...)
	b.step.mu.Unlock()
	// Once all c sequences decode, every prompt is prefilled, so these
	// steps carry decode rows alone and nothing runs between them.
	first, last := -1, -1
	for i, rows := range tb.rows {
		if len(rows) == c {
			if first < 0 {
				first = i
			}
			last = i
		}
	}
	if first < 0 {
		t.Fatalf("no decode step of %d rows", c)
	}
	for i := first; i <= last; i++ {
		if len(tb.rows[i]) != c {
			t.Fatalf("decode step %d has %d rows between steps of %d", i, len(tb.rows[i]), c)
		}
		dev += graphTime(t, b.step, tb.rows[i])
	}
	b.step.mu.Lock()
	b.step.hostTimings = capturedTimings
	b.step.mu.Unlock()
	steps = last - first + 1
	wall = tb.exit[last].Sub(tb.enter[first])
	return wall / time.Duration(steps), dev / time.Duration(steps), steps
}

// timedBackend records each decode call's rows and when it starts and
// ends, and spins for delay at its start.
type timedBackend struct {
	*serveBackend
	delay       time.Duration
	enter, exit []time.Time
	rows        [][]serveRow
}

func (b *timedBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	start := time.Now()
	b.enter = append(b.enter, start)
	var rows []serveRow
	for _, s := range states {
		if seq, ok := s.KV.(serveSequence); ok {
			rows = append(rows, serveRow{token: s.Current, slot: seq.slot, pos: s.Position})
		}
	}
	b.rows = append(b.rows, rows)
	for time.Since(start) < b.delay {
	}
	r := b.serveBackend.DecodeBatch(ctx, states)
	b.exit = append(b.exit, time.Now())
	return r
}

// graphTime returns the device time of one decode step over rows, from
// events between launches of its graph queued back to back, so that no
// host gap falls between them.
func graphTime(t *testing.T, step *serveStep, rows []serveRow) time.Duration {
	t.Helper()
	const reps = 3
	return graphSpan(t, step, rows, reps) / reps
}

// graphSpan returns the device span of launches back-to-back launches of
// rows' captured step, measured by events on its stream. Every row is an
// output.
func graphSpan(t *testing.T, step *serveStep, rows []serveRow, launches int) time.Duration {
	t.Helper()
	outs := make([]int, len(rows))
	for i := range outs {
		outs[i] = i
	}
	return graphSpanOutputs(t, step, rows, outs, launches)
}

// graphSpanOutputs is graphSpan for a step whose outputs are the rows
// indexed by outs.
func graphSpanOutputs(t *testing.T, step *serveStep, rows []serveRow, outs []int, launches int) time.Duration {
	t.Helper()
	// The step leaves rows' inputs on the device for the launches below.
	if _, err := step.run(context.Background(), rows, outs); err != nil {
		t.Fatal(err)
	}
	sh, lerr := step.layout(rows, outs)
	if lerr != nil {
		t.Fatal(lerr)
	}
	var d time.Duration
	err := step.dev.WithContext(func() error {
		exec, err := step.graph(sh)
		if err != nil {
			return err
		}
		var evs [2]*cuda.Event
		for i := range evs {
			if evs[i], err = step.dev.NewEvent(); err != nil {
				return err
			}
			defer evs[i].Close()
		}
		// A launch queued first keeps the timed ones from waiting on the host.
		if err := exec.Launch(step.stream); err != nil {
			return err
		}
		if err := evs[0].Record(step.stream); err != nil {
			return err
		}
		for range launches {
			if err := exec.Launch(step.stream); err != nil {
				return err
			}
		}
		if err := evs[1].Record(step.stream); err != nil {
			return err
		}
		if err := step.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		d, err = evs[1].ElapsedSince(evs[0])
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestServeHostTimingBreakdown(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLAMA_SERVE_HOST_TIMING", "1")
	arms := []struct {
		name     string
		pageable string
		syncDet  string
	}{
		{name: "baseline(pageable+sync_detok)", pageable: "1", syncDet: "1"},
		{name: "pinned+async_detok", pageable: "", syncDet: ""},
		{name: "mutant_pageable_io", pageable: "1", syncDet: ""},
		{name: "mutant_sync_detokenize", pageable: "", syncDet: "1"},
	}
	for _, arm := range arms {
		t.Setenv("LLAMA_SERVE_PAGEABLE_IO", arm.pageable)
		t.Setenv("LLAMA_SERVE_SYNC_DETOKENIZE", arm.syncDet)
		b, err := newTestServeBackend(t, eng, cfg, servingSequences)
		if err != nil {
			t.Fatal(err)
		}
		// Warm up once before measuring.
		_, _, _ = decodeIdle(t, b, 4, 0)
		for _, c := range []int{4, 16} {
			wall, dev, steps := decodeIdle(t, b, c, 0)
			summary := b.step.hostTimingSummary(c)
			b.step.resetHostTimings()
			t.Logf("[%s] decode %d rows: %d steps, wall %v/step, device %v/step, idle %v/step",
				arm.name, c, steps, wall, dev, wall-dev)
			t.Logf("  %s", summary)
		}
		b.Close()
	}
}
