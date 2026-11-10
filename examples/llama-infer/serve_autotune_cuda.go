//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/tmc/lib/examples/internal/regime"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/changeadmission"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// A serveAutotuneWorkload is the input every autotune trial runs: Rows
// sequences, each prefilled with Context tokens, then decoded. A parity run
// decodes ParityTokens greedy tokens; a timing session times Steps decode
// steps at a fixed position, so every session does the same work.
type serveAutotuneWorkload struct {
	Rows, Context, Steps, ParityTokens int
}

// defaultServeAutotuneWorkload is the workload of serve.continual_autotune.
var defaultServeAutotuneWorkload = serveAutotuneWorkload{Rows: 1, Context: 512, Steps: 8, ParityTokens: 16}

// serveAutotuneCUDA runs autotune trials on a shadow serving step, compiled
// with IKET and sharing the live engine's weights, and swaps admitted
// candidates into the live step between steps.
//
// The variant measured at Rows rows applies to steps of every row count.
type serveAutotuneCUDA struct {
	shadow *serveStep
	cal    *iket.ClockCalibration
	work   serveAutotuneWorkload

	// live is the serving step a swap changes. liveMu, held while a step
	// of live runs, is held across each trial too, so trials and serving
	// steps never share the device.
	live   *serveStep
	liveMu sync.Locker

	seq int
}

// newServeAutotuneCUDA builds the shadow step for live, which liveMu guards,
// and prefills the workload's sequences.
func newServeAutotuneCUDA(eng *ModelEngine, live *serveStep, liveMu sync.Locker, work serveAutotuneWorkload) (_ *serveAutotuneCUDA, err error) {
	if work.Rows <= 0 || work.Context <= 0 || work.Steps <= 0 || work.ParityTokens <= 0 {
		return nil, fmt.Errorf("autotune workload %+v: every count must be positive", work)
	}
	if work.Context+work.ParityTokens > eng.mCfg.MaxSeqLen {
		return nil, fmt.Errorf("autotune workload: %d context and %d parity tokens exceed %d positions", work.Context, work.ParityTokens, eng.mCfg.MaxSeqLen)
	}
	snap := *defaultServeSettingsSnapshot()
	snap.Model.WeightDType = "bf16"
	if eng.weights.fp8 {
		snap.Model.WeightDType = "fp8"
	}
	snap.Tracing.IKETEnabled = true
	shadow, err := newServeStepWithSettingsIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, work.Rows, &snap, true)
	if err != nil {
		return nil, fmt.Errorf("autotune shadow step: %w", err)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, shadow.close())
		}
	}()
	if shadow.iket == nil {
		return nil, errors.New("autotune shadow step: iket is not enabled")
	}
	ts, err := newServeTimestampBracket(eng.dev, shadow.arena)
	if err != nil {
		return nil, fmt.Errorf("autotune clock bracket: %w", err)
	}
	cal, err := calibrateDeviceGlobaltimer(eng.dev, shadow.stream, ts)
	err = errors.Join(err, ts.close())
	if err != nil {
		return nil, fmt.Errorf("autotune clock calibration: %w", err)
	}
	e := &serveAutotuneCUDA{shadow: shadow, cal: cal, work: work, live: live, liveMu: liveMu}
	if e.liveMu == nil {
		e.liveMu = new(sync.Mutex)
	}
	if err := e.prefill(context.Background()); err != nil {
		return nil, err
	}
	return e, nil
}

func (e *serveAutotuneCUDA) close() error { return e.shadow.close() }

// prefill writes the workload's prompts into the shadow step's slots.
func (e *serveAutotuneCUDA) prefill(ctx context.Context) error {
	chunk := max(1, e.shadow.prefillRows)
	for slot := range e.work.Rows {
		for lo := 0; lo < e.work.Context; lo += chunk {
			hi := min(e.work.Context, lo+chunk)
			rows := make([]serveRow, hi-lo)
			for i := range rows {
				rows[i] = serveRow{token: int32(1000 + (lo+i)*7%5000), slot: slot, pos: lo + i}
			}
			if _, err := e.shadow.run(ctx, rows, []int{len(rows) - 1}); err != nil {
				return fmt.Errorf("autotune prefill slot %d: %w", slot, err)
			}
		}
	}
	return nil
}

func (e *serveAutotuneCUDA) Check(c serveAutotuneCandidate) error {
	switch {
	case c.Splits < 0 || c.Splits > serveMaxSplits:
		return fmt.Errorf("attention splits %d outside [0, %d]", c.Splits, serveMaxSplits)
	case e.shadow.fp8 && c.Splits > 1:
		return errors.New("fp8 steps attend with one split")
	case e.live != nil && e.live.tp != nil:
		return errors.New("tensor-parallel steps take their splits from rank 0's heuristic")
	case e.live != nil && e.live.reqTrace != nil:
		return errors.New("request tracing decodes steps after they run, under the split count current then")
	}
	return nil
}

// decodeRows returns one decode row per workload sequence at position pos.
func (e *serveAutotuneCUDA) decodeRows(tokens []int32, pos int) ([]serveRow, []int) {
	rows := make([]serveRow, e.work.Rows)
	outs := make([]int, e.work.Rows)
	for i := range rows {
		rows[i] = serveRow{token: tokens[i], slot: i, pos: pos}
		outs[i] = i
	}
	return rows, outs
}

// greedy decodes the workload's parity tokens with c active.
func (e *serveAutotuneCUDA) greedy(ctx context.Context, c serveAutotuneCandidate) ([]int32, error) {
	if err := e.shadow.setAttentionVariant(c.Splits, c.combineMutant); err != nil {
		return nil, err
	}
	next := make([]int32, e.work.Rows)
	for i := range next {
		next[i] = 1234
	}
	var out []int32
	for t := range e.work.ParityTokens {
		rows, outs := e.decodeRows(next, e.work.Context+t)
		got, err := e.shadow.run(ctx, rows, outs)
		if err != nil {
			return nil, err
		}
		if len(got) < e.work.Rows {
			return nil, fmt.Errorf("decode step returned %d tokens for %d rows", len(got), e.work.Rows)
		}
		copy(next, got)
		out = append(out, got[:e.work.Rows]...)
	}
	return out, nil
}

func (e *serveAutotuneCUDA) Parity(ctx context.Context, incumbent, c serveAutotuneCandidate) error {
	e.liveMu.Lock()
	defer e.liveMu.Unlock()
	want, err := e.greedy(ctx, incumbent)
	if err != nil {
		return fmt.Errorf("incumbent %s: %w", incumbent.ID, err)
	}
	got, err := e.greedy(ctx, c)
	if err != nil {
		return err
	}
	for i := range want {
		if got[i] != want[i] {
			return fmt.Errorf("sequence %d token %d: %d, incumbent %s gives %d", i%e.work.Rows, i/e.work.Rows, got[i], incumbent.ID, want[i])
		}
	}
	return nil
}

func (e *serveAutotuneCUDA) Session(ctx context.Context, c serveAutotuneCandidate) ([]cudaotlp.Span, error) {
	e.liveMu.Lock()
	defer e.liveMu.Unlock()
	s := e.shadow
	if err := s.setAttentionVariant(c.Splits, c.combineMutant); err != nil {
		return nil, err
	}
	tokens := make([]int32, e.work.Rows)
	for i := range tokens {
		tokens[i] = 1234
	}
	rows, outs := e.decodeRows(tokens, e.work.Context)
	// An untimed step captures the decode graph if this variant lacks it.
	if _, err := s.run(ctx, rows, outs); err != nil {
		return nil, err
	}
	e.seq++
	traceID := deriveServeHexID(fmt.Sprintf("llama-infer-autotune:%d:%d:%s", os.Getpid(), e.seq, c.ID), 16)
	sessionID := deriveServeHexID("session:"+traceID, 8)
	var spans []cudaotlp.Span
	for i := range e.work.Steps {
		sh, err := s.layout(rows, outs)
		if err != nil {
			return nil, err
		}
		if _, err := s.run(ctx, rows, outs); err != nil {
			return nil, err
		}
		tr, err := s.drainIKET("llama_serve_decode_step")
		if err != nil {
			return nil, err
		}
		step, _, err := s.stepHierarchyToOTLP(sh, tr, &ServeStepOTLPOptions{
			TraceID:       traceID,
			SessionSpanID: sessionID,
			StepIndex:     i,
			Phase:         "decode",
			BatchRows:     len(rows),
			GraphReplay:   !s.eager,
			Calibration:   e.cal,
		})
		if err != nil {
			return nil, fmt.Errorf("step %d spans: %w", i, err)
		}
		if len(step) == 0 {
			return nil, fmt.Errorf("step %d has no spans", i)
		}
		spans = append(spans, step...)
	}
	start, end := spans[0].Start, spans[0].End
	for _, sp := range spans {
		start, end = min(start, sp.Start), max(end, sp.End)
	}
	session := s.buildSessionSpan(traceID, sessionID, start, end, &ServeStepOTLPOptions{TraceID: traceID, SessionSpanID: sessionID, Calibration: e.cal})
	return append([]cudaotlp.Span{session}, spans...), nil
}

func (e *serveAutotuneCUDA) Swap(ctx context.Context, c serveAutotuneCandidate) error {
	if e.live == nil {
		return errors.New("no live step")
	}
	e.liveMu.Lock()
	defer e.liveMu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	return e.live.setAttentionVariant(c.Splits, c.combineMutant)
}

// serveAutotuneCandidates returns the candidate space of one round: each
// attention split count, the incumbent heuristic aside.
func serveAutotuneCandidates() []serveAutotuneCandidate {
	var cands []serveAutotuneCandidate
	for n := 1; n <= serveMaxSplits; n *= 2 {
		cands = append(cands, serveAutotuneCandidate{ID: "splits-" + strconv.Itoa(n), Splits: n})
	}
	return cands
}

// startAutotune runs one autotune round in the background when
// serve.continual_autotune is set, challenging the default heuristic with
// serveAutotuneCandidates. It appends the round's lineage spans as JSONL to
// serve.continual_autotune_out when that is set. Close stops the round.
func (b *serveBackend) startAutotune(c servesettings.Compiler) {
	if !c.ContinualAutotune {
		return
	}
	switch {
	case b.desc != nil:
		log.Printf("serve autotune: disabled: descriptor-planned steps")
		return
	case b.step.tp != nil || b.step.reqTrace != nil:
		log.Printf("serve autotune: disabled: tensor-parallel or request-traced steps")
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	b.autotuneStop = func() { cancel(); <-done }
	go func() {
		defer close(done)
		if _, err := b.autotune(ctx, c.ContinualAutotuneOut, defaultServeAutotuneWorkload); err != nil {
			log.Printf("serve autotune: %v", err)
		}
	}()
}

// autotune runs one autotune round on work and returns it, or nil if the
// round could not start.
func (b *serveBackend) autotune(ctx context.Context, out string, work serveAutotuneWorkload) (round *serveAutotuneRound, err error) {
	eng, err := newServeAutotuneCUDA(b.engine, b.step, &b.stepMu, work)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, eng.close()) }()
	start := time.Now()
	round, err = runServeAutotune(ctx, eng, serveAutotuneCandidate{ID: "default"}, serveAutotuneCandidates(), serveAutotuneOptions{})
	if round != nil {
		for _, t := range round.Trials {
			log.Printf("serve autotune: %s vs %s: gate=%q promoted=%v ratio=%.4f wins=%d losses=%d p=%.4g err=%v",
				t.Candidate.ID, t.Parent, t.Gate, t.Promoted, t.ABBA.Ratio, t.ABBA.Wins, t.ABBA.Losses, t.ABBA.SignP, t.Err)
		}
		log.Printf("serve autotune: champion %s after %v (a/a noise %.2f%%)", round.Champion.ID, time.Since(start).Round(time.Millisecond), round.NoisePct)
		if out != "" {
			err = errors.Join(err, writeServeAutotuneLineage(out, round, start))
		}
	}
	return round, err
}

// writeServeAutotuneLineage appends round's lineage spans to the JSONL file path.
func writeServeAutotuneLineage(path string, round *serveAutotuneRound, start time.Time) error {
	spans, err := round.lineage(strconv.FormatInt(start.UnixNano(), 10))
	if err != nil {
		return fmt.Errorf("autotune lineage: %w", err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	err = cudaotlp.WriteSpansJSONL(f, spans)
	return errors.Join(err, f.Close())
}

// startRegimeWatch watches the request load when serve.regime_reextract is
// set. Its re-extraction is an autotune round on the default workload with
// the load's mean prompt length as context; the round's lineage goes to
// serve.continual_autotune_out when that is set. Close stops it.
func (b *serveBackend) startRegimeWatch(c servesettings.Compiler) error {
	if !c.RegimeReextract {
		return nil
	}
	switch {
	case b.desc != nil:
		log.Printf("serve regime: disabled: descriptor-planned steps")
		return nil
	case b.step.tp != nil || b.step.reqTrace != nil:
		log.Printf("serve regime: disabled: tensor-parallel or request-traced steps")
		return nil
	}
	w, err := newServeRegimeWatcher(func(ctx context.Context, f regime.Features) (changeadmission.Verdict, string) {
		work := defaultServeAutotuneWorkload
		n, err := serveRegimeContext(f, work.ParityTokens, b.engine.mCfg.MaxSeqLen)
		if err != nil {
			return changeadmission.Withheld, err.Error()
		}
		work.Context = n
		round, err := b.autotune(ctx, c.ContinualAutotuneOut, work)
		if err != nil {
			return changeadmission.Withheld, err.Error()
		}
		return round.verdict()
	}, nil, nil)
	if err != nil {
		return fmt.Errorf("serve regime: %w", err)
	}
	b.regime = w
	return nil
}
