package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"log"
	"strconv"
	"sync"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/regime"
	"github.com/tmc/lib/nvidia/x/changeadmission"
)

// Regime re-extraction (serve.regime_reextract) classifies the load of
// finished requests into the regimes of serve_regimes.json, each read from
// a recorded load profile. When the load stays outside every regime
// for the dwell, the watcher runs one background re-extraction for it, a
// gated autotune round shaped like that load. A round whose
// changeadmission.Verdict is RETAINED, one that promoted a candidate, admits
// a new regime around the load; a REJECTED or WITHHELD round refuses it,
// and the server stays on the nearest regime.
//
// No per-regime plan table exists yet, so a regime switch is only logged.

// serveRegimesJSON holds the calibrated regimes, each read from a
// recorded load profile by regime.FromProfile, and the thresholds no
// recording supplies. TestServeRegimeCalibration regenerates it with
// -update-regimes.
//
//go:embed serve_regimes.json
var serveRegimesJSON []byte

// serveRegimeCalibration decodes serveRegimesJSON.
func serveRegimeCalibration() (*regime.Calibration, error) {
	var c regime.Calibration
	if err := json.Unmarshal(serveRegimesJSON, &c); err != nil {
		return nil, fmt.Errorf("decode serve_regimes.json: %w", err)
	}
	if len(c.Regimes) == 0 {
		return nil, fmt.Errorf("serve_regimes.json: no calibrated regimes")
	}
	if c.Span <= 0 || serveRegimeWindow%time.Duration(c.Span) != 0 {
		return nil, fmt.Errorf("serve_regimes.json: span %v does not divide the %v window", time.Duration(c.Span), serveRegimeWindow)
	}
	return &c, nil
}

const (
	serveRegimeWindow = time.Minute
	serveRegimeDwell  = 30 * time.Second
)

// A serveRegimeReextractor re-extracts a plan for load f and returns the
// admission verdict on the result, with the reason for it. Only a RETAINED
// result is admitted.
type serveRegimeReextractor func(ctx context.Context, f regime.Features) (changeadmission.Verdict, string)

// serveRegimeWatcher feeds finished requests to a regime controller and
// runs its re-extractions in the background.
type serveRegimeWatcher struct {
	reextract serveRegimeReextractor
	now       func() time.Time
	logf      func(format string, args ...any)

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu     sync.Mutex
	win    *regime.Window
	ctl    *regime.Controller
	n      int // re-extractions started
	closed bool
}

// newServeRegimeWatcher returns a watcher over the calibrated regimes that
// starts in the first. A nil now uses time.Now and a nil logf uses
// log.Printf.
func newServeRegimeWatcher(reextract serveRegimeReextractor, now func() time.Time, logf func(string, ...any)) (*serveRegimeWatcher, error) {
	cal, err := serveRegimeCalibration()
	if err != nil {
		return nil, err
	}
	cls, err := cal.Classifier()
	if err != nil {
		return nil, err
	}
	ctl, err := regime.NewController(cls, cal.Regimes[0].Name, serveRegimeDwell)
	if err != nil {
		return nil, err
	}
	win, err := regime.NewWindow(serveRegimeWindow)
	if err != nil {
		return nil, err
	}
	if now == nil {
		now = time.Now
	}
	if logf == nil {
		logf = log.Printf
	}
	for _, o := range cal.Owed {
		logf("serve regime: owed %s: %s", o.Input, o.Reason)
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &serveRegimeWatcher{reextract: reextract, now: now, logf: logf, ctx: ctx, cancel: cancel, win: win, ctl: ctl}, nil
}

// observe records one finished request. Requests that never ran are not
// load and are ignored.
func (w *serveRegimeWatcher) observe(o continuousbatch.RequestObservation) {
	if o.SubmittedAt.IsZero() || !o.FirstToken {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return
	}
	if err := w.win.Add(o.SubmittedAt, o.PromptTokens, o.Generated); err != nil {
		w.logf("serve regime: %v", err)
		return
	}
	now := w.now()
	f, ok := w.win.Features(now)
	if !ok {
		return
	}
	ev := w.ctl.Observe(now, f)
	switch ev.Action {
	case regime.Switch:
		w.logf("serve regime: switch %s to %s (rate %.2f/s, prompt %.0f, output %.0f)", ev.From, ev.To, f.ArrivalRate, f.PromptTokens, f.OutputTokens)
	case regime.Reextract:
		w.n++
		name := "reextract-" + strconv.Itoa(w.n)
		w.logf("serve regime: load outside every regime (rate %.2f/s, prompt %.0f, output %.0f): re-extracting %s on %s", f.ArrivalRate, f.PromptTokens, f.OutputTokens, name, ev.From)
		w.wg.Add(1)
		go w.run(name, f)
	}
}

// run re-extracts for f and admits the result if it is RETAINED, and
// refuses it otherwise.
func (w *serveRegimeWatcher) run(name string, f regime.Features) {
	defer w.wg.Done()
	start := w.now()
	v, why := w.reextract(w.ctx, f)
	w.mu.Lock()
	defer w.mu.Unlock()
	if v == changeadmission.Retained {
		err := w.ctl.Admit(serveRegimeAround(name, f))
		if err == nil {
			w.logf("serve regime: %s %s after %v: %s", name, v, w.now().Sub(start), why)
			return
		}
		v, why = changeadmission.Withheld, err.Error()
	}
	w.logf("serve regime: %s %s after %v, refused: %s", name, v, w.now().Sub(start), why)
	if rerr := w.ctl.Refuse(); rerr != nil {
		w.logf("serve regime: %v", rerr)
	}
}

// serveRegimeAround returns a regime named name spanning a factor of two
// on either side of f's prompt and output lengths.
func serveRegimeAround(name string, f regime.Features) regime.Regime {
	return regime.Regime{
		Name:         name,
		PromptTokens: regime.Range{Min: f.PromptTokens / 2, Max: f.PromptTokens * 2},
		OutputTokens: regime.Range{Min: f.OutputTokens / 2, Max: f.OutputTokens * 2},
	}
}

// stats returns the controller's counters and current regime.
func (w *serveRegimeWatcher) stats() (regime.Stats, string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.ctl.Stats(), w.ctl.Current()
}

// close cancels running re-extractions and waits for them.
func (w *serveRegimeWatcher) close() {
	w.mu.Lock()
	w.closed = true
	w.mu.Unlock()
	w.cancel()
	w.wg.Wait()
}

// serveRegimeContext returns the autotune context length for load f: its
// mean prompt length, at least one token, leaving room for parity tokens
// within maxSeq positions.
func serveRegimeContext(f regime.Features, parityTokens, maxSeq int) (int, error) {
	if maxSeq-parityTokens < 1 {
		return 0, fmt.Errorf("regime context: %d positions leave no room for %d parity tokens", maxSeq, parityTokens)
	}
	return min(max(int(f.PromptTokens+0.5), 1), maxSeq-parityTokens), nil
}
