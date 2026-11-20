// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/budget"
	"github.com/tmc/fuzztape/history"
	"github.com/tmc/fuzztape/stats"
	"github.com/tmc/fuzztape/tlaplus"

	"github.com/tmc/lib/examples/internal/wavepp"
)

func loadWavePPTLASpec(t testing.TB) *tlaplus.Spec {
	t.Helper()
	src, err := os.ReadFile("testdata/WavePPEscrow.tla")
	if err != nil {
		t.Fatalf("read WavePPEscrow.tla: %v", err)
	}
	spec, err := tlaplus.Parse("testdata/WavePPEscrow.tla", src)
	if err != nil {
		t.Fatalf("parse WavePPEscrow.tla: %v", err)
	}
	return spec
}

func observeCoord(c *wavepp.Coordinator) tlaplus.State {
	snaps := c.Snapshot()
	free := make(map[int]int, len(snaps))
	freeEsc := make(map[int]int, len(snaps))
	victims := make(map[int]int, len(snaps))
	for _, sn := range snaps {
		free[sn.Stage] = sn.FreeBlocks
		freeEsc[sn.Stage] = sn.FreeEscrowed
		victims[sn.Stage] = sn.VictimEscrows
	}
	return tlaplus.State{
		"free":    free,
		"freeEsc": freeEsc,
		"victims": victims,
	}
}

func startWavePPTLATrace(t *fuzztape.T, base *tlaplus.Spec, c *wavepp.Coordinator) *tlaplus.Trace {
	t.Helper()
	snaps := c.Snapshot()
	stages := make(map[int]struct{}, len(snaps))
	total := make(map[int]int, len(snaps))
	floor := make(map[int]int, len(snaps))
	for _, sn := range snaps {
		stages[sn.Stage] = struct{}{}
		total[sn.Stage] = sn.TotalBlocks
		floor[sn.Stage] = sn.Floor
	}
	spec, err := base.With(map[string]any{
		"Stages":    stages,
		"BlockSize": c.BlockSize(),
		"Total":     total,
		"Floor":     floor,
	})
	if err != nil {
		t.Fatalf("tlaplus Spec.With: %v", err)
	}
	tr, err := spec.Start("Init", observeCoord(c))
	if err != nil {
		t.Fatalf("tlaplus Spec.Start(Init): %v", err)
	}
	return tr
}

type tlaMachineState struct {
	*machineState
	trace *tlaplus.Trace
}

func waveppTLAMachine(baseSpec *tlaplus.Spec) fuzztape.Machine[*tlaMachineState] {
	admitOp := fuzztape.NewRecordedOp("admit",
		func(t *fuzztape.Tape) int { return t.IntN(1000) },
		func(tag int) string { return fmt.Sprintf("tag=%d", tag) },
		func(t *fuzztape.T, s *tlaMachineState, _ int) {
			id := s.nextID
			s.nextID++
			tokens := drawPrompt(t.Tape, s.blockSize, s.roots)
			adm, err := s.coord.Admit(id, tokens)
			if err != nil {
				if errors.Is(err, wavepp.ErrInsufficientCapacity) ||
					errors.Is(err, wavepp.ErrCapacityFloor) ||
					errors.Is(err, wavepp.ErrNoVictimReplacement) ||
					errors.Is(err, wavepp.ErrAdmissionCap) {
					t.Reject("admit rejected: %v", err)
				}
				t.Fatalf("Admit(%d) unexpected error: %v", id, err)
			}
			if err := s.trace.Step(observeCoord(s.coord), "Admit", int(id), len(tokens), adm.Endpoint, adm.Rounds); err != nil {
				t.Fatalf("TLA+ Admit(%d): %v", id, err)
			}
			s.live = append(s.live, &machineReq{
				id:     id,
				mat:    make([]bool, s.p),
				waves:  make([]int, s.p),
				maxWav: 1 + t.IntN(2),
			})
		},
	)
	admitOp.Weight = 3

	waveOp := fuzztape.NewRecordedOp("wave-advance",
		func(t *fuzztape.Tape) bool { return t.Bool() },
		func(preferMat bool) string { return fmt.Sprintf("preferMat=%v", preferMat) },
		func(t *fuzztape.T, s *tlaMachineState, preferMat bool) {
			r := fuzztape.Pick(t.Tape, s.live)
			var unmat []int
			for st := range s.p {
				if !r.mat[st] {
					unmat = append(unmat, st)
				}
			}
			var waveElig []int
			for st := range s.p {
				if r.mat[st] && r.waves[st] < r.maxWav && (st == 0 || r.waves[st-1] > r.waves[st]) {
					waveElig = append(waveElig, st)
				}
			}
			if len(unmat) == 0 && len(waveElig) == 0 {
				t.Reject("request %d completed all waves", r.id)
			}
			if len(unmat) > 0 && (len(waveElig) == 0 || preferMat) {
				stage := fuzztape.Pick(t.Tape, unmat)
				if _, err := s.coord.MaterializeStage(r.id, stage); err != nil {
					t.Fatalf("MaterializeStage(%d, %d): %v", r.id, stage, err)
				}
				r.mat[stage] = true
				if err := s.trace.Step(observeCoord(s.coord), "Materialize", int(r.id), stage); err != nil {
					t.Fatalf("TLA+ Materialize(%d, %d): %v", r.id, stage, err)
				}
				return
			}
			stage := fuzztape.Pick(t.Tape, waveElig)
			w, err := s.coord.AdvanceWave(r.id, stage)
			if err != nil {
				t.Fatalf("AdvanceWave(%d, %d): %v", r.id, stage, err)
			}
			r.waves[stage] = w
			if err := s.trace.Step(observeCoord(s.coord), "AdvanceWave", int(r.id), stage); err != nil {
				t.Fatalf("TLA+ AdvanceWave(%d, %d): %v", r.id, stage, err)
			}
		},
	)
	waveOp.Weight = 6
	waveOp.When = func(s *tlaMachineState) bool { return len(s.live) > 0 }

	finishOp := fuzztape.Op[*tlaMachineState]{
		Name:   "finish",
		Weight: 4,
		When: func(s *tlaMachineState) bool {
			for _, r := range s.live {
				if s.allMaterialized(r) {
					return true
				}
			}
			return false
		},
		Apply: func(t *fuzztape.T, s *tlaMachineState) {
			var ready []int
			for i, r := range s.live {
				if s.allMaterialized(r) {
					ready = append(ready, i)
				}
			}
			idx := fuzztape.Pick(t.Tape, ready)
			id := s.live[idx].id
			if err := s.coord.Finish(id); err != nil {
				t.Fatalf("Finish(%d): %v", id, err)
			}
			s.removeLive(idx)
			if err := s.trace.Step(observeCoord(s.coord), "Finish", int(id)); err != nil {
				t.Fatalf("TLA+ Finish(%d): %v", id, err)
			}
		},
	}

	cancelOp := fuzztape.Op[*tlaMachineState]{
		Name:   "cancel",
		Weight: 1,
		When:   func(s *tlaMachineState) bool { return len(s.live) > 0 },
		Apply: func(t *fuzztape.T, s *tlaMachineState) {
			idx := t.IntN(len(s.live))
			id := s.live[idx].id
			if err := s.coord.Cancel(id); err != nil {
				t.Fatalf("Cancel(%d): %v", id, err)
			}
			s.removeLive(idx)
			if err := s.trace.Step(observeCoord(s.coord), "Cancel", int(id)); err != nil {
				t.Fatalf("TLA+ Cancel(%d): %v", id, err)
			}
		},
	}

	evictOp := fuzztape.NewRecordedOp("evict",
		func(t *fuzztape.Tape) struct {
			n     int
			stage bool
		} {
			return struct {
				n     int
				stage bool
			}{n: 1 + t.IntN(3), stage: t.Bool()}
		},
		func(v struct {
			n     int
			stage bool
		}) string {
			if v.stage {
				return fmt.Sprintf("stage:n=%d", v.n)
			}
			return fmt.Sprintf("tree:n=%d", v.n)
		},
		func(t *fuzztape.T, s *tlaMachineState, v struct {
			n     int
			stage bool
		}) {
			if v.stage {
				stage := t.IntN(s.p)
				ev, err := s.coord.EvictStage(stage, v.n)
				if err != nil {
					t.Fatalf("EvictStage(%d, %d): %v", stage, v.n, err)
				}
				if ev == 0 {
					t.Reject("stage %d had no evictable blocks", stage)
				}
				if err := s.trace.Step(observeCoord(s.coord), "EvictStage", stage, ev); err != nil {
					t.Fatalf("TLA+ EvictStage(%d, %d): %v", stage, ev, err)
				}
				return
			}
			ev, err := s.coord.EvictTree(v.n)
			if err != nil {
				t.Fatalf("EvictTree(%d): %v", v.n, err)
			}
			if ev == 0 {
				t.Reject("shared tree had no evictable leaves")
			}
			if err := s.trace.Step(observeCoord(s.coord), "EvictTree"); err != nil {
				t.Fatalf("TLA+ EvictTree: %v", err)
			}
		},
	)
	evictOp.Weight = 2
	evictOp.When = func(s *tlaMachineState) bool { return hasCachedBlocks(s.coord) }

	return fuzztape.Machine[*tlaMachineState]{
		Name:   "FuzzWavePPTLA",
		MaxOps: 64,
		Init: func(t *fuzztape.T) *tlaMachineState {
			blockSize, stages := drawStagesConfig(t.Tape)
			ledger := new(budget.Ledger)
			c, err := wavepp.NewCoordinator(wavepp.Config{
				BlockSize: blockSize,
				Stages:    stages,
				MaxNodes:  128,
				Ledger:    ledger,
			})
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			ms := &machineState{
				coord:     c,
				ledger:    ledger,
				p:         len(stages),
				blockSize: blockSize,
				roots:     sharedPromptRoots(blockSize),
				nextID:    1,
			}
			tr := startWavePPTLATrace(t, baseSpec, c)
			st := &tlaMachineState{machineState: ms, trace: tr}
			ledger.Balanced(t)
			t.Cleanup(func() { ms.drain(t) })
			return st
		},
		Ops: []fuzztape.Op[*tlaMachineState]{
			admitOp,
			waveOp,
			finishOp,
			cancelOp,
			evictOp,
		},
		Check: func(t *fuzztape.T, s *tlaMachineState) {
			if err := s.coord.CheckInvariants(); err != nil {
				t.Fatalf("invariant violation: %v", err)
			}
			s.checkLedger(t)
		},
	}
}

// TestWavePPTLAMachine checks live Go Coordinator executions step-by-step
// against testdata/WavePPEscrow.tla using fuzztape/tlaplus across P in {2,3,4}.
func TestWavePPTLAMachine(t *testing.T) {
	baseSpec := loadWavePPTLASpec(t)
	m := waveppTLAMachine(baseSpec)
	wrapped, rep := stats.Wrap(m.Ops)
	m.Ops = wrapped
	m.Run(t, 200)
	rep.Log(t)
	if missing := rep.Missing(); len(missing) > 0 {
		t.Fatalf("TLA+ machine never applied ops: %v", missing)
	}
}

func FuzzWavePPTLA(f *testing.F) {
	baseSpec := loadWavePPTLASpec(f)
	waveppTLAMachine(baseSpec).Fuzz(f)
}

// TestWavePPTLANegative verifies that WavePPEscrow.tla is non-vacuous and
// rejects planted escrow, floor, reconciliation-bound, conservation, and
// lifecycle violations.
func TestWavePPTLANegative(t *testing.T) {
	baseSpec := loadWavePPTLASpec(t)
	spec, err := baseSpec.With(map[string]any{
		"Stages":    map[int]struct{}{0: {}, 1: {}},
		"BlockSize": 4,
		"Total":     map[int]int{0: 6, 1: 4},
		"Floor":     map[int]int{0: 1, 1: 1},
	})
	if err != nil {
		t.Fatalf("Spec.With: %v", err)
	}
	initObs := tlaplus.State{
		"free":    map[int]int{0: 6, 1: 4},
		"freeEsc": map[int]int{0: 0, 1: 0},
		"victims": map[int]int{0: 0, 1: 0},
	}

	type step struct {
		action string
		args   []any
		obs    tlaplus.State
	}
	tests := []struct {
		name  string
		steps []step
		want  string
	}{
		{
			name: "reconcile-rounds-exceed-bound",
			// 9 tokens, B=4 => MaxReuse=2 => rounds must be <= 3; 4 must fail.
			steps: []step{{
				action: "Admit",
				args:   []any{1, 9, 0, 4},
				obs: tlaplus.State{
					"free":    map[int]int{0: 6, 1: 4},
					"freeEsc": map[int]int{0: 3, 1: 3},
					"victims": map[int]int{0: 0, 1: 0},
				},
			}},
			want: "rounds <= MaxReuse(toks) + 1",
		},
		{
			name: "endpoint-exceeds-max-reuse",
			// 9 tokens, B=4 => MaxReuse=2; e=3 must fail.
			steps: []step{{
				action: "Admit",
				args:   []any{1, 9, 3, 1},
				obs: tlaplus.State{
					"free":    map[int]int{0: 6, 1: 4},
					"freeEsc": map[int]int{0: 0, 1: 0},
					"victims": map[int]int{0: 0, 1: 0},
				},
			}},
			want: "e <= MaxReuse(toks)",
		},
		{
			name: "admit-without-escrow",
			// 9 tokens, e=0 => need=3, but freeEsc left at 0.
			steps: []step{{
				action: "Admit",
				args:   []any{1, 9, 0, 1},
				obs:    initObs,
			}},
			want: "freeEsc'[s] + victims'[s] = freeEsc[s] + victims[s] + need",
		},
		{
			name: "admit-violates-capacity-floor",
			// stage 1 Total=4, Floor=1 => max freeEsc is 3; 13 tokens needs 4 blocks.
			steps: []step{{
				action: "Admit",
				args:   []any{1, 13, 0, 1},
				obs: tlaplus.State{
					"free":    map[int]int{0: 6, 1: 4},
					"freeEsc": map[int]int{0: 4, 1: 4},
					"victims": map[int]int{0: 0, 1: 0},
				},
			}},
			want: "free'[s] >= Floor[s] + freeEsc'[s]",
		},
		{
			name: "materialize-breaks-unreserved-conservation",
			// Admit 9 tokens (need=3), then Materialize stage 0 drops free by 4 instead of 3.
			steps: []step{
				{
					action: "Admit",
					args:   []any{1, 9, 0, 1},
					obs: tlaplus.State{
						"free":    map[int]int{0: 6, 1: 4},
						"freeEsc": map[int]int{0: 3, 1: 3},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
				{
					action: "Materialize",
					args:   []any{1, 0},
					obs: tlaplus.State{
						"free":    map[int]int{0: 2, 1: 4},
						"freeEsc": map[int]int{0: 0, 1: 3},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
			},
			want: "free'[stage] + victims'[stage] = free[stage] + victims[stage] - need",
		},
		{
			name: "cancel-leaks-escrow",
			// Admit 9 tokens (need=3), then Cancel leaves stage 1 freeEsc=3.
			steps: []step{
				{
					action: "Admit",
					args:   []any{1, 9, 0, 1},
					obs: tlaplus.State{
						"free":    map[int]int{0: 6, 1: 4},
						"freeEsc": map[int]int{0: 3, 1: 3},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
				{
					action: "Cancel",
					args:   []any{1},
					obs: tlaplus.State{
						"free":    map[int]int{0: 6, 1: 4},
						"freeEsc": map[int]int{0: 0, 1: 3},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
			},
			want: "freeEsc'[s] + victims'[s] = freeEsc[s] + victims[s] - reqs[id].suffix",
		},
		{
			name: "finish-before-all-stages-materialized",
			steps: []step{
				{
					action: "Admit",
					args:   []any{1, 9, 0, 1},
					obs: tlaplus.State{
						"free":    map[int]int{0: 6, 1: 4},
						"freeEsc": map[int]int{0: 3, 1: 3},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
				{
					action: "Materialize",
					args:   []any{1, 0},
					obs: tlaplus.State{
						"free":    map[int]int{0: 3, 1: 4},
						"freeEsc": map[int]int{0: 0, 1: 3},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
				{
					action: "Finish",
					args:   []any{1},
					obs: tlaplus.State{
						"free":    map[int]int{0: 6, 1: 4},
						"freeEsc": map[int]int{0: 0, 1: 0},
						"victims": map[int]int{0: 0, 1: 0},
					},
				},
			},
			want: "reqs[id].mat = Stages",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr, err := spec.Start("Init", initObs)
			if err != nil {
				t.Fatalf("Start: %v", err)
			}
			for _, st := range tt.steps {
				err = tr.Step(st.obs, st.action, st.args...)
				if err != nil {
					break
				}
			}
			if err == nil {
				t.Fatalf("TLA+ spec accepted invalid trace %q, want error containing %q", tt.name, tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("TLA+ error %q does not contain %q", err.Error(), tt.want)
			}
		})
	}
}

// TestWavePPHistoryRoundTrip records fuzztape Machine.Exec histories through
// fuzztape/history (NDJSON + end marker) and verifies both clean round-trip
// decoding and rejection of truncated histories.
func TestWavePPHistoryRoundTrip(t *testing.T) {
	baseSpec := loadWavePPTLASpec(t)
	m := waveppTLAMachine(baseSpec)

	// Deterministic 384-byte tape yielding a rich multi-op execution covering
	// admit, wave-advance, finish, evict, and cancel (plus rejected ops).
	data := make([]byte, 384)
	for i := range data {
		data[i] = byte((i*37 + 13) % 251)
	}
	res := m.Exec(data)
	if res.Failure != nil {
		t.Fatalf("Machine.Exec failed: %s", res.Failure.Message)
	}
	if len(res.Records) < 10 {
		t.Fatalf("recorded %d ops, want >= 10", len(res.Records))
	}

	var buf bytes.Buffer
	if err := history.Write(&buf, res); err != nil {
		t.Fatalf("history.Write: %v", err)
	}
	ndjson := buf.String()
	events, err := history.Read(strings.NewReader(ndjson))
	if err != nil {
		t.Fatalf("history.Read: %v\n%s", err, ndjson)
	}
	if len(events) != len(res.Records) {
		t.Fatalf("history.Read returned %d events, want %d", len(events), len(res.Records))
	}
	hasRecordedArgs := false
	for i, ev := range events {
		if ev.Seq != i+1 {
			t.Fatalf("event[%d].Seq = %d, want %d", i, ev.Seq, i+1)
		}
		if ev.Args != "" {
			hasRecordedArgs = true
		}
	}
	if !hasRecordedArgs {
		t.Fatalf("no event carried NewRecordedOp args:\n%s", ndjson)
	}

	// Dropping the trailing end marker must be rejected (guards against truncated traces).
	lines := strings.Split(strings.TrimSuffix(ndjson, "\n"), "\n")
	if len(lines) < 2 {
		t.Fatalf("expected >= 2 NDJSON lines, got %d", len(lines))
	}
	truncated := strings.Join(lines[:len(lines)-1], "\n") + "\n"
	if _, err := history.Read(strings.NewReader(truncated)); err == nil || !strings.Contains(err.Error(), "missing end marker") {
		t.Fatalf("truncated history error = %v, want missing end marker", err)
	}
}
