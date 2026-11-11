package pdsim

import "testing"

func TestEnvelopeContains(t *testing.T) {
	env := &Envelope{MaxDecodeRows: 64, MaxStepRows: 512, Context: &ContextRange{Min: 100, Max: 400}}
	tests := []struct {
		name             string
		decode, prompt   int
		context          int
		want             bool
		wantWithoutRange bool
	}{
		{"inside", 16, 256, 200, true, true},
		{"step edge", 64, 448, 400, true, true},
		{"decode over", 65, 0, 200, false, false},
		{"step over", 16, 497, 200, false, false},
		{"context below", 4, 0, 99, false, true},
		{"context above", 4, 0, 401, false, true},
		{"prefill only ignores context", 0, 512, 0, true, true},
	}
	owed := *env
	owed.Context = nil
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := env.Contains(tt.decode, tt.prompt, tt.context); got != tt.want {
				t.Errorf("Contains(%d, %d, %d) = %v, want %v", tt.decode, tt.prompt, tt.context, got, tt.want)
			}
			if got := owed.Contains(tt.decode, tt.prompt, tt.context); got != tt.wantWithoutRange {
				t.Errorf("without context range: Contains(%d, %d, %d) = %v, want %v", tt.decode, tt.prompt, tt.context, got, tt.wantWithoutRange)
			}
		})
	}
}

// TestRunCountsExtrapolatedSteps checks that a step the default model was
// not measured on is counted, on each simulator path, and that raising the
// scheduling limit MaxStepRows does not widen the envelope.
func TestRunCountsExtrapolatedSteps(t *testing.T) {
	long := GenerateServebenchSet("env", 1, 1, 32, FixedDist(1500), FixedDist(16))
	short := GenerateServebenchSet("env", 1, 1, 8, UniformDist(32, 64), FixedDist(16))
	many := GenerateServebenchSet("env", 1, 1, 128, FixedDist(8), FixedDist(64))
	wide := DefaultL4Llama1BCostModel()
	wide.MaxStepRows = 2048
	fittedWide := wide.Clone()
	fittedWide.Envelope.GreenSplitSource = "synthetic test fit"
	tests := []struct {
		name   string
		model  *CostModel
		level  ActuatorLevel
		gpus   int
		policy Policy
		router Router
		reqs   []RequestSpec
		batch  int
		want   bool
	}{
		{"gpu inside", DefaultL4Llama1BCostModel(), LevelGPU, 1, NewStaticMixedPolicy(), nil, short, 64, false},
		{"gpu wide step", wide, LevelGPU, 1, NewStaticMixedPolicy(), nil, long, 64, true},
		{"gpu large batch", DefaultL4Llama1BCostModel(), LevelGPU, 1, NewStaticMixedPolicy(), nil, many, 128, true},
		{"gpu green split fitted wide", fittedWide, LevelGPU, 1, NewStaticGreenSplitPolicy(32), nil, long, 64, true},
		{"node inside", DefaultL4Llama1BCostModel(), LevelNode, 2, NewStaticMixedPolicy(), nil, short, 64, false},
		{"node wide step", wide, LevelNode, 2, NewStaticMixedPolicy(), nil, long, 64, true},
		{"node routed wide step", wide, LevelNode, 2, NewStaticMixedPolicy(), RoundRobinRouter{}, long, 64, true},
		{"node split wide step", wide, LevelNode, 2, NewStaticRoleSplitPolicy(1, 1, 0), nil, long, 64, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultSimConfig(tt.model, tt.level, tt.gpus)
			cfg.MaxBatch = tt.batch
			cfg.Router = tt.router
			m := RunClosedLoop(cfg, tt.policy, tt.reqs, 128)
			if m.NumRequests != len(tt.reqs) {
				t.Fatalf("completed %d of %d requests", m.NumRequests, len(tt.reqs))
			}
			if m.EnvelopeOwed {
				t.Fatal("default model reported an owed envelope")
			}
			if got := m.ExtrapolatedSteps > 0; got != tt.want {
				t.Fatalf("extrapolated steps = %d of %d prefill and %d decode, want extrapolation %v", m.ExtrapolatedSteps, m.PrefillSteps, m.DecodeSteps, tt.want)
			}
		})
	}
}

func TestScaledModelOwesEnvelope(t *testing.T) {
	scaled := DefaultL4Llama1BCostModel().ScaleModel("8B-estimate", 6, 4)
	if scaled.Envelope != nil {
		t.Fatalf("scaled model kept the measured envelope %+v", scaled.Envelope)
	}
	cfg := DefaultSimConfig(scaled, LevelGPU, 1)
	m := RunClosedLoop(cfg, NewStaticMixedPolicy(), GenerateServebenchSet("env", 1, 1, 8, FixedDist(64), FixedDist(8)), 4)
	if !m.EnvelopeOwed || m.ExtrapolatedSteps != 0 {
		t.Fatalf("owed=%v extrapolated=%d, want owed with no steps checked", m.EnvelopeOwed, m.ExtrapolatedSteps)
	}
}

func TestCloneCopiesEnvelope(t *testing.T) {
	m := DefaultL4Llama1BCostModel()
	m.Envelope.Context = &ContextRange{Min: 1, Max: 2}
	cp := m.Clone()
	cp.Envelope.MaxStepRows = 1
	cp.Envelope.Context.Max = 9
	if m.Envelope.MaxStepRows != 512 || m.Envelope.Context.Max != 2 {
		t.Fatalf("Clone shares the envelope: %+v %+v", m.Envelope, m.Envelope.Context)
	}
}

// TestGreenSplitStepsAreOwed checks that a green-context split step is
// outside the envelope while no fit of the split coefficients is
// recorded, even when its rows are inside, and inside once one is.
func TestGreenSplitStepsAreOwed(t *testing.T) {
	reqs := GenerateServebenchSet("green", 1, 1, 16, UniformDist(32, 64), FixedDist(16))
	var green int
	run := func(m *CostModel) SimMetrics {
		cfg := DefaultSimConfig(m, LevelGPU, 1)
		green = 0
		cfg.ObserveStep = func(r StepRecord) {
			if r.Green {
				green++
			}
		}
		return RunClosedLoop(cfg, NewStaticGreenSplitPolicy(32), reqs, 8)
	}
	m := run(DefaultL4Llama1BCostModel())
	if green == 0 || m.ExtrapolatedSteps != green || !m.EnvelopeOwed {
		t.Fatalf("unfitted split: %d green steps, %d extrapolated, owed %v; want all green steps extrapolated and owed", green, m.ExtrapolatedSteps, m.EnvelopeOwed)
	}
	fitted := DefaultL4Llama1BCostModel()
	fitted.Envelope.GreenSplitSource = "synthetic test fit"
	if m := run(fitted); m.ExtrapolatedSteps != 0 || m.EnvelopeOwed {
		t.Fatalf("fitted split: %d extrapolated, owed %v; want none", m.ExtrapolatedSteps, m.EnvelopeOwed)
	}
	if mixed := RunClosedLoop(DefaultSimConfig(nil, LevelGPU, 1), NewStaticMixedPolicy(), reqs, 8); mixed.ExtrapolatedSteps != 0 || mixed.EnvelopeOwed {
		t.Fatalf("mixed run: %d extrapolated, owed %v; want none", mixed.ExtrapolatedSteps, mixed.EnvelopeOwed)
	}
}
