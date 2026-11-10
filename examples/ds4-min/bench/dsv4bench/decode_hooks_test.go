package dsv4bench

import (
	"context"
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
)

// The real State is passed through unchanged; no wrapper may hide capabilities.
type hookBackend struct {
	benchBackend
	events              []string
	failEval            error
	badPrefix, badFinal bool
	finalFaultCalls     int
	cancel              context.CancelFunc
}

func (b *hookBackend) Eval(s dsv4.State, token, pos int) error {
	if s != b.s {
		panic("state identity changed")
	}
	b.events = append(b.events, "eval")
	if pos >= 2 {
		if b.cancel != nil {
			b.cancel()
		}
		if b.failEval != nil {
			return b.failEval
		}
	}
	return b.benchBackend.Eval(s, token, pos)
}
func (b *hookBackend) Logits(s dsv4.State) []float32 {
	if s != b.s {
		panic("state identity changed")
	}
	b.events = append(b.events, "logits")
	if b.badFinal && len(b.s.tokens) > 2 {
		b.finalFaultCalls++
		b.events = append(b.events, "final-fault")
		return []float32{float32(math.NaN())}
	}
	if b.badPrefix {
		return []float32{float32(math.NaN())}
	}
	return b.benchBackend.Logits(s)
}
func TestRunDecodeHooks(t *testing.T) {
	evalErr := errors.New("eval sentinel")
	startErr := errors.New("start sentinel")
	stopErr := errors.New("stop sentinel")
	for _, tt := range []struct {
		name                                       string
		failEval, failStart, failStop              error
		cancel, eos, badPrefix, badFinal, nilHooks bool
	}{
		{name: "normal"}, {name: "nil", nilHooks: true}, {name: "start", failStart: startErr},
		{name: "eval", failEval: evalErr, failStop: stopErr}, {name: "cancel", cancel: true},
		{name: "eos", eos: true}, {name: "prefix", badPrefix: true}, {name: "final", badFinal: true}, {name: "stop", failStop: stopErr},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := runFixture()
			cfg.Max = cfg.Start
			cfg.TeacherForced = true
			if tt.badFinal {
				cfg.Generate = 1
			}
			if tt.eos {
				cfg.Prompt[2] = cfg.EOS
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			b := &hookBackend{failEval: tt.failEval, badPrefix: tt.badPrefix, badFinal: tt.badFinal}
			if tt.cancel {
				b.cancel = cancel
			}
			if !tt.nilHooks {
				cfg.BeforeDecode = func() error { b.events = append(b.events, "start"); return tt.failStart }
				cfg.AfterDecode = func() error { b.events = append(b.events, "stop"); return tt.failStop }
			}
			got, err := Run(ctx, b, cfg)
			wantErr := tt.failStart != nil || tt.failEval != nil || tt.failStop != nil || tt.cancel || tt.badPrefix || tt.badFinal
			if (err != nil) != wantErr {
				t.Fatalf("error=%v", err)
			}
			for _, sentinel := range []error{tt.failStart, tt.failEval, tt.failStop} {
				if sentinel != nil && !errors.Is(err, sentinel) {
					t.Fatalf("lost primary/joined error %v: %v", sentinel, err)
				}
			}
			if tt.cancel && !errors.Is(err, context.Canceled) {
				t.Fatalf("lost cancellation: %v", err)
			}
			if err != nil && !reflect.DeepEqual(got, RunResult{}) {
				t.Fatal("partial result escaped")
			}
			if !b.s.closed {
				t.Fatal("state not closed")
			}
			if tt.badFinal {
				want := []string{"eval", "eval", "logits", "start", "logits", "eval", "logits", "final-fault", "stop"}
				if b.finalFaultCalls != 1 || !reflect.DeepEqual(b.events, want) {
					t.Fatalf("final post-Eval logits fault not reached exactly once: faults=%d events=%v", b.finalFaultCalls, b.events)
				}
			}
			starts, stops := 0, 0
			for i, event := range b.events {
				if event == "start" {
					starts++
					if i != 3 {
						t.Fatalf("hook before completed prefix/logits: %v", b.events)
					}
				}
				if event == "stop" {
					stops++
					if i != len(b.events)-1 {
						t.Fatalf("work after stop: %v", b.events)
					}
				}
			}
			wantStart := 1
			if tt.nilHooks || tt.badPrefix {
				wantStart = 0
			}
			wantStop := wantStart
			if tt.failStart != nil {
				wantStop = 0
			}
			if starts != wantStart || stops != wantStop {
				t.Fatalf("starts=%d stops=%d events=%v", starts, stops, b.events)
			}
			if tt.nilHooks && !reflect.DeepEqual(b.events, []string{"eval", "eval", "logits", "logits", "eval", "logits", "eval", "logits"}) {
				t.Fatalf("default calls changed: %v", b.events)
			}
		})
	}
}
func TestRunRejectsDecodeHooks(t *testing.T) {
	for _, tt := range []struct {
		before, after bool
		generate      int
	}{{true, false, 2}, {false, true, 2}, {true, true, 0}} {
		cfg := runFixture()
		cfg.Generate = tt.generate
		if tt.before {
			cfg.BeforeDecode = func() error { return nil }
		}
		if tt.after {
			cfg.AfterDecode = func() error { return nil }
		}
		b := new(benchBackend)
		if _, err := Run(context.Background(), b, cfg); err == nil || b.s != nil {
			t.Fatal("invalid hooks reached state allocation")
		}
	}
}
