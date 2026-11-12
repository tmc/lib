package stockform_test

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank/stockform"
)

func candidate(launches int, read, write int64, tensor, scalar float64) kernelrank.Candidate {
	return kernelrank.Candidate{
		Launches: []kernelrank.Launch{{Kernel: "k", Count: 1}, {Kernel: "k2", Count: launches - 1}},
		Work:     kernelrank.Work{ReadBytes: read, WriteBytes: write, TensorFLOPs: tensor, ScalarFLOPs: scalar},
	}
}

func TestTotals(t *testing.T) {
	c := candidate(5, 1000, 24, 3e6, 1e6)
	bytes, flops, launches := stockform.Totals(c)
	if bytes != 1024 || flops != 4e6 || launches != 5 {
		t.Errorf("Totals = %g bytes, %g FLOPs, %g launches; want 1024, 4e6, 5", bytes, flops, launches)
	}
	for name, tt := range map[string]struct {
		p    kernelrank.Predictor
		want float64
	}{
		"fewer bytes":    {stockform.FewerBytes, 1024},
		"fewer launches": {stockform.FewerLaunches, 5},
	} {
		if got, err := tt.p(kernelrank.Decision{}, c); err != nil || got != tt.want {
			t.Errorf("%s = %g, %v; want %g", name, got, err, tt.want)
		}
	}
}

// TestForms checks each time form against the term that should dominate
// it: more of that term costs more, and the launch term is the stated
// constant per launch.
func TestForms(t *testing.T) {
	l4 := kernelrank.Decision{Device: kernelrank.Device{Product: "NVIDIA L4"}}
	for name, p := range map[string]kernelrank.Predictor{"stepplan": stockform.Stepplan, "cudalower": stockform.Cudalower} {
		ns := func(c kernelrank.Candidate) float64 {
			t.Helper()
			v, err := p(l4, c)
			if err != nil || v <= 0 {
				t.Fatalf("%s: %g, %v", name, v, err)
			}
			return v
		}
		base := ns(candidate(2, 1<<30, 0, 0, 0))
		if more := ns(candidate(2, 2<<30, 0, 0, 0)); more <= base {
			t.Errorf("%s: twice the bytes %g, not above %g", name, more, base)
		}
		if more := ns(candidate(2, 1<<30, 0, 1e15, 0)); more <= base {
			t.Errorf("%s: 1e15 FLOPs added %g, not above %g", name, more, base)
		}
		if name == "cudalower" {
			if got := ns(candidate(3, 1<<30, 0, 0, 0)) - base; got != 2000 {
				t.Errorf("cudalower: one more launch costs %g ns, want 2000", got)
			}
		}
	}
	if _, err := stockform.Cudalower(kernelrank.Decision{Device: kernelrank.Device{Product: "no such device"}}, candidate(2, 1, 0, 0, 0)); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("cudalower on an unrecorded device: %v, want ErrUnknown", err)
	}
	if _, err := stockform.Stepplan(kernelrank.Decision{Device: kernelrank.Device{Product: "no such device"}}, candidate(2, 1, 0, 0, 0)); err != nil {
		t.Errorf("stepplan form prices every device: %v", err)
	}
}
