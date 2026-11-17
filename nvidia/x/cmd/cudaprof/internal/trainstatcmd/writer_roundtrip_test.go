package trainstatcmd

import (
	"bytes"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"golang.org/x/perf/benchfmt"
)

// TestWriterRoundTrip reads trainstat.Writer's output with x/perf's benchfmt
// reader and checks that names, configuration, units and every value's
// bits come back.
func TestWriterRoundTrip(t *testing.T) {
	type result struct {
		name   string
		config map[string]string
		vs     []timing.Value
	}
	third := float64(float32(1.0 / 3))
	want := []result{
		{"Train/step=1", map[string]string{"seed": "1", "mode": "lora"}, []timing.Value{{V: 0.1 + 0.2, Unit: "loss"}, {V: third, Unit: "grad-norm"}, {V: 2.412, Unit: "sec/step"}}},
		{"Train/step=2", map[string]string{"seed": "1", "mode": "lora"}, []timing.Value{{V: math.NaN(), Unit: "loss"}, {V: math.Inf(1), Unit: "grad-norm"}, {V: 5e-324, Unit: "sec/step"}}},
		{"Eval/split=val/group=all/cal=raw/step=2", map[string]string{"seed": "1", "mode": "lora"}, []timing.Value{{V: 0.7968, Unit: "accuracy"}}},
		{"Final/split=val/group=all/cal=temp", map[string]string{"seed": "1", "mode": "lora", "out-model-sha256": "7be1"}, []timing.Value{{V: 0.8119, Unit: "accuracy"}, {V: -0, Unit: "ece"}}},
		{"Run", map[string]string{"seed": "2", "mode": "lora"}, []timing.Value{{V: 1830, Unit: "steps"}, {V: 1, Unit: "done"}}},
	}
	var buf bytes.Buffer
	w := timing.NewWriter(&buf)
	w.Unit("grad-norm", "assume=normal", "better=lower")
	for i, r := range want {
		switch i {
		case 0:
			w.Config("seed", "1")
			w.Config("mode", "lora")
		case 3:
			w.Config("out-model-sha256", "7be1")
		case 4:
			w.Config("out-model-sha256", "")
			w.Config("seed", "2")
		}
		if err := w.Result(r.name, 1, r.vs...); err != nil {
			t.Fatal(err)
		}
	}

	rd := benchfmt.NewReader(&buf, "trainstat.txt")
	var got []result
	for rd.Scan() {
		switch rec := rd.Result().(type) {
		case *benchfmt.SyntaxError:
			t.Fatal(rec)
		case *benchfmt.Result:
			r := result{name: rec.Name.String(), config: make(map[string]string)}
			for _, c := range rec.Config {
				r.config[c.Key] = string(c.Value)
			}
			for _, v := range rec.Values {
				val, unit := v.Value, v.Unit
				if v.OrigUnit != "" {
					val, unit = v.OrigValue, v.OrigUnit
				}
				r.vs = append(r.vs, timing.Value{V: val, Unit: unit})
			}
			got = append(got, r)
		}
	}
	if err := rd.Err(); err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("read %d results, want %d:\n%s", len(got), len(want), buf.String())
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.name != w.name {
			t.Errorf("result %d: name %q, want %q", i, g.name, w.name)
		}
		if len(g.config) != len(w.config) {
			t.Errorf("%s: config %v, want %v", w.name, g.config, w.config)
		}
		for k, v := range w.config {
			if g.config[k] != v {
				t.Errorf("%s: config %s = %q, want %q", w.name, k, g.config[k], v)
			}
		}
		if len(g.vs) != len(w.vs) {
			t.Errorf("%s: values %v, want %v", w.name, g.vs, w.vs)
			continue
		}
		for j := range w.vs {
			if g.vs[j].Unit != w.vs[j].Unit || math.Float64bits(g.vs[j].V) != math.Float64bits(w.vs[j].V) {
				t.Errorf("%s: value %d = %v, want %v", w.name, j, g.vs[j], w.vs[j])
			}
		}
	}
	units := rd.Units()
	for _, tt := range []struct{ unit, key, want string }{
		{"loss", "better", "lower"},
		{"accuracy", "delta", "abs"},
		{"grad-norm", "better", "lower"},
		{"sec/step", "kind", "time"},
	} {
		m := units.Get(tt.unit, tt.key)
		if m == nil || m.Value != tt.want {
			t.Errorf("unit %s %s = %v, want %s", tt.unit, tt.key, m, tt.want)
		}
	}
}
