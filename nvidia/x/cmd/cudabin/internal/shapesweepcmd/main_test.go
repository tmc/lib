package shapesweepcmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/rank"
)

// useEval makes run sweep with eval instead of a device. A nil eval
// fails the test if run asks for one.
func useEval(t *testing.T, eval func(*spec) rank.LoopEvaluator) {
	t.Helper()
	old := openEval
	t.Cleanup(func() { openEval = old })
	openEval = func(s *spec, device int, nvcc string, minOf int) (rank.LoopEvaluator, string, func() error, error) {
		if eval == nil {
			t.Error("run opened a device")
			return nil, "", nil, errors.New("no device in this test")
		}
		return eval(s), "", func() error { return nil }, nil
	}
}

func TestRunCheck(t *testing.T) {
	useEval(t, nil)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-check", newFixture().write(t)}, &stdout, &stderr); code != 0 {
		t.Fatalf("-check on a valid spec exits %d: %s", code, stderr.String())
	}
	if want := "spec ok: kernel scale, 3 shapes, default block=128,blocks=48\n"; stdout.String() != want {
		t.Errorf("-check printed %q, want %q", stdout.String(), want)
	}

	// A capture that changed after its hash was recorded.
	fx := newFixture()
	path := fx.write(t)
	stale := bytes.Clone(fx.files["a.bin"])
	stale[5] ^= 1
	if err := os.WriteFile(strings.TrimSuffix(path, "spec.json")+"a.bin", stale, 0o644); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-check", path}, &stdout, &stderr); code != 2 {
		t.Errorf("-check on a stale capture exits %d, want 2", code)
	}
	if !strings.Contains(stderr.String(), "buffer a: a.bin has sha256") || stdout.Len() != 0 {
		t.Errorf("-check on a stale capture printed %q and %q", stdout.String(), stderr.String())
	}
}

func TestRunUsage(t *testing.T) {
	useEval(t, nil)
	tests := []struct {
		args []string
		want int
	}{
		{nil, 2},
		{[]string{"-h"}, 0},
		{[]string{"a.json", "b.json"}, 2},
		{[]string{"-no-such-flag", "a.json"}, 2},
		{[]string{"-pairs", "0", "a.json"}, 2},
		{[]string{"absent.json"}, 2},
	}
	for _, tt := range tests {
		var stdout, stderr bytes.Buffer
		if got := run(tt.args, &stdout, &stderr); got != tt.want {
			t.Errorf("run(%q) = %d, want %d", tt.args, got, tt.want)
		}
		if stderr.Len() == 0 {
			t.Errorf("run(%q) printed nothing to standard error", tt.args)
		}
	}
}

func TestExitCodes(t *testing.T) {
	tests := []struct {
		name   string
		cost   float64 // synthetic cost of blocks=24, not a measurement
		ref    bool    // corrupt the reference
		want   int
		winner string
	}{
		{"winner", 800, false, 0, shapeKey("24")},
		{"no winner", 1200, false, 1, ""},
		{"wrong default", 800, true, 2, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fx := newFixture()
			if tt.ref {
				fx.files["out.ref.bin"][0] ^= 1
			}
			useEval(t, func(s *spec) rank.LoopEvaluator {
				e := newFake(t, s)
				e.amp = 0.002
				e.cost[shapeKey("24")] = tt.cost
				return e
			})
			var stdout, stderr bytes.Buffer
			if got := run([]string{"-json", fx.write(t)}, &stdout, &stderr); got != tt.want {
				t.Fatalf("exit %d, want %d; stderr: %s", got, tt.want, stderr.String())
			}
			if tt.want == 2 {
				if !strings.Contains(stderr.String(), errReference.Error()) || stdout.Len() != 0 {
					t.Errorf("printed %q and %q, want only the reference error", stdout.String(), stderr.String())
				}
				return
			}
			var rep struct {
				Winner string            `json:"winner"`
				Shapes []json.RawMessage `json:"shapes"`
			}
			if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
				t.Fatalf("decode report: %v\n%s", err, stdout.String())
			}
			if rep.Winner != tt.winner || len(rep.Shapes) != 2 {
				t.Errorf("winner %q over %d shapes, want %q over 2", rep.Winner, len(rep.Shapes), tt.winner)
			}
		})
	}
}

func TestRunText(t *testing.T) {
	useEval(t, func(s *spec) rank.LoopEvaluator {
		e := newFake(t, s)
		e.amp = 0.002
		e.cost[shapeKey("24")] = 800
		return e
	})
	var stdout, stderr bytes.Buffer
	if got := run([]string{newFixture().write(t)}, &stdout, &stderr); got != 0 {
		t.Fatalf("exit %d: %s", got, stderr.String())
	}
	for _, want := range []string{
		"kernel scale for sm_121a, default shape block=128,blocks=48\n",
		"shape_ns",
		"FASTER",
		"-20.000",
		"winner: block=128,blocks=24\n",
	} {
		if !strings.Contains(stdout.String(), want) {
			t.Errorf("report lacks %q:\n%s", want, stdout.String())
		}
	}
}
