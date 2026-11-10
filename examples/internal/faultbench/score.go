package faultbench

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/blindeval"
)

// NullRuns and NullAlpha set each tool's null gate: its run accuracy is
// compared with its accuracy against NullRuns shuffles of the planted
// classes, and it claims nothing unless p <= NullAlpha.
const (
	NullRuns  = 99
	NullAlpha = 0.05
)

// Ambiguous is the prediction of a tool whose top cause names more than
// one class. It is never a planted class.
const Ambiguous = "ambiguous"

// EffectTolerance is the largest error, as a fraction of the measured
// change, at which a predicted ITL p99 change counts as right.
const EffectTolerance = 0.10

// An Outcome is one tool's grade on one blinded run.
type Outcome struct {
	Run     string
	Planted Fault
	// Named is the tool's top-ranked cause that names a fault class, and
	// Classes the classes it names. Named is "" when the tool named none.
	Named   string
	Classes []Class
	Correct bool
	Void    bool // the run leaked a token and is not scored
	NotRun  bool // the tool left no attribution for the run
}

// A ClassScore counts one tool's correct runs of one planted class.
type ClassScore struct {
	Class   Class
	Correct int
	Scored  int // runs graded: not void and not missing
	Void    int
	NotRun  int
}

// An Effect is one tool's effect prediction for one fault instance
// against the change measured on its held-out runs.
type Effect struct {
	Instance int
	Fault    Fault
	// Predicted is the median prediction over the instance's scored runs
	// that carried one, and Predictions their count; Gaps counts scored
	// runs without one. Predicted is NaN when Predictions is 0.
	Predicted   float64
	Predictions int
	Gaps        int
	// Measured is median(fault p99)/median(base p99) - 1 over the held-out
	// runs, and AASpread is (max - min)/median of the base runs. Both are
	// NaN unless each arm has at least two measurements.
	Measured            float64
	AASpread            float64
	BaseRuns, FaultRuns int // held-out runs measured per arm
	// Within reports |Predicted - Measured| <= EffectTolerance*|Measured|.
	Within bool
}

// A ToolScore is one tool's scorecard.
type ToolScore struct {
	Tool     string
	Outcomes []Outcome // by run order
	Classes  []ClassScore
	// FaultInstances counts fault instances with at least one scored run;
	// InstancesCorrect those where every scored run was correct.
	FaultInstances, InstancesCorrect int
	// NoFaultCaused counts scored no-fault runs where the tool named a
	// fault class; NoFaultScored is their denominator.
	NoFaultCaused, NoFaultScored int
	Effects                      []Effect
	// Null gates the tool's accuracy over its runs that are not void,
	// a missing attribution counting as wrong, against the planted
	// classes shuffled among those runs. It is the zero NullGate when
	// every run is void.
	Null blindeval.NullGate
}

// A Scorecard grades every tool on one sealed benchmark.
type Scorecard struct {
	Tools []ToolScore
	// Chance is the number of scored runs a tool that always gives the
	// same answer gets right with its best answer, out of ChanceOf.
	Chance, ChanceOf int
	Void             []string // runs voided by the leak search
}

// Score grades attrs against k. cmap must be the map whose digest k
// sealed. measured gives the ITL p99, in any unit, of held-out runs only.
// void lists blinded runs the leak search voided; they are reported and
// not graded. Score refuses an attribution of a held-out run, a
// measurement of a blinded run, an unknown run, and a cause the map does
// not list: each would let the analysis grade itself.
func Score(k *Key, cmap *CauseMap, attrs []Attribution, measured map[string]float64, void map[string]bool) (*Scorecard, error) {
	if cmap.SHA256 != k.CauseMapSHA256 {
		return nil, fmt.Errorf("score: cause map %s is not the map sealed at planting, %s", cmap.SHA256, k.CauseMapSHA256)
	}
	blinded := make(map[string]Run)
	for _, r := range k.Blinded {
		blinded[r.ID] = r
	}
	heldOut := make(map[string]Run)
	for _, r := range k.HeldOut {
		heldOut[r.ID] = r
	}
	for id := range measured {
		if _, ok := blinded[id]; ok {
			return nil, fmt.Errorf("score: run %s was analysed; effects are measured on held-out runs only", id)
		}
		if _, ok := heldOut[id]; !ok {
			return nil, fmt.Errorf("score: measurement of unknown run %s", id)
		}
	}
	for id := range void {
		if _, ok := blinded[id]; !ok {
			return nil, fmt.Errorf("score: void run %s is not a blinded run", id)
		}
	}

	byTool := make(map[string]map[string]Attribution)
	for _, a := range attrs {
		if _, ok := heldOut[a.Run]; ok {
			return nil, fmt.Errorf("score: %s attributed held-out run %s, which must never be analysed", a.Tool, a.Run)
		}
		if _, ok := blinded[a.Run]; !ok {
			return nil, fmt.Errorf("score: %s attributed unknown run %s", a.Tool, a.Run)
		}
		if byTool[a.Tool] == nil {
			byTool[a.Tool] = make(map[string]Attribution)
		}
		if _, dup := byTool[a.Tool][a.Run]; dup {
			return nil, fmt.Errorf("score: %s attributed run %s twice", a.Tool, a.Run)
		}
		for _, c := range a.Causes {
			if _, ok := cmap.Classes(a.Tool, c); !ok {
				return nil, fmt.Errorf("score: %s cause %q of run %s is not in the cause map", a.Tool, c, a.Run)
			}
		}
		byTool[a.Tool][a.Run] = a
	}

	sc := &Scorecard{}
	for _, r := range k.Blinded {
		if void[r.ID] {
			sc.Void = append(sc.Void, r.ID)
		}
	}
	tools := make([]string, 0, len(byTool))
	for t := range byTool {
		tools = append(tools, t)
	}
	sort.Strings(tools)
	for _, tool := range tools {
		var err error
		ts := scoreTool(k, cmap, tool, byTool[tool], measured, void)
		if ts.Null, err = nullGate(k, ts.Outcomes); err != nil {
			return nil, fmt.Errorf("score %s: %w", tool, err)
		}
		sc.Tools = append(sc.Tools, ts)
	}

	perClass := make(map[Class]int)
	for _, r := range k.Blinded {
		if !void[r.ID] {
			perClass[k.Instances[r.Instance].Class]++
			sc.ChanceOf++
		}
	}
	for _, n := range perClass {
		sc.Chance = max(sc.Chance, n)
	}
	return sc, nil
}

// predicted returns the class a tool's top cause predicts: NoFault for
// no cause, the class it names, or Ambiguous.
func predicted(classes []Class) string {
	switch len(classes) {
	case 0:
		return string(NoFault)
	case 1:
		return string(classes[0])
	}
	return Ambiguous
}

// nullGate gates the accuracy of outcomes against the planted classes
// shuffled among the runs that are not void.
func nullGate(k *Key, outcomes []Outcome) (blindeval.NullGate, error) {
	labels, pred := make(blindeval.Labels), make(blindeval.Predictions)
	for _, o := range outcomes {
		if o.Void {
			continue
		}
		labels[o.Run] = string(o.Planted.Class)
		if !o.NotRun {
			pred[o.Run] = predicted(o.Classes)
		}
	}
	if len(labels) == 0 {
		return blindeval.NullGate{}, nil
	}
	return blindeval.Null(labels, pred, NullRuns, k.Seed, NullAlpha)
}

// Predictions returns every attribution's prediction, keyed "tool/run".
// It needs the cause map but not the key, so its digest can be recorded
// before the key is opened.
func Predictions(cmap *CauseMap, attrs []Attribution) (blindeval.Predictions, error) {
	p := make(blindeval.Predictions)
	for _, a := range attrs {
		var classes []Class
		for _, c := range a.Causes {
			got, ok := cmap.Classes(a.Tool, c)
			if !ok {
				return nil, fmt.Errorf("predictions: %s cause %q of run %s is not in the cause map", a.Tool, c, a.Run)
			}
			if len(got) > 0 {
				classes = got
				break
			}
		}
		id := a.Tool + "/" + a.Run
		if _, dup := p[id]; dup {
			return nil, fmt.Errorf("predictions: %s attributed run %s twice", a.Tool, a.Run)
		}
		p[id] = predicted(classes)
	}
	return p, nil
}

func scoreTool(k *Key, cmap *CauseMap, tool string, attrs map[string]Attribution, measured map[string]float64, void map[string]bool) ToolScore {
	ts := ToolScore{Tool: tool}
	classes := make(map[Class]*ClassScore)
	for _, c := range Classes {
		classes[c] = &ClassScore{Class: c}
	}
	type instance struct{ scored, correct int }
	inst := make([]instance, len(k.Instances))
	preds := make([][]float64, len(k.Instances))
	gaps := make([]int, len(k.Instances))
	for _, r := range k.Blinded {
		planted := k.Instances[r.Instance]
		o := Outcome{Run: r.ID, Planted: planted}
		cs := classes[planted.Class]
		a, ok := attrs[r.ID]
		switch {
		case void[r.ID]:
			o.Void = true
			cs.Void++
		case !ok:
			o.NotRun = true
			cs.NotRun++
		default:
			for _, c := range a.Causes {
				if got, _ := cmap.Classes(tool, c); len(got) > 0 {
					o.Named, o.Classes = c, got
					break
				}
			}
			o.Correct = predicted(o.Classes) == string(planted.Class)
			if planted.Class == NoFault {
				ts.NoFaultScored++
				if !o.Correct {
					ts.NoFaultCaused++
				}
			} else {
				if a.P99Change != nil {
					preds[r.Instance] = append(preds[r.Instance], *a.P99Change)
				} else {
					gaps[r.Instance]++
				}
			}
			cs.Scored++
			inst[r.Instance].scored++
			if o.Correct {
				cs.Correct++
				inst[r.Instance].correct++
			}
		}
		ts.Outcomes = append(ts.Outcomes, o)
	}
	for _, c := range Classes {
		ts.Classes = append(ts.Classes, *classes[c])
	}
	for i, f := range k.Instances {
		if f.Class == NoFault {
			continue
		}
		if inst[i].scored > 0 {
			ts.FaultInstances++
			if inst[i].correct == inst[i].scored {
				ts.InstancesCorrect++
			}
		}
		ts.Effects = append(ts.Effects, effect(k, i, preds[i], gaps[i], measured))
	}
	return ts
}

func effect(k *Key, i int, preds []float64, gaps int, measured map[string]float64) Effect {
	e := Effect{Instance: i, Fault: k.Instances[i], Predictions: len(preds), Gaps: gaps,
		Predicted: median(preds), Measured: math.NaN(), AASpread: math.NaN()}
	var base, fault []float64
	for _, r := range k.HeldOut {
		v, ok := measured[r.ID]
		if r.Instance != i || !ok {
			continue
		}
		if r.Arm == ArmBase {
			base = append(base, v)
		} else {
			fault = append(fault, v)
		}
	}
	e.BaseRuns, e.FaultRuns = len(base), len(fault)
	if len(base) >= 2 && len(fault) >= 2 {
		mb := median(base)
		e.Measured = median(fault)/mb - 1
		e.AASpread = (slices.Max(base) - slices.Min(base)) / mb
	}
	e.Within = math.Abs(e.Predicted-e.Measured) <= EffectTolerance*math.Abs(e.Measured)
	return e
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	s := slices.Clone(v)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// ServebenchP99 returns the ITL p99 in milliseconds of the point at
// concurrency c in a servebench record. A record with no such point, more
// than one, or an invalid one is an error: the run was not measured.
func ServebenchP99(data []byte, c int) (float64, error) {
	var rec struct {
		Points []struct {
			Concurrency int    `json:"concurrency"`
			Valid       bool   `json:"valid"`
			Invalid     string `json:"invalid"`
			Summary     *struct {
				ITL struct {
					N   int     `json:"n"`
					P99 float64 `json:"p99"`
				} `json:"itl"`
			} `json:"summary"`
		} `json:"points"`
	}
	if err := json.NewDecoder(bytes.NewReader(data)).Decode(&rec); err != nil {
		return 0, fmt.Errorf("decode servebench record: %w", err)
	}
	var p99 float64
	found := 0
	for _, p := range rec.Points {
		if p.Concurrency != c {
			continue
		}
		found++
		if !p.Valid || p.Summary == nil {
			return 0, fmt.Errorf("servebench point c=%d is invalid: %s", c, p.Invalid)
		}
		if p.Summary.ITL.N == 0 {
			return 0, fmt.Errorf("servebench point c=%d has no ITL samples", c)
		}
		p99 = p.Summary.ITL.P99 * 1e3
	}
	if found != 1 {
		return 0, fmt.Errorf("servebench record has %d points at c=%d, want 1", found, c)
	}
	return p99, nil
}

// WriteText writes the scorecard as plain text: per tool, the per-class
// "k of n" table, every miss, the no-fault arm, and the effect table.
func (sc *Scorecard) WriteText(w io.Writer) error {
	var b strings.Builder
	fmt.Fprintf(&b, "chance: a constant answer gets %d of %d scored runs\n", sc.Chance, sc.ChanceOf)
	fmt.Fprintf(&b, "void (leak search): %d run(s) %s\n", len(sc.Void), strings.Join(sc.Void, " "))
	for _, t := range sc.Tools {
		fmt.Fprintf(&b, "\n== %s\n", t.Tool)
		fmt.Fprintf(&b, "fault instances named: %d of %d\n", t.InstancesCorrect, t.FaultInstances)
		fmt.Fprintf(&b, "no-fault runs given a cause: %d of %d\n", t.NoFaultCaused, t.NoFaultScored)
		if g := t.Null; g.Nulls != nil {
			verdict := "CLAIM"
			if !g.Claim {
				verdict = "NO CLAIM"
			}
			fmt.Fprintf(&b, "null gate: %s: accuracy %.3f; %d of %d shuffles of the planted classes scored at least as well (p=%.3g, alpha %g)\n",
				verdict, g.Score, g.AtLeast, len(g.Nulls), g.P, g.Alpha)
		}
		fmt.Fprintf(&b, "%-16s %8s %5s %7s\n", "class", "correct", "void", "not_run")
		for _, c := range t.Classes {
			fmt.Fprintf(&b, "%-16s %3d of %-2d %5d %7d\n", c.Class, c.Correct, c.Scored, c.Void, c.NotRun)
		}
		for _, o := range t.Outcomes {
			switch {
			case o.Void:
				fmt.Fprintf(&b, "VOID     %s %s\n", o.Run, o.Planted)
			case o.NotRun:
				fmt.Fprintf(&b, "NOT_RUN  %s %s\n", o.Run, o.Planted)
			case !o.Correct:
				named := "no cause"
				if o.Named != "" {
					named = fmt.Sprintf("%s -> %v", o.Named, o.Classes)
				}
				fmt.Fprintf(&b, "MISS     %s %s: named %s\n", o.Run, o.Planted, named)
			}
		}
		fmt.Fprintf(&b, "%-22s %10s %10s %10s %6s %s\n", "effect", "predicted", "measured", "aa_spread", "within", "runs base/fault")
		for _, e := range t.Effects {
			pred := "GAP"
			if e.Predictions > 0 {
				pred = fmt.Sprintf("%+.3f", e.Predicted)
			}
			meas, aa, within := "NOT_RUN", "NOT_RUN", "-"
			if !math.IsNaN(e.Measured) {
				meas, aa = fmt.Sprintf("%+.3f", e.Measured), fmt.Sprintf("%.3f", e.AASpread)
				if e.Predictions > 0 {
					within = fmt.Sprint(e.Within)
				}
			}
			fmt.Fprintf(&b, "%-22s %10s %10s %10s %6s %d/%d (%d without prediction)\n", e.Fault, pred, meas, aa, within, e.BaseRuns, e.FaultRuns, e.Gaps)
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}
