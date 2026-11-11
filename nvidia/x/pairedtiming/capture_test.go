package pairedtiming

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

func captureDigest(s string) [32]byte { return sha256.Sum256([]byte(s)) }
func capturePointer[T any](v T) *T    { return &v }

// syntheticCaptures makes CPU-only receipt-shaped data, not native evidence.
// Every capture has distinct authenticated synthetic identities. Input seed and
// intercept are explicitly zero to exercise presence independently of value.
func syntheticCaptures(ratios ...float64) (CaptureContext, []Capture) {
	q := CaptureContext{Sources: [2][32]byte{captureDigest("base source"), captureDigest("candidate source")},
		Case: captureDigest("case"), Config: captureDigest("config"), Device: captureDigest("synthetic device"),
		Runtime: captureDigest("runtime"), Boundary: captureDigest("boundary")}
	var captures []Capture
	for i, ratio := range ratios {
		c := Capture{Context: q, ID: captureDigest(fmt.Sprint("receipt", i)), Process: captureDigest("one process"),
			AllocationSeed: capturePointer(uint64(i)), Intercept: capturePointer(0.0)}
		for a := range 2 {
			c.Graphs[a] = captureDigest(fmt.Sprint("graph", i, a))
			c.States[a] = captureDigest(fmt.Sprint("state", i, a))
		}
		c.Rounds = []CaptureRound{{InputSeed: capturePointer(uint64(0)), Block: &Block{100, 100 / ratio, 100 / ratio, 100}}}
		captures = append(captures, c)
	}
	return q, captures
}

// syntheticVerifier checks exact retained CPU fixture bytes, including all raw
// samples. It demonstrates the callback boundary, not hardware independence.
func syntheticVerifier(captures []Capture) func(Capture) error {
	bound := make(map[[32]byte]string)
	for _, c := range captures {
		b, _ := json.Marshal(c)
		bound[c.ID] = string(b)
	}
	return func(c Capture) error {
		b, err := json.Marshal(c)
		if err != nil || bound[c.ID] != string(b) {
			return errors.New("fixture receipt mismatch")
		}
		return nil
	}
}

func captureOptions() CaptureOptions { return CaptureOptions{MinCaptures: 2, Draws: 2000, Seed: 1} }

func TestCompareCaptures(t *testing.T) {
	q, c := syntheticCaptures(1.1, 1.2, 0.9, 1.0)
	before := cloneCaptures(c)
	r, err := CompareCaptures(q, c, captureOptions(), syntheticVerifier(c))
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != "CAPTURE_POOL_ADMITTED" || len(r.Estimates) != 4 || len(r.Statistics.Estimate.Ratios) != 4 {
		t.Fatalf("incomplete capture result: %+v", r)
	}
	if !reflect.DeepEqual(c, before) || !reflect.DeepEqual(r.Captures, before) {
		t.Fatal("raw observations changed")
	}
	if r.Statistics.Wins != 2 || r.Statistics.Losses != 1 {
		t.Fatalf("capture signs: %+v", r.Statistics)
	}
	if r.Captures[0].AllocationSeed == nil || *r.Captures[0].AllocationSeed != 0 || r.Captures[0].Intercept == nil || *r.Captures[0].Intercept != 0 {
		t.Fatal("explicit zero lost")
	}
	*c[0].Rounds[0].Block = Block{}
	*c[0].AllocationSeed = 100
	if !reflect.DeepEqual(r.Captures, before) {
		t.Fatal("report aliases caller observations")
	}
}

func TestCaptureRejections(t *testing.T) {
	tests := []struct {
		name, want string
		mutate     func(*CaptureContext, *[]Capture, *CaptureOptions)
	}{
		{"source", "context mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Context.Sources[1] = captureDigest("foreign")
		}},
		{"config", "context mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Context.Config = captureDigest("foreign")
		}},
		{"case", "context mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Context.Case = captureDigest("foreign")
		}},
		{"device", "context mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Context.Device = captureDigest("foreign")
		}},
		{"runtime", "context mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Context.Runtime = captureDigest("foreign")
		}},
		{"boundary", "context mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Context.Boundary = captureDigest("foreign")
		}},
		{"query absent", "incomplete query", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { q.Device = [32]byte{} }},
		{"duplicate receipt", "duplicate receipt", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].ID = (*c)[0].ID }},
		{"absent receipt", "receipt/process", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].ID = [32]byte{} }},
		{"absent process", "receipt/process", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Process = [32]byte{} }},
		{"duplicate graph", "graph/state", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Graphs[0] = (*c)[0].Graphs[0] }},
		{"duplicate state", "graph/state", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].States[0] = (*c)[0].States[0] }},
		{"aliased arms", "graph/state", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].States[1] = (*c)[1].States[0] }},
		{"absent graph", "graph/state", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Graphs[0] = [32]byte{} }},
		{"repeated seed", "allocation seed", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].AllocationSeed = (*c)[0].AllocationSeed
		}},
		{"absent seed", "allocation seed", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].AllocationSeed = nil }},
		{"absent input", "unavailable sample/input", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds[0].InputSeed = nil }},
		{"absent block", "unavailable sample/input", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds[0].Block = nil }},
		{"no rounds", "intercept/rounds", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds = nil }},
		{"missing intercept", "intercept/rounds", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Intercept = nil }},
		{"negative intercept", "intercept/rounds", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Intercept = capturePointer(-1.0) }},
		{"NaN intercept", "intercept/rounds", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Intercept = capturePointer(math.NaN())
		}},
		{"NaN sample", "sample not above", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds[0].Block.B1 = math.NaN() }},
		{"infinite sample", "sample not above", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds[0].Block.A2 = math.Inf(1) }},
		{"zero sample", "sample not above", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds[0].Block.A2 = 0 }},
		{"unrepresentable ratio", "ratio is not finite", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Rounds[0].Block = &Block{math.MaxFloat64, math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, math.MaxFloat64}
		}},
		{"large finite changed data", "fixture receipt mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Rounds[0].Block = &Block{math.MaxFloat64, 1, 1, math.MaxFloat64}
		}},
		{"changed data", "fixture receipt mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { (*c)[1].Rounds[0].Block.B2 += 1 }},
		{"changed input", "fixture receipt mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Rounds[0].InputSeed = capturePointer(uint64(42))
		}},
		{"changed process", "fixture receipt mismatch", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) {
			(*c)[1].Process = captureDigest("other process")
		}},
		{"too few", "below required", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { *c = (*c)[:1] }},
		{"missing captures", "below required", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { *c = nil }},
		{"required replication", "below required", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { o.MinCaptures = 8 }},
		{"policy min", "at least two", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { o.MinCaptures = 1 }},
		{"zero draws", "positive bootstrap", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { o.Draws = 0 }},
		{"unknown estimator", "unknown estimator", func(q *CaptureContext, c *[]Capture, o *CaptureOptions) { o.Estimator = Estimator(10) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q, c := syntheticCaptures(1.1, 1.2)
			verify := syntheticVerifier(c)
			opts := captureOptions()
			tt.mutate(&q, &c, &opts)
			r, err := CompareCaptures(q, c, opts, verify)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error %v, want %q", err, tt.want)
			}
			if r.Status != "NOT_EVALUATED" || r.Statistics != nil || r.Estimates != nil {
				t.Fatal("rejected pool exported statistics")
			}
			// NaN is not equal to itself, so use the exact encoded representation
			// only for finite data; count/pointer assertions cover the NaN cases.
			if len(r.Captures) != len(c) {
				t.Fatal("rejected raw capture dropped")
			}
			for i := range c {
				if len(r.Captures[i].Rounds) != len(c[i].Rounds) {
					t.Fatal("rejected raw round dropped")
				}
			}
		})
	}
}

func TestCaptureVerifierBoundary(t *testing.T) {
	q, c := syntheticCaptures(1.1, 1.2)
	if r, e := CompareCaptures(q, c, captureOptions(), nil); e == nil || r.Statistics != nil {
		t.Fatal("missing verifier accepted")
	}
	check := syntheticVerifier(c)
	r, e := CompareCaptures(q, c, captureOptions(), func(copy Capture) error {
		if err := check(copy); err != nil {
			return err
		}
		*copy.Rounds[0].Block = Block{}
		*copy.Intercept = 99
		return nil
	})
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(r.Captures, c) {
		t.Fatal("verifier mutation rewrote reported samples")
	}
}

func TestCapturePoolProcessesAndEstimator(t *testing.T) {
	for _, estimator := range []Estimator{Geometric, Sum} {
		t.Run(estimator.String(), func(t *testing.T) {
			q, c := syntheticCaptures(0.9, 1.0, 1.1, 1.2)
			// A fresh process may assign the same local graph/state IDs. The process
			// incarnation must distinguish it; one input source pair stays fixed.
			c[2].Process = captureDigest("second process")
			c[3].Process = c[2].Process
			c[2].Graphs = c[0].Graphs
			c[2].States = c[0].States
			c[3].Graphs = c[1].Graphs
			c[3].States = c[1].States
			opts := captureOptions()
			opts.Estimator = estimator
			r, e := CompareCaptures(q, c, opts, syntheticVerifier(c))
			if e != nil {
				t.Fatal(e)
			}
			again, e := CompareCaptures(q, c, opts, syntheticVerifier(c))
			if e != nil || !reflect.DeepEqual(r, again) {
				t.Fatal("not deterministic")
			}
		})
	}
}

func TestSyntheticCaptureReplication(t *testing.T) {
	q, c := syntheticCaptures(0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2)
	var flattened []Block
	for i := range c {
		round := c[i].Rounds[0]
		for j := 0; j < 49; j++ {
			c[i].Rounds = append(c[i].Rounds, CaptureRound{InputSeed: capturePointer(uint64(j + 1)), Block: capturePointer(*round.Block)})
		}
		for _, round := range c[i].Rounds {
			flattened = append(flattened, *round.Block)
		}
	}
	opts := captureOptions()
	opts.MinCaptures = 8
	r, e := CompareCaptures(q, c, opts, syntheticVerifier(c))
	if e != nil {
		t.Fatal(e)
	}
	flat, e := Bootstrap([]Series{{Name: "SYNTHETIC incorrectly independent rounds", Load: "same case", Weight: 1, Blocks: flattened}}, Geometric, opts.Draws, opts.Seed)
	if e != nil {
		t.Fatal(e)
	}
	iv := r.Statistics.Interval
	if iv.Hi-iv.Lo <= flat.Hi-flat.Lo {
		t.Fatalf("synthetic capture interval %+v not wider than flattened %+v", iv, flat)
	}
	if len(r.Statistics.Estimate.Ratios) != 8 || len(flattened) != 400 {
		t.Fatal("wrong replication counts")
	}
	oneRound := cloneCaptures(c)
	for i := range oneRound {
		oneRound[i].Rounds = oneRound[i].Rounds[:1]
	}
	one, e := CompareCaptures(q, oneRound, opts, syntheticVerifier(oneRound))
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(one.Statistics, r.Statistics) {
		t.Fatal("duplicated within-capture blocks increased statistical replication")
	}
	t.Logf("SYNTHETIC ONLY: 400 correlated rounds across 8 captures; flattened interval %+v; capture-unit interval %+v; capture wins/losses %d/%d", flat, iv, r.Statistics.Wins, r.Statistics.Losses)
}
