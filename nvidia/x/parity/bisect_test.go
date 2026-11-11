package parity

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

var attrs = []string{"pdl.qkv", "pdl.attn", "pdl.o", "pdl.gate", "pdl.up", "pdl.down", "early.attn", "early.down"}

// race returns a trial that breaks parity with probability p when every
// attribute in culprits is enabled, and never otherwise.
func race(culprits []string, p float64, seed uint64) (Trial, *int) {
	rng := rand.New(rand.NewPCG(seed, seed))
	runs := new(int)
	return func(enabled []string) (bool, error) {
		*runs++
		for _, c := range culprits {
			if !slices.Contains(enabled, c) {
				return false, nil
			}
		}
		return rng.Float64() < p, nil
	}, runs
}

func TestBisect(t *testing.T) {
	for _, tt := range []struct {
		name     string
		culprits []string
	}{
		{"one", []string{"pdl.down"}},
		{"pair", []string{"pdl.attn", "early.down"}},
		{"adjacent", []string{"pdl.gate", "pdl.up"}},
		{"three", []string{"pdl.qkv", "pdl.o", "early.attn"}},
		{"all", attrs},
	} {
		t.Run(tt.name, func(t *testing.T) {
			// Each run breaks with probability 1/2, so 16 repeats miss a
			// breaking configuration with probability 2^-16.
			trial, runs := race(tt.culprits, 0.5, 1)
			r, err := Bisect(attrs, 16, trial)
			if err != nil {
				t.Fatal(err)
			}
			want := slices.Clone(tt.culprits)
			got := slices.Clone(r.Minimal)
			slices.Sort(want)
			slices.Sort(got)
			if !slices.Equal(got, want) {
				t.Fatalf("Bisect = %v, want %v\n%v", r.Minimal, tt.culprits, r)
			}
			if *runs != 16*len(r.Runs) || r.Runs[0].Enabled != nil || r.Runs[0].Broke != 0 || r.Runs[1].Broke == 0 {
				t.Fatalf("%d trial runs for %d configurations; runs %v", *runs, len(r.Runs), r.Runs[:2])
			}
		})
	}
}

func TestBisectRefuses(t *testing.T) {
	never, _ := race([]string{"nosuch"}, 1, 1)
	if r, err := Bisect(attrs, 4, never); err == nil {
		t.Errorf("Bisect with parity holding everywhere = %v, want error", r)
	}
	always := func([]string) (bool, error) { return true, nil }
	if r, err := Bisect(attrs, 4, always); err == nil {
		t.Errorf("Bisect with parity broken by nothing = %v, want error", r)
	}
	boom := errors.New("boom")
	failing := func([]string) (bool, error) { return false, boom }
	if _, err := Bisect(attrs, 4, failing); !errors.Is(err, boom) {
		t.Errorf("Bisect with a failing trial = %v, want %v", err, boom)
	}
	if _, err := Bisect(attrs, 0, always); err == nil {
		t.Error("Bisect with 0 repeats: no error")
	}
}

// TestBisectRepeats checks that a single run per configuration can miss
// a nondeterministic break, which is why Bisect repeats.
func TestBisectRepeats(t *testing.T) {
	missed := 0
	for seed := range uint64(20) {
		trial, _ := race([]string{"pdl.attn"}, 0.5, seed)
		r, err := Bisect(attrs, 1, trial)
		if err != nil || !slices.Equal(r.Minimal, []string{"pdl.attn"}) {
			missed++
		}
	}
	if missed == 0 {
		t.Error("one run per configuration never missed a break that occurs half the time")
	}
}
