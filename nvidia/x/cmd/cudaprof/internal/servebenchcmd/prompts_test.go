package servebenchcmd

import (
	"fmt"
	"strings"
	"testing"
)

func testSets(t *testing.T, seed uint64, repeat int) []promptSet {
	t.Helper()
	pd, err := parseDist("uniform:20:40")
	if err != nil {
		t.Fatal(err)
	}
	od, err := parseDist("8")
	if err != nil {
		t.Fatal(err)
	}
	return syntheticSets(seed, repeat, 3, 4, 16, pd, od)
}

func TestSyntheticSetsDistinct(t *testing.T) {
	w := &Workload{API: "completions", IgnoreEOS: true}
	seen := map[string]string{}
	words := map[string]string{} // prompt text after the leading number
	for _, repeat := range []int{0, 1, 2} {
		sets := testSets(t, 1, repeat)
		if err := distinctSets(sets); err != nil {
			t.Errorf("repeat %d: %v", repeat, err)
		}
		for k, s := range sets {
			_, rest, _ := strings.Cut(s.measured[0].Text, " ")
			where := fmt.Sprintf("repeat %d point %d", repeat, k)
			if prev, ok := words[rest]; ok {
				t.Errorf("%s draws the words of %s", where, prev)
			}
			words[rest] = where
			if len(s.warm) != 4 || len(s.measured) != 16 {
				t.Fatalf("repeat %d point %d: %d warmup, %d measured prompts, want 4, 16", repeat, k, len(s.warm), len(s.measured))
			}
			for role, ps := range map[string][]prompt{"warmup": s.warm, "measured": s.measured} {
				h := w.setHash(ps)
				where := fmt.Sprintf("repeat %d point %d %s", repeat, k, role)
				if prev, ok := seen[h]; ok {
					t.Errorf("%s has the prompt set of %s", where, prev)
				}
				seen[h] = where
			}
		}
	}
}

func TestSyntheticSetsDeterministic(t *testing.T) {
	w := &Workload{API: "completions"}
	a, b := testSets(t, 7, 2), testSets(t, 7, 2)
	for k := range a {
		if w.setHash(a[k].measured) != w.setHash(b[k].measured) || w.setHash(a[k].warm) != w.setHash(b[k].warm) {
			t.Errorf("point %d: two draws with one seed and repeat differ", k)
		}
	}
	c := testSets(t, 8, 2)
	if w.setHash(a[0].measured) == w.setHash(c[0].measured) {
		t.Errorf("seeds 7 and 8 drew the same prompts")
	}
}

// TestDistinctSetsMutation checks that distinctSets rejects the prompt
// sets the generator must not produce.
func TestDistinctSetsMutation(t *testing.T) {
	tests := []struct {
		name   string
		mutate func([]promptSet) []promptSet
		want   string
	}{
		{
			name: "identical-points",
			mutate: func(s []promptSet) []promptSet {
				for k := range s {
					s[k] = s[0]
				}
				return s
			},
			want: "point 1 warmup prompt 0 repeats point 0 warmup prompt 0",
		},
		{
			name: "warmup-overlaps-measured",
			mutate: func(s []promptSet) []promptSet {
				s[0].warm = s[0].measured[:2]
				return s
			},
			want: "point 0 measured prompt 0 repeats point 0 warmup prompt 0",
		},
		{
			name: "one-prompt-shared-across-points",
			mutate: func(s []promptSet) []promptSet {
				s[2].measured[5] = s[1].measured[3]
				return s
			},
			want: "point 2 measured prompt 5 repeats point 1 measured prompt 3",
		},
		{
			name: "dataset",
			mutate: func(s []promptSet) []promptSet {
				d, err := datasetSets(s[0].measured, 3, 4)
				if err != nil {
					t.Fatal(err)
				}
				return d
			},
			want: "point 1 warmup prompt 0 repeats point 0 warmup prompt 0",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := distinctSets(tt.mutate(testSets(t, 1, 0)))
			if err == nil || err.Error() != tt.want {
				t.Fatalf("distinctSets = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestWorkloadHash checks that the workload hash covers every point and
// the warmup prompts. That it ignores -repeat is checked by dryrun.txt.
func TestWorkloadHash(t *testing.T) {
	sets := testSets(t, 1, 0)
	var whole Workload
	whole.hash(sets)
	for name, cut := range map[string][]promptSet{
		"fewer-points": sets[:2],
		"no-warmup":    {{measured: sets[0].measured}, sets[1], sets[2]},
		"repeat-1":     testSets(t, 1, 1),
	} {
		var w Workload
		w.hash(cut)
		if w.Hash == whole.Hash {
			t.Errorf("%s: hash equals the whole workload's", name)
		}
	}
}

func TestPairSets(t *testing.T) {
	rec := func(hashes ...string) *Record {
		r := &Record{}
		for i, h := range hashes {
			r.Points = append(r.Points, Point{Concurrency: 1 << (2 * i), PromptSet: h})
		}
		return r
	}
	mk := func(recs ...*Record) *side {
		s := &side{recs: recs}
		for i := range recs {
			s.names = append(s.names, fmt.Sprintf("r%d.json", i))
		}
		return s
	}
	r1, r2 := rec("a1", "b1"), rec("a2", "b2")
	tests := []struct {
		name string
		a, b *side
		want string // error substring; "" for pairing
	}{
		{"single", mk(r1), mk(rec("a1", "b1")), ""},
		{"abba", mk(r1, r2), mk(rec("a1", "b1"), rec("a2", "b2")), ""},
		{"abba-reordered", mk(r1, r2), mk(rec("a2", "b2"), rec("a1", "b1")), ""},
		{"other-repeat", mk(r1), mk(r2), "concurrency 1: prompt sets do not pair: A sent [a1], B sent [a2]"},
		{"unequal-counts", mk(r1, r2), mk(r1), "prompt sets do not pair: A sent [a1 a2], B sent [a1]"},
		{"same-repeat-twice", mk(r1, r1), mk(r1, r2), "A sent [a1 a1], B sent [a1 a2]"},
		{"second-point", mk(r1), mk(rec("a1", "x")), "concurrency 4: prompt sets do not pair"},
		{"missing", mk(r1), mk(r1, rec("", "")), "r1.json: concurrency 1 has no prompt set hash"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := pairSets(tt.a, tt.b)
			switch {
			case tt.want == "" && err != nil:
				t.Fatalf("pairSets: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Fatalf("pairSets = %v, want error containing %q", err, tt.want)
			}
		})
	}
}
