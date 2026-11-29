package campaign

import (
	"crypto/sha256"
	"fmt"
	"math"
	"slices"
	"testing"
)

func synthetic(tally int, constant, shuffled func(int) int64) (Protocol, []Receipt) {
	digest := func(s string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(s))) }
	p := Protocol{
		Pins:     Pins{Protocol: digest("protocol"), Fixture: digest("fixture"), Tools: digest("tools")},
		Endpoint: "verified numerical results", Unit: "count", Direction: Higher, Evaluations: 2_000_000,
	}
	var rows []Receipt
	for i := range tally {
		id := fmt.Sprint(i)
		order := [3]Arm{arms[i%3], arms[(i+1)%3], arms[(i+2)%3]}
		pair := Pair{ID: id, Seed: digest("seed-" + id), Order: order}
		p.Pairs = append(p.Pairs, pair)
		values := map[Arm]int64{Guided: 0, Constant: -constant(i), Shuffled: -shuffled(i)}
		for orderIndex, arm := range order {
			value := values[arm]
			rows = append(rows, Receipt{
				Pins: p.Pins, Replicate: id, Seed: pair.Seed, Arm: arm, Status: ValidatedSuccess, Order: orderIndex + 1,
				Requested: p.Evaluations, Completed: p.Evaluations, Value: &value,
				LeaseID: "lease-" + id, LeaseClosed: true, LeaseEvidence: digest("closed-" + id),
			})
		}
	}
	return p, rows
}

func TestAnalyze(t *testing.T) {
	pos := func(int) int64 { return 1 }
	neg := func(int) int64 { return -1 }
	zero := func(int) int64 { return 0 }
	mixed := func(i int) int64 { return []int64{1, -1, 0}[i%3] }
	for _, tc := range []struct {
		name               string
		constant, shuffled func(int) int64
		direction          Direction
		nonzero            [2]int
		tail               [2]uint64
		holm               [2]float64
	}{
		{"positive", pos, pos, Higher, [2]int{10, 10}, [2]uint64{1, 1}, [2]float64{2.0 / 1024, 2.0 / 1024}},
		{"negative", neg, neg, Higher, [2]int{10, 10}, [2]uint64{1024, 1024}, [2]float64{1, 1}},
		{"lower favors negative", neg, neg, Lower, [2]int{10, 10}, [2]uint64{1, 1}, [2]float64{2.0 / 1024, 2.0 / 1024}},
		{"null", zero, zero, Higher, [2]int{0, 0}, [2]uint64{1, 1}, [2]float64{1, 1}},
		{"ties and Holm rank", mixed, pos, Higher, [2]int{7, 10}, [2]uint64{64, 1}, [2]float64{0.5, 2.0 / 1024}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, rows := synthetic(10, tc.constant, tc.shuffled)
			p.Direction = tc.direction
			// More than one completed triple may share a lease and its
			// closure evidence.
			for i := range rows[3:6] {
				rows[3+i].LeaseID = rows[0].LeaseID
				rows[3+i].LeaseEvidence = rows[0].LeaseEvidence
			}
			slices.Reverse(rows)
			result, err := Analyze(p, rows)
			if err != nil || len(result.Issues) != 0 || len(result.Comparisons) != 2 {
				t.Fatalf("Analyze: %+v, %v", result, err)
			}
			for i, got := range result.Comparisons {
				wantAssignments := uint64(1) << tc.nonzero[i]
				if got.Control != arms[i+1] || got.NonzeroPairs != tc.nonzero[i] || got.Tail != tc.tail[i] ||
					got.Assignments != wantAssignments || got.RawP != float64(tc.tail[i])/float64(wantAssignments) ||
					got.Floor != 1/float64(wantAssignments) || got.HolmP != tc.holm[i] {
					t.Errorf("comparison %d: %+v", i, got)
				}
			}
		})
	}
}

func TestAnalyzeInvalidReceipts(t *testing.T) {
	zero := func(int) int64 { return 0 }
	for _, tc := range []struct {
		name   string
		change func([]Receipt) []Receipt
		want   []int
	}{
		{"pins", func(r []Receipt) []Receipt { r[0].Fixture = r[0].Tools; return r }, []int{0}},
		{"seed", func(r []Receipt) []Receipt { r[0].Seed = r[3].Seed; return r }, []int{0}},
		{"order", func(r []Receipt) []Receipt { r[0].Order = 2; return r }, []int{0}},
		{"budget", func(r []Receipt) []Receipt { r[0].Completed--; return r }, []int{0}},
		{"unvalidated", func(r []Receipt) []Receipt { r[0].Status = ""; return r }, []int{0}},
		{"errored", func(r []Receipt) []Receipt { r[0].Status = "error"; return r }, []int{0}},
		{"unmeasured", func(r []Receipt) []Receipt { r[0].Value = nil; return r }, []int{0}},
		{"open lease", func(r []Receipt) []Receipt { r[0].LeaseClosed = false; return r }, []int{0}},
		{"unpaired lease", func(r []Receipt) []Receipt { r[1].LeaseID = "different-lease"; return r }, []int{1}},
		{"conflicting lease digest across pairs", func(r []Receipt) []Receipt {
			for i := range r[3:6] {
				r[3+i].LeaseID = r[0].LeaseID
			}
			return r
		}, []int{0, 1, 2, 3, 4, 5}},
		{"missing", func(r []Receipt) []Receipt { return r[1:] }, []int{-1}},
		{"duplicate", func(r []Receipt) []Receipt { return append(r, r[0]) }, []int{0, 30}},
		{"undeclared", func(r []Receipt) []Receipt { r[0].Replicate = "undeclared"; return r }, []int{0, -1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, rows := synthetic(10, zero, zero)
			result, err := Analyze(p, tc.change(rows))
			var indices []int
			for _, issue := range result.Issues {
				indices = append(indices, issue.Row)
			}
			if err != nil || len(result.Comparisons) != 0 || !slices.Equal(indices, tc.want) {
				t.Fatalf("Analyze: %+v, %v; want issue indices %v", result, err, tc.want)
			}
		})
	}
}

func TestAnalyzeBounds(t *testing.T) {
	zero := func(int) int64 { return 0 }
	p, rows := synthetic(20, zero, zero)
	const maxAssignment = 1 << 20
	for i := range rows {
		if rows[i].Arm == Guided {
			*rows[i].Value = 1
		}
	}
	result, err := Analyze(p, rows)
	if err != nil || len(result.Comparisons) != 2 || result.Comparisons[0].Assignments != maxAssignment {
		t.Fatalf("Analyze 20 pairs: %+v, %v", result, err)
	}
	*rows[0].Value, *rows[1].Value = math.MaxInt64, -1
	if _, err := Analyze(p, rows); err == nil {
		t.Fatal("Analyze accepted overflowing differences")
	}
	p.Pairs = p.Pairs[:9]
	if _, err := Analyze(p, rows); err == nil {
		t.Fatal("Analyze accepted too few pairs")
	}
}

func ExampleAnalyze() {
	positive := func(int) int64 { return 1 }
	p, rows := synthetic(10, positive, positive)
	result, err := Analyze(p, rows)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, c := range result.Comparisons {
		fmt.Printf("%s: %d/%d, Holm %.8f\n", c.Control, c.Tail, c.Assignments, c.HolmP)
	}
	// Output:
	// constant: 1/1024, Holm 0.00195312
	// shuffled: 1/1024, Holm 0.00195312
}
