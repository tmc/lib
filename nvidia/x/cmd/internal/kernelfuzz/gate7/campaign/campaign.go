package campaign

import (
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

// Arm identifies an experiment arm.
type Arm string

const (
	Guided   Arm = "guided"
	Constant Arm = "constant"
	Shuffled Arm = "shuffled"
)

var arms = [...]Arm{Guided, Constant, Shuffled}

// Direction specifies how the frozen endpoint is interpreted.
type Direction string

const (
	Higher Direction = "higher"
	Lower  Direction = "lower"
)

// Pins identifies the protocol, project-owned numerical fixture, and tool
// manifest by lowercase SHA-256 digest. The caller obtains these digests from
// trusted artifacts before the campaign and verifies the underlying evidence.
type Pins struct {
	Protocol string
	Fixture  string
	Tools    string
}

// Pair is one predeclared replicate, including its shared seed digest and the
// order in which its three arms run.
type Pair struct {
	ID    string
	Seed  string
	Order [3]Arm
}

// Protocol declares the fixed budget and endpoint before any scored runs.
// Receipts represent the endpoint as integer quanta in the specified unit.
type Protocol struct {
	Pins
	Endpoint    string
	Unit        string
	Direction   Direction
	Evaluations uint64
	Pairs       []Pair
}

// ReceiptStatus records the outcome of validating an arm execution.
type ReceiptStatus string

// ValidatedSuccess indicates that the arm succeeded and its evidence passed
// the upstream receipt validator.
const ValidatedSuccess ReceiptStatus = "validated-success"

// Receipt describes one arm of one replicate. Order is one-based. A nil
// Value means the endpoint was not measured. LeaseEvidence identifies the
// retained closure evidence, which this offline package does not fetch.
type Receipt struct {
	Pins
	Replicate     string
	Seed          string
	Arm           Arm
	Status        ReceiptStatus
	Order         int
	Requested     uint64
	Completed     uint64
	Value         *int64
	Counters      map[string]uint64
	LeaseID       string
	LeaseClosed   bool
	LeaseEvidence string
}

// Issue classifies an invalid receipt or a missing arm. Row is the zero-based
// receipt index, or -1 for a missing arm.
type Issue struct {
	Row       int
	Replicate string
	Arm       Arm
	Reason    string
}

// Comparison gives the exact upper-tail count over all sign assignments to
// nonzero paired differences. Ties at the observed sum count in the tail.
// RawP, Floor, and HolmP are exact binary fractions.
type Comparison struct {
	Control      Arm
	ObservedSum  int64
	NonzeroPairs int
	Tail         uint64
	Assignments  uint64
	RawP         float64
	Floor        float64
	HolmP        float64
}

// Result retains row validation issues. Comparisons are present only for a
// fully valid campaign.
type Result struct {
	Issues      []Issue
	Comparisons []Comparison
}

// Analyze validates all rows against the predeclared protocol. Any receipt
// issue suppresses both comparisons. An invalid protocol or an endpoint range
// that cannot be analyzed with exact int64 arithmetic returns an error.
func Analyze(protocol Protocol, receipts []Receipt) (Result, error) {
	var result Result
	if err := validateProtocol(protocol); err != nil {
		return result, err
	}
	pairs := make(map[string]Pair, len(protocol.Pairs))
	rows := make(map[string]map[Arm][]int, len(protocol.Pairs))
	for _, p := range protocol.Pairs {
		pairs[p.ID] = p
		rows[p.ID] = make(map[Arm][]int, len(arms))
	}
	issue := func(i int, id string, arm Arm, reason string) {
		result.Issues = append(result.Issues, Issue{i, id, arm, reason})
	}
	leaseEvidence := make(map[string]string)
	conflictingLeases := make(map[string]bool)
	for i, r := range receipts {
		p, ok := pairs[r.Replicate]
		if !ok {
			issue(i, r.Replicate, r.Arm, "undeclared replicate")
			continue
		}
		if !validArm(r.Arm) {
			issue(i, r.Replicate, r.Arm, "unknown arm")
			continue
		}
		rows[r.Replicate][r.Arm] = append(rows[r.Replicate][r.Arm], i)
		switch {
		case r.Pins != protocol.Pins:
			issue(i, r.Replicate, r.Arm, "mismatched pins")
		case r.Seed != p.Seed:
			issue(i, r.Replicate, r.Arm, "mismatched seed")
		case r.Order < 1 || r.Order > len(arms) || p.Order[r.Order-1] != r.Arm:
			issue(i, r.Replicate, r.Arm, "mismatched arm order")
		case r.Requested != protocol.Evaluations || r.Completed != r.Requested:
			issue(i, r.Replicate, r.Arm, "incomplete or mismatched evaluation budget")
		case r.Status != ValidatedSuccess:
			issue(i, r.Replicate, r.Arm, fmt.Sprintf("arm status %q is not validated-success", r.Status))
		case r.Value == nil:
			issue(i, r.Replicate, r.Arm, "endpoint unmeasured")
		case !validName(r.LeaseID) || !r.LeaseClosed || !validDigest(r.LeaseEvidence):
			issue(i, r.Replicate, r.Arm, "missing closed-lease evidence")
		default:
			if prior, ok := leaseEvidence[r.LeaseID]; ok && prior != r.LeaseEvidence {
				conflictingLeases[r.LeaseID] = true
			}
			leaseEvidence[r.LeaseID] = r.LeaseEvidence
			for name := range r.Counters {
				if !validName(name) {
					issue(i, r.Replicate, r.Arm, "invalid counter name")
					break
				}
			}
		}
	}
	for i, r := range receipts {
		if conflictingLeases[r.LeaseID] {
			issue(i, r.Replicate, r.Arm, "lease ID has conflicting closure digests")
		}
	}
	for _, p := range protocol.Pairs {
		for _, arm := range arms {
			switch indices := rows[p.ID][arm]; len(indices) {
			case 0:
				issue(-1, p.ID, arm, "missing arm")
			case 1:
			default:
				for _, i := range indices {
					issue(i, p.ID, arm, "duplicate arm")
				}
			}
		}
		if g, c, s := rows[p.ID][Guided], rows[p.ID][Constant], rows[p.ID][Shuffled]; len(g) == 1 && len(c) == 1 && len(s) == 1 {
			for _, i := range []int{c[0], s[0]} {
				if receipts[i].LeaseID != receipts[g[0]].LeaseID || receipts[i].LeaseEvidence != receipts[g[0]].LeaseEvidence {
					issue(i, p.ID, receipts[i].Arm, "paired arms have different lease evidence")
				}
			}
		}
	}
	if len(result.Issues) > 0 {
		return result, nil
	}
	for _, control := range []Arm{Constant, Shuffled} {
		var differences []int64
		for _, p := range protocol.Pairs {
			g := *receipts[rows[p.ID][Guided][0]].Value
			c := *receipts[rows[p.ID][control][0]].Value
			if protocol.Direction == Lower {
				g, c = c, g
			}
			if c > 0 && g < math.MinInt64+c || c < 0 && g > math.MaxInt64+c {
				return Result{}, fmt.Errorf("replicate %q: %s endpoint difference overflows", p.ID, control)
			}
			differences = append(differences, g-c)
		}
		comparison, err := compare(control, differences)
		if err != nil {
			return Result{}, err
		}
		result.Comparisons = append(result.Comparisons, comparison)
	}
	a, b := &result.Comparisons[0], &result.Comparisons[1]
	if a.RawP > b.RawP {
		a, b = b, a
	}
	a.HolmP = min(1, 2*a.RawP)
	b.HolmP = max(b.RawP, a.HolmP)
	return result, nil
}

func validateProtocol(p Protocol) error {
	if !validDigest(p.Protocol) || !validDigest(p.Fixture) || !validDigest(p.Tools) {
		return fmt.Errorf("invalid protocol, fixture, or tool digest")
	}
	if !validName(p.Endpoint) || !validName(p.Unit) || p.Direction != Higher && p.Direction != Lower {
		return fmt.Errorf("missing or invalid endpoint definition")
	}
	if p.Evaluations < 2_000_000 || len(p.Pairs) < 10 || len(p.Pairs) > 20 {
		return fmt.Errorf("campaign requires at least 2000000 evaluations and 10 to 20 paired replicates")
	}
	ids, seeds := make(map[string]bool), make(map[string]bool)
	for _, pair := range p.Pairs {
		if !validName(pair.ID) || !validDigest(pair.Seed) || ids[pair.ID] || seeds[pair.Seed] {
			return fmt.Errorf("invalid or repeated replicate ID or seed for %q", pair.ID)
		}
		ids[pair.ID], seeds[pair.Seed] = true, true
		seen := make(map[Arm]bool, len(arms))
		for _, arm := range pair.Order {
			if !validArm(arm) || seen[arm] {
				return fmt.Errorf("invalid arm order for replicate %q", pair.ID)
			}
			seen[arm] = true
		}
	}
	return nil
}

func validArm(arm Arm) bool {
	return arm == Guided || arm == Constant || arm == Shuffled
}

func validDigest(s string) bool {
	if len(s) != 64 || s != strings.ToLower(s) {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func validName(s string) bool {
	return s != "" && strings.TrimSpace(s) == s
}

// compare uses the sum statistic and the inclusive upper tail under sign
// invariance. A checked bound on the sum of absolute differences also bounds
// every intermediate sum in the enumeration.
func compare(control Arm, differences []int64) (Comparison, error) {
	var weights []int64
	var observed, bound int64
	for _, d := range differences {
		if d == 0 {
			continue
		}
		if d == math.MinInt64 {
			return Comparison{}, fmt.Errorf("%s absolute endpoint difference overflows", control)
		}
		w := max(d, -d)
		if w > math.MaxInt64-bound {
			return Comparison{}, fmt.Errorf("%s sum of absolute endpoint differences overflows", control)
		}
		bound += w
		observed += d
		weights = append(weights, w)
	}
	var tail uint64
	var enumerate func(int, int64)
	enumerate = func(i int, sum int64) {
		if i == len(weights) {
			if sum >= observed {
				tail++
			}
			return
		}
		enumerate(i+1, sum+weights[i])
		enumerate(i+1, sum-weights[i])
	}
	enumerate(0, 0)
	n := uint64(1) << len(weights)
	return Comparison{
		Control: control, ObservedSum: observed, NonzeroPairs: len(weights),
		Tail: tail, Assignments: n, RawP: float64(tail) / float64(n), Floor: 1 / float64(n),
	}, nil
}
