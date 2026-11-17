package smtopology

import (
	"fmt"
	"math/rand/v2"
	"slices"
)

// A Pair names the unit whose work is timed and the unit that interferes
// with it, by index. In this package's probe a unit is an SM. A pair of
// one unit with itself is the positive control: it does both jobs.
type Pair struct {
	Victim     int `json:"victim"`
	Interferer int `json:"interferer"`
}

// Control reports whether p is a positive control.
func (p Pair) Control() bool { return p.Victim == p.Interferer }

// Launches per pair and process, and their bounds.
const (
	Arms     = 3 // null, interfered, null again
	Warmups  = 2 // untimed launches at the start of a process
	MaxTries = 3 // launches of one arm before it is given up as discarded
)

// Launches returns the number of launches a sweep of the given pairs makes
// in the given number of processes if none is discarded, and the most it
// can make if every arm uses all its tries.
func Launches(pairs, processes int) (planned, bound int) {
	return processes * (Warmups + Arms*pairs), processes * (Warmups + Arms*MaxTries*pairs)
}

// Rows returns the pairs that measure each victim against every SM of the
// device: its control, then every other SM as interferer.
func Rows(sms int, victims []int) ([]Pair, error) {
	var out []Pair
	for _, v := range victims {
		if v < 0 || v >= sms {
			return nil, fmt.Errorf("victim %d of %d SMs", v, sms)
		}
		out = append(out, Pair{v, v})
		for j := range sms {
			if j != v {
				out = append(out, Pair{v, j})
			}
		}
	}
	return out, nil
}

// NextVictims returns at most n SMs to measure as victims next, spread
// evenly over those not yet covered. An SM is covered once it has been a
// victim or belongs to a set that was found, so rounds of NextVictims and
// [Rows] end after at most sms victims, with every SM placed.
func NextVictims(sms int, covered []int, n int) []int {
	var open []int
	for sm := range sms {
		if !slices.Contains(covered, sm) {
			open = append(open, sm)
		}
	}
	if len(open) <= n {
		return open
	}
	out := make([]int, n)
	for k := range out {
		out[k] = open[k*len(open)/n]
	}
	return out
}

// Confirm returns the pairs that test a hypothesis from [Rows]: that the
// given sets are coupled throughout and nothing else is. For each set it
// lists a ring through the set's members in random order, so that every
// member is a victim and an interferer, then the set's other ordered
// pairs at random, at most within pairs per set in all. Then it lists
// across pairs drawn at random from those the hypothesis predicts
// uncoupled. Pairs in done are left out. The draw depends only on seed.
func Confirm(sms int, sets [][]int, done []Pair, within, across int, seed uint64) []Pair {
	r := rand.New(rand.NewPCG(seed, 0x636f6e6669726d))
	skip := make(map[Pair]bool)
	for _, p := range done {
		skip[p] = true
	}
	set := make([]int, sms) // 1 + index of the SM's set, or 0
	var out []Pair
	for k, s := range sets {
		for _, sm := range s {
			set[sm] = k + 1
		}
		ring := slices.Clone(s)
		r.Shuffle(len(ring), func(i, j int) { ring[i], ring[j] = ring[j], ring[i] })
		var cand, rest []Pair
		for i, sm := range ring {
			cand = append(cand, Pair{sm, ring[(i+1)%len(ring)]})
		}
		for _, i := range s {
			for _, j := range s {
				if p := (Pair{i, j}); i != j && !slices.Contains(cand, p) {
					rest = append(rest, p)
				}
			}
		}
		r.Shuffle(len(rest), func(i, j int) { rest[i], rest[j] = rest[j], rest[i] })
		n := 0
		for _, p := range append(cand, rest...) {
			if n == within {
				break
			}
			if !skip[p] {
				skip[p] = true
				out = append(out, p)
				n++
			}
		}
	}
	var cand []Pair
	for i := range sms {
		for j := range sms {
			if p := (Pair{i, j}); i != j && (set[i] == 0 || set[i] != set[j]) && !skip[p] {
				cand = append(cand, p)
			}
		}
	}
	r.Shuffle(len(cand), func(i, j int) { cand[i], cand[j] = cand[j], cand[i] })
	return append(out, cand[:min(across, len(cand))]...)
}
