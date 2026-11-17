package lower

import (
	"errors"
	"math/rand/v2"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
)

// nvfp4 is E2M1 to bf16x2 by the subnormal trick: magnitudes at bits 6-8
// and the sign at 15 of each half, four registers from one word.
var nvfp4 = Problem{Words: 1, Outputs: []uint32{0x81C081C0, 0x81C081C0, 0x81C081C0, 0x81C081C0}}

func TestSolveNVFP4(t *testing.T) {
	sol, err := Solve(nvfp4, 9)
	if err != nil {
		t.Fatal(err)
	}
	if got := sol.Cost(); got != 9 {
		t.Errorf("cost %d, want 9", got)
	}
	t.Logf("\n%s", sol.CUDA("dequant"))
}

// TestNoNVFP4Below9 proves that the model has no 8-instruction program for
// any packing.
func TestNoNVFP4Below9(t *testing.T) {
	_, err := Solve(nvfp4, 8)
	if !errors.Is(err, ErrNoProgram) {
		t.Fatalf("Solve(cost 8) = %v, want ErrNoProgram", err)
	}
}

// TestSolveBytes checks a problem with a known answer: four copies of the
// low byte cost q & 0xff and three shifted copies masked, 7 instructions.
func TestSolveBytes(t *testing.T) {
	p := Problem{Words: 1, Outputs: []uint32{0xff, 0xff, 0xff, 0xff}}
	sol, err := Solve(p, 7)
	if err != nil {
		t.Fatal(err)
	}
	if sol.Cost() != 7 {
		t.Errorf("cost %d, want 7", sol.Cost())
	}
	if _, err := Solve(p, 6); !errors.Is(err, ErrNoProgram) {
		t.Errorf("Solve(cost 6) = %v, want ErrNoProgram", err)
	}
}

// TestSolveMatchesNaive compares Solve's optimal cost with a search that
// has no symmetry breaking and no single-part shortcut, on small problems.
func TestSolveMatchesNaive(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping the naive search in -short mode")
	}
	parallelTest(t)
	r := rand.New(rand.NewPCG(1, 2))
	probs := make([]Problem, 40)
	for i := range probs {
		// Shifts and rotations only, so the naive search stays small.
		p := Problem{Words: 1, Ops: []Op{Shl, Shr, Funnel}}
		n := 2 + r.IntN(3)
		for range n {
			var m uint32
			for range 2 + r.IntN(5) {
				m |= 1 << r.IntN(32)
			}
			p.Outputs = append(p.Outputs, m)
		}
		if i%2 == 0 { // equal outputs, which the symmetry breaking prunes
			for k := 1; k < n; k++ {
				p.Outputs[k] = p.Outputs[0]
			}
		}
		probs[i] = p
	}
	costs := map[int]int{} // cost above the number of outputs -> problems
	defer func() { t.Logf("extra cost histogram %v", costs) }()
	for _, p := range probs {
		n := len(p.Outputs)
		want := naiveCost(p, n+3)
		sol, err := Solve(p, n+3)
		got := -1
		if err == nil {
			got = sol.Cost()
		}
		if got != want {
			t.Errorf("%#x: Solve cost %d, naive %d", p.Outputs, got, want)
		}
		if want >= 0 {
			costs[want-len(p.Outputs)]++
		}
	}
}

// naiveCost returns the least cost up to max by enumerating move sets and
// every output's part sets, or -1.
func naiveCost(p Problem, max int) int {
	s := newSearcher(p)
	n := len(p.Outputs)
	canMask := n <= 16
	var needMask [16]uint64
	if canMask {
		for k := range n {
			m := len(s.targets[k])
			if m > 64 {
				canMask = false
				break
			}
			if m == 64 {
				needMask[k] = ^uint64(0)
			} else {
				needMask[k] = (uint64(1) << m) - 1
			}
		}
	}
	var moveCov [][16]uint64
	if canMask {
		moveCov = make([][16]uint64, len(s.moves))
		for m := range s.moves {
			for k := range n {
				var mask uint64
				for i, b := range s.targets[k] {
					if s.src[m][k][b] >= 0 {
						mask |= uint64(1) << i
					}
				}
				moveCov[m][k] = mask
			}
		}
	}
	nonid := s.moves[p.Words:]
	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	for c := n; c <= max; c++ {
		for k := 0; k <= c-n; k++ {
			if k < 2 || workers == 1 || len(nonid) < 2 {
				found := false
				var pick []int
				var rec func(start int)
				rec = func(start int) {
					if found {
						return
					}
					if len(pick) == k {
						avail := make([]int, len(pick)+p.Words)
						copy(avail, pick)
						for w := range p.Words {
							avail[len(pick)+w] = w
						}
						if naiveParts(s, avail, c-k, canMask, needMask, moveCov) {
							found = true
						}
						return
					}
					for j := start; j < len(nonid); j++ {
						pick = append(pick, p.Words+j)
						rec(j + 1)
						pick = pick[:len(pick)-1]
					}
				}
				rec(0)
				if found {
					return c
				}
				continue
			}

			var found atomic.Bool
			var nextJ atomic.Int64
			var wg sync.WaitGroup
			for range workers {
				wg.Go(func() {
					pick := make([]int, 1, k)
					avail := make([]int, k+p.Words)
					var rec func(start int)
					rec = func(start int) {
						if found.Load() {
							return
						}
						if len(pick) == k {
							copy(avail, pick)
							for w := range p.Words {
								avail[k+w] = w
							}
							if naiveParts(s, avail, c-k, canMask, needMask, moveCov) {
								found.Store(true)
							}
							return
						}
						for j := start; j < len(nonid); j++ {
							pick = append(pick, p.Words+j)
							rec(j + 1)
							pick = pick[:len(pick)-1]
						}
					}
					for !found.Load() {
						j := int(nextJ.Add(1) - 1)
						if j >= len(nonid) {
							return
						}
						pick[0] = p.Words + j
						rec(j + 1)
					}
				})
			}
			wg.Wait()
			if found.Load() {
				return c
			}
		}
	}
	return -1
}

// naiveParts reports whether the outputs can take part sets from avail
// with total size parts and a matching of all their bits.
func naiveParts(s *searcher, avail []int, parts int, canMask bool, needMask [16]uint64, moveCov [][16]uint64) bool {
	n := len(s.p.Outputs)
	if canMask {
		var availCov [16]uint64
		for _, m := range avail {
			for k := range n {
				availCov[k] |= moveCov[m][k]
			}
		}
		for k := range n {
			if availCov[k] != needMask[k] {
				return false
			}
		}
	}
	sets := make([][]int, n)
	var buf [16][32]int
	var rec func(k, left int) bool
	rec = func(k, left int) bool {
		if k == n {
			return left == 0 && naiveMatch(s, sets)
		}
		cur := buf[k][:0]
		maxLen := left - (n - k - 1)
		var comb func(start int, mask uint64) bool
		comb = func(start int, mask uint64) bool {
			if len(cur) > 0 && (!canMask || mask == needMask[k]) && (k < n-1 || len(cur) == left) {
				sets[k] = cur
				if rec(k+1, left-len(cur)) {
					return true
				}
			}
			if len(cur) == maxLen {
				return false
			}
			for j := start; j < len(avail); j++ {
				m := avail[j]
				cur = append(cur, m)
				nextMask := mask
				if canMask {
					nextMask |= moveCov[m][k]
				}
				if comb(j+1, nextMask) {
					return true
				}
				cur = cur[:len(cur)-1]
			}
			return false
		}
		return comb(0, 0)
	}
	return rec(0, parts)
}

// naiveMatch reports whether every bit of every output can read a
// distinct input bit through one of the moves in its set.
func naiveMatch(s *searcher, sets [][]int) bool {
	var adjBuf [128][]int
	nt := 0
	for k, set := range sets {
		for _, b := range s.targets[k] {
			var inBuf [16]int
			in := inBuf[:0]
			for _, m := range set {
				if x := s.src[m][k][b]; x >= 0 {
					in = append(in, x)
				}
			}
			adjBuf[nt] = in
			nt++
		}
	}
	var owner [128]int
	for i := range owner {
		owner[i] = -1
	}
	var seen [128]int
	stamp := 0
	var aug func(t int) bool
	aug = func(t int) bool {
		for _, x := range adjBuf[t] {
			if seen[x] == stamp {
				continue
			}
			seen[x] = stamp
			if o := owner[x]; o < 0 || aug(o) {
				owner[x] = t
				return true
			}
		}
		return false
	}
	for t := range nt {
		stamp++
		if !aug(t) {
			return false
		}
	}
	return true
}
