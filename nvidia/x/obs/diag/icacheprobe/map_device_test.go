package icacheprobe_test

import (
	"flag"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag/icacheprobe"
)

var (
	mapTargets  = flag.String("icache.map.targets", "all", "SMs to time, comma-separated, or all")
	mapPartners = flag.String("icache.map.partners", "all", "SMs to run the other block on, comma-separated, or all")
	mapSizes    = flag.String("icache.map.sizes", "100+100", "block size pairs A+B, in KB")
	mapRest     = flag.String("icache.map.rest", "idle", "what the other SMs do: idle or busy (run A), comma-separated")
	mapSamples  = flag.Int("icache.map.samples", 2, "launches per target and partner")
)

func smList(t *testing.T, s string, sms int) []int {
	var out []int
	if s == "all" {
		for i := range sms {
			out = append(out, i)
		}
		return out
	}
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(f)
		if err != nil || n < 0 || n >= sms {
			t.Fatalf("bad SM %q", f)
		}
		out = append(out, n)
	}
	return out
}

// mapped launches the pair kernel with block A on SM t, block B on SM u
// (none if u is -1) and rest on the others, and returns the ns per pass on
// t and on u.
func (r *rig) mapped(fn driver.Function, a, b icacheprobe.Block, t, u, rest, passes int, check bool) (tns, uns float64) {
	r.t.Helper()
	w := r.launch(fn, r.sms, 32**warpsFlag, uint32(seed), int32(icacheprobe.ModeMap), int32(warmPasses), int32(passes), int32(t), int32(u), int32(rest))
	seen := make(map[int]bool)
	for blk := range r.sms {
		sm := int(w[icacheprobe.OutWords*blk+2]) - 1
		seen[sm] = true
		ns := float64(w[icacheprobe.OutWords*blk]) / float64(passes)
		switch sm {
		case t:
			tns = ns
		case u:
			uns = ns
		}
		if !check {
			continue
		}
		if want := icacheprobe.State(a, b, seed, blk, icacheprobe.MapMode(sm, t, u, rest), warmPasses+passes); w[icacheprobe.OutWords*blk+3] != want {
			r.t.Fatalf("map t=%d u=%d: block %d on SM %d state %#x, want %#x", t, u, blk, sm, w[icacheprobe.OutWords*blk+3], want)
		}
	}
	if len(seen) != r.sms {
		r.t.Fatalf("map t=%d u=%d: blocks ran on %d of %d SMs", t, u, len(seen), r.sms)
	}
	return tns, uns
}

// TestSharingMap maps which SMs share instruction cache capacity. Block A
// runs on one SM, the target, and block B on one other, the partner; the
// rest idle or run A. If A and B together exceed the capacity, the target
// slows down only when the partner shares with it. Each target's time
// with no partner is its control and null arm.
func TestSharingMap(t *testing.T) {
	r := newRig(t)
	skeleton, perStmt := r.perStatement()
	log := openLog(t)
	targets, partners := smList(t, *mapTargets, r.sms), smList(t, *mapPartners, r.sms)
	for i, kb := range parsePairs(t, *mapSizes) {
		na, nb := int(float64(kb[0])*1024/perStmt), int(float64(kb[1])*1024/perStmt)
		a, b := icacheprobe.NewBlock(uint64(2*i+501), na), icacheprobe.NewBlock(uint64(2*i+502), nb)
		compiled, total, sha := r.build(icacheprobe.PairSource(a, b), icacheprobe.PairKernel)
		fn := r.function(compiled, icacheprobe.PairKernel)
		passes := max(16, *workFlag/2/(na+nb))
		for _, restName := range strings.Split(*mapRest, ",") {
			rest := 0
			if restName == "busy" {
				rest = icacheprobe.ModeA
			} else if restName != "idle" {
				t.Fatalf("bad -icache.map.rest %q", restName)
			}
			name := fmt.Sprintf("%d+%d/%s", kb[0], kb[1], restName)
			r.mapped(fn, a, b, targets[0], (targets[0]+1)%r.sms, rest, passes, true)
			var out strings.Builder
			fmt.Fprintf(&out, "%-6s %10s %8s  %s\n", "target", "alone ns", "null", "partners that slow it by more than 5%: SM (target's ratio to alone; partner's ratio to the fastest partner)")
			for _, tg := range targets {
				// Launch order: none, the partners forward, none; then
				// the same backward, and so on.
				order := []int{-1}
				for _, u := range partners {
					if u != tg {
						order = append(order, u)
					}
				}
				order = append(order, -1)
				for range warmLaunches {
					r.mapped(fn, a, b, tg, -1, rest, passes, false)
				}
				ns, uns := make(map[int][]float64), make(map[int][]float64)
				for round := range *mapSamples {
					if round > 0 {
						slices.Reverse(order)
					}
					for _, u := range order {
						x, y := r.mapped(fn, a, b, tg, u, rest, passes, false)
						ns[u], uns[u] = append(ns[u], x), append(uns[u], y)
						if log == nil {
							continue
						}
						err := log.Write(icacheprobe.Sample{
							Probe: "P1m", Arm: fmt.Sprintf("%s/t%02d", name, tg), Null: u < 0, Sample: len(ns[u]) - 1, NS: x,
							Unit: "device ns per pass on the target SM", SMs: r.sms, CodeBytes: total - skeleton,
							CubinSHA256: sha, Driver: r.driver, Toolkit: r.toolkit, SMID: &tg, Partner: &u,
							Note: fmt.Sprintf("warps=%d passes=%d stmts=%d+%d kernel_bytes=%d rest=%s partner_ns=%.1f", *warpsFlag, passes, na, nb, total, restName, y),
						})
						if err != nil {
							t.Fatal(err)
						}
					}
				}
				alone := median(ns[-1])
				// The fastest any partner ran B stands for B alone.
				fastB := 0.0
				for u, v := range uns {
					if m := median(v); u >= 0 && (fastB == 0 || m < fastB) {
						fastB = m
					}
				}
				fmt.Fprintf(&out, "%-6d %10.1f %8.4f ", tg, alone, (slices.Max(ns[-1])-slices.Min(ns[-1]))/alone)
				for _, u := range partners {
					if v, ok := ns[u]; ok && median(v) > 1.05*alone {
						fmt.Fprintf(&out, " %d (%.2f; %.2f)", u, median(v)/alone, median(uns[u])/fastB)
					}
				}
				out.WriteString("\n")
			}
			t.Logf("P1m %s, kernel %d code bytes, %d passes:\n%s", name, total, passes, out.String())
		}
	}
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	return timing.Median(slices.Sorted(slices.Values(v)))
}

// TestBlockPlacement records which SM each block of a launch runs on, for
// 1, 2 and 4 blocks per SM, ten launches each, and reports whether the
// assignment repeats.
func TestBlockPlacement(t *testing.T) {
	r := newRig(t)
	a := icacheprobe.NewBlock(601, 2000)
	compiled, _, _ := r.build(icacheprobe.PairSource(a, icacheprobe.NewBlock(602, 0)), icacheprobe.PairKernel)
	fn := r.function(compiled, icacheprobe.PairKernel)
	for _, per := range []int{1, 2, maxBlocksPerSM} {
		grid := per * r.sms
		var first []int
		same := 0
		for launch := range 10 {
			w := r.launch(fn, grid, 32**warpsFlag, uint32(seed), int32(icacheprobe.ModeA), int32(0), int32(200), int32(0), int32(0), int32(0))
			var sm []int
			for blk := range grid {
				sm = append(sm, int(w[icacheprobe.OutWords*blk+2])-1)
			}
			if launch == 0 {
				first = sm
			}
			if slices.Equal(sm, first) {
				same++
			}
		}
		count := make(map[int]int)
		for _, sm := range first {
			count[sm]++
		}
		lo, hi := grid, 0
		for _, n := range count {
			lo, hi = min(lo, n), max(hi, n)
		}
		t.Logf("%d blocks (%d per SM): %d of 10 launches placed blocks identically; %d SMs used, %d to %d blocks each; block -> SM on the first launch:\n%v", grid, per, same, len(count), lo, hi, first)
	}
}
