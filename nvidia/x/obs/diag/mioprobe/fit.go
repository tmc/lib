package mioprobe

import (
	"fmt"
	"math"
	"slices"
)

// An Interval is a mean over independent processes with its 95%
// confidence interval from Student's t.
type Interval struct {
	Mean, Lo, Hi float64
	N            int       // processes
	Values       []float64 // one per process
}

func (iv Interval) String() string {
	return fmt.Sprintf("%.3f [%.3f, %.3f] n=%d", iv.Mean, iv.Lo, iv.Hi, iv.N)
}

// A Spread is the median, minimum and maximum of per-process values.
type Spread struct {
	Median, Min, Max float64
	N                int
}

// An ArmFit is one arm's cost per instruction against warp count.
type ArmFit struct {
	Arm     string
	Samples int // launches read
	Valid   int // launches that counted

	// PerOp is the SM clock ticks one instruction under test added to
	// warp 0's loop, by warp count, over processes.
	PerOp map[int]Spread

	// Slope is the least-squares slope of PerOp against warp count, in
	// ticks per instruction per warp, fitted in each process.
	Slope Interval

	// SlopeHigh is (PerOp(wmax) - PerOp(wmax/2)) / (wmax/2) in each
	// process: the slope over the top half of the sweep.
	SlopeHigh Interval

	MHz Spread // SM clock during the valid launches
}

type cell struct {
	proc, warps, k int
}

// Fit reduces samples to one ArmFit per arm, in the order arms first
// appear. Only valid samples count. The cost per instruction in a process
// at a warp count is the difference of the medians of warp 0's loop at the
// largest and smallest K, over the extra instructions warp 0 ran.
func Fit(samples []Sample) ([]ArmFit, error) {
	var order []string
	byArm := map[string][]Sample{}
	for _, s := range samples {
		if _, ok := byArm[s.Arm]; !ok {
			order = append(order, s.Arm)
		}
		byArm[s.Arm] = append(byArm[s.Arm], s)
	}
	var fits []ArmFit
	for _, arm := range order {
		f, err := fitArm(arm, byArm[arm])
		if err != nil {
			return nil, err
		}
		fits = append(fits, f)
	}
	return fits, nil
}

func fitArm(arm string, ss []Sample) (ArmFit, error) {
	f := ArmFit{Arm: arm, Samples: len(ss), PerOp: map[int]Spread{}}
	ticks := map[cell][]float64{}
	n0 := map[cell]int{}
	var mhz []float64
	kLo, kHi := math.MaxInt, 0
	for _, s := range ss {
		if !s.Valid() {
			continue
		}
		f.Valid++
		c := cell{s.Proc, s.Warps, s.K}
		if n, ok := n0[c]; ok && n != s.N0 {
			return f, fmt.Errorf("arm %s: process %d warps %d k %d has n0 %d and %d", arm, s.Proc, s.Warps, s.K, n, s.N0)
		}
		n0[c] = s.N0
		ticks[c] = append(ticks[c], float64(s.Ticks))
		mhz = append(mhz, s.MHz)
		kLo, kHi = min(kLo, s.K), max(kHi, s.K)
	}
	if kLo >= kHi {
		return f, fmt.Errorf("arm %s: need valid samples at two values of k", arm)
	}
	f.MHz = spread(mhz)

	perOp := map[int]map[int]float64{} // proc -> warps -> ticks per op
	byWarps := map[int][]float64{}
	for c := range ticks {
		if c.k != kHi {
			continue
		}
		lo := cell{c.proc, c.warps, kLo}
		if len(ticks[lo]) == 0 || n0[lo] != n0[c] {
			continue
		}
		v := (median(ticks[c]) - median(ticks[lo])) / float64((kHi-kLo)*n0[c])
		if perOp[c.proc] == nil {
			perOp[c.proc] = map[int]float64{}
		}
		perOp[c.proc][c.warps] = v
		byWarps[c.warps] = append(byWarps[c.warps], v)
	}
	for w, vs := range byWarps {
		f.PerOp[w] = spread(vs)
	}
	var slopes, highs []float64
	for _, proc := range sortedKeys(perOp) {
		pts := perOp[proc]
		ws := sortedKeys(pts)
		if len(ws) < 2 {
			continue
		}
		var xs, ys []float64
		for _, w := range ws {
			xs, ys = append(xs, float64(w)), append(ys, pts[w])
		}
		slopes = append(slopes, olsSlope(xs, ys))
		top := ws[len(ws)-1]
		if v, ok := pts[top/2]; ok && top >= 2 {
			highs = append(highs, (pts[top]-v)/float64(top-top/2))
		}
	}
	f.Slope = interval(slopes)
	f.SlopeHigh = interval(highs)
	return f, nil
}

func sortedKeys[V any](m map[int]V) []int {
	ks := make([]int, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

func median(xs []float64) float64 {
	s := slices.Clone(xs)
	slices.Sort(s)
	n := len(s)
	if n == 0 {
		return math.NaN()
	}
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func spread(xs []float64) Spread {
	if len(xs) == 0 {
		return Spread{Median: math.NaN(), Min: math.NaN(), Max: math.NaN()}
	}
	return Spread{Median: median(xs), Min: slices.Min(xs), Max: slices.Max(xs), N: len(xs)}
}

// olsSlope returns the least-squares slope of ys against xs.
func olsSlope(xs, ys []float64) float64 {
	var mx, my float64
	for i := range xs {
		mx += xs[i]
		my += ys[i]
	}
	mx /= float64(len(xs))
	my /= float64(len(ys))
	var sxy, sxx float64
	for i := range xs {
		sxy += (xs[i] - mx) * (ys[i] - my)
		sxx += (xs[i] - mx) * (xs[i] - mx)
	}
	return sxy / sxx
}

// t975 is Student's t 0.975 quantile by degrees of freedom.
var t975 = []float64{math.NaN(), 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
	2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086}

func interval(xs []float64) Interval {
	iv := Interval{N: len(xs), Values: xs}
	if len(xs) == 0 {
		iv.Mean, iv.Lo, iv.Hi = math.NaN(), math.NaN(), math.NaN()
		return iv
	}
	for _, x := range xs {
		iv.Mean += x
	}
	iv.Mean /= float64(len(xs))
	if len(xs) < 2 {
		iv.Lo, iv.Hi = math.NaN(), math.NaN()
		return iv
	}
	var ss float64
	for _, x := range xs {
		ss += (x - iv.Mean) * (x - iv.Mean)
	}
	sd := math.Sqrt(ss / float64(len(xs)-1))
	t := 1.96
	if df := len(xs) - 1; df < len(t975) {
		t = t975[df]
	}
	h := t * sd / math.Sqrt(float64(len(xs)))
	iv.Lo, iv.Hi = iv.Mean-h, iv.Mean+h
	return iv
}
