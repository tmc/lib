package corun_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/corun"
	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
)

var indexBuckets = [][2]int{{0, 1}, {1, 2}, {2, 10}, {10, 50}}

// excessTable returns, per step-index bucket, the share of together and
// of alone steps over the alone p99.
func excessTable(g corun.GPUReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "    index   together          alone\n")
	for _, k := range indexBuckets {
		var n, over [2]int
		for _, s := range g.Steps {
			if s.Index < k[0] || s.Index >= k[1] {
				continue
			}
			j := 0
			if s.Together {
				j = 1
			}
			n[j]++
			if s.Time > g.Alone.P99 {
				over[j]++
			}
		}
		fmt.Fprintf(&b, "    %2d-%-2d   %4d/%-4d %.3f  %4d/%-4d %.3f\n", k[0], k[1]-1,
			over[1], n[1], ratio(over[1], n[1]), over[0], n[0], ratio(over[0], n[0]))
	}
	return b.String()
}

func ratio(a, b int) float64 {
	if b == 0 {
		return math.NaN()
	}
	return float64(a) / float64(b)
}

// stepMeans returns, per metric, the mean over the samples that overlap
// [start, end), weighted by overlap; sm__cycles_elapsed.avg becomes
// GHz, and a .sum becomes a rate per µs.
func stepMeans(start, end int64, samples []cuptipmsampling.Sample, metrics []string) []float64 {
	sum := make([]float64, len(metrics))
	var w float64
	for _, s := range samples {
		lo, hi := max(start, int64(s.StartTimestamp)), min(end, int64(s.EndTimestamp))
		if hi <= lo || s.DurationNs == 0 {
			continue
		}
		f := float64(hi - lo)
		w += f
		for i, m := range metrics {
			v := s.Values[m]
			if m == "sm__cycles_elapsed.avg" || strings.HasSuffix(m, ".sum") {
				v /= float64(s.DurationNs) // per ns: GHz for cycles
				if strings.HasSuffix(m, ".sum") {
					v *= 1000 // per µs
				}
			}
			sum[i] += f * v
		}
	}
	for i := range sum {
		sum[i] /= w
	}
	return sum
}

func TestStepMeans(t *testing.T) {
	const cyc, hit, miss = "sm__cycles_elapsed.avg", "lts__t_sector_hit_rate.pct", "lts__t_sectors_srcunit_tex_lookup_miss.sum"
	metrics := []string{cyc, hit, miss}
	// Two 1000 ns samples: 2 GHz, 90% hits, 4 misses per ns; then 1 GHz,
	// 60%, 1 per ns.
	samples := []cuptipmsampling.Sample{
		{StartTimestamp: 1000, EndTimestamp: 2000, DurationNs: 1000, Values: map[string]float64{cyc: 2000, hit: 90, miss: 4000}},
		{StartTimestamp: 2000, EndTimestamp: 3000, DurationNs: 1000, Values: map[string]float64{cyc: 1000, hit: 60, miss: 1000}},
	}
	tests := []struct {
		start, end int64
		want       []float64
	}{
		{1000, 2000, []float64{2, 90, 4000}},
		{1500, 3000, []float64{(500*2 + 1000*1) / 1500.0, (500*90 + 1000*60) / 1500.0, (500*4000 + 1000*1000) / 1500.0}},
		{2500, 2600, []float64{1, 60, 1000}},
	}
	for _, tt := range tests {
		got := stepMeans(tt.start, tt.end, samples, metrics)
		for i := range got {
			if math.Abs(got[i]-tt.want[i]) > 1e-9*math.Abs(tt.want[i]) {
				t.Errorf("stepMeans(%d, %d) = %v, want %v", tt.start, tt.end, got, tt.want)
				break
			}
		}
	}
	if got := stepMeans(5000, 6000, samples, metrics); !math.IsNaN(got[0]) {
		t.Errorf("stepMeans outside every sample = %v, want NaN", got)
	}
}

func TestExcessTable(t *testing.T) {
	g := corun.GPUReport{Alone: corun.Stats{P99: 10}}
	for i := range 50 {
		g.Steps = append(g.Steps,
			corun.StepRecord{Index: i, Together: true, Time: map[bool]float64{true: 11, false: 9}[i == 0]},
			corun.StepRecord{Index: i, Time: 9})
	}
	got := excessTable(g)
	for _, want := range []string{" 0-0       1/1    1.000     0/1    0.000", "10-49      0/40   0.000     0/40   0.000"} {
		if !strings.Contains(got, want) {
			t.Errorf("excessTable missing %q:\n%s", want, got)
		}
	}
}
