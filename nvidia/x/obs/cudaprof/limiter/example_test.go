package limiter_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

func Example() {
	// A GB10 kernel reading 96 MB in 0.5 ms: 192 GB/s of the 239.6 GB/s
	// measured for device-resident memory.
	in := limiter.Input{
		Kernel:    "decode_matvec",
		Device:    "NVIDIA GB10",
		Arch:      "sm_121",
		Residency: "device",
		Metrics: map[string]float64{
			"gpu__time_duration.sum":                              500e3,
			"lts__t_sectors_srcunit_tex_lookup_miss.sum":          3e6,
			"lts__t_sectors.avg.pct_of_peak_sustained_elapsed":    41,
			"smsp__issue_active.avg.pct_of_peak_sustained_active": 18,
			"sm__warps_active.avg.pct_of_peak_sustained_active":   71,
		},
		Stalls: map[string]uint64{"long_scoreboard": 700, "selected": 120, "lg_throttle": 90},
	}
	v, err := limiter.Diagnose(in)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(v.Limiter, v.Confidence)
	fmt.Println(v.Actions[0].ID)
	// Output:
	// memory-bandwidth 0.922
	// more-bytes-in-flight
}

func ExampleCompare() {
	verdict := func(ns float64, dram float64) *limiter.Verdict {
		v, _ := limiter.Diagnose(limiter.Input{
			Kernel: "k", Device: "NVIDIA GB10", Residency: "device",
			Metrics: map[string]float64{
				"gpu__time_duration.sum":                     ns,
				"lts__t_sectors_srcunit_tex_lookup_miss.sum": dram * 239.6 * ns / 32,
			},
		})
		return v
	}
	base := []*limiter.Verdict{verdict(1000e3, 0.90), verdict(1010e3, 0.89)}
	cand := []*limiter.Verdict{verdict(520e3, 0.88), verdict(515e3, 0.90)}
	c, _ := limiter.Compare(base, cand)
	fmt.Println(c.Base, "->", c.Candidate, "speedup", c.Speedup, "moved", c.Duration.Moved)
	// Output: memory-bandwidth -> memory-bandwidth speedup 1.942 moved true
}
