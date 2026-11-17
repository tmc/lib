package timing_test

import (
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func ExampleLadder_Search() {
	slo := timing.SLO{TTFTP99: time.Second, ITLP99: 15 * time.Millisecond}
	l := timing.Ladder{Lo: 1, Hi: 20, Tol: 0.05, Runs: 2, Requests: 512, SLO: slo}
	// A server whose ITL p99 exceeds 15ms above 7.3 req/s.
	measure := func(rate float64, run int) (timing.GoodputOutcome, error) {
		o := timing.GoodputOutcome{Requests: l.Requests, TTFTP99: 400 * time.Millisecond, ITLP99: 12 * time.Millisecond}
		if rate > 7.3 {
			o.ITLP99 = 18 * time.Millisecond
		}
		return o, nil
	}
	res, err := l.Search(measure)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("goodput %.2f req/s at %v after %d rates\n", res.Goodput, res.SLO, len(res.Trials))
	// Output:
	// goodput 7.25 req/s at ttft_p99<=1000ms itl_p99<=15ms after 10 rates
}
