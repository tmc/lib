package policysearch

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/goodput"
)

// PoissonGoodput runs ladder l for c with l.Requests Poisson-arrival
// requests of the given lengths per run and at most limit in flight (0 for
// no cap). Run k at each rate draws its arrivals with seed k+1. The
// ladder's SLO must be the simulator's.
func (s *Simulator) PoissonGoodput(c Candidate, l goodput.Ladder, limit int, prompt, output pdsim.LengthDist) (goodput.Result, error) {
	if l.SLO != s.SLO {
		return goodput.Result{}, fmt.Errorf("poisson goodput: ladder slo %v differs from simulator slo %v", l.SLO, s.SLO)
	}
	return l.Search(func(rate float64, run int) (goodput.Outcome, error) {
		sc, err := s.Evaluate(c, poissonCell(rate, run, l.Requests, limit, prompt, output))
		return outcome(sc.Metrics), err
	})
}

// poissonCell is run number run at rate: n requests drawn with seed run+1,
// at most limit in flight.
func poissonCell(rate float64, run, n, limit int, prompt, output pdsim.LengthDist) Cell {
	return Cell{
		Name:     fmt.Sprintf("poisson/%greqs/cap%d/run%d", rate, limit, run),
		Requests: pdsim.GeneratePoisson(uint64(run+1), rate, n, prompt, output),
		Cap:      limit,
	}
}
