package servestrategy

import (
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/stats"
)

// runAllOps runs m as m.Run(t, iters) does and then fails t if some op
// was never applied, so that a machine which silently stops exercising an
// op fails instead of passing on the ops that remain.
func runAllOps[S any](t *testing.T, m fuzztape.Machine[S], iters int) {
	t.Helper()
	ops, rep := stats.Wrap(m.Ops)
	m.Ops = ops
	m.Run(t, iters)
	rep.Log(t)
	if t.Failed() {
		return
	}
	if missing := rep.Missing(); len(missing) > 0 {
		t.Errorf("ops never applied in %d runs: %v (applied/rejected: %s)", iters, missing, rep)
	}
}
