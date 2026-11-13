package advise

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// idleRules are the rules whose findings measure time the device spent
// without this capture's work. A neighbour process time-slicing the device
// without MPS produces exactly that, so each can fire on a neighbour.
var idleRules = map[string]bool{
	"capture-idle":   true,
	"host-dispatch":  true,
	"idle-base":      true,
	"iteration-idle": true,
}

// AddCotenants records c on r and notes, on each idle finding, the foreign
// compute processes whose sampled residency overlaps the capture window.
// Without MPS such a process time-slices with the target, which records the
// slices as idle, so these findings cannot tell a neighbour from host idle.
//
// The note does not change a finding's severity or rank: residency is
// sampled and does not say how much of the idle was the neighbour's. The
// overlap is tested against the whole capture window, which holds every idle
// interval the findings count, because the device timeline is not on the
// observer's clock. A state other than present adds no note: unknown is not
// evidence of a neighbour, and the report's Cotenants says it was unknown.
func (r *Report) AddCotenants(c cudaprof.Cotenants) {
	r.Cotenants = &c
	if c.State != cudaprof.CotenantsPresent {
		return
	}
	over := c.Overlapping(c.Window.Start, c.Window.End)
	if len(over) == 0 {
		return
	}
	note, rec := cotenantNote(c, over)
	for i := range r.Items {
		item := &r.Items[i]
		if !idleRules[item.Rule] {
			continue
		}
		item.Finding += note
		item.ActionableRecommendation = rec + item.ActionableRecommendation
	}
}

// cotenantNote returns the sentence an idle finding gains, and the
// recommendation it is prefixed with.
func cotenantNote(c cudaprof.Cotenants, over []cudaprof.Cotenant) (string, string) {
	var procs []string
	for _, p := range over {
		s := fmt.Sprintf("pid %d", p.Process.PID)
		if p.Executable != "" {
			s += " (" + p.Executable + ")"
		}
		s += fmt.Sprintf(" on %s, sampled resident from %.3f ms to %.3f ms of the capture window", p.GPU, float64(p.First-c.Window.Start)/1e6, float64(p.Last-c.Window.Start)/1e6)
		procs = append(procs, s)
	}
	note := fmt.Sprintf(" Another compute process was resident on this GPU during the capture: %s. Without MPS its time slices are recorded here as idle, so this capture cannot tell that process's share of the idle from this one's.", strings.Join(procs, "; "))
	rec := "Re-capture with the GPU to this process alone before acting on this idle: part of it may belong to the co-tenant named in the finding. "
	return note, rec
}
