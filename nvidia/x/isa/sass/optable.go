package sass

import (
	"fmt"
	"sort"
	"strings"

	cudaerrors "github.com/tmc/lib/nvidia/x/cuda"
)

// OpTableClaim holds descriptor-table scheduling claims for one base opcode,
// supplied by the caller (for example from an external descriptor parser).
// This package embeds no vendor descriptor text.
type OpTableClaim struct {
	Opcode         string
	Pipe           string // e.g. "fma_pipe", "lsu_pipe", "alu_pipe"
	ScoreboardType string // e.g. "fixed", "variable-barrier"
	MinWaitNeeded  int    // claimed minimum wait cycles (0 if variable/unknown)
}

// OpTableComparison compares a descriptor-table claim for one opcode against
// what cudasass observed in its calibrated sm_121a tables and a disassembled
// function. Silicon measurements are not performed on the host.
type OpTableComparison struct {
	Opcode               string
	Pipe                 string
	ScoreboardType       string
	TableMinWait         int
	ObservedPtxasLatency int // from ObservedLatencies(); 0 if absent
	HasObservedLatency   bool
	ObservedMinStall     int // min stall field seen in fn (-1 if unseen)
	ObservedMaxStall     int // max stall field seen in fn (-1 if unseen)
	ObservedBarriers     int // count of instructions arming wr/rd barrier in fn
	SiliconStatus        string
	SiliconErr           error
	Mismatch             string
}

func (c OpTableComparison) String() string {
	obsLat := "n/a"
	if c.HasObservedLatency {
		obsLat = fmt.Sprintf("%d", c.ObservedPtxasLatency)
	}
	stall := "unseen"
	if c.ObservedMinStall >= 0 {
		stall = fmt.Sprintf("%d..%d (barriers=%d)", c.ObservedMinStall, c.ObservedMaxStall, c.ObservedBarriers)
	}
	line := fmt.Sprintf("%-8s pipe=%-10s sb=%-16s table_min_wait=%-2d ptxas_obs=%-3s sass_obs=%-20s silicon=%s",
		c.Opcode, c.Pipe, c.ScoreboardType, c.TableMinWait, obsLat, stall, c.SiliconStatus)
	if c.Mismatch != "" {
		line += " [MISMATCH: " + c.Mismatch + "]"
	}
	return line
}

// CompareOpTables dumps descriptor-table claims alongside cudasass's observed
// ptxas latencies and control-field observations from fn (when non-nil).
//
// This is the host-only half of table-vs-silicon comparison: SiliconStatus is
// always "unmeasured (host-only)" and SiliconErr wraps
// [cudaerrors.ErrHardwarePending].
func CompareOpTables(fn *Function, arch Arch, claims []OpTableClaim) ([]OpTableComparison, error) {
	type obsStats struct {
		minStall int
		maxStall int
		barriers int
		seen     bool
	}
	seen := make(map[string]*obsStats)
	if fn != nil {
		for _, inst := range fn.Instructions {
			base := BaseOpcode(inst.Opcode)
			st := seen[base]
			if st == nil {
				st = &obsStats{minStall: -1, maxStall: -1}
				seen[base] = st
			}
			if !inst.Encoding.Present() {
				continue
			}
			ctrl, err := DecodeControl(inst.Encoding, arch)
			if err != nil {
				return nil, fmt.Errorf("cudasass: instruction %#x: %w", inst.Address, err)
			}
			st.seen = true
			s := int(ctrl.Stall)
			if st.minStall < 0 || s < st.minStall {
				st.minStall = s
			}
			if s > st.maxStall {
				st.maxStall = s
			}
			if ctrl.WriteBarrier != NoBarrier || ctrl.ReadBarrier != NoBarrier {
				st.barriers++
			}
		}
	}

	lat := ObservedLatencies()
	out := make([]OpTableComparison, 0, len(claims))
	for _, cl := range claims {
		base := BaseOpcode(cl.Opcode)
		comp := OpTableComparison{
			Opcode:           base,
			Pipe:             cl.Pipe,
			ScoreboardType:   cl.ScoreboardType,
			TableMinWait:     cl.MinWaitNeeded,
			ObservedMinStall: -1,
			ObservedMaxStall: -1,
			SiliconStatus:    "unmeasured (host-only)",
			SiliconErr:       fmt.Errorf("silicon latency for %s on %s: %w", base, arch, cudaerrors.ErrHardwarePending),
		}
		if v, ok := lat.Result[base]; ok {
			comp.ObservedPtxasLatency = int(v)
			comp.HasObservedLatency = true
		}
		if st := seen[base]; st != nil && st.seen {
			comp.ObservedMinStall = st.minStall
			comp.ObservedMaxStall = st.maxStall
			comp.ObservedBarriers = st.barriers
		}

		// Flag structural disagreements between table claims and cudasass observations.
		var diffs []string
		if comp.HasObservedLatency && cl.MinWaitNeeded > 0 && cl.MinWaitNeeded != comp.ObservedPtxasLatency {
			diffs = append(diffs, fmt.Sprintf("table MIN_WAIT_NEEDED=%d != ptxas observed=%d",
				cl.MinWaitNeeded, comp.ObservedPtxasLatency))
		}
		if strings.HasPrefix(cl.ScoreboardType, "fixed") && comp.ObservedBarriers > 0 {
			diffs = append(diffs, fmt.Sprintf("table claims fixed scoreboard but listing armed %d barrier(s)",
				comp.ObservedBarriers))
		}
		comp.Mismatch = strings.Join(diffs, "; ")
		out = append(out, comp)
	}

	sort.Slice(out, func(i, j int) bool { return out[i].Opcode < out[j].Opcode })
	return out, nil
}
