package tcgen05

import (
	"context"
	"errors"
	"fmt"
	"testing"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// TestHostEmuHazards runs the host-emulation skeleton of each synthesized
// schedule under the race checker. Its stages are handed on by mbarriers,
// with a named barrier per role ordering the role's threads before one of
// them arrives, so the checker must find no race in a correct schedule
// and a race in each broken protocol.
func TestHostEmuHazards(t *testing.T) {
	if _, err := nnhostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	if testing.Short() {
		t.Skip("host emulation compiles C++")
	}
	type run struct {
		name     string
		s        Schedule
		p        protocol
		wantRace bool
	}
	var runs []run
	for name, s := range schedules(t) {
		runs = append(runs, run{name, s, protocol{}, false})
	}
	early := schedules(t)["early"]
	runs = append(runs,
		run{"early parity k&1", early, protocol{parityByIter: true}, true},
		run{"early no empty wait", early, protocol{skipEmptyWait: true}, true},
	)
	for _, r := range runs {
		t.Run(r.name, func(t *testing.T) {
			t.Parallel()
			const tiles = 16
			src, err := r.s.emitEmu("ws", tiles, r.p)
			if err != nil {
				t.Fatal(err)
			}
			n := tiles * HostEmuElems
			rep, err := nnhostemu.CheckHazards(context.Background(), src, nnhostemu.Launch{
				Kernel: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), %d, ws, in, out)",
					32*r.s.TotalWarps, r.s.PipelineStagesD*HostEmuElems*4),
			}, nnhostemu.ZeroBufferArg("in", "float", 4*n), nnhostemu.ZeroBufferArg("out", "float", 4*n))
			if errors.Is(err, nnhostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			// A broken protocol may also fail the run; the races found
			// before the failure are still reported.
			if err != nil && (rep == nil || !r.wantRace) {
				t.Fatalf("CheckHazards: %v", err)
			}
			if got := rep.Has(nnhostemu.HazardSharedRace); got != r.wantRace {
				t.Fatalf("race reported %v, want %v (hazards: %+v)", got, r.wantRace, rep.Hazards)
			}
			if r.wantRace {
				for _, h := range rep.Hazards {
					t.Logf("race: %s", h.Detail)
				}
			}
			if !r.wantRace {
				if len(rep.Hazards) != 0 {
					t.Fatalf("unexpected hazards: %+v", rep.Hazards)
				}
				c := rep.Coverage
				t.Logf("tracked: %d shared bytes read, %d written, %d by copies; syncs %v",
					c.SharedReadBytes, c.SharedWriteBytes, c.CopyWriteBytes, c.Syncs)
				if c.SharedReadBytes == 0 || c.CopyWriteBytes == 0 || c.Syncs["mbarrier.wait"] == 0 {
					t.Fatalf("checker tracked too little to be evidence: %+v", c)
				}
			}
		})
	}
}
