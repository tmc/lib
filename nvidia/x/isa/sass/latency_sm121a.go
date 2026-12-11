package sass

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A MeasuredLatencyRecord records one hardware latency and throughput
// measurement on NVIDIA GB10 (sm_121a).
type MeasuredLatencyRecord struct {
	Opcode          string
	Reader          string  // "" for general result latency, or specific consumer base opcode
	MedianCycles    float64 // dependent-chain (2N - N)/N median cycles
	MinCycles       float64
	MaxCycles       float64
	HotColdCycles   float64 // binary-patched hot minus cold NOP median cycles per instruction
	IssueCycles     float64 // independent-chain issue cycles per instruction
	SchedulerCycles uint8   // integer stall bound for VerifyHazardSafety and RecomputeSwap
	Label           string  // "MEASURED"
	Device          string
	Driver          string
	Toolkit         string
	GPULockLease    string
}

// sm121aMeasuredRecords holds the GB10 (sm_121a) measurements captured by
// TestSM121aLatencyProbeNative under gpu-lock.
var sm121aMeasuredRecords = []MeasuredLatencyRecord{
	{Opcode: "LOP3", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.83, IssueCycles: 2, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "IADD3", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.8, IssueCycles: 2.06, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "IADD", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.81, IssueCycles: 2, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "IMAD", Reader: "IMAD", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.92, IssueCycles: 2.01, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FADD", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4.05, HotColdCycles: 1.09, IssueCycles: 1.21, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "IMAD", Reader: "", MedianCycles: 4, MinCycles: 3.99, MaxCycles: 4.01, HotColdCycles: 1.88, IssueCycles: 2, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "MOV", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.84, IssueCycles: 2, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "SHF", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.7, IssueCycles: 2, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "PRMT", Reader: "", MedianCycles: 3.99, MinCycles: 3.98, MaxCycles: 4, HotColdCycles: 1.8, IssueCycles: 2.05, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "SEL", Reader: "", MedianCycles: 4.98, MinCycles: 4.92, MaxCycles: 5, HotColdCycles: 5.02, IssueCycles: 4.98, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "LEA", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.86, IssueCycles: 2, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FMUL", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4.01, HotColdCycles: 1.02, IssueCycles: 1.26, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FFMA", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4.02, HotColdCycles: 1.08, IssueCycles: 1.23, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "HFMA2", Reader: "", MedianCycles: 4, MinCycles: 3.99, MaxCycles: 4, HotColdCycles: 2.03, IssueCycles: 2, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "I2FP", Reader: "", MedianCycles: 6, MinCycles: 5.99, MaxCycles: 6, HotColdCycles: 5, IssueCycles: 6, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "I2F", Reader: "", MedianCycles: 19.14, MinCycles: 19.13, MaxCycles: 19.14, HotColdCycles: 19.14, IssueCycles: 19.14, SchedulerCycles: 19, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "F2I", Reader: "", MedianCycles: 18, MinCycles: 17.94, MaxCycles: 18, HotColdCycles: 18, IssueCycles: 18, SchedulerCycles: 18, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "MUFU", Reader: "", MedianCycles: 18, MinCycles: 17.99, MaxCycles: 18.01, HotColdCycles: 8, IssueCycles: 8, SchedulerCycles: 18, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "LDS", Reader: "", MedianCycles: 26.94, MinCycles: 26.93, MaxCycles: 26.94, HotColdCycles: 4.21, IssueCycles: 4.21, SchedulerCycles: 27, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "LDG", Reader: "", MedianCycles: 37.03, MinCycles: 37.03, MaxCycles: 37.03, HotColdCycles: 5.31, IssueCycles: 5.31, SchedulerCycles: 37, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "ISETP", Reader: "ISETP", MedianCycles: 4.99, MinCycles: 4.95, MaxCycles: 5, HotColdCycles: 4.94, IssueCycles: 4.99, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "ISETP", Reader: "SEL", MedianCycles: 5.02, MinCycles: 5.02, MaxCycles: 5.02, HotColdCycles: 5, IssueCycles: 5.02, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "ISETP", Reader: "", MedianCycles: 13.06, MinCycles: 13.05, MaxCycles: 13.06, HotColdCycles: 13, IssueCycles: 13.06, SchedulerCycles: 13, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "NOP", Reader: "", MedianCycles: 1.24, MinCycles: 1.12, MaxCycles: 1.24, HotColdCycles: 1.24, IssueCycles: 1.24, SchedulerCycles: 1, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "EXIT", Reader: "", MedianCycles: 5.76, MinCycles: 5.76, MaxCycles: 5.76, HotColdCycles: 5.76, IssueCycles: 5.76, SchedulerCycles: 6, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "ISETP", Reader: "BRA", MedianCycles: 13.24, MinCycles: 13.24, MaxCycles: 13.24, HotColdCycles: 13.24, IssueCycles: 13.24, SchedulerCycles: 13, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FSETP", Reader: "FSETP", MedianCycles: 5, MinCycles: 4.95, MaxCycles: 5.01, HotColdCycles: 4.92, IssueCycles: 5, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FSETP", Reader: "SEL", MedianCycles: 5.02, MinCycles: 5.02, MaxCycles: 5.07, HotColdCycles: 5, IssueCycles: 5.02, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FSETP", Reader: "", MedianCycles: 13.06, MinCycles: 13, MaxCycles: 13.07, HotColdCycles: 13, IssueCycles: 13.06, SchedulerCycles: 13, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "FSETP", Reader: "BRA", MedianCycles: 13.24, MinCycles: 13.24, MaxCycles: 13.24, HotColdCycles: 13.24, IssueCycles: 13.24, SchedulerCycles: 13, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "ULOP3", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 2.81, IssueCycles: 2.75, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "UIMAD", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 1.8, IssueCycles: 1.75, SchedulerCycles: 6, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3413365"},
	{Opcode: "UIADD3", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 2.81, IssueCycles: 2.75, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "UMOV", Reader: "", MedianCycles: 2, MinCycles: 2, MaxCycles: 2, HotColdCycles: 1, IssueCycles: 1.56, SchedulerCycles: 2, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "USEL", Reader: "", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 4, IssueCycles: 4, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "UISETP", Reader: "USEL", MedianCycles: 4, MinCycles: 4, MaxCycles: 4, HotColdCycles: 4, IssueCycles: 4, SchedulerCycles: 4, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "UISETP", Reader: "", MedianCycles: 11, MinCycles: 11, MaxCycles: 11, HotColdCycles: 11, IssueCycles: 11, SchedulerCycles: 11, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "BRA", Reader: "", MedianCycles: 12.76, MinCycles: 12.76, MaxCycles: 12.76, HotColdCycles: 12.76, IssueCycles: 12.76, SchedulerCycles: 13, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "UISETP", Reader: "BRA", MedianCycles: 9.24, MinCycles: 9.24, MaxCycles: 9.24, HotColdCycles: 9.24, IssueCycles: 9.24, SchedulerCycles: 9, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "S2R", Reader: "", MedianCycles: 27.94, MinCycles: 27.94, MaxCycles: 27.94, HotColdCycles: 27.94, IssueCycles: 27.94, SchedulerCycles: 28, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
	{Opcode: "CS2R", Reader: "", MedianCycles: 5.01, MinCycles: 5.01, MaxCycles: 5.03, HotColdCycles: 5, IssueCycles: 5.01, SchedulerCycles: 5, Label: "MEASURED", Device: "NVIDIA GB10 (sm_121a)", Driver: "580.173.02", Toolkit: "CUDA 13.4", GPULockLease: "pid=3409068"},
}

// MeasuredSM121aLatencyRecords returns a copy of the GB10 hardware latency
// measurements.
func MeasuredSM121aLatencyRecords() []MeasuredLatencyRecord {
	out := make([]MeasuredLatencyRecord, len(sm121aMeasuredRecords))
	copy(out, sm121aMeasuredRecords)
	return out
}

// SM121aLatencies returns the [Latencies] table populated from
// [MeasuredSM121aLatencyRecords].
func SM121aLatencies() Latencies {
	res := make(map[string]uint8)
	br := make(map[string]uint8)
	pair := make(map[[2]string]uint8)
	for _, r := range sm121aMeasuredRecords {
		sc := r.SchedulerCycles
		if sc == 0 {
			sc = uint8(math.Ceil(r.MedianCycles))
		}
		switch {
		case r.Reader == "":
			res[r.Opcode] = sc
		case r.Reader == "BRA":
			br[r.Opcode] = sc
		default:
			pair[[2]string{r.Opcode, r.Reader}] = sc
		}
	}
	// Predicate ALU-stage consumers (PLOP3, cross ISETP/FSETP) share the same
	// 5-cycle execution-stage predicate bypass measured on ISETP->ISETP/SEL and
	// FSETP->FSETP/SEL, whereas instruction guard predication (@P) uses Result (13).
	if v, ok := pair[[2]string{"ISETP", "ISETP"}]; ok {
		pair[[2]string{"ISETP", "FSETP"}] = v
		pair[[2]string{"ISETP", "PLOP3"}] = v
	}
	if v, ok := pair[[2]string{"FSETP", "FSETP"}]; ok {
		pair[[2]string{"FSETP", "ISETP"}] = v
		pair[[2]string{"FSETP", "PLOP3"}] = v
	}
	if v, ok := pair[[2]string{"UISETP", "USEL"}]; ok {
		pair[[2]string{"UISETP", "UISETP"}] = v
		pair[[2]string{"UISETP", "UPLOP3"}] = v
	}
	return Latencies{
		Result: res,
		Branch: br,
		Pair:   pair,
	}
}

// MeasuredLatencies returns the hardware-measured [Latencies] table for target
// sm. Only GB10 ("sm_121" / "sm_121a") has silicon measurements today; other
// known SM architectures wrap [cuda.ErrHardwarePending], and unknown target
// strings wrap [cuda.ErrUnsupported].
func MeasuredLatencies(sm string) (Latencies, error) {
	s := strings.ToLower(strings.TrimSpace(sm))
	if strings.HasPrefix(s, "sm") && !strings.HasPrefix(s, "sm_") {
		s = "sm_" + s[2:]
	}
	t, err := ParseTarget(s)
	if err != nil {
		return Latencies{}, fmt.Errorf("measured latencies for %q: %w", sm, cuda.ErrUnsupported)
	}
	if t.SM == 121 {
		return SM121aLatencies(), nil
	}
	switch t.SM {
	case 70, 75, 80, 86, 87, 89, 90, 100, 101, 103, 110, 120:
		return Latencies{}, fmt.Errorf("measured latencies for %s: %w", sm, cuda.ErrHardwarePending)
	default:
		return Latencies{}, fmt.Errorf("measured latencies for %s: %w", sm, cuda.ErrUnsupported)
	}
}

// RecomputeSwap returns the control codes that positions min(i,j) and max(i,j)
// of b (which must be adjacent) carry after exchanging places on arch.
//
// RecomputeSwap clears operand-reuse hints on the swapped pair, checks that any
// preceding instruction does not carry a reuse hint into position min(i,j), and
// verifies intra-block hazard safety against [SM121aLatencies]. Only [SM121a]
// has measured hardware latencies; any other arch returns an error wrapping
// [cuda.ErrUnsupported]. When the pair's original stall counts differ or
// swapping them creates an intra-block hazard, RecomputeSwap searches for a
// hazard- and boundary-safe stall assignment.
func RecomputeSwap(b BasicBlock, i, j int, arch Arch) (firstAfter, secondAfter ControlCode, err error) {
	if arch != SM121a {
		return ControlCode{}, ControlCode{}, fmt.Errorf("recompute swap on %q: %w (only %s has measured latencies)", arch, cuda.ErrUnsupported, SM121a)
	}
	if i < 0 || i >= len(b.Instructions) || j < 0 || j >= len(b.Instructions) {
		return ControlCode{}, ControlCode{}, errors.New("position out of range")
	}
	if j != i+1 {
		if i == j+1 {
			i, j = j, i
		} else {
			return ControlCode{}, ControlCode{}, fmt.Errorf("positions %d and %d are not adjacent", i, j)
		}
	}
	a, c := b.Instructions[i], b.Instructions[j]
	ca, err1 := DecodeControl(a.Encoding, arch)
	cc, err2 := DecodeControl(c.Encoding, arch)
	if err1 != nil || err2 != nil {
		return ControlCode{}, ControlCode{}, fmt.Errorf("decode controls for both instructions on %s: %w", arch, errors.Join(err1, err2))
	}
	if ca.WaitMask != 0 || cc.WaitMask != 0 {
		return ControlCode{}, ControlCode{}, errors.New("one instruction waits on a scoreboard barrier; moving it changes when the wait is observed")
	}

	orig, err := Bundles(b, arch)
	if err != nil {
		return ControlCode{}, ControlCode{}, err
	}
	if i > 0 && orig[i-1].Ctrl.Reuse != 0 {
		return ControlCode{}, ControlCode{}, fmt.Errorf("instruction %d carries an operand reuse hint for position %d", i-1, i)
	}
	lat := SM121aLatencies()
	if err := VerifyHazardSafety(orig, lat); err != nil {
		return ControlCode{}, ControlCode{}, fmt.Errorf("original block schedule: %w", err)
	}

	cand := make([]Bundle, len(orig))
	copy(cand, orig)
	cand[i], cand[j] = orig[j], orig[i]
	// Clear operand-reuse cache hints on the swapped pair since their
	// immediately following instructions changed.
	cand[i].Ctrl.Reuse = 0
	cand[j].Ctrl.Reuse = 0

	if ca.Stall == cc.Stall {
		if err := VerifyHazardSafety(cand, lat); err == nil {
			return cand[i].Ctrl, cand[j].Ctrl, nil
		}
	}

	// Fixed-latency instructions being swapped that define registers must have
	// measured latency entries in SM121aLatencies when recomputing stalls.
	for _, idx := range [2]int{i, j} {
		bd := &orig[idx]
		if !bd.variable() && len(bd.Defs) > 0 {
			if _, ok := lat.Result[BaseOpcode(bd.Inst.Opcode)]; !ok {
				return ControlCode{}, ControlCode{}, fmt.Errorf("opcode %s has no measured sm_121a latency entry", bd.Inst.Opcode)
			}
		}
	}

	minStall := func(bd *Bundle) uint8 {
		if BaseOpcode(bd.Inst.Opcode) == "NOP" {
			return 0
		}
		return 1
	}
	maxStall := func(bd *Bundle) uint8 {
		if BaseOpcode(bd.Inst.Opcode) == "NOP" {
			return 15
		}
		return 11
	}

	origSum := int(ca.Stall) + int(cc.Stall)
	lo0, hi0 := minStall(&cand[i]), maxStall(&cand[i])
	lo1, hi1 := minStall(&cand[j]), maxStall(&cand[j])

	var lastErr error
	// Search candidate stall pairs starting at total stall >= origSum (so
	// downstream instructions never move closer to earlier producers), ordered
	// by smallest total stall then smallest first stall.
	for sum := max(int(lo0)+int(lo1), origSum); sum <= int(hi0)+int(hi1); sum++ {
		for s0 := int(lo0); s0 <= int(hi0); s0++ {
			s1 := sum - s0
			if s1 < int(lo1) || s1 > int(hi1) {
				continue
			}
			cand[i].Ctrl.Stall = uint8(s0)
			cand[j].Ctrl.Stall = uint8(s1)
			if err := VerifyHazardSafety(cand, lat); err != nil {
				lastErr = err
				continue
			}
			if err := swapBoundarySafe(orig, cand, lat); err != nil {
				lastErr = err
				continue
			}
			return cand[i].Ctrl, cand[j].Ctrl, nil
		}
	}
	if lastErr != nil {
		return ControlCode{}, ControlCode{}, lastErr
	}
	return ControlCode{}, ControlCode{}, fmt.Errorf("no hazard-safe sm_121a stall assignment for swapping %s (stall=%d) and %s (stall=%d)", a.Opcode, ca.Stall, c.Opcode, cc.Stall)
}

// swapBoundarySafe checks block-boundary dependencies across an instruction
// swap, tracking live-in first-read cycle and live-out last-def distance by
// register rather than by instruction index.
func swapBoundarySafe(orig, cand []Bundle, lat Latencies) error {
	io, ic := issueTimes(orig), issueTimes(cand)
	maxLat := lat.maxLatency()

	origLiveInRead := firstLiveInReads(orig, io)
	candLiveInRead := firstLiveInReads(cand, ic)
	for r, origT := range origLiveInRead {
		candT, ok := candLiveInRead[r]
		if !ok {
			continue
		}
		if need := min(origT, maxLat); candT < need {
			return &HazardError{
				Kind:   RAW,
				From:   -1,
				To:     0,
				Reg:    r,
				Reason: fmt.Sprintf("live-in read of %v moved to cycle %d after block entry, was %d", r, candT, origT),
			}
		}
	}

	// If the block terminates unconditionally in EXIT or KILL, no register is
	// live out of the block.
	if n := len(cand); n > 0 {
		last := cand[n-1].Inst
		base := BaseOpcode(last.Opcode)
		if alw, _ := guard(last.Predicate); alw && (base == "EXIT" || base == "KILL") {
			return nil
		}
	}

	origEnd, candEnd := io[len(orig)], ic[len(cand)]
	origLastDef := lastFixedDefs(orig)
	for p := range cand {
		if cand[p].variable() {
			continue
		}
		for _, r := range cand[p].Defs {
			if redefined(cand, p, r) {
				continue
			}
			origP, ok := origLastDef[r]
			if !ok {
				continue
			}
			n, ok := lat.latency(cand[p].Inst.Opcode, "", true)
			if !ok {
				n = uint8(maxLat)
			}
			origDist := origEnd - io[origP]
			candDist := candEnd - ic[p]
			if need := min(origDist, int(n)); candDist < need {
				return &HazardError{
					Kind:   RAW,
					From:   p,
					To:     len(cand),
					Reg:    r,
					Reason: fmt.Sprintf("live-out result %v is %d cycles before block exit, was %d", r, candDist, origDist),
				}
			}
		}
	}
	return nil
}

func firstLiveInReads(block []Bundle, issue []int) map[Register]int {
	out := make(map[Register]int)
	defined := make(map[Register]bool)
	for idx := range block {
		for _, r := range block[idx].Uses {
			if defined[r] {
				continue
			}
			if _, seen := out[r]; !seen {
				out[r] = issue[idx]
			}
		}
		if alw, _ := guard(block[idx].Inst.Predicate); alw {
			for _, r := range block[idx].Defs {
				defined[r] = true
			}
		}
	}
	return out
}

func lastFixedDefs(block []Bundle) map[Register]int {
	out := make(map[Register]int)
	for idx := range block {
		for _, r := range block[idx].Defs {
			out[r] = idx
		}
	}
	return out
}
