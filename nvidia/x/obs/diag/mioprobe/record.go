package mioprobe

import (
	"fmt"
)

// A Warp is what one warp's lane 0 wrote.
type Warp struct {
	T0, T1 uint64 // %clock64 before and after the timed loop
	T2     uint64 // %clock64 after the tail loop
	G0, G1 uint64 // %globaltimer before and after the timed loop
	G2     uint64 // %globaltimer after the tail loop
	Acc    uint64 // the loop's accumulator
	Last   uint64 // the tail loop's last value, zero-extended
}

// Ticks returns the SM clock ticks the warp's timed loop took.
func (w Warp) Ticks() uint64 { return w.T1 - w.T0 }

// Decode splits a launch's output into one Warp per warp.
func Decode(words []uint64, warps int) ([]Warp, error) {
	if len(words) < warps*Words {
		return nil, fmt.Errorf("decode: %d words for %d warps, want %d", len(words), warps, warps*Words)
	}
	ws := make([]Warp, warps)
	for i := range ws {
		r := words[i*Words:]
		ws[i] = Warp{
			T0: r[WordT0], T1: r[WordT1], T2: r[WordT2],
			G0: r[WordG0], G1: r[WordG1], G2: r[WordG2],
			Acc: r[WordAcc], Last: r[WordLast],
		}
	}
	return ws, nil
}

// CheckValue reports an error unless w's last loop value could have come
// from the register a reads: a %clock value inside the warp's %clock64
// window of the tail loop, which produced it, a %globaltimer value inside
// the tail loop's %globaltimer window, or an SM index below sms. Arms that
// read no special register always pass.
//
// It is the gate that a patch took effect: an S2R whose selector change
// the device ignored reads the SM index, which falls in neither window.
// It checks the tail loop's reads only; the timed loop's are the same
// instructions, which [Census] and the patch's decode check establish.
func (a Arm) CheckValue(w Warp, sms int) error {
	v := uint32(w.Last)
	switch a.Reg {
	case "SR_CLOCKLO":
		if v-uint32(w.T1) > uint32(w.T2-w.T1) {
			return fmt.Errorf("arm %s: last value %#x outside tail clock window [%#x, %#x]", a.Name, v, uint32(w.T1), uint32(w.T2))
		}
	case "SR_GLOBALTIMERLO":
		if v-uint32(w.G1) > uint32(w.G2-w.G1) {
			return fmt.Errorf("arm %s: last value %#x outside tail globaltimer window [%#x, %#x]", a.Name, v, uint32(w.G1), uint32(w.G2))
		}
	case "SR_VIRTUALSMID":
		if int(v) >= sms {
			return fmt.Errorf("arm %s: last value %d is not an SM index below %d", a.Name, v, sms)
		}
	}
	return nil
}

// Covered reports whether every other warp was running for all of warp
// 0's timed loop: it started its timed loop no later than a twentieth of
// warp 0's timed loop after warp 0 did, and ended its tail loop no earlier
// than warp 0 ended its timed loop. All warps share one SM's clock.
func Covered(ws []Warp) bool {
	if len(ws) == 0 {
		return false
	}
	w0 := ws[0]
	slack := w0.Ticks() / 20
	for _, w := range ws[1:] {
		if int64(w.T0-w0.T0) > int64(slack) || int64(w.T2-w0.T1) < 0 {
			return false
		}
	}
	return true
}

// A Sample is one launch, as the device test writes it.
type Sample struct {
	Proc    int     `json:"proc"`  // index of the process that ran it
	Arm     string  `json:"arm"`   //
	K       int     `json:"k"`     // instructions under test per iteration
	Warps   int     `json:"warps"` // warps in the CTA
	Rep     int     `json:"rep"`   // repetition within the process
	N0      int     `json:"n0"`    // timed loop iterations
	N1      int     `json:"n1"`    // tail loop iterations
	Ticks   uint64  `json:"ticks"` // warp 0's loop in SM clock ticks
	NS      uint64  `json:"ns"`    // warp 0's loop in %globaltimer ns
	MHz     float64 `json:"mhz"`   // Ticks/NS, the SM clock during the loop
	Covered bool    `json:"covered"`
	Value   string  `json:"value,omitempty"` // CheckValue's error for any warp, or ""
	Last    uint64  `json:"last"`            // warp 0's last value
}

// Valid reports whether s counts: its value check passed and the other
// warps covered warp 0's loop.
func (s Sample) Valid() bool { return s.Value == "" && s.Covered }
