package mioprobe

import (
	"math"
	"testing"
)

func TestCheckValue(t *testing.T) {
	w := Warp{T0: 0x1_0000_1000, T1: 0x1_0000_9000, G0: 5_000_000, G1: 5_004_000}
	wrap := Warp{T0: 0xffff_f000, T1: 0x1_0000_1000}
	tests := []struct {
		name string
		arm  string
		w    Warp
		last uint64
		ok   bool
	}{
		{"clock inside", "s2r.clock", w, 0x5000, true},
		{"clock at start", "s2r.clock", w, 0x1000, true},
		{"clock at end", "s2r.clock", w, 0x9000, true},
		{"clock after", "s2r.clock", w, 0x9001, false},
		{"clock wraps", "cs2r.clock", wrap, 0x10, true},
		// An ignored patch reads the SM index: the gate must fire.
		{"clock arm reads smid", "s2r.clock", w, 3, false},
		{"globaltimer inside", "s2ur.gt", w, 5_002_000, true},
		{"globaltimer arm reads smid", "s2ur.gt", w, 3, false},
		{"smid", "s2r.smid", w, 47, true},
		{"smid too large", "s2r.smid", w, 48, false},
		{"smid arm reads clock", "s2r.smid", w, 0x5000, false},
		{"no register", "fadd", w, 12345, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ww := tt.w
			ww.Last = tt.last
			err := mustArm(t, tt.arm).CheckValue(ww, 48)
			if (err == nil) != tt.ok {
				t.Errorf("CheckValue = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestCovered(t *testing.T) {
	w0 := Warp{T0: 1000, T1: 3000, T2: 5000}
	tests := []struct {
		name string
		ws   []Warp
		want bool
	}{
		{"alone", []Warp{w0}, true},
		{"covering", []Warp{w0, {T0: 1050, T1: 3100, T2: 5100}}, true},
		{"started earlier", []Warp{w0, {T0: 900, T1: 2900, T2: 4900}}, true},
		{"started late", []Warp{w0, {T0: 1101, T1: 3100, T2: 5100}}, false},
		{"ended early", []Warp{w0, {T0: 1000, T1: 2000, T2: 2999}}, false},
		{"empty", nil, false},
	}
	for _, tt := range tests {
		if got := Covered(tt.ws); got != tt.want {
			t.Errorf("%s: Covered = %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestDecode(t *testing.T) {
	words := make([]uint64, 2*Words)
	for i := range words {
		words[i] = uint64(i)
	}
	ws, err := Decode(words, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := Warp{T0: 7, T1: 8, T2: 9, G0: 10, G1: 11, Acc: 12, Last: 13}
	if ws[1] != want {
		t.Errorf("warp 1 = %+v, want %+v", ws[1], want)
	}
	if _, err := Decode(words, 3); err == nil {
		t.Errorf("Decode of too few words succeeded")
	}
}

// samples returns launches of an arm whose cost per instruction is
// base+slope*warps ticks, with the given loop overhead, in procs processes.
func samples(arm string, base, slope float64, procs int) []Sample {
	var ss []Sample
	const n0 = 1000
	for p := range procs {
		for _, w := range []int{1, 2, 4, 8, 16, 32} {
			for _, k := range []int{4, 8} {
				for rep := range 3 {
					perOp := base + slope*float64(w) + 0.01*float64(p) // processes differ slightly
					ticks := 500 + n0*(float64(k)*perOp+3) + float64(rep)
					ss = append(ss, Sample{Proc: p, Arm: arm, K: k, Warps: w, Rep: rep, N0: n0, N1: n0, Ticks: uint64(ticks), Covered: true, MHz: 2400})
				}
			}
		}
	}
	return ss
}

func TestFit(t *testing.T) {
	ss := append(samples("s2r", 4, 1.9, 5), samples("fadd", 1, 0.25, 5)...)
	// Invalid launches must not count, however wrong they are.
	ss = append(ss, Sample{Proc: 0, Arm: "s2r", K: 8, Warps: 32, N0: 1000, Ticks: 1 << 40, Covered: false})
	ss = append(ss, Sample{Proc: 0, Arm: "s2r", K: 8, Warps: 32, N0: 1000, Ticks: 1 << 40, Covered: true, Value: "bad"})
	fits, err := Fit(ss)
	if err != nil {
		t.Fatal(err)
	}
	if len(fits) != 2 || fits[0].Arm != "s2r" || fits[1].Arm != "fadd" {
		t.Fatalf("fits = %+v", fits)
	}
	for _, tt := range []struct {
		f     ArmFit
		slope float64
	}{{fits[0], 1.9}, {fits[1], 0.25}} {
		if math.Abs(tt.f.Slope.Mean-tt.slope) > 0.01 || tt.f.Slope.N != 5 {
			t.Errorf("%s: slope %v, want %.2f over 5 processes", tt.f.Arm, tt.f.Slope, tt.slope)
		}
		if !(tt.f.Slope.Lo-0.01 <= tt.slope && tt.slope <= tt.f.Slope.Hi+0.01) {
			t.Errorf("%s: interval %v excludes %.2f", tt.f.Arm, tt.f.Slope, tt.slope)
		}
		if math.Abs(tt.f.SlopeHigh.Mean-tt.slope) > 0.01 {
			t.Errorf("%s: high slope %v, want %.2f", tt.f.Arm, tt.f.SlopeHigh, tt.slope)
		}
	}
	if fits[0].Valid != fits[0].Samples-2 {
		t.Errorf("s2r: %d valid of %d, want all but 2", fits[0].Valid, fits[0].Samples)
	}
	if got := fits[0].PerOp[32].Median; math.Abs(got-(4+1.9*32)) > 0.1 {
		t.Errorf("s2r: %.2f ticks per op at 32 warps, want %.2f", got, 4+1.9*32)
	}
}

func TestFitNeedsTwoK(t *testing.T) {
	var ss []Sample
	for _, s := range samples("x", 1, 1, 2) {
		if s.K == 4 {
			ss = append(ss, s)
		}
	}
	if _, err := Fit(ss); err == nil {
		t.Errorf("Fit with one k succeeded")
	}
}
