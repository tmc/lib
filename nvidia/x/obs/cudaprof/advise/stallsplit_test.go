package advise

import (
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// stallSample is one PC sample of kernel k at pc with the given values.
type stallSample struct {
	pc     uint64
	opcode string
	values []int64
}

// stallCapture returns a capture of kernel k whose profile declares types and
// holds samples, with the k09 disassembly if disasm is set.
func stallCapture(types []string, samples []stallSample, disasm bool) *obsprofcore.Capture {
	p := &profile.Profile{}
	for _, t := range types {
		p.SampleType = append(p.SampleType, &profile.ValueType{Type: t, Unit: "count"})
	}
	for _, s := range samples {
		labels := map[string][]string{"kernel": {"k09"}}
		if s.opcode != "" {
			labels["sass.opcode"] = []string{s.opcode}
		}
		p.Sample = append(p.Sample, &profile.Sample{
			Location: []*profile.Location{{Address: s.pc, Line: []profile.Line{{Function: &profile.Function{Name: "k09"}}}}},
			Value:    s.values,
			Label:    labels,
		})
	}
	cap := &obsprofcore.Capture{Profile: p}
	if disasm {
		const sass = `
Function : k09
        /*0000*/ MOV R1, c[0x0][0x28] ;
        /*0010*/ FFMA R2, R2, R3, R4 ;
        /*0020*/ FFMA R2, R2, R3, R4 ;
        /*0030*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/ MEMBAR.SC.GPU ;
        /*0050*/ EXIT ;
`
		cap.Files = map[string][]byte{"kernel.sass": []byte(sass)}
		cap.Code = obsprofcore.CodeFiles{SASS: "kernel.sass"}
	}
	return cap
}

// TestSplitStallRules checks that a profile with the split stall types
// reports barriers and fences from their own counters, needing no
// disassembly, and that stall_wait there is a fixed-latency wait even at a
// BAR, since a barrier wait would have been counted apart.
func TestSplitStallRules(t *testing.T) {
	split := []string{"stall_wait", "stall_barrier", "stall_sync", "stall_membar", "stall_math"}
	tests := []struct {
		name    string
		types   []string
		samples []stallSample
		disasm  bool
		want    map[string]string // rule -> text its finding contains
	}{
		{
			name:    "barrier counter, no disassembly",
			types:   split,
			samples: []stallSample{{pc: 0x30, values: []int64{0, 800, 0, 0, 200}}},
			want:    map[string]string{"stall-wait": "stall_barrier+stall_sync is 80.0%"},
		},
		{
			name:    "sync counts as barrier",
			types:   split,
			samples: []stallSample{{pc: 0x30, values: []int64{0, 0, 800, 0, 200}}},
			want:    map[string]string{"stall-wait": "Barrier synchronization latency"},
		},
		{
			name:    "fence counter",
			types:   split,
			samples: []stallSample{{pc: 0x40, values: []int64{0, 0, 0, 900, 100}}},
			disasm:  true,
			want:    map[string]string{"stall-membar": "Memory fence latency: stall_membar is 90.0%"},
		},
		{
			name:    "wait at a BAR is fixed latency once barriers are split",
			types:   split,
			samples: []stallSample{{pc: 0x30, values: []int64{900, 0, 0, 0, 100}}},
			disasm:  true,
			want:    map[string]string{"stall-fixed-latency": "barriers and fences are counted apart"},
		},
		{
			name:    "fence and barrier at two PCs",
			types:   split,
			samples: []stallSample{{pc: 0x30, values: []int64{0, 500, 0, 0, 0}}, {pc: 0x40, values: []int64{0, 0, 0, 500, 0}}},
			want:    map[string]string{"stall-wait": "PC 0x0030", "stall-membar": "PC 0x0040"},
		},
		{
			name:    "folded profile still infers the barrier",
			types:   []string{"stall_wait", "stall_math"},
			samples: []stallSample{{pc: 0x30, values: []int64{900, 100}}},
			disasm:  true,
			want:    map[string]string{"stall-wait": "stall_wait is 90.0%"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			report, err := Analyze(stallCapture(tt.types, tt.samples, tt.disasm))
			if err != nil {
				t.Fatal(err)
			}
			got := map[string]string{}
			for _, item := range findings(report) {
				if strings.HasPrefix(item.Rule, "stall-") {
					got[item.Rule] += item.Finding + "\n"
				}
			}
			for rule, text := range tt.want {
				if !strings.Contains(got[rule], text) {
					t.Errorf("%s finding %q, want it containing %q", rule, got[rule], text)
				}
			}
			for rule := range got {
				if _, ok := tt.want[rule]; !ok {
					t.Errorf("unexpected %s: %s", rule, got[rule])
				}
			}
		})
	}
}

// TestStallVolumeGate checks that the per-PC stall rules read only a kernel
// with enough stall samples, cite only a PC with enough of the stall, and
// leave stall_wait on EXIT, or on a PC the kernel barely samples, unreported.
func TestStallVolumeGate(t *testing.T) {
	types := []string{"stall_wait", "stall_mem", "stall_math"}
	tests := []struct {
		name    string
		samples []stallSample
		want    []string
	}{
		{"kernel at the floor", []stallSample{{pc: 0x20, values: []int64{180, 0, 20}}}, []string{"stall-fixed-latency"}},
		{"kernel below the floor", []stallSample{{pc: 0x20, values: []int64{179, 0, 20}}}, nil},
		{"wait on EXIT", []stallSample{{pc: 0x50, opcode: "EXIT", values: []int64{900, 0, 100}}}, nil},
		{"PC wait below 50 samples", []stallSample{{pc: 0x20, values: []int64{49, 0, 0}}, {pc: 0x10, values: []int64{0, 0, 951}}}, nil},
		{"PC wait under 5% of the kernel", []stallSample{{pc: 0x20, values: []int64{60, 0, 0}}, {pc: 0x10, values: []int64{0, 0, 1141}}}, nil},
		{"PC wait at 5% of the kernel", []stallSample{{pc: 0x20, values: []int64{60, 0, 0}}, {pc: 0x10, values: []int64{0, 0, 1140 - 60}}}, []string{"stall-fixed-latency"}},
		{"mem below 50 samples", []stallSample{{pc: 0x10, opcode: "LDG.E", values: []int64{0, 49, 30}}, {pc: 0x20, values: []int64{0, 0, 921}}}, nil},
		{"mem at 50 samples", []stallSample{{pc: 0x10, opcode: "LDG.E", values: []int64{0, 50, 30}}, {pc: 0x20, values: []int64{0, 0, 920}}}, []string{"stall-mem"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			report, err := Analyze(stallCapture(types, tt.samples, false))
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, item := range findings(report) {
				if strings.HasPrefix(item.Rule, "stall-") && !slices.Contains(got, item.Rule) {
					got = append(got, item.Rule)
				}
			}
			slices.Sort(got)
			if !slices.Equal(got, tt.want) {
				t.Errorf("stall rules %q, want %q", got, tt.want)
			}
		})
	}
}
