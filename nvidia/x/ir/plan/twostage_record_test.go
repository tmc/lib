package plan_test

import (
	"fmt"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

// A twoSummary is the median, least and greatest of values over processes.
type twoSummary struct {
	Median float64 `json:"median"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
}

func twoSummarize(v []float64) twoSummary {
	if len(v) == 0 {
		return twoSummary{}
	}
	s := slices.Clone(v)
	slices.Sort(s)
	m := s[len(s)/2]
	if len(s)%2 == 0 {
		m = (s[len(s)/2-1] + s[len(s)/2]) / 2
	}
	return twoSummary{Median: m, Min: s[0], Max: s[len(s)-1]}
}

type twoDevice struct {
	Name              string `json:"name"`
	ComputeCapability string `json:"compute_capability"`
	SMs               int    `json:"sms"`
	L2Bytes           int    `json:"l2_bytes"`
}

type twoConditions struct {
	CUDADriver            int    `json:"cuda_driver"`
	KernelDriver          string `json:"kernel_driver"`
	NVRTC                 string `json:"nvrtc"`
	Kernels               string `json:"kernels"`
	Platform              string `json:"platform"`
	Processes             int    `json:"processes"`
	Reps                  int    `json:"reps"`
	OtherComputeProcesses int    `json:"other_compute_processes"`
}

type twoWorkload struct {
	MemorySteps     int    `json:"memory_steps"`
	MemoryStepBytes int64  `json:"memory_step_bytes"` // bytes each memory step reads from its side input
	MemoryElements  int    `json:"memory_elements"`
	Loads           int    `json:"loads"`
	SliceElements   int    `json:"slice_elements"`
	ComputeSteps    int    `json:"compute_steps"`
	ComputeElements int    `json:"compute_elements"`
	ComputeFMAs     int    `json:"compute_fmas"`
	Pools           string `json:"pools"`
}

type twoProvenance struct {
	Commit    string    `json:"commit"`
	Date      time.Time `json:"date"`
	Raw       string    `json:"raw"`
	RawSHA256 string    `json:"raw_sha256"`
}

// A twoRow summarizes one arm over processes; a process's value is the
// mean of its timed runs that were not discarded.
type twoRow struct {
	Arm            string      `json:"arm"`
	Kind           string      `json:"kind"`
	B              int         `json:"microbatches"`
	N              int         `json:"n"`
	Discards       int         `json:"discards"`
	DeviceMS       twoSummary  `json:"device_ms"`
	HostMS         twoSummary  `json:"host_ms"`
	HostOverDevice twoSummary  `json:"host_over_device"`
	OverlapMS      *twoSummary `json:"overlap_ms,omitempty"`
	StageSMs       [][]int     `json:"stage_sms"`
}

type twoPoint struct {
	SMs   int        `json:"sms"`
	Value twoSummary `json:"value"`
}

type twoPair struct {
	Arm   string     `json:"arm"`
	Of    string     `json:"of"`
	Ratio twoSummary `json:"ratio"`
	N     int        `json:"n"`
}

// twoCharacterization holds the characterization arms' per-microbatch
// stage times and the preregistered criteria computed from them.
type twoCharacterization struct {
	MemoryMS       []twoPoint `json:"memory_ms"`
	ComputeMS      []twoPoint `json:"compute_ms"`
	MemoryRatio8   float64    `json:"memory_8_over_48"`
	MemoryBound    bool       `json:"memory_bound"`
	ComputeScaling []twoPoint `json:"compute_scaling"` // t(k)*k / (t(48)*48), medians
	ComputeBound   bool       `json:"compute_bound"`
	Balance        float64    `json:"balance"` // compute stage over memory stage, 48 SMs
	BalanceInRange bool       `json:"balance_in_range"`
	DriftParts     []twoPair  `json:"drift_parts"`
	Drift          float64    `json:"drift"`
}

type twoRatio struct {
	Arm               string     `json:"arm"`
	Of                string     `json:"of"`
	B                 int        `json:"microbatches"`
	N                 int        `json:"n"`
	Ratio             twoSummary `json:"ratio"`
	PredictedBalanced float64    `json:"predicted_balanced"` // closed form at balance 1
	PredictedFacts    float64    `json:"predicted_facts"`    // closed form at the measured balance
	PredictedChar     float64    `json:"predicted_char"`     // from the characterization stage times
	Verdict           string     `json:"verdict"`
}

type twoRecord struct {
	Version          int                  `json:"version"`
	Scope            string               `json:"scope"`
	Device           twoDevice            `json:"device"`
	Conditions       twoConditions        `json:"conditions"`
	Workload         twoWorkload          `json:"workload"`
	Preregistered    string               `json:"preregistered_sha256"`
	PreregisteredAt  string               `json:"preregistered_at"`
	Characterization *twoCharacterization `json:"characterization"`
	AA               []twoRatio           `json:"aa,omitempty"`
	Ratios           []twoRatio           `json:"ratios,omitempty"`
	Valid            bool                 `json:"valid"`
	Invalid          []string             `json:"invalid,omitempty"`
	Conclusion       string               `json:"conclusion"`
	Calibration      string               `json:"calibration,omitempty"`
	Rows             []twoRow             `json:"rows"`
	NotMeasured      []string             `json:"not_measured"`
	Provenance       twoProvenance        `json:"provenance"`
}

// Preregistered thresholds; see testdata/twostage-prereg.txt.
const (
	twoMemoryBoundMax = 1.15 // memory step: t(8) / t(48) at most this
	twoComputeLo      = 0.90 // compute step: t(k)*k / (t(48)*48) within [lo, hi]
	twoComputeHi      = 1.10
	twoBalanceLo      = 0.80 // compute stage over memory stage on 48 SMs
	twoBalanceHi      = 1.25
)

// twoVerdict applies the preregistered rule to an arm's ratio over the
// temporal arm: faster or slower only if every process lies beyond the
// A/A band and the median beyond the split-partition drift.
func twoVerdict(r, aa twoSummary, drift float64) string {
	switch {
	case r.Max < aa.Min && r.Median < 1-drift:
		return "faster"
	case r.Min > aa.Max && r.Median > 1+drift:
		return "slower"
	}
	return "unresolved"
}

// twoPredict is the closed-form pipeline time of B microbatches over the
// temporal time, with stage times tm and tc in the split and stage times
// tm48 and tc48 on all SMs: the first microbatch's two stages, then B-1
// periods of the slower stage.
func twoPredict(tm, tc, tm48, tc48 float64, b int) float64 {
	return (tm + tc + float64(b-1)*max(tm, tc)) / (float64(b) * (tm48 + tc48))
}

// twoArmSMs returns the SMs of the memory and compute stages of a split
// arm: stage 0 is memory, 8 SMs a unit.
func twoArmSMs(a twoArm) (mem, comp int) {
	return 8 * len(a.Pools[0]), 8 * len(a.Pools[1])
}

// twoReduce reduces samples into the rows, characterization, ratios,
// verdicts and conclusion of a record, by the preregistered rules.
func twoReduce(arms []twoArm, all []twoSample) twoRecord {
	var r twoRecord
	type acc struct {
		dev, host []float64
		overlap   []float64
		discards  int
		sms       []map[int]bool
	}
	per := make(map[string]map[int]*acc) // arm, process
	for _, x := range all {
		if per[x.Arm] == nil {
			per[x.Arm] = make(map[int]*acc)
		}
		a := per[x.Arm][x.Process]
		if a == nil {
			a = new(acc)
			per[x.Arm][x.Process] = a
		}
		if x.Discard != "" {
			a.discards++
			continue
		}
		a.dev = append(a.dev, float64(x.DeviceNS)/1e6)
		a.host = append(a.host, float64(x.HostNS)/1e6)
		a.overlap = append(a.overlap, float64(x.OverlapNS)/1e6)
		for s, sms := range x.StageSMs {
			for len(a.sms) <= s {
				a.sms = append(a.sms, make(map[int]bool))
			}
			for _, sm := range sms {
				a.sms[s][sm] = true
			}
		}
	}
	mean := func(v []float64) float64 {
		var s float64
		for _, x := range v {
			s += x
		}
		return s / float64(len(v))
	}
	// value[arm][process] is the process's mean device span in ms.
	value := make(map[string]map[int]float64)
	byName := make(map[string]twoArm)
	for _, a := range arms {
		byName[a.Name] = a
		row := twoRow{Arm: a.Name, Kind: a.Kind, B: a.B}
		var dev, host, ratio, overlap []float64
		var sms []map[int]bool
		value[a.Name] = make(map[int]float64)
		for p, x := range per[a.Name] {
			row.Discards += x.discards
			if len(x.dev) == 0 {
				continue
			}
			row.N++
			d, h := mean(x.dev), mean(x.host)
			value[a.Name][p] = d
			dev, host, ratio = append(dev, d), append(host, h), append(ratio, h/d)
			overlap = append(overlap, mean(x.overlap))
			for s, m := range x.sms {
				for len(sms) <= s {
					sms = append(sms, make(map[int]bool))
				}
				for sm := range m {
					sms[s][sm] = true
				}
			}
		}
		row.DeviceMS, row.HostMS, row.HostOverDevice = twoSummarize(dev), twoSummarize(host), twoSummarize(ratio)
		if len(a.Pools) == 2 {
			o := twoSummarize(overlap)
			row.OverlapMS = &o
		}
		for _, m := range sms {
			var list []int
			for sm := range m {
				list = append(list, sm)
			}
			slices.Sort(list)
			row.StageSMs = append(row.StageSMs, list)
		}
		r.Rows = append(r.Rows, row)
	}
	ratioOf := func(arm, of string) (twoSummary, int) {
		var v []float64
		for p, x := range value[arm] {
			if y, ok := value[of][p]; ok {
				v = append(v, x/y)
			}
		}
		return twoSummarize(v), len(v)
	}
	// Characterization: per-microbatch time of each stage alone.
	c := new(twoCharacterization)
	tm := make(map[int]float64)
	tc := make(map[int]float64)
	for k := 8; k <= 48; k += 8 {
		for _, plan := range []string{twoMem, twoComp} {
			arm := fmt.Sprintf("char/%s/%d", plan, k)
			if _, ok := byName[arm]; !ok {
				continue
			}
			var v []float64
			for _, x := range value[arm] {
				v = append(v, x/float64(byName[arm].B))
			}
			pt := twoPoint{SMs: k, Value: twoSummarize(v)}
			if plan == twoMem {
				c.MemoryMS, tm[k] = append(c.MemoryMS, pt), pt.Value.Median
			} else {
				c.ComputeMS, tc[k] = append(c.ComputeMS, pt), pt.Value.Median
			}
		}
	}
	if tm[48] > 0 && tc[48] > 0 {
		c.MemoryRatio8 = tm[8] / tm[48]
		c.MemoryBound = tm[8] > 0 && c.MemoryRatio8 <= twoMemoryBoundMax
		c.ComputeBound = true
		for k := 8; k < 48; k += 8 {
			s := tc[k] * float64(k) / (tc[48] * 48)
			c.ComputeScaling = append(c.ComputeScaling, twoPoint{SMs: k, Value: twoSummary{Median: s, Min: s, Max: s}})
			if !(s >= twoComputeLo && s <= twoComputeHi) {
				c.ComputeBound = false
			}
		}
		c.Balance = tc[48] / tm[48]
		c.BalanceInRange = c.Balance >= twoBalanceLo && c.Balance <= twoBalanceHi
	}
	for _, plan := range []string{twoMem, twoComp} {
		for _, k := range []int{8, 24} {
			arm, of := fmt.Sprintf("char/%s/last%d", plan, k), fmt.Sprintf("char/%s/%d", plan, k)
			s, n := ratioOf(arm, of)
			if n == 0 {
				continue
			}
			c.DriftParts = append(c.DriftParts, twoPair{Arm: arm, Of: of, Ratio: s, N: n})
			c.Drift = max(c.Drift, math.Abs(s.Median-1))
		}
	}
	r.Characterization = c

	aa := make(map[int]twoSummary)
	for _, a := range arms {
		if a.Kind != "aa" {
			continue
		}
		of := fmt.Sprintf("temporal/%d", a.B)
		s, n := ratioOf(a.Name, of)
		aa[a.B] = s
		r.AA = append(r.AA, twoRatio{Arm: a.Name, Of: of, B: a.B, N: n, Ratio: s, PredictedBalanced: 1, PredictedFacts: 1, PredictedChar: 1, Verdict: "control"})
	}
	if len(r.AA) == 0 {
		r.Conclusion = "characterization only"
		return r
	}
	var faster []string
	swappedSlower := true
	for _, a := range arms {
		if a.Kind != "spatial" && a.Kind != "swapped" {
			continue
		}
		of := fmt.Sprintf("temporal/%d", a.B)
		s, n := ratioOf(a.Name, of)
		m, k := twoArmSMs(a)
		x := twoRatio{Arm: a.Name, Of: of, B: a.B, N: n, Ratio: s,
			PredictedBalanced: twoPredict(1, 48/float64(k), 1, 1, a.B),
			PredictedFacts:    twoPredict(1, c.Balance*48/float64(k), 1, c.Balance, a.B),
			PredictedChar:     twoPredict(tm[m], tc[k], tm[48], tc[48], a.B),
			Verdict:           twoVerdict(s, aa[a.B], c.Drift)}
		r.Ratios = append(r.Ratios, x)
		switch {
		case a.Kind == "swapped" && x.Verdict != "slower":
			swappedSlower = false
		case a.Kind == "spatial" && x.Verdict == "faster":
			faster = append(faster, fmt.Sprintf("%s (%.3f)", a.Name, s.Median))
		}
	}
	if !c.MemoryBound {
		r.Invalid = append(r.Invalid, fmt.Sprintf("memory step not memory-bound: t(8)/t(48) = %.3f > %.2f", c.MemoryRatio8, twoMemoryBoundMax))
	}
	if !c.ComputeBound {
		r.Invalid = append(r.Invalid, fmt.Sprintf("compute step does not scale inversely with SMs within [%.2f, %.2f]", twoComputeLo, twoComputeHi))
	}
	if !c.BalanceInRange {
		r.Invalid = append(r.Invalid, fmt.Sprintf("balance %.3f outside [%.2f, %.2f]", c.Balance, twoBalanceLo, twoBalanceHi))
	}
	if !swappedSlower {
		r.Invalid = append(r.Invalid, "a swapped control is not slower than temporal: the mechanism is not what is measured")
	}
	r.Valid = len(r.Invalid) == 0
	switch {
	case !r.Valid:
		r.Conclusion = "invalid: " + strings.Join(r.Invalid, "; ")
	case len(faster) == 0:
		r.Conclusion = "no gain on this device: no spatial arm is faster than temporal by the preregistered rule"
	default:
		r.Conclusion = "faster than temporal by the preregistered rule (median ratio): " + strings.Join(faster, ", ")
	}
	r.NotMeasured = []string{
		"graph replay of the stages (stream launches only)",
		"splits other than whole 8-SM units, and microbatch counts other than 2 and 4",
		"memory steps that write as much as they read (the memory steps read their side input and write 8 MiB)",
		"L2-resident traffic beside the memory stage, and memory traffic in the compute stage",
		"any other device, driver, or workload; model steps of any kind",
		"DRAM bytes by a device counter: this device exposes none",
	}
	return r
}

// table formats the record's rows and ratios for the test log.
func (r twoRecord) table() string {
	var b strings.Builder
	for _, row := range r.Rows {
		fmt.Fprintf(&b, "%-22s B=%d device %.3f [%.3f, %.3f] ms host %.3f ms host/device %.3f n %d discards %d",
			row.Arm, row.B, row.DeviceMS.Median, row.DeviceMS.Min, row.DeviceMS.Max, row.HostMS.Median, row.HostOverDevice.Median, row.N, row.Discards)
		if row.OverlapMS != nil {
			fmt.Fprintf(&b, " overlap %.3f ms", row.OverlapMS.Median)
		}
		for s, sms := range row.StageSMs {
			fmt.Fprintf(&b, " stage%d %d SMs", s, len(sms))
		}
		b.WriteByte('\n')
	}
	if c := r.Characterization; c != nil {
		fmt.Fprintf(&b, "memory t(8)/t(48) %.3f bound %v; compute bound %v %v; balance %.3f in range %v; drift %.4f\n",
			c.MemoryRatio8, c.MemoryBound, c.ComputeBound, c.ComputeScaling, c.Balance, c.BalanceInRange, c.Drift)
	}
	for _, x := range append(slices.Clone(r.AA), r.Ratios...) {
		fmt.Fprintf(&b, "%-22s / %-11s %.4f [%.4f, %.4f] n %d predicted %.3f (balanced) %.3f (facts) %.3f (char): %s\n",
			x.Arm, x.Of, x.Ratio.Median, x.Ratio.Min, x.Ratio.Max, x.N, x.PredictedBalanced, x.PredictedFacts, x.PredictedChar, x.Verdict)
	}
	fmt.Fprintf(&b, "conclusion: %s\n", r.Conclusion)
	return b.String()
}

func TestTwoVerdict(t *testing.T) {
	aa := twoSummary{Median: 1, Min: 0.98, Max: 1.02}
	tests := []struct {
		name  string
		r     twoSummary
		drift float64
		want  string
	}{
		{"faster", twoSummary{0.80, 0.78, 0.82}, 0.01, "faster"},
		{"slower", twoSummary{1.30, 1.25, 1.35}, 0.01, "slower"},
		{"inside aa band", twoSummary{0.97, 0.96, 0.985}, 0.01, "unresolved"},
		{"inside drift", twoSummary{0.96, 0.95, 0.97}, 0.05, "unresolved"},
		{"slower inside drift", twoSummary{1.04, 1.03, 1.05}, 0.05, "unresolved"},
		{"straddles", twoSummary{0.9, 0.85, 1.05}, 0.01, "unresolved"},
	}
	for _, tt := range tests {
		if got := twoVerdict(tt.r, aa, tt.drift); got != tt.want {
			t.Errorf("%s: twoVerdict(%v) = %s, want %s", tt.name, tt.r, got, tt.want)
		}
	}
}

// TestTwoPredict checks the preregistered closed-form predictions at
// balance 1.
func TestTwoPredict(t *testing.T) {
	tests := []struct {
		name   string
		tm, tc float64
		b      int
		want   float64
	}{
		{"spatial m8+c40 B2", 1, 48.0 / 40, 2, 0.85},
		{"spatial m8+c40 B4", 1, 48.0 / 40, 4, 0.725},
		{"spatial m16+c32 B2", 1, 48.0 / 32, 2, 1.0},
		{"spatial m16+c32 B4", 1, 48.0 / 32, 4, 0.875},
		{"spatial m24+c24 B2", 1, 2, 2, 1.25},
		{"spatial m24+c24 B4", 1, 2, 4, 1.125},
		{"swapped c8+m40 B2", 1, 6, 2, 3.25},
		{"swapped c8+m40 B4", 1, 6, 4, 3.125},
		{"swapped c16+m32 B2", 1, 3, 2, 1.75},
		{"swapped c16+m32 B4", 1, 3, 4, 1.625},
	}
	for _, tt := range tests {
		if got := twoPredict(tt.tm, tt.tc, 1, 1, tt.b); math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("%s: twoPredict = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestTwoReduce checks the reduction on synthetic samples: a split arm
// whose ratio lies below the A/A band is faster, and the swapped control
// slower.
func TestTwoReduce(t *testing.T) {
	arms := twoArms(false)
	var all []twoSample
	for p := range 4 {
		for _, a := range arms {
			ns := 10e6 * float64(a.B)
			switch {
			case a.Kind == "char" && a.Plan == twoComp:
				k := 8 * len(a.Pools[0])
				ns = 1e6 * float64(a.B) * 48 / float64(k)
			case a.Kind == "char":
				ns = 1e6 * float64(a.B)
			case a.Name == "spatial/m8+c40/2":
				ns *= 0.8
			case a.Kind == "swapped":
				ns *= 2
			}
			for rep := range 2 {
				jitter := 1 + 0.001*float64(p+rep)
				all = append(all, twoSample{Arm: a.Name, Process: p, Rep: rep, DeviceNS: int64(ns * jitter), HostNS: int64(ns * jitter * 1.01), StageSMs: [][]int{{0, 1}}})
			}
		}
	}
	all = append(all, twoSample{Arm: "temporal/2", Process: 0, Rep: 0, Try: 1, Discard: "test"})
	r := twoReduce(arms, all)
	if !r.Valid {
		t.Fatalf("record invalid: %v", r.Invalid)
	}
	verdicts := make(map[string]string)
	for _, x := range r.Ratios {
		verdicts[x.Arm] = x.Verdict
	}
	if v := verdicts["spatial/m8+c40/2"]; v != "faster" {
		t.Errorf("spatial/m8+c40/2: %s, want faster", v)
	}
	if v := verdicts["spatial/m8+c40/4"]; v != "unresolved" {
		t.Errorf("spatial/m8+c40/4: %s, want unresolved", v)
	}
	if v := verdicts["swapped/c8+m40/4"]; v != "slower" {
		t.Errorf("swapped/c8+m40/4: %s, want slower", v)
	}
	if !strings.HasPrefix(r.Conclusion, "faster than temporal") {
		t.Errorf("conclusion %q", r.Conclusion)
	}
	for _, row := range r.Rows {
		if row.Arm == "temporal/2" && row.Discards != 1 {
			t.Errorf("temporal/2 discards = %d, want 1", row.Discards)
		}
	}
}

// TestTwoFixture compiles the three plans without a device and checks
// their steps: the full plan's first three steps are stage 0 (two memory
// steps and the slice), its last two stage 1.
func TestTwoFixture(t *testing.T) {
	tests := []struct {
		kind  string
		steps int
	}{
		{twoFull, twoFullSteps},
		{twoMem, twoMemSteps + 1},
		{twoComp, twoCompSteps},
	}
	for _, tt := range tests {
		snap, registry, out := twoFixture(t, "sm_121a", tt.kind, 256, 8)
		p, err := cudaplan.Compile(snap, cudaplan.WithKernelRegistry(registry))
		if err != nil {
			t.Fatalf("%s: %v", tt.kind, err)
		}
		steps := p.Steps()
		if len(steps) != tt.steps {
			t.Fatalf("%s: %d steps, want %d", tt.kind, len(steps), tt.steps)
		}
		if steps[len(steps)-1].NodeName != out {
			t.Errorf("%s: last step %s, want output %s", tt.kind, steps[len(steps)-1].NodeName, out)
		}
		if err := p.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestTwoMemPTX(t *testing.T) {
	ptx := twoMemPTX("sm_121a", 0, 8)
	if n := strings.Count(ptx, "ld.global.v4.f32"); n != 8 {
		t.Errorf("memory step issues %d wide loads, want 8", n)
	}
	if n := strings.Count(ptx, "add.rn.f32 s, s,"); n != 31 {
		t.Errorf("memory step sums %d loaded words after the first, want 31", n)
	}
	if strings.Contains(twoCompPTX("sm_121a", 2, 256), "ld.global.v4") {
		t.Error("compute step reads a side input")
	}
}
