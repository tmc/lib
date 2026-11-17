package bwprobe

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func mixSizes() MixSizes {
	return MixSizes{OwnedSlice: 512, StreamCols: 1024, CachedCols: 2, StrideBytes: 1024 * StreamColBytes,
		ShortNS: 2e7, LongNS: 4e8, OnceNS: 2e9}
}

func TestMixPlan(t *testing.T) {
	z := mixSizes()
	z.StreamCols, z.StrideBytes, z.CachedCols = 65536, 32<<20, 64
	arms, err := MixPlan(8, 6, z)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, a := range arms {
		names = append(names, a.Name)
		stream := a.Parts[0].Work == WorkStream
		if stream != (a.StrideBytes == z.StrideBytes) || (a.Passes == 1) != strings.HasPrefix(a.Name, "once/") {
			t.Errorf("%s: stride %d, passes %d", a.Name, a.StrideBytes, a.Passes)
		}
		if (a.Kind == KindPair) != (len(a.Parts) == 2) {
			t.Errorf("%s: kind %s of %d parts", a.Name, a.Kind, len(a.Parts))
		}
	}
	want := []string{
		"alone/20ms/stream8", "alone/20ms/stream16", "alone/20ms/stream24", "alone/20ms/stream32", "alone/20ms/stream40", "alone/20ms/stream48",
		"alone/400ms/stream8", "alone/400ms/stream16", "alone/400ms/stream24", "alone/400ms/stream32", "alone/400ms/stream40", "alone/400ms/stream48",
		"once/once/stream8", "once/once/stream16", "once/once/stream24", "once/once/stream32", "once/once/stream40", "once/once/stream48",
		"cached/20ms/stream8", "cached/20ms/stream16",
		"alone/20ms/owned8", "alone/20ms/owned16", "alone/20ms/owned24", "alone/20ms/owned32", "alone/20ms/owned40", "alone/20ms/owned48",
		"alone/20ms/dep8", "alone/20ms/dep16", "alone/20ms/dep24", "alone/20ms/dep32", "alone/20ms/dep40",
		"pair/20ms/owned8+dep40", "pair/20ms/dep8+owned40",
		"pair/20ms/owned16+dep32", "pair/20ms/dep16+owned32",
		"pair/20ms/owned24+dep24", "pair/20ms/dep24+owned24",
		"aa/20ms/stream16", "aa/20ms/owned24", "aa/20ms/dep24",
	}
	if !reflect.DeepEqual(names, want) {
		t.Errorf("MixPlan names\n got %v\nwant %v", names, want)
	}
	bad := z
	bad.StreamCols /= 2
	if _, err := MixPlan(8, 6, bad); err == nil {
		t.Error("MixPlan with regions short of the stride succeeded")
	}
	bad = z
	bad.CachedCols = z.StreamCols
	if _, err := MixPlan(8, 6, bad); err == nil {
		t.Error("MixPlan with cached regions that overflow the stride succeeded")
	}
	if got := StreamBlockBytes(65536, 32<<20); got != 256<<20 {
		t.Errorf("StreamBlockBytes of full regions = %d", got)
	}
	if got := StreamBlockBytes(64, 32<<20); got != 64*StreamColBytes {
		t.Errorf("StreamBlockBytes of cached regions = %d", got)
	}
}

// synthMix returns samples of every mix arm over the given processes on a
// device of 6 units of 4 SMs: stream 220 alone, 400 cached; owned 200
// alone (as synthOwned); dep 300 a SM; each pair side at slow times its
// alone rate.
func synthMix(processes int, slow float64) []Sample {
	arms, err := MixPlan(4, 6, mixSizes())
	if err != nil {
		panic(err)
	}
	var out []Sample
	for p := range processes {
		for i, a := range Order(arms, p) {
			x := Sample{Arm: a.Name, Kind: a.Kind, Process: p, Rep: i / len(arms), WindowNS: a.WindowNS}
			first := 0
			for _, part := range a.Parts {
				var rate float64
				switch part.Work {
				case WorkStream:
					rate = 220
					if strings.HasPrefix(a.Name, OwnedCached+"/") {
						rate = 400
					}
				case WorkOwned:
					rate = 200
				case WorkDep:
					rate = 300 * float64(part.SMs)
				}
				if a.Kind == KindPair {
					rate *= slow
				}
				var seen []int
				for k := range part.SMs {
					seen = append(seen, first+k)
				}
				first += part.SMs
				x.Parts = append(x.Parts, Measured{Part: part, Rate: rate * (1 + float64(p)/1000), SMsSeen: seen})
			}
			if a.Kind == KindPair {
				x.Overlap = 0.999
			}
			out = append(out, x)
		}
	}
	return out
}

func mixFrom(samples []Sample) Mix {
	r := validRecord()
	r.Device.SMs = 24
	r.Green = Green{Granule: 2, Groups: 12, Unit: 4, Pools: "units"}
	m := Mix{Version: MixVersion, Scope: Scope, Device: r.Device, Conditions: r.Conditions, Green: r.Green,
		Preregistered: strings.Repeat("c", 64), PreregisteredAt: "nvidia/x/cudaprobe/bwprobe/testdata/mix-prereg.txt",
		Method: "synthetic",
		Works: []MixWork{
			{Work: WorkStream, Kernel: StreamKernel, RateUnit: ReadBytesPerSecond, Method: "stream", SliceBytes: 8 << 20, CachedSliceBytes: 8 << 10, StrideBytes: 1 << 20},
			{Work: WorkOwned, Kernel: OwnedKernel, RateUnit: BytesPerSecond, Method: "owned", SliceBytes: 4 << 20},
			{Work: WorkDep, Kernel: DepKernel, RateUnit: FMAPerSecond, Method: "dep"},
		},
		DepLoopCheck: "synthetic", PriorSHA256: strings.Repeat("d", 64),
		Supersedes: []string{}, NotMeasured: []string{"other devices"}, Deviations: []string{}, Provenance: r.Provenance,
		OwnedSourceSHA256: strings.Repeat("e", 64), OwnedCubinSHA256: strings.Repeat("f", 64)}
	m.Rows, m.AA = ReduceMix(samples)
	m.Verdicts = JudgeMix(m, validOwned())
	return m
}

func validMix() Mix { return mixFrom(synthMix(5, 1)) }

func TestReduceMix(t *testing.T) {
	m := validMix()
	if len(m.Rows) != 40 || len(m.AA) != 3 {
		t.Fatalf("%d rows, %d A/A", len(m.Rows), len(m.AA))
	}
	row := func(arm string) MixRow {
		r, ok := m.row(arm)
		if !ok {
			t.Fatalf("no row %s", arm)
		}
		return r
	}
	if p := row("pair/20ms/dep4+owned20").Parts; p[0].Work != WorkDep || p[0].OfAlone != (Spread{1, 1, 1}) || p[1].SMs != 20 || len(p[1].SMsSeen) != 20 {
		t.Errorf("%+v", p)
	}
	if r := row("once/once/stream8"); r.WindowNS != 2e9 || r.Overlap != nil || r.Parts[0].OfAlone != (Spread{}) {
		t.Errorf("%+v", r)
	}
	for _, a := range m.AA {
		if a.N != 5 || a.Ratio != (Spread{1, 1, 1}) || !strings.HasPrefix(a.Of, "alone/20ms/") {
			t.Errorf("A/A %+v", a)
		}
	}
}

func TestJudgeMix(t *testing.T) {
	verdicts := func(m Mix) map[string]string {
		out := make(map[string]string)
		for _, v := range JudgeMix(m, validOwned()) {
			out[v.Rule+" "+v.Arm] = v.Verdict
		}
		return out
	}
	scale := func(m *Mix, arm string, part int, by float64) {
		for i := range m.Rows {
			if m.Rows[i].Arm == arm {
				r := &m.Rows[i].Parts[part].Rate
				r.Median, r.Min, r.Max = r.Median*by, r.Min*by, r.Max*by
				return
			}
		}
		t.Fatalf("no row %s", arm)
	}
	tests := []struct {
		name   string
		mutate func(*Mix)
		want   map[string]string
	}{
		{"as designed", func(*Mix) {}, map[string]string{
			"S0 cached/20ms/stream4": "holds", "S0 cached/20ms/stream8": "holds",
			"fact alone/20ms/stream4": "fact", "fact alone/20ms/stream24": "fact", "S2 ": "flat",
			"A1 alone/20ms/owned4": "holds", "A1 alone/20ms/owned24": "holds", "fact alone/20ms/owned16": "fact",
			"F0 aa aa/20ms/dep12": "holds", "F0 loop ": "holds", "fact alone/20ms/dep20": "fact", "F1 ": "proportional",
			"P owned4 pair/20ms/owned4+dep20": "unaffected", "P dep20 pair/20ms/owned4+dep20": "unaffected",
		}},
		{"cached reads as DRAM", func(m *Mix) { scale(m, "cached/20ms/stream8", 0, 1.3/1.8) }, map[string]string{
			"S0 cached/20ms/stream8": "fails", "fact alone/20ms/stream4": "no fact", "fact alone/20ms/owned16": "fact",
		}},
		{"long window reads more", func(m *Mix) { scale(m, "alone/400ms/stream12", 0, 1.06) }, map[string]string{
			"S1 window alone/20ms/stream12": "fails", "fact alone/20ms/stream12": "no fact", "fact alone/20ms/stream16": "fact",
		}},
		{"windowed over once", func(m *Mix) { scale(m, "once/once/stream16", 0, 0.9) }, map[string]string{
			"S1 once alone/20ms/stream16": "fails", "fact alone/20ms/stream16": "no fact",
		}},
		{"stream not flat", func(m *Mix) {
			scale(m, "alone/20ms/stream24", 0, 1.2)
			scale(m, "alone/400ms/stream24", 0, 1.2)
			scale(m, "once/once/stream24", 0, 1.2)
		},
			map[string]string{"fact alone/20ms/stream24": "fact", "S2 ": "not flat"}},
		{"anchor off", func(m *Mix) { scale(m, "alone/20ms/owned24", 0, 1.03) }, map[string]string{
			"A1 alone/20ms/owned24": "fails", "fact alone/20ms/owned16": "no fact", "P owned4 pair/20ms/owned4+dep20": "no fact",
			"P dep20 pair/20ms/owned4+dep20": "unaffected",
		}},
		{"loop touches memory", func(m *Mix) { m.DepLoopMemory = 1 }, map[string]string{
			"F0 loop ": "fails", "fact alone/20ms/dep20": "no fact", "P dep20 pair/20ms/owned4+dep20": "no fact",
		}},
		{"loop not read", func(m *Mix) { m.DepLoopMemory = -1 }, map[string]string{"F0 loop ": "fails"}},
		{"dep not proportional", func(m *Mix) { scale(m, "alone/20ms/dep16", 0, 0.97) }, map[string]string{"F1 ": "not proportional"}},
		{"partial overlap", func(m *Mix) {
			for i := range m.Rows {
				if m.Rows[i].Arm == "pair/20ms/dep8+owned16" {
					m.Rows[i].Overlap = &Spread{0.9, 0.9, 0.9}
				}
			}
		}, map[string]string{"P owned16 pair/20ms/dep8+owned16": "no fact", "P dep4 pair/20ms/dep4+owned20": "unaffected"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := validMix()
			tt.mutate(&m)
			got := verdicts(m)
			for k, v := range tt.want {
				if got[k] != v {
					t.Errorf("%q = %q, want %q", k, got[k], v)
				}
			}
		})
	}
	slowed := verdicts(mixFrom(synthMix(5, 0.9)))
	if v := slowed["P owned8 pair/20ms/owned8+dep16"]; v != "slowed" {
		t.Errorf("a pair at 0.9 of alone: %q, want slowed", v)
	}
}

func TestMixRoundTrip(t *testing.T) {
	m := validMix()
	data, err := m.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeMix(data)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, m) {
		t.Error("round trip changed the mix record")
	}
	for _, n := range []int{0, len(data) / 2, len(data) - 3} {
		if _, err := DecodeMix(data[:n]); err == nil {
			t.Errorf("a mix record cut to %d bytes decoded", n)
		}
	}
}

func TestDecodeMixMutated(t *testing.T) {
	row := func(m *Mix, arm string) *MixRow {
		for i := range m.Rows {
			if m.Rows[i].Arm == arm {
				return &m.Rows[i]
			}
		}
		panic("no row " + arm)
	}
	drop := func(m *Mix, role string) {
		var rows []MixRow
		for _, r := range m.Rows {
			if r.Role != role {
				rows = append(rows, r)
			}
		}
		m.Rows = rows
	}
	const pair = "pair/20ms/owned4+dep20"
	tests := []struct {
		name   string
		mutate func(*Mix)
	}{
		{"version", func(m *Mix) { m.Version = 2 }},
		{"no preregistration", func(m *Mix) { m.Preregistered = "" }},
		{"stream slice within reach of L2", func(m *Mix) { m.Works[0].SliceBytes = int64(m.Device.L2Bytes) }},
		{"owned slice within reach of L2", func(m *Mix) { m.Works[1].SliceBytes = 2 * int64(m.Device.L2Bytes) }},
		{"dep with a slice", func(m *Mix) { m.Works[2].SliceBytes = 4 << 20 }},
		{"stream without stride", func(m *Mix) { m.Works[0].StrideBytes = 0 }},
		{"no dep work", func(m *Mix) { m.Works = m.Works[:2] }},
		{"wrong rate unit", func(m *Mix) { m.Works[0].RateUnit = BytesPerSecond }},
		{"cached slices overflow L2", func(m *Mix) { m.Works[0].CachedSliceBytes = int64(m.Device.L2Bytes) / 8 }},
		{"row repeated", func(m *Mix) { m.Rows = append(m.Rows, m.Rows[0]) }},
		{"unknown role", func(m *Mix) { r := row(m, "alone/20ms/dep4"); r.Role, r.Arm = "warm", "warm/20ms/dep4" }},
		{"once of owned work", func(m *Mix) {
			r := row(m, "once/once/stream4")
			r.Parts[0].Work, r.Arm = WorkOwned, "once/once/owned4"
		}},
		{"name and window disagree", func(m *Mix) { row(m, "alone/20ms/stream4").WindowNS = 4e8 }},
		{"pair of one part", func(m *Mix) { r := row(m, pair); r.Parts = r.Parts[:1] }},
		{"pair of one work", func(m *Mix) {
			r := row(m, pair)
			r.Parts[1].Work, r.Arm = WorkOwned, "pair/20ms/owned4+owned20"
		}},
		{"part of unknown work", func(m *Mix) { r := row(m, "alone/20ms/dep4"); r.Parts[0].Work, r.Arm = WorkFMA, "alone/20ms/fma4" }},
		{"fewer SMs seen", func(m *Mix) { p := &row(m, "alone/20ms/owned8").Parts[0]; p.SMsSeen = p.SMsSeen[1:] }},
		{"pair shares an SM", func(m *Mix) { r := row(m, pair); r.Parts[1].SMsSeen[0] = r.Parts[0].SMsSeen[0] }},
		{"pair without overlap", func(m *Mix) { row(m, pair).Overlap = nil }},
		{"pair without ratio to alone", func(m *Mix) { row(m, pair).Parts[0].OfAlone = Spread{} }},
		{"alone with ratio to alone", func(m *Mix) { row(m, "alone/20ms/dep4").Parts[0].OfAlone = Spread{1, 1, 1} }},
		{"overlap over one", func(m *Mix) { row(m, pair).Overlap.Max = 1.5 }},
		{"rate median under min", func(m *Mix) { p := &row(m, "once/once/stream4").Parts[0]; p.Rate.Median = p.Rate.Min / 2 }},
		{"no once arm", func(m *Mix) { drop(m, OwnedOnce) }},
		{"no cached arm", func(m *Mix) { drop(m, OwnedCached) }},
		{"no A/A", func(m *Mix) { m.AA = nil }},
		{"A/A against itself", func(m *Mix) { m.AA[0].Of = m.AA[0].Arm }},
		{"dep loop unexplained", func(m *Mix) { m.DepLoopCheck = "" }},
		{"no verdicts", func(m *Mix) { m.Verdicts = nil }},
		{"no prior", func(m *Mix) { m.PriorSHA256 = "" }},
		{"supersedes not a list", func(m *Mix) { m.Supersedes = nil }},
		{"supersedes a streams arm", func(m *Mix) { m.Supersedes = []string{"streams/dram/24+24"} }},
		{"deviations not a list", func(m *Mix) { m.Deviations = nil }},
		{"dirty commit", func(m *Mix) { m.Provenance.Commit = "abc+dirty" }},
		{"no owned CUBIN", func(m *Mix) { m.OwnedCubinSHA256 = "" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := validMix()
			tt.mutate(&m)
			data, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeMix(data); err == nil {
				t.Error("decoded")
			}
		})
	}
}
