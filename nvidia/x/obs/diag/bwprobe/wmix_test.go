package bwprobe

import (
	"math"
	"math/bits"
	"strconv"
	"strings"
	"testing"
)

func wmixSizes() WMixSizes {
	return WMixSizes{StrideBytes: 2048 * StreamColBytes, Cols: 2048, CachedCols: 128, OwnedSlice: 1024, Stores: []int{1, 3, 8},
		Warps: 32, ShortNS: 20e6, LongNS: 400e6, OnceNS: 2e9}
}

func TestWMixMask(t *testing.T) {
	for s := 0; s <= WMixCycle; s++ {
		m := WMixMask(s)
		if bits.OnesCount32(m) != s {
			t.Errorf("WMixMask(%d) = %#x: %d stores", s, m, bits.OnesCount32(m))
		}
		// Even: any window of WMixCycle/s operations holds at most one
		// store more than another.
		for w := 1; w <= WMixCycle; w++ {
			lo, hi := WMixCycle, 0
			for o := range WMixCycle {
				n := 0
				for k := range w {
					n += int(m >> ((o + k) % WMixCycle) & 1)
				}
				lo, hi = min(lo, n), max(hi, n)
			}
			if hi-lo > 1 {
				t.Errorf("WMixMask(%d) = %#x: windows of %d hold %d to %d stores", s, m, w, lo, hi)
				break
			}
		}
	}
	if got := WMixMask(16); got != 0xaaaaaaaa {
		t.Errorf("WMixMask(16) = %#x", got)
	}
}

func TestParseWMixWork(t *testing.T) {
	tests := []struct {
		work string
		kind string
		s    int
		ok   bool
	}{
		{"w0", WMixApart, 0, true},
		{"w3", WMixApart, 3, true},
		{"i16", WMixInPlace, 16, true},
		{"w32", WMixApart, 32, true},
		{"w33", "", 0, false},
		{"w03", "", 0, false},
		{"w-1", "", 0, false},
		{"w", "", 0, false},
		{WorkStream, "", 0, false},
		{WorkOwned, "", 0, false},
	}
	for _, tt := range tests {
		kind, s, ok := ParseWMixWork(tt.work)
		if kind != tt.kind || s != tt.s || ok != tt.ok {
			t.Errorf("ParseWMixWork(%q) = %q, %d, %v, want %q, %d, %v", tt.work, kind, s, ok, tt.kind, tt.s, tt.ok)
		}
	}
}

func TestWMixPlan(t *testing.T) {
	arms, err := WMixPlan(4, 6, wmixSizes())
	if err != nil {
		t.Fatal(err)
	}
	if len(arms) != 6*11+2+24+2 {
		t.Fatalf("%d arms", len(arms))
	}
	names := make(map[string]bool)
	for _, a := range arms {
		if names[a.Name] {
			t.Errorf("arm %s repeated", a.Name)
		}
		names[a.Name] = true
		p := a.Parts[0]
		if p.SMs != 4*p.Units || p.Restrict != ByGreen || a.BlocksPerSM != 1 {
			t.Errorf("%+v", a)
		}
		switch {
		case p.Work == WorkOwned:
			if a.SliceChunks != 1024 || a.StrideBytes != 0 {
				t.Errorf("%+v", a)
			}
		case strings.HasPrefix(a.Name, OwnedCached+"/"):
			if a.SliceChunks != 128 || p.Work != "w3" {
				t.Errorf("%+v", a)
			}
		default:
			if a.SliceChunks != 2048 || a.StrideBytes != 2048*StreamColBytes {
				t.Errorf("%+v", a)
			}
		}
		if strings.HasPrefix(a.Name, OwnedOnce+"/") != (a.Passes == 1) {
			t.Errorf("%s: passes %d", a.Name, a.Passes)
		}
	}
	for _, want := range []string{"alone/20ms/stream/4", "alone/20ms/owned/24", "alone/20ms/w0/8", "alone/20ms/w16/12", "alone/20ms/i1/16",
		"alone/20ms/i16/20", "aa/20ms/w3/4", "aa/20ms/w3/24", "alone/400ms/w16/24", "once/once/w3/4", "cached/20ms/w3/8"} {
		if !names[want] {
			t.Errorf("no arm %s", want)
		}
	}
	// At each count the alone arms of the short window are adjacent.
	for i := 0; i < 6; i++ {
		var first int
		for j, a := range arms {
			if a.Name == WMixName(OwnedAlone, 20e6, WorkStream, 4*(i+1)) {
				first = j
			}
		}
		for j := first; j < first+11; j++ {
			if a := arms[j]; a.Parts[0].SMs != 4*(i+1) || !strings.HasPrefix(a.Name, "alone/20ms/") {
				t.Errorf("arm %d: %s", j, a.Name)
			}
		}
	}
	bad := []func(*WMixSizes){
		func(z *WMixSizes) { z.Cols = 1000 },
		func(z *WMixSizes) { z.CachedCols = 64 },
		func(z *WMixSizes) { z.Stores = []int{1, 8} },
		func(z *WMixSizes) { z.Stores = []int{3, 16} },
		func(z *WMixSizes) { z.LongNS = z.ShortNS },
	}
	for i, f := range bad {
		z := wmixSizes()
		f(&z)
		if _, err := WMixPlan(4, 6, z); err == nil {
			t.Errorf("sizes %d: no error for %+v", i, z)
		}
	}
}

func TestPredictedOverMeasured(t *testing.T) {
	tests := []struct {
		c, f, c0, c50, want float64
	}{
		{220, 0, 220, 200, 1},
		{200, 0.5, 220, 200, 1},
		{1 / (0.75/220 + 0.25/200*2 - 0.25/220), 0.25, 220, 200, 1}, // times add
		{2 * 220, 0, 220, 200, 2},
		{100, 0.25, 100, 100, 1},
	}
	for _, tt := range tests {
		if got := PredictedOverMeasured(tt.c, tt.f, tt.c0, tt.c50); math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("PredictedOverMeasured(%v, %v, %v, %v) = %v, want %v", tt.c, tt.f, tt.c0, tt.c50, got, tt.want)
		}
	}
}

// synthWMix returns the samples of processes processes of the write-mix
// plan in which bw_stream and w0 read 220 bytes per ns, bw_owned, w16 and
// i16 move 200, and every other mix moves k times what "times add"
// predicts from those.
func synthWMix(processes int, k float64) []Sample {
	z := wmixSizes()
	arms, err := WMixPlan(4, 6, z)
	if err != nil {
		panic(err)
	}
	var out []Sample
	for p := range processes {
		for i, a := range Order(arms, p) {
			part := a.Parts[0]
			rate := 220.0
			m := Measured{Part: part}
			if _, s, ok := ParseWMixWork(part.Work); ok {
				f := float64(s) / WMixCycle
				rate = 1 / ((1-2*f)/220 + 2*f/200)
				if s != 0 && s != WMixCycle/2 {
					rate *= k
				}
				// Chunks moved in a run: about one per byte per ns, in
				// multiples of a mask's 4 rounds of 32 warps.
				chunks := uint64(rate) * 128
				m.WrittenBytes = chunks * ChunkBytes * uint64(s) / WMixCycle
				m.ReadBytes = chunks*ChunkBytes - m.WrittenBytes
			}
			switch {
			case part.Work == WorkOwned:
				rate = 200
			case strings.HasPrefix(a.Name, OwnedCached+"/"):
				rate = 400
			}
			for s := range part.SMs {
				m.SMsSeen = append(m.SMsSeen, s)
			}
			m.Rate = rate * (1 + float64(p)/1000)
			out = append(out, Sample{Arm: a.Name, Kind: a.Kind, Process: p, Rep: i / len(arms), WindowNS: a.WindowNS, Parts: []Measured{m}})
		}
	}
	return out
}

func wmixFrom(samples []Sample) WMix {
	prior := validMix()
	m := WMix{Version: WMixVersion, Scope: Scope, Device: prior.Device, Conditions: prior.Conditions, Green: prior.Green,
		Preregistered: strings.Repeat("c", 64), PreregisteredAt: "nvidia/x/cudaprobe/bwprobe/testdata/wmix-prereg.txt",
		Method: "synthetic", PriorSHA256: strings.Repeat("d", 64),
		Host:        HostState{Before: "host-before.txt", After: "host-after.txt", BeforeSHA256: strings.Repeat("2", 64), AfterSHA256: strings.Repeat("3", 64)},
		NotMeasured: []string{"other devices"}, Deviations: []string{}, Provenance: prior.Provenance,
		MixSourceSHA256: MixSourceSHA256(), MixCubinSHA256: strings.Repeat("e", 64),
		OwnedSourceSHA256: OwnedSourceSHA256(), OwnedCubinSHA256: strings.Repeat("f", 64)}
	slice := int64(1 << 30)
	m.Works = []WMixSpec{
		{Work: WorkStream, Kernel: StreamKernel, Stores: -1, RateUnit: ReadBytesPerSecond, SliceBytes: slice, Method: "stream", Occupancy: 1, LoopLoads: 8},
		{Work: WorkOwned, Kernel: OwnedKernel, Stores: -1, RateUnit: BytesPerSecond, SliceBytes: slice, Method: "owned", Occupancy: 1, LoopLoads: 8, LoopStores: 8},
	}
	for _, kind := range []string{WMixApart, WMixInPlace} {
		for _, s := range []int{0, 1, 3, 8, 16} {
			if kind == WMixInPlace && s == 0 {
				continue
			}
			m.Works = append(m.Works, WMixSpec{Work: WMixWork(kind, s), Kernel: WMixKernel, Stores: s, Mask: WMixMask(s),
				RateUnit: BytesPerSecond, SliceBytes: slice, Method: "mix", Occupancy: 1, LoopLoads: 8, LoopStores: 8})
			if s > 0 {
				m.Census = append(m.Census, WMixCensus{Work: WMixWork(kind, s), Blocks: 4, Expected: 4 * uint64(slice) * uint64(s) / WMixCycle,
					Min: 4 * uint64(slice) * uint64(s) / WMixCycle, Max: 4 * uint64(slice) * uint64(s) / WMixCycle, N: m.Conditions.Processes})
			}
		}
	}
	m.Rows, m.AA, m.Ratios = ReduceWMix(samples)
	m.Verdicts = JudgeWMix(m, prior)
	return m
}

func TestReduceWMix(t *testing.T) {
	m := wmixFrom(synthWMix(5, 0.9))
	if len(m.Rows) != 94 || len(m.AA) != 2 {
		t.Fatalf("%d rows, %d A/A", len(m.Rows), len(m.AA))
	}
	// Per count: 3 apart mixes on 2 bases, 3 in place on 1, 2 kernel ratios.
	if len(m.Ratios) != 6*(3*2+3+2) {
		t.Fatalf("%d ratios", len(m.Ratios))
	}
	for _, r := range m.Rows {
		_, s, ok := ParseWMixWork(r.Work)
		if ok && math.Abs(r.WriteFraction-float64(s)/WMixCycle) > 1e-12 {
			t.Errorf("%s: write fraction %v", r.Arm, r.WriteFraction)
		}
		if r.N != 5 || len(r.SMsSeen) != r.SMs {
			t.Errorf("%+v", r)
		}
	}
	for _, r := range m.Ratios {
		want := 0.9
		if r.Basis == "kernel" {
			want = 1
		}
		if math.Abs(r.Ratio.Median-want) > 1e-9 || r.N != 5 {
			t.Errorf("ratio %+v, want %v", r, want)
		}
	}
}

func TestJudgeWMix(t *testing.T) {
	verdicts := func(m WMix) map[string]string {
		out := make(map[string]string)
		for _, v := range JudgeWMix(m, validMix()) {
			out[v.Rule+" "+v.Arm] = v.Verdict
		}
		return out
	}
	tests := []struct {
		name   string
		k      float64
		mutate func(*WMix)
		want   map[string]string
	}{
		{"times add", 1, nil, map[string]string{
			"H self w3": "agrees", "H reference w8": "agrees", "H inplace i1": "agrees", "P self w3 24": "agrees", "A alone/20ms/owned/8": "holds"}},
		{"overlap", 1.10, nil, map[string]string{
			"H self w3": "disagrees", "H reference w1": "disagrees", "P inplace i8 4": "disagrees"}},
		{"within band", 1.02, nil, map[string]string{"H self w8": "agrees"}},
		{"mixed", 1, func(m *WMix) {
			for i := range m.Ratios {
				if m.Ratios[i].Of == "w3" && m.Ratios[i].Basis == BasisSelf && m.Ratios[i].SMs <= 4 {
					m.Ratios[i].Ratio = Spread{1.05, 1.05, 1.05}
				}
			}
		}, map[string]string{"P self w3 4": "disagrees", "P self w3 12": "agrees", "H self w3": "agrees"}},
		{"straddles", 1, func(m *WMix) {
			for i := range m.Ratios {
				if m.Ratios[i].Of == "w8" && m.Ratios[i].Basis == BasisSelf {
					m.Ratios[i].Ratio = Spread{1.05, 0.99, 1.08}
				}
			}
		}, map[string]string{"P self w8 4": "unresolved", "H self w8": "unresolved"}},
		{"anchor off", 1, func(m *WMix) {
			for i := range m.Rows {
				if m.Rows[i].Arm == "alone/20ms/stream/8" {
					m.Rows[i].Rate.Median *= 1.05
				}
			}
		}, map[string]string{"A alone/20ms/stream/8": "fails", "P reference w3 8": "no verdict", "H reference w3": "unresolved", "H self w3": "agrees"}},
		{"cached", 1, func(m *WMix) {
			for i := range m.Rows {
				if strings.HasPrefix(m.Rows[i].Arm, OwnedCached+"/") {
					m.Rows[i].Rate.Median = 230
				}
			}
		}, map[string]string{"C0 cached/20ms/w3/4": "fails", "P self w3 4": "no verdict", "H self w3": "unresolved"}},
		{"window", 1, func(m *WMix) {
			for i := range m.Rows {
				if m.Rows[i].Arm == "alone/400ms/w16/12" {
					m.Rows[i].Rate.Median *= 1.2
				}
			}
		}, map[string]string{"C1 window alone/20ms/w16/12": "fails", "P self w8 12": "no verdict", "P self w8 16": "agrees", "H self w8": "agrees"}},
		{"tally", 1, func(m *WMix) {
			for i := range m.Rows {
				if m.Rows[i].Work == "w8" {
					m.Rows[i].WriteFraction = 0.24
				}
			}
		}, map[string]string{"W tally w8": "fails", "H self w8": "unresolved", "H self w3": "agrees"}},
		{"spills", 1, func(m *WMix) {
			for i := range m.Works {
				if m.Works[i].Kernel == WMixKernel {
					m.Works[i].LoopStores = 0
				}
			}
		}, map[string]string{"K bw_wmix": "fails", "K bw_stream": "holds", "H self w3": "unresolved", "A alone/20ms/stream/8": "holds"}},
		{"census", 1, func(m *WMix) { m.Census[1].Max++ }, map[string]string{"W census w3": "fails", "H self w3": "unresolved"}},
		{"noise", 1, func(m *WMix) { m.AA[0].Ratio.Median = 0.97 }, map[string]string{"AA aa/20ms/w3/4": "fails", "H self w1": "unresolved", "P self w1 4": "no verdict"}},
	}
	for _, tt := range tests {
		m := wmixFrom(synthWMix(5, tt.k))
		if tt.mutate != nil {
			tt.mutate(&m)
		}
		got := verdicts(m)
		for k, want := range tt.want {
			if got[k] != want {
				t.Errorf("%s: %s = %q, want %q", tt.name, k, got[k], want)
			}
		}
	}
}

func TestWMixBandOf(t *testing.T) {
	tests := []struct {
		r    Spread
		want string
	}{
		{Spread{1, 0.9, 1.1}, "agrees"},
		{Spread{1.0279, 1, 1.1}, "agrees"},
		{Spread{1.03, 1.001, 1.06}, "disagrees"},
		{Spread{0.96, 0.9, 0.99}, "disagrees"},
		{Spread{1.03, 0.99, 1.06}, "unresolved"},
	}
	for _, tt := range tests {
		if got := WMixBandOf(tt.r); got != tt.want {
			t.Errorf("WMixBandOf(%+v) = %q, want %q", tt.r, got, tt.want)
		}
	}
}

func TestWMixRoundTrip(t *testing.T) {
	m := wmixFrom(synthWMix(5, 1))
	enc, err := m.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeWMix(enc)
	if err != nil {
		t.Fatal(err)
	}
	again, err := got.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if string(again) != string(enc) {
		t.Error("record changed in a round trip")
	}
}

func TestDecodeWMixMutated(t *testing.T) {
	tests := []func(*WMix){
		func(m *WMix) { m.Version++ },
		func(m *WMix) { m.Works[2].Mask++ },
		func(m *WMix) { m.Works[3].Stores = 2 },
		func(m *WMix) { m.Works[0].SliceBytes = int64(m.Device.L2Bytes) },
		func(m *WMix) { m.Works = m.Works[1:] },
		func(m *WMix) { m.Rows[0].ReadBytes = 1 },
		func(m *WMix) {
			for i := range m.Rows {
				if m.Rows[i].Work == "w3" {
					m.Rows[i].WrittenBytes++
					return
				}
			}
		},
		func(m *WMix) { m.Rows[0].Arm = "alone/20ms/stream/5" },
		func(m *WMix) { m.Census[0].Expected++ },
		func(m *WMix) { m.Census = nil },
		func(m *WMix) { m.AA = nil },
		func(m *WMix) { m.Ratios = append(m.Ratios, m.Ratios[0]) },
		func(m *WMix) { m.Ratios[0].Basis = "other" },
		func(m *WMix) { m.Host.Before = "/abs/host-before.txt" },
		func(m *WMix) { m.Deviations = nil },
		func(m *WMix) { m.OwnedCubinSHA256 = "" },
		func(m *WMix) { m.PreregisteredAt = "/abs/prereg.txt" },
	}
	for i, f := range tests {
		m := wmixFrom(synthWMix(5, 1))
		f(&m)
		if _, err := m.Encode(); err == nil {
			t.Errorf("mutation %d: encoded", i)
		}
	}
	if _, err := DecodeWMix([]byte(`{"version":` + strconv.Itoa(WMixVersion) + `,"extra":1}`)); err == nil {
		t.Error("unknown field decoded")
	}
}
