package bwprobe

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func shapeSizes() ShapeSizes {
	return ShapeSizes{StrideBytes: 1 << 20, Group: 2, NarrowBlocks: 3, CachedCols: 2, ShortNS: 2e7, LongNS: 4e8, OnceNS: 2e9}
}

func TestShapePlan(t *testing.T) {
	z := ShapeSizes{StrideBytes: 32 << 20, Group: 2, NarrowBlocks: 6, CachedCols: 16, ShortNS: 2e7, LongNS: 4e8, OnceNS: 2e9}
	arms, err := ShapePlan(8, 6, z)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, a := range arms {
		names = append(names, a.Name)
		p := a.Parts[0]
		wantBlocks := 1
		if p.Work == ShapeNarrow {
			wantBlocks = 6
		}
		if a.BlocksPerSM != wantBlocks || a.StrideBytes != z.StrideBytes || (a.Passes == 1) != strings.HasPrefix(a.Name, "once/") {
			t.Errorf("%s: %d blocks per SM, stride %d, passes %d", a.Name, a.BlocksPerSM, a.StrideBytes, a.Passes)
		}
		if (a.Kind == KindAA) != strings.HasPrefix(a.Name, "aa/") || p.Restrict != ByGreen || p.SMs != 8*p.Units {
			t.Errorf("%s: kind %s, part %+v", a.Name, a.Kind, p)
		}
	}
	want := []string{
		"alone/20ms/mix/8", "alone/20ms/wide/8", "alone/20ms/narrow/8", "aa/20ms/narrow/8",
		"alone/20ms/mix/16", "alone/20ms/wide/16", "alone/20ms/narrow/16",
		"alone/20ms/mix/24", "alone/20ms/wide/24", "alone/20ms/narrow/24",
		"alone/20ms/mix/32", "alone/20ms/wide/32", "alone/20ms/narrow/32",
		"alone/20ms/mix/40", "alone/20ms/wide/40", "alone/20ms/narrow/40",
		"alone/20ms/mix/48", "alone/20ms/wide/48", "alone/20ms/narrow/48", "aa/20ms/narrow/48",
		"alone/400ms/wide/8", "alone/400ms/narrow/8", "alone/400ms/wide/16", "alone/400ms/narrow/16",
		"alone/400ms/wide/24", "alone/400ms/narrow/24", "alone/400ms/wide/32", "alone/400ms/narrow/32",
		"alone/400ms/wide/40", "alone/400ms/narrow/40", "alone/400ms/wide/48", "alone/400ms/narrow/48",
		"once/once/wide/8", "once/once/narrow/8", "once/once/wide/16", "once/once/narrow/16",
		"once/once/wide/24", "once/once/narrow/24", "once/once/wide/32", "once/once/narrow/32",
		"once/once/wide/40", "once/once/narrow/40", "once/once/wide/48", "once/once/narrow/48",
		"cached/20ms/wide/8", "cached/20ms/narrow/8", "cached/20ms/wide/16", "cached/20ms/narrow/16",
	}
	if !reflect.DeepEqual(names, want) {
		t.Errorf("ShapePlan names\n got %v\nwant %v", names, want)
	}
	extent := func(name string) uint64 {
		for _, a := range arms {
			if a.Name == name {
				return ShapeExtent(a)
			}
		}
		t.Fatalf("no arm %s", name)
		return 0
	}
	tests := []struct {
		arm  string
		want uint64
	}{
		{"alone/20ms/mix/48", 48 << 28},                                   // 48 slices of 256 MiB
		{"alone/20ms/narrow/48", 144 << 28},                               // 288 blocks of 128 MiB, two to a 256 MiB run
		{"alone/20ms/wide/8", 4 << 28},                                    // 8 blocks of 128 MiB
		{"cached/20ms/narrow/16", 96*16*StreamColBytes + 7*z.StrideBytes}, // 96 blocks side by side
		{"cached/20ms/wide/8", 8*16*StreamColBytes + 7*z.StrideBytes},
	}
	for _, tt := range tests {
		if got := extent(tt.arm); got != tt.want {
			t.Errorf("ShapeExtent(%s) = %d, want %d", tt.arm, got, tt.want)
		}
	}
	for _, a := range arms {
		group, gstride := ShapeGeometry(a)
		if a.Parts[0].Work == ShapeMix && (group != 1 || gstride != StreamLoads*z.StrideBytes) ||
			a.Parts[0].Work != ShapeMix && a.Kind != KindAA && !strings.HasPrefix(a.Name, "cached/") && (group != 2 || a.SliceChunks*StreamColBytes*group != z.StrideBytes) {
			t.Errorf("%s: group %d, gstride %d, cols %d", a.Name, group, gstride, a.SliceChunks)
		}
	}
	for _, bad := range []ShapeSizes{
		{StrideBytes: 32 << 20, Group: 3, NarrowBlocks: 6, CachedCols: 16, ShortNS: 2e7, LongNS: 4e8, OnceNS: 2e9},   // regions do not divide
		{StrideBytes: 32 << 20, Group: 2, NarrowBlocks: 0, CachedCols: 16, ShortNS: 2e7, LongNS: 4e8, OnceNS: 2e9},   // no blocks
		{StrideBytes: 32 << 20, Group: 2, NarrowBlocks: 6, CachedCols: 1024, ShortNS: 2e7, LongNS: 4e8, OnceNS: 2e9}, // cached overflow
		{StrideBytes: 32 << 20, Group: 2, NarrowBlocks: 6, CachedCols: 16, ShortNS: 2e7, LongNS: 2e7, OnceNS: 2e9},   // long not longer
	} {
		if _, err := ShapePlan(8, 6, bad); err == nil {
			t.Errorf("ShapePlan(%+v) succeeded", bad)
		}
	}
}

func TestShapeBand(t *testing.T) {
	tests := []struct {
		r    float64
		want string
	}{
		{0.85, "beyond"}, {0.905, "accounts"}, {0.93, "accounts"}, {0.955, "accounts"}, {0.96, "partial"},
		{0.975, "refutes"}, {1.00, "refutes"}, {1.025, "refutes"}, {1.03, "faster"},
	}
	for _, tt := range tests {
		if got := ShapeBand(tt.r); got != tt.want {
			t.Errorf("ShapeBand(%v) = %q, want %q", tt.r, got, tt.want)
		}
	}
}

// synthShape returns samples of every shape arm over the given processes
// on a device of 6 units of 4 SMs: every stream 220 alone and once, 400
// cached, and the narrow shape at ratio times that but cached; odd
// processes read the narrow shape at skew times more.
func synthShape(processes int, ratio, skew float64) []Sample {
	arms, err := ShapePlan(4, 6, shapeSizes())
	if err != nil {
		panic(err)
	}
	var out []Sample
	for p := range processes {
		for i, a := range Order(arms, p) {
			part := a.Parts[0]
			rate := 220.0
			switch {
			case strings.HasPrefix(a.Name, OwnedCached+"/"):
				rate = 400
			case part.Work == ShapeNarrow:
				rate *= ratio
				if p%2 == 1 {
					rate *= skew
				}
			}
			var seen, blocks []int
			for k := range part.SMs {
				seen = append(seen, k)
				blocks = append(blocks, a.BlocksPerSM)
			}
			x := Sample{Arm: a.Name, Kind: a.Kind, Process: p, Rep: i / len(arms), WindowNS: a.WindowNS,
				Parts: []Measured{{Part: part, Rate: rate * (1 + float64(p)/1000), SMsSeen: seen, BlocksPerSM: blocks}}}
			out = append(out, x)
		}
	}
	return out
}

func shapeFrom(samples []Sample) Shape {
	m := validMix()
	s := Shape{Version: ShapeVersion, Scope: Scope, Device: m.Device, Conditions: m.Conditions, Green: m.Green,
		Preregistered: strings.Repeat("c", 64), PreregisteredAt: "nvidia/x/cudaprobe/bwprobe/testdata/shape-prereg.txt",
		Method: "synthetic",
		TwoStage: TwoStageStep{PTXSHA256: strings.Repeat("1", 64), Source: "synthetic", Threads: NarrowThreads, GridBlocks: 8192,
			Registers: 40, BlocksPerSM: 3, MaxThreadsPerSM: 1536, MaxBlocksPerSM: 32, RegistersPerSM: 65536},
		Shapes: []ShapeSpec{
			{Shape: ShapeMix, Kernel: StreamKernel, Threads: WideThreads, BlocksPerSM: 1, Registers: 60, Occupancy: 1, LoopLoads: 8,
				Group: 1, SliceBytes: 8 << 20, StrideBytes: 1 << 20, RateUnit: ReadBytesPerSecond, Method: "mix"},
			{Shape: ShapeWide, Kernel: ShapeWideKernel, Threads: WideThreads, BlocksPerSM: 1, Registers: 60, Occupancy: 1, LoopLoads: 8,
				Group: 2, SliceBytes: 4 << 20, CachedSliceBytes: 8 << 10, StrideBytes: 1 << 20, RateUnit: ReadBytesPerSecond, Method: "wide"},
			{Shape: ShapeNarrow, Kernel: ShapeNarrowKernel, Threads: NarrowThreads, BlocksPerSM: 3, Registers: 40, Occupancy: 3, LoopLoads: 8,
				Group: 2, SliceBytes: 4 << 20, CachedSliceBytes: 8 << 10, StrideBytes: 1 << 20, RateUnit: ReadBytesPerSecond, Method: "narrow"},
		},
		Matched: []string{"threads"}, NotMatched: []string{"work"},
		PriorSHA256: strings.Repeat("d", 64),
		Host:        HostState{Before: "host-before.txt", After: "host-after.txt", BeforeSHA256: strings.Repeat("2", 64), AfterSHA256: strings.Repeat("3", 64)},
		NotMeasured: []string{"other devices"}, Deviations: []string{}, Provenance: m.Provenance,
		MixSourceSHA256: MixSourceSHA256(), MixCubinSHA256: strings.Repeat("e", 64), FillSourceSHA256: OwnedSourceSHA256()}
	s.Rows, s.AA, s.Ratios, s.Order = ReduceShape(samples)
	s.Verdicts = JudgeShape(s, m)
	return s
}

func validShape() Shape { return shapeFrom(synthShape(5, 1, 1)) }

func TestReduceShape(t *testing.T) {
	s := shapeFrom(synthShape(5, 0.93, 1))
	if len(s.Rows) != 48 || len(s.AA) != 2 || len(s.Ratios) != 18 || len(s.Order) != 3 {
		t.Fatalf("%d rows, %d A/A, %d ratios, %d order", len(s.Rows), len(s.AA), len(s.Ratios), len(s.Order))
	}
	for _, r := range s.Rows {
		want := 1
		if r.Shape == ShapeNarrow {
			want = 3
		}
		if r.BlocksPerSM != [2]int{want, want} || r.N != 5 || len(r.SMsSeen) != r.SMs {
			t.Errorf("%+v", r)
		}
	}
	for _, r := range s.Ratios {
		want := 0.93
		if r.Of == RatioWideMix {
			want = 1
		}
		if d := r.Ratio.Median - want; d > 1e-9 || d < -1e-9 || r.N != 5 {
			t.Errorf("ratio %+v, want median %v", r, want)
		}
	}
	for _, a := range s.AA {
		if a.Ratio != (Spread{1, 1, 1}) || !strings.HasPrefix(a.Of, "alone/20ms/narrow/") {
			t.Errorf("A/A %+v", a)
		}
	}
	if o := s.Order[0]; o.Of != RatioNarrowMix || o.N != 12 || o.Even.Median-o.Odd.Median > 1e-9 {
		t.Errorf("order %+v", o)
	}
}

func TestJudgeShape(t *testing.T) {
	verdicts := func(s Shape) map[string]string {
		out := make(map[string]string)
		for _, v := range JudgeShape(s, validMix()) {
			out[v.Rule+" "+v.Arm] = v.Verdict
		}
		return out
	}
	scale := func(s *Shape, arm string, by float64) {
		for i := range s.Rows {
			if s.Rows[i].Arm == arm {
				r := &s.Rows[i].Rate
				r.Median, r.Min, r.Max = r.Median*by, r.Min*by, r.Max*by
				return
			}
		}
		t.Fatalf("no row %s", arm)
	}
	ratio := func(s *Shape, of string, sms int, v float64) {
		for i := range s.Ratios {
			if s.Ratios[i].Of == of && s.Ratios[i].SMs == sms {
				s.Ratios[i].Ratio = Spread{v, v, v}
				return
			}
		}
		t.Fatalf("no ratio %s at %d", of, sms)
	}
	tests := []struct {
		name    string
		samples []Sample
		mutate  func(*Shape)
		want    map[string]string
	}{
		{"no effect", synthShape(5, 1, 1), func(*Shape) {}, map[string]string{
			"A alone/20ms/mix/4": "holds", "A alone/20ms/mix/24": "holds", "K narrow bw_shape_narrow": "holds",
			"C0 narrow cached/20ms/narrow/8": "holds", "C1 window alone/20ms/narrow/12": "holds",
			"fact alone/20ms/narrow/24": "fact", "fact alone/20ms/mix/16": "fact", "AA aa/20ms/narrow/4": "holds",
			"O narrow/mix": "holds", "R narrow/mix 8": "refutes", "R wide/mix 8": "refutes", "H narrow/mix": "refuted",
		}},
		{"shape accounts", synthShape(5, 0.93, 1), func(*Shape) {}, map[string]string{
			"R narrow/mix 4": "accounts", "R narrow/wide 24": "accounts", "R wide/mix 24": "refutes", "H narrow/mix": "supported",
			"C1 window alone/20ms/narrow/4": "holds", "fact alone/20ms/narrow/4": "fact",
		}},
		{"one count off", synthShape(5, 1, 1), func(s *Shape) { ratio(s, RatioNarrowMix, 12, 0.96) }, map[string]string{
			"R narrow/mix 12": "partial", "H narrow/mix": "refuted",
		}},
		{"two counts off", synthShape(5, 1, 1), func(s *Shape) {
			ratio(s, RatioNarrowMix, 12, 0.96)
			ratio(s, RatioNarrowMix, 16, 0.93)
		}, map[string]string{"R narrow/mix 16": "accounts", "H narrow/mix": "unresolved"}},
		{"anchor off", synthShape(5, 1, 1), func(s *Shape) { scale(s, "alone/20ms/mix/24", 1.03) }, map[string]string{
			"A alone/20ms/mix/24": "fails", "fact alone/20ms/mix/8": "no fact", "R narrow/mix 8": "no verdict", "H narrow/mix": "disqualified",
		}},
		{"cached reads as DRAM", synthShape(5, 1, 1), func(s *Shape) { scale(s, "cached/20ms/narrow/4", 1.3/1.8) }, map[string]string{
			"C0 narrow cached/20ms/narrow/4": "fails", "fact alone/20ms/narrow/8": "no fact", "fact alone/20ms/wide/8": "fact",
			"R narrow/mix 8": "no verdict", "R wide/mix 8": "refutes", "H narrow/mix": "unresolved",
		}},
		{"long window reads more", synthShape(5, 1, 1), func(s *Shape) { scale(s, "alone/400ms/narrow/16", 1.06) }, map[string]string{
			"C1 window alone/20ms/narrow/16": "fails", "fact alone/20ms/narrow/16": "no fact", "R narrow/mix 16": "no verdict",
			"H narrow/mix": "refuted",
		}},
		{"windowed over once", synthShape(5, 1, 1), func(s *Shape) { scale(s, "once/once/wide/8", 0.9) }, map[string]string{
			"C1 once alone/20ms/wide/8": "fails", "fact alone/20ms/wide/8": "no fact", "R narrow/wide 8": "no verdict",
		}},
		{"kernel spills", synthShape(5, 1, 1), func(s *Shape) { s.Shapes[2].LocalBytes = 16 }, map[string]string{
			"K narrow bw_shape_narrow": "fails", "fact alone/20ms/narrow/4": "no fact", "H narrow/mix": "unresolved",
		}},
		{"loop loads not read", synthShape(5, 1, 1), func(s *Shape) { s.Shapes[1].LoopLoads = -1 }, map[string]string{
			"K wide bw_shape_wide": "fails", "fact alone/20ms/wide/4": "no fact", "H narrow/mix": "refuted",
		}},
		{"A/A drifts", synthShape(5, 1, 1), func(s *Shape) { s.AA[1].Ratio = Spread{0.97, 0.96, 0.98} }, map[string]string{
			"AA aa/20ms/narrow/24": "fails", "R narrow/mix 8": "no verdict", "H narrow/mix": "unresolved",
		}},
		{"order moves the ratio", synthShape(5, 1, 0.97), func(*Shape) {}, map[string]string{
			"O narrow/mix": "fails", "R narrow/mix 8": "no verdict", "H narrow/mix": "unresolved",
		}},
		{"missing process", synthShape(5, 1, 1), func(s *Shape) {
			for i := range s.Rows {
				if s.Rows[i].Arm == "alone/20ms/narrow/20" {
					s.Rows[i].N = 4
				}
			}
		}, map[string]string{"fact alone/20ms/narrow/20": "no fact", "R narrow/mix 20": "no verdict", "H narrow/mix": "refuted"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := shapeFrom(tt.samples)
			tt.mutate(&s)
			got := verdicts(s)
			for k, v := range tt.want {
				if got[k] != v {
					t.Errorf("%q = %q, want %q", k, got[k], v)
				}
			}
		})
	}
}

func TestShapeRoundTrip(t *testing.T) {
	s := validShape()
	data, err := s.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeShape(data)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, s) {
		t.Error("round trip changed the shape record")
	}
	for _, n := range []int{0, len(data) / 2, len(data) - 3} {
		if _, err := DecodeShape(data[:n]); err == nil {
			t.Errorf("a shape record cut to %d bytes decoded", n)
		}
	}
}

func TestDecodeShapeMutated(t *testing.T) {
	row := func(s *Shape, arm string) *ShapeRow {
		for i := range s.Rows {
			if s.Rows[i].Arm == arm {
				return &s.Rows[i]
			}
		}
		panic("no row " + arm)
	}
	drop := func(s *Shape, role string) {
		var rows []ShapeRow
		for _, r := range s.Rows {
			if r.Role != role {
				rows = append(rows, r)
			}
		}
		s.Rows = rows
	}
	tests := []struct {
		name   string
		mutate func(*Shape)
	}{
		{"version", func(s *Shape) { s.Version = 2 }},
		{"no preregistration", func(s *Shape) { s.Preregistered = "" }},
		{"two-stage step of 1024 threads", func(s *Shape) { s.TwoStage.Threads = 1024 }},
		{"two-stage step without PTX digest", func(s *Shape) { s.TwoStage.PTXSHA256 = "" }},
		{"two-stage occupancy past the thread limit", func(s *Shape) { s.TwoStage.MaxThreadsPerSM = 512 }},
		{"narrow blocks other than the two-stage step's", func(s *Shape) { s.TwoStage.BlocksPerSM = 4 }},
		{"narrow of 1024 threads", func(s *Shape) { s.Shapes[2].Threads = WideThreads }},
		{"slice within reach of L2", func(s *Shape) { s.Shapes[2].SliceBytes = int64(s.Device.L2Bytes) }},
		{"cached slices overflow L2", func(s *Shape) { s.Shapes[2].CachedSliceBytes = int64(s.Device.L2Bytes) / 8 }},
		{"mix with a cached arm", func(s *Shape) {
			r := row(s, "cached/20ms/wide/4")
			r.Shape, r.Arm = ShapeMix, "cached/20ms/mix/4"
		}},
		{"mix over the long window", func(s *Shape) {
			r := row(s, "alone/400ms/wide/4")
			r.Shape, r.Arm = ShapeMix, "alone/400ms/mix/4"
		}},
		{"unknown shape", func(s *Shape) { s.Shapes[1].Shape = "tall" }},
		{"no wide shape", func(s *Shape) { s.Shapes = append(s.Shapes[:1], s.Shapes[2]) }},
		{"no matched list", func(s *Shape) { s.Matched = nil }},
		{"row repeated", func(s *Shape) { s.Rows = append(s.Rows, s.Rows[0]) }},
		{"name and window disagree", func(s *Shape) { row(s, "alone/20ms/narrow/4").WindowNS = 4e8 }},
		{"unknown role", func(s *Shape) { r := row(s, "alone/20ms/narrow/4"); r.Role, r.Arm = "warm", "warm/20ms/narrow/4" }},
		{"fewer SMs seen", func(s *Shape) { r := row(s, "alone/20ms/narrow/8"); r.SMsSeen = r.SMsSeen[1:] }},
		{"an SM short of blocks", func(s *Shape) { row(s, "alone/20ms/narrow/8").BlocksPerSM = [2]int{2, 3} }},
		{"a wide SM of two blocks", func(s *Shape) { row(s, "alone/20ms/wide/8").BlocksPerSM = [2]int{1, 2} }},
		{"rate median under min", func(s *Shape) { r := row(s, "once/once/narrow/4"); r.Rate.Median = r.Rate.Min / 2 }},
		{"no once arm", func(s *Shape) { drop(s, OwnedOnce) }},
		{"no cached arm", func(s *Shape) { drop(s, OwnedCached) }},
		{"no A/A", func(s *Shape) { s.AA = nil }},
		{"A/A against itself", func(s *Shape) { s.AA[0].Of = s.AA[0].Arm }},
		{"ratio repeated", func(s *Shape) { s.Ratios = append(s.Ratios, s.Ratios[0]) }},
		{"no reported ratio on every SM", func(s *Shape) {
			var rs []ShapeRatio
			for _, r := range s.Ratios {
				if r.Of != RatioNarrowMix || r.SMs != s.Device.SMs {
					rs = append(rs, r)
				}
			}
			s.Ratios = rs
		}},
		{"order without odd half", func(s *Shape) { s.Order[0].Odd = Spread{} }},
		{"no verdicts", func(s *Shape) { s.Verdicts = nil }},
		{"no prior", func(s *Shape) { s.PriorSHA256 = "" }},
		{"host state at a path", func(s *Shape) { s.Host.Before = "/tmp/host-before.txt" }},
		{"host state without digest", func(s *Shape) { s.Host.AfterSHA256 = "" }},
		{"other compute present but none counted", func(s *Shape) { s.Host.OtherCompute = true }},
		{"deviations not a list", func(s *Shape) { s.Deviations = nil }},
		{"dirty commit", func(s *Shape) { s.Provenance.Commit = "abc+dirty" }},
		{"no mix CUBIN", func(s *Shape) { s.MixCubinSHA256 = "" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := validShape()
			tt.mutate(&s)
			data, err := json.Marshal(s)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeShape(data); err == nil {
				t.Error("decoded")
			}
		})
	}
}
