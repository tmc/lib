package sfuprobe

import (
	"math"
	"os"
	"strings"
	"testing"
)

func readFixture(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile("testdata/sfu.sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestSource(t *testing.T) {
	tests := []struct {
		name          string
		op            string
		chains, iters int
		want          []string // substrings
		wantN         string   // substring that must occur Unroll*chains times
		wantErr       bool
	}{
		{name: "ex2", op: "ex2", chains: 8, iters: 256,
			want:  []string{"void __launch_bounds__(1024) sfu_ex2(float* sink, u64* stamps, float seed)", "i < 256;", "#pragma unroll 1", "%%globaltimer", "clock64()", "sum += a7;"},
			wantN: `"ex2.approx.ftz.f32 %0, %0;"`},
		{name: "fma", op: "fma", chains: 2, iters: 1,
			want:  []string{"sfu_fma(", `: "+f"(a1) : "f"(b), "f"(c));`},
			wantN: `"fma.rn.f32 %0, %0, %1, %2;"`},
		{name: "tanh", op: "tanh", chains: 1, iters: 4, wantN: `"tanh.approx.f32 %0, %0;"`},
		{name: "rcp", op: "rcp", chains: 32, iters: 4, wantN: `"rcp.approx.ftz.f32 %0, %0;"`},
		{name: "unknown op", op: "sin", chains: 1, iters: 1, wantErr: true},
		{name: "no chains", op: "ex2", chains: 0, iters: 1, wantErr: true},
		{name: "too many chains", op: "ex2", chains: 33, iters: 1, wantErr: true},
		{name: "no iters", op: "ex2", chains: 1, iters: 0, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src, err := Source(tt.op, tt.chains, tt.iters)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Source: err = %v, want error %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			for _, w := range tt.want {
				if !strings.Contains(src, w) {
					t.Errorf("source lacks %q", w)
				}
			}
			if got, want := strings.Count(src, tt.wantN), Unroll*tt.chains; got != want {
				t.Errorf("source has %d of %s, want %d", got, tt.wantN, want)
			}
			if strings.Contains(src, "%!") {
				t.Errorf("source has a formatting error:\n%s", src)
			}
		})
	}
}

func TestCountOps(t *testing.T) {
	tests := []struct {
		name string
		sass string
		want map[string]int
	}{
		{"empty", "", map[string]int{}},
		{"plain", "        /*0060*/                   MUFU.EX2 R2, R2 ;", map[string]int{"MUFU.EX2": 1}},
		{"predicated", "        /*0070*/               @!P1 FMUL R2, R2, 0.5 ;\n        /*0180*/                @P0 BRA `(.L_x_0) ;",
			map[string]int{"FMUL": 1, "BRA": 1}},
		{"uniform predicate", "        /*0080*/              @!UP0 FFMA R2, R2, R3, R4 ;", map[string]int{"FFMA": 1}},
		{"modifiers", "        /*0170*/                   ISETP.NE.AND P0, PT, R3, 0x100, PT ;", map[string]int{"ISETP.NE.AND": 1}},
		{"no semicolon space", "        /*00f0*/                   BRA `(.L_x_0);", map[string]int{"BRA": 1}},
		{"not instructions", ".L_x_0:\n\t.section\t.text.sfu_ex2\n//------ .text.sfu_ex2 ---\nsfu_ex2:", map[string]int{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := CountOps(tt.sass)
			if len(got) != len(tt.want) {
				t.Fatalf("CountOps = %v, want %v", got, tt.want)
			}
			for k, v := range tt.want {
				if got[k] != v {
					t.Errorf("CountOps[%s] = %d, want %d (all %v)", k, got[k], v, got)
				}
			}
		})
	}
}

func TestCount(t *testing.T) {
	mix := map[string]int{"MUFU.EX2": 3, "MUFU.EX2.FTZ": 2, "MUFU.EX2X": 7, "MUFU.RCP": 1, "FFMA": 4, "FFMA2": 5}
	tests := []struct {
		opcode string
		want   int
	}{
		{"MUFU.EX2", 5},
		{"MUFU.RCP", 1},
		{"MUFU.TANH", 0},
		{"FFMA", 4},
	}
	for _, tt := range tests {
		if got := Count(mix, tt.opcode); got != tt.want {
			t.Errorf("Count(%s) = %d, want %d", tt.opcode, got, tt.want)
		}
	}
}

func TestLoopCheck(t *testing.T) {
	sass := readFixture(t)
	tests := []struct {
		kernel  string
		op      string
		ptx     int
		want    int    // Opcode instructions per trip
		wantMix string // FormatMix of the loop
		wantErr string
	}{
		{"sfu_ex2", "ex2", 16, 16, "MUFU.EX2=16 BRA=1 IADD3=1 ISETP.NE.AND=1", ""},
		{"sfu_fma", "fma", 16, 16, "FFMA=16 BRA=1 IADD3=1 ISETP.NE.AND=1", ""},
		{"sfu_ex2_split", "ex2", 16, 16, "FMUL=32 FSETP.GEU.AND=16 MUFU.EX2=16 BRA=1 IADD3=1 ISETP.NE.AND=1", ""},
		{"sfu_ex2", "fma", 16, 0, "", "loop has no FFMA"},
		{"sfu_nomufu", "ex2", 16, 0, "", "loop has no MUFU.EX2"},
		{"sfu_unrolled", "ex2", 16, 0, "", "trips unknown"},
		{"sfu_ex2", "ex2", 12, 16, "", ""}, // a count that is not a multiple is kept
	}
	for _, tt := range tests {
		t.Run(tt.kernel+"/"+tt.op, func(t *testing.T) {
			loop, err := Loop(sass, tt.kernel)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasPrefix(loop, ".L_x_") || !strings.Contains(loop, "BRA") {
				t.Errorf("loop does not run from label to branch:\n%s", loop)
			}
			mix := CountOps(loop)
			if tt.wantMix != "" {
				if got := FormatMix(mix); got != tt.wantMix {
					t.Errorf("mix = %s, want %s", got, tt.wantMix)
				}
			}
			op, err := Lookup(tt.op)
			if err != nil {
				t.Fatal(err)
			}
			got, err := Check(op, mix, tt.ptx)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Check = %d, %v; want error containing %q", got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("Check = %d, %v; want %d", got, err, tt.want)
			}
		})
	}
}

func TestLoopErrors(t *testing.T) {
	sass := readFixture(t)
	if _, err := Loop(sass, "sfu_missing"); err == nil {
		t.Error("Loop of a missing function: no error")
	}
	noLoop := "sfu_x:\n        /*0000*/                   EXIT ;\n"
	if _, err := Loop(noLoop, "sfu_x"); err == nil {
		t.Error("Loop of a function without a loop: no error")
	}
	fwd := "sfu_x:\n        /*0000*/                @P0 BRA `(.L_x_1) ;\n.L_x_1:\n        /*0010*/                   EXIT ;\n"
	if _, err := Loop(fwd, "sfu_x"); err == nil {
		t.Error("Loop of a function with only a forward branch: no error")
	}
}

// stamps returns the stamps of blocks, each {t0, t1, c0, c1, smid+1}.
func stamps(blocks ...[Words]uint64) []uint64 {
	var s []uint64
	for _, b := range blocks {
		s = append(s, b[:]...)
	}
	return s
}

func TestAnalyze(t *testing.T) {
	tests := []struct {
		name      string
		stamps    []uint64
		threads   int
		perThread float64
		want      Launch
		wantErr   bool
	}{
		{
			name: "one block per SM",
			// 128 threads of 1000 instructions: 128000 per SM, over
			// 8000 and 16000 clocks.
			stamps:    stamps([Words]uint64{100, 4100, 0, 8000, 1}, [Words]uint64{200, 4200, 50, 16050, 2}),
			threads:   128,
			perThread: 1000,
			want:      Launch{Blocks: 2, SMs: 2, PerSMCycle: 12, MinSM: 8, MaxSM: 16, SpanNS: 4100, PerSecond: 256000 / 4100.0 * 1e9, MHz: 3000},
		},
		{
			name: "two blocks on one SM",
			// The SM's clocks run from the first start to the last end.
			stamps:    stamps([Words]uint64{0, 1000, 100, 2100, 5}, [Words]uint64{0, 1000, 1100, 4100, 5}),
			threads:   10,
			perThread: 100,
			want:      Launch{Blocks: 2, SMs: 1, Shared: 1, PerSMCycle: 0.5, MinSM: 0.5, MaxSM: 0.5, SpanNS: 1000, PerSecond: 2000 / 1000.0 * 1e9, MHz: 4000},
		},
		{name: "no stamps", stamps: stamps([Words]uint64{1, 2, 3, 4, 0}), threads: 1, perThread: 1, wantErr: true},
		{name: "time backward", stamps: stamps([Words]uint64{5, 2, 3, 4, 1}), threads: 1, perThread: 1, wantErr: true},
		{name: "clock backward", stamps: stamps([Words]uint64{1, 2, 9, 4, 1}), threads: 1, perThread: 1, wantErr: true},
		{name: "no clocks", stamps: stamps([Words]uint64{1, 2, 4, 4, 1}), threads: 1, perThread: 1, wantErr: true},
		{name: "short", stamps: []uint64{1, 2, 3}, threads: 1, perThread: 1, wantErr: true},
		{name: "empty", threads: 1, perThread: 1, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Analyze(tt.stamps, tt.threads, tt.perThread)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Analyze: err = %v, want error %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if !near(got.PerSecond, tt.want.PerSecond) {
				t.Errorf("PerSecond = %g, want %g", got.PerSecond, tt.want.PerSecond)
			}
			got.PerSecond, tt.want.PerSecond = 0, 0
			if got != tt.want {
				t.Errorf("Analyze = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func near(a, b float64) bool { return math.Abs(a-b) <= 1e-9*math.Max(math.Abs(a), math.Abs(b)) }

func TestRatio(t *testing.T) {
	rs := []Result{
		{Op: "fma", PerSMCycle: 120}, {Op: "fma", PerSMCycle: 128}, {Op: "fma", PerSMCycle: 126},
		{Op: "ex2", PerSMCycle: 16}, {Op: "ex2", PerSMCycle: 15}, {Op: "ex2", PerSMCycle: 31.5},
		{Op: "zero", PerSMCycle: 0},
	}
	tests := []struct {
		op, base string
		want     float64
		wantErr  bool
	}{
		{"ex2", "fma", 16.0 / 126, false},
		{"fma", "ex2", 126.0 / 16, false},
		{"tanh", "fma", 0, true},
		{"ex2", "tanh", 0, true},
		{"ex2", "zero", 0, true},
	}
	for _, tt := range tests {
		got, err := Ratio(rs, tt.op, tt.base)
		if (err != nil) != tt.wantErr || !near(got, tt.want) {
			t.Errorf("Ratio(%s, %s) = %g, %v; want %g, error %v", tt.op, tt.base, got, err, tt.want, tt.wantErr)
		}
	}
}

func TestSummarize(t *testing.T) {
	rs := []Result{
		{Op: "ex2", Chains: 8, Opcode: "MUFU.EX2", PerSMCycle: 16, Mix: map[string]int{"MUFU.EX2": 128}},
		{Op: "ex2", Chains: 1, Opcode: "MUFU.EX2", PerSMCycle: 4},
		{Op: "ex2", Chains: 8, Opcode: "MUFU.EX2", PerSMCycle: 14},
		{Op: "ex2", Chains: 8, Opcode: "MUFU.EX2", PerSMCycle: 15},
	}
	rows := Summarize(rs)
	if len(rows) != 2 {
		t.Fatalf("Summarize = %d rows, want 2", len(rows))
	}
	if r := rows[0]; r.Chains != 8 || r.N != 3 || r.Median != 15 || r.Min != 14 || r.Max != 16 || r.Mix != "MUFU.EX2=128" {
		t.Errorf("row 0 = %+v", r)
	}
	if r := rows[1]; r.Chains != 1 || r.N != 1 || r.Median != 4 {
		t.Errorf("row 1 = %+v", r)
	}
	var w strings.Builder
	if err := Fprint(&w, rows); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(w.String(), "per SM per clock") || strings.Count(w.String(), "\n") != 3 {
		t.Errorf("Fprint:\n%s", w.String())
	}
}

func TestMedian(t *testing.T) {
	tests := []struct {
		v    []float64
		want float64
	}{
		{nil, 0},
		{[]float64{3}, 3},
		{[]float64{3, 1, 2}, 2},
		{[]float64{4, 1, 3, 2}, 2.5},
	}
	for _, tt := range tests {
		if got := Median(tt.v); got != tt.want {
			t.Errorf("Median(%v) = %g, want %g", tt.v, got, tt.want)
		}
	}
}
