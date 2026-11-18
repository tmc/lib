package cudatimer

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

// sample reads c every period ns, n times, from t0.
func sample(c sys.TestClock, t0, period int64, n int) []uint64 {
	v := make([]uint64, n)
	for i := range v {
		v[i] = c.Device(t0 + int64(i)*period)
	}
	return v
}

func TestStepsTick(t *testing.T) {
	tests := []struct {
		name    string
		reads   [][]uint64
		want    uint64
		wantErr string
	}{
		{"32 ns tick, 7 ns reader", [][]uint64{sample(sys.TestClock{DeviceBase: 1 << 40, TickNs: 32}, 5, 7, 4096)}, 32, ""},
		{"1024 ns tick, 50 ns reader", [][]uint64{sample(sys.TestClock{DeviceBase: 3 << 20, TickNs: 1024}, 0, 50, 4096)}, 1024, ""},
		{"two readers", [][]uint64{
			sample(sys.TestClock{TickNs: 64}, 0, 9, 1000),
			sample(sys.TestClock{TickNs: 64}, 1e6, 13, 1000),
		}, 64, ""},
		// The reader is slower than the tick: every read differs, and
		// the smallest step is the reader's period, not the tick.
		{"reader slower than tick", [][]uint64{sample(sys.TestClock{TickNs: 32}, 0, 100, 4096)}, 0, "tick unresolved"},
		{"backward", [][]uint64{{0, 32, 64, 32, 96}}, 0, "went backward"},
		{"constant", [][]uint64{{5, 5, 5}}, 0, "never moved"},
		// Steps of 64 and 96 with repeats: 64 is not the GCD 32.
		{"step not the gcd", [][]uint64{{0, 0, 64, 64, 160}}, 0, "not the GCD"},
		{"one read", [][]uint64{{7}}, 0, "no steps"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var s Steps
			for _, r := range tt.reads {
				s.Add(r)
			}
			got, err := s.Tick()
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Tick() = %d, %v; want error %q", got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("Tick() = %d, %v; want %d", got, err, tt.want)
			}
		})
	}
}

func TestStepsAlign(t *testing.T) {
	var s Steps
	s.Add(sample(sys.TestClock{DeviceBase: 1 << 30, TickNs: 128}, 0, 7, 500))
	if s.Align != 128 {
		t.Errorf("align %d, want 128", s.Align)
	}
	// An offset of 32 on a 128 ns tick leaves only 32 common.
	s.Add([]uint64{128*5 + 32, 128*6 + 32})
	if s.Align != 32 {
		t.Errorf("align after offset reads %d, want 32", s.Align)
	}
	if s.Readers != 2 || s.Hist[128] == 0 {
		t.Errorf("readers %d, hist %v", s.Readers, s.Hist)
	}
}

// splitRead models reading LO then HI of a 64-bit counter c at times t
// and t+gap.
func splitRead(c sys.TestClock, t, gap int64) uint64 {
	lo := c.Device(t) & math.MaxUint32
	hi := c.Device(t+gap) >> 32
	return hi<<32 | lo
}

// tearRow builds a tear kernel row from reads the way cudatimer.cu does.
func tearRow(reads []uint64, sm int) []uint64 {
	row := make([]uint64, TearRow)
	hi0 := reads[0] >> 32
	var back, fp, fc, maxback uint64
	kept := 0
	for i := 1; i < len(reads); i++ {
		v, prev := reads[i], reads[i-1]
		if v < prev {
			if back == 0 {
				fp, fc = prev, v
			}
			back++
			maxback = max(maxback, prev-v)
		}
		if kept == 0 && v>>32 != hi0 {
			row[8] = reads[max(i-2, 0)]
			row[9] = prev
			kept = 2
		}
		if kept != 0 && kept < TearWindow {
			row[8+kept] = v
			kept++
		}
	}
	row[0], row[1], row[3], row[4], row[5] = uint64(len(reads)), back, fp, fc, maxback
	if kept != 0 {
		row[2] = 1
	}
	row[6], row[7] = uint64(sm+1), uint64(kept)
	return row
}

func TestSummarizeTears(t *testing.T) {
	c := sys.TestClock{DeviceBase: 1<<32 - 10_000, TickNs: 32}
	const period = 40
	reads := func(gap, start int64) []uint64 {
		var v []uint64
		for t := start; t < start+20_000; t += period {
			v = append(v, splitRead(c, t, gap))
		}
		return v
	}
	tests := []struct {
		name string
		rows [][]uint64
		want TearSummary
	}{
		// Reads 0 ns apart cannot straddle the wrap.
		{"atomic", [][]uint64{tearRow(reads(0, 0), 0), tearRow(reads(0, 7), 1)}, TearSummary{Readers: 2, Wrapped: 2}},
		// A 35 ns gap in a 40 ns loop straddles the wrap: the torn read
		// is 2^32 too large and the next steps back.
		{"split", [][]uint64{tearRow(reads(35, 5), 0)}, TearSummary{Readers: 1, Wrapped: 1, Torn: 1, Backward: 1, WindowTorn: 1}},
		// A reader that stops before the wrap is excluded, and an
		// unwritten row is not a reader.
		{"unwrapped", [][]uint64{tearRow(reads(35, -50_000), 3), make([]uint64, TearRow)}, TearSummary{Readers: 1, Unwrapped: 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts, err := DecodeTears(slices.Concat(tt.rows...))
			if err != nil {
				t.Fatal(err)
			}
			got := SummarizeTears(ts)
			got.Reads = 0
			if got != tt.want {
				t.Errorf("got %+v\nwant %+v", got, tt.want)
			}
		})
	}
	if _, err := DecodeTears(make([]uint64, TearRow+1)); err == nil {
		t.Error("ragged buffer decoded")
	}
	bad := make([]uint64, TearRow)
	bad[7] = TearWindow + 1
	if _, err := DecodeTears(bad); err == nil {
		t.Error("oversized window decoded")
	}
}

// TestSummarizeTearsWindowIndependent checks that the window count does not
// just echo the device's count: a row that claims no backward step but
// kept a torn window is caught by the window, and the reverse.
func TestSummarizeTearsWindowIndependent(t *testing.T) {
	c := sys.TestClock{DeviceBase: 1<<32 - 1000, TickNs: 32}
	var v []uint64
	for t := int64(5); t < 2000; t += 40 {
		v = append(v, splitRead(c, t, 35))
	}
	row := tearRow(v, 0)
	row[1] = 0 // device lost the count
	ts, err := DecodeTears(row)
	if err != nil {
		t.Fatal(err)
	}
	if s := SummarizeTears(ts); s.Torn != 0 || s.WindowTorn != 1 {
		t.Errorf("got %+v, want torn 0, window torn 1", s)
	}
}

func TestSeriesGHz(t *testing.T) {
	got := SeriesGHz([]uint64{100, 1000, 2500, 2000, 4900, 3000, 0, 0, 9, 9})
	if want := []float64{2.4, 2.4}; !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestEstimateOffset(t *testing.T) {
	// A peer 300 ns ahead, a 1,000 ns one-way delay out and back, except
	// the best round with 200 ns each way.
	ex := []Exchange{
		{T1: 0, T2: 1300, T3: 2000},
		{T1: 5000, T2: 5500, T3: 5400},
		{T1: 9000, T2: 10300, T3: 11000},
	}
	o, err := EstimateOffset(ex, 32)
	if err != nil {
		t.Fatal(err)
	}
	if o.Offset != 300 || o.RTT != 400 || o.Bound != 232 || o.Rounds != 3 {
		t.Errorf("got %+v", o)
	}
	if !o.Contains(300) || o.Contains(0) {
		t.Errorf("%+v: contains 300 %v, contains 0 %v", o, o.Contains(300), o.Contains(0))
	}
	// Mutant: a peer in step with the reference contains 0.
	ex[1].T2 = 5200
	if o, _ = EstimateOffset(ex, 32); !o.Contains(0) {
		t.Errorf("in-step peer %+v excludes 0", o)
	}
	if _, err := EstimateOffset([]Exchange{{T1: 5, T3: 4}}, 0); err == nil {
		t.Error("reply before send accepted")
	}
	if _, err := EstimateOffset(nil, 0); err == nil {
		t.Error("no exchanges accepted")
	}
}

func TestDecodePings(t *testing.T) {
	buf := make([]uint64, 3*2*PingRow)
	buf[3] = 5 // block 0 on SM 4
	for k := 1; k < 3; k++ {
		for r := range 2 {
			copy(buf[(k*2+r)*PingRow:], []uint64{uint64(10 * r), uint64(10*r + 5), uint64(10*r + 9), uint64(k + 10)})
		}
	}
	ex, sm, err := DecodePings(buf, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sm, []int{4, 10, 11}) || ex[0] != nil || len(ex[2]) != 2 || ex[2][1] != (Exchange{10, 15, 19}) {
		t.Errorf("sm %v, exchanges %v", sm, ex)
	}
	if _, _, err := DecodePings(buf, 3, 3); err == nil {
		t.Error("wrong round count accepted")
	}
}

// releaseBuf builds timer_release output: block b reads at base+offset[b],
// its second warp floor ns later, and block rel releases.
func releaseBuf(base uint64, offset []uint64, floor uint64, rel int) []uint64 {
	var buf []uint64
	for b, o := range offset {
		var r uint64
		if b == rel {
			r = 1
		}
		buf = append(buf, base+o, base+o+floor, uint64(b+1), r)
	}
	return buf
}

func TestSummarizeReleases(t *testing.T) {
	// Block 3 releases and reads first; block 2 is 8,000 ns late.
	off := []uint64{100, 140, 8100, 0, 120}
	buf := slices.Concat(releaseBuf(1e6, off, 20, 3), releaseBuf(2e6, off, 30, 3))
	rs, err := DecodeReleases(buf, 5)
	if err != nil {
		t.Fatal(err)
	}
	s := SummarizeReleases(rs)
	if s.Releases != 2 || s.SMs != 5 {
		t.Errorf("releases %d, SMs %d", s.Releases, s.SMs)
	}
	if !slices.Equal(s.Spread, []float64{8000, 8000}) || !slices.Equal(s.Floor, []float64{20, 30}) {
		t.Errorf("spread %v, floor %v", s.Spread, s.Floor)
	}
	// Others' median is (120+140)/2 = 130.
	if got := s.LateBy(2); got != 7970 {
		t.Errorf("late by %v, want 7970", got)
	}
	if got := s.LateBy(3); !math.IsNaN(got) {
		t.Errorf("releaser late by %v, want NaN", got)
	}
	// Mutant: without the late block, the spread is the 40 ns of the rest.
	off[2] = 110
	rs, _ = DecodeReleases(releaseBuf(1e6, off, 20, 3), 5)
	if s := SummarizeReleases(rs); s.Spread[0] != 40 {
		t.Errorf("spread %v, want 40", s.Spread)
	}

	for _, tt := range []struct {
		name string
		buf  []uint64
	}{
		{"no releaser", releaseBuf(0, []uint64{1, 2}, 0, -1)},
		{"two releasers", slices.Concat(releaseBuf(0, []uint64{1}, 0, 0), releaseBuf(0, []uint64{1}, 0, 0))},
	} {
		if _, err := DecodeReleases(tt.buf, 2); err == nil {
			t.Errorf("%s: decoded", tt.name)
		}
	}
}

func TestMedian(t *testing.T) {
	for _, tt := range []struct {
		v    []float64
		want float64
	}{{[]float64{3, 1, 2}, 2}, {[]float64{4, 1, 3, 2}, 2.5}} {
		if got := Median(tt.v); got != tt.want {
			t.Errorf("Median(%v) = %v, want %v", tt.v, got, tt.want)
		}
	}
	if !math.IsNaN(Median(nil)) {
		t.Error("Median(nil) is not NaN")
	}
}
