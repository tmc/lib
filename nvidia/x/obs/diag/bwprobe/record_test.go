package bwprobe

import (
	"bytes"
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

func validRecord() Record {
	r := Record{
		Version: RecordVersion, Scope: Scope,
		Device: Device{Name: "test device", ComputeCapability: "9.0", SMs: 16, L2Bytes: 1 << 20},
		Conditions: Conditions{CUDADriver: 13000, NVRTC: "13.0", Platform: "linux/arm64", Processes: 5, Reps: 2,
			LeadNS: 2e6, WindowNS: 2e7, OtherComputeProcesses: 0},
		Green:  Green{Granule: 2, Groups: 8, Unit: 4, Pools: "contiguous driver groups"},
		Method: "synthetic",
		Works: []WorkSpec{
			{Work: WorkDRAM, Kernel: CopyKernel, RateUnit: BytesPerSecond, WorkingSetBytes: 8 << 20, CodeBytes: 1024, Method: "copy"},
			{Work: WorkL2, Kernel: CopyKernel, RateUnit: BytesPerSecond, WorkingSetBytes: 256 << 10, CodeBytes: 1024, Method: "copy"},
			{Work: WorkFMA, Kernel: FMAKernel, RateUnit: FLOPPerSecond, CodeBytes: 768, Method: "fma"},
		},
		NotMeasured: []string{"any other device"},
		Provenance: Provenance{Commit: "09b201f70", Date: time.Date(2026, 11, 13, 0, 0, 0, 0, time.UTC), Raw: "samples.jsonl",
			RawSHA256: strings.Repeat("a", 64), SourceSHA256: SourceSHA256(), CubinSHA256: strings.Repeat("b", 64)},
	}
	r.Alone, r.Pairs, r.Streams, r.AA = Reduce(synth(5))
	return r
}

func TestRecordRoundTrip(t *testing.T) {
	r := validRecord()
	data, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeRecord(data)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, r) {
		t.Errorf("round trip changed the record:\n got %+v\nwant %+v", got, r)
	}
	if a, ok := got.Lookup(WorkDRAM, ByGreen, 8); !ok || a.SMs != 8 {
		t.Errorf("Lookup = %+v, %v", a, ok)
	}
	if _, ok := got.Lookup(WorkDRAM, ByGreen, 9); ok {
		t.Error("Lookup found an arm that was not measured")
	}
}

func TestDecodeRecordTruncated(t *testing.T) {
	data, err := validRecord().Encode()
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{0, 1, len(data) / 3, len(data) / 2, len(data) - 3} {
		if _, err := DecodeRecord(data[:n]); err == nil {
			t.Errorf("a record cut to %d of %d bytes decoded", n, len(data))
		}
	}
}

func TestDecodeRecordMutated(t *testing.T) {
	pair := func(r *Record, work string) *Pair {
		for i := range r.Pairs {
			if r.Pairs[i].A.Work == work {
				return &r.Pairs[i]
			}
		}
		panic("no pair of " + work)
	}
	tests := []struct {
		name   string
		mutate func(*Record)
	}{
		{"version", func(r *Record) { r.Version = 2 }},
		{"scope", func(r *Record) { r.Scope = "valid everywhere" }},
		{"no SMs", func(r *Record) { r.Device.SMs = 0 }},
		{"no L2", func(r *Record) { r.Device.L2Bytes = 0 }},
		{"no processes", func(r *Record) { r.Conditions.Processes = 0 }},
		{"no window", func(r *Record) { r.Conditions.WindowNS = 0 }},
		{"groups past the device", func(r *Record) { r.Green.Groups = 9 }},
		{"unit not whole groups", func(r *Record) { r.Green.Unit = 5 }},
		{"unit under a group", func(r *Record) { r.Green.Granule, r.Green.Groups, r.Green.Unit = 8, 2, 4 }},
		{"no method", func(r *Record) { r.Method = "" }},
		{"no pools", func(r *Record) { r.Green.Pools = "" }},
		{"no code bytes", func(r *Record) { r.Works[0].CodeBytes = 0 }},
		{"alone fewer SMs seen than blocks", func(r *Record) { r.Alone[3].SMsSeen = r.Alone[3].SMsSeen[1:] }},
		{"alone SMs seen not ascending", func(r *Record) { s := r.Alone[3].SMsSeen; s[0], s[1] = s[1], s[0] }},
		{"alone SM off the device", func(r *Record) { s := r.Alone[3].SMsSeen; s[len(s)-1] = 16 }},
		{"pair sides share an SM", func(r *Record) {
			p := pair(r, WorkDRAM)
			p.A.SMsSeen = []int{0, 1, 2, p.B.SMsSeen[0]}
		}},
		{"wrong rate unit", func(r *Record) { r.Works[2].RateUnit = BytesPerSecond }},
		{"work twice", func(r *Record) { r.Works = append(r.Works, r.Works[0]) }},
		{"no DRAM work", func(r *Record) { r.Works = r.Works[1:] }},
		{"no alone", func(r *Record) { r.Alone = nil }},
		{"no pairs", func(r *Record) { r.Pairs = nil }},
		{"alone twice", func(r *Record) { r.Alone = append(r.Alone, r.Alone[0]) }},
		{"alone off the device", func(r *Record) { r.Alone[0].SMs = 17 }},
		{"alone green not whole groups", func(r *Record) {
			for i := range r.Alone {
				if r.Alone[i].Restrict == ByGreen {
					r.Alone[i].SMs = 6
					return
				}
			}
		}},
		{"alone more processes than ran", func(r *Record) { r.Alone[0].N = 6 }},
		{"alone median under min", func(r *Record) { r.Alone[0].Rate.Median = r.Alone[0].Rate.Min / 2 }},
		{"alone zero rate", func(r *Record) { r.Alone[0].Rate = Spread{} }},
		{"pair side no ratio", func(r *Record) { pair(r, WorkL2).A.OfAlone = Spread{} }},
		{"pair second side not DRAM", func(r *Record) { pair(r, WorkL2).B.Work = WorkL2 }},
		{"pair past the groups", func(r *Record) { pair(r, WorkL2).B.SMs = 16 }},
		{"overlap over one", func(r *Record) { pair(r, WorkL2).Overlap.Max = 1.2 }},
		{"same-unit pair without a sum", func(r *Record) { pair(r, WorkDRAM).Sum = nil }},
		{"fma pair with a sum", func(r *Record) { s := Spread{1, 1, 1}; pair(r, WorkFMA).Sum = &s }},
		{"l2 pair with a union ratio", func(r *Record) { s := Spread{1, 1, 1}; pair(r, WorkL2).OfUnion = &s }},
		{"dram pair without a union ratio", func(r *Record) { pair(r, WorkDRAM).OfUnion = nil }},
		{"no streams of 2", func(r *Record) {
			var keep []Streams
			for _, x := range r.Streams {
				if x.Launches != 2 {
					keep = append(keep, x)
				}
			}
			r.Streams = keep
		}},
		{"streams launches not shares", func(r *Record) { r.Streams[1].Launches = 3 }},
		{"streams not covering the groups", func(r *Record) { r.Streams[1].Shares = r.Streams[1].Shares[:1]; r.Streams[1].Launches = 1 }},
		{"streams equal flag wrong", func(r *Record) { r.Streams[0].Equal = false }},
		{"streams share not DRAM", func(r *Record) { r.Streams[1].Shares[0].Work = WorkL2 }},
		{"streams shares share an SM", func(r *Record) {
			x := &r.Streams[len(r.Streams)-1]
			x.Shares[1].SMsSeen = slices.Clone(x.Shares[0].SMsSeen)
		}},
		{"streams no total", func(r *Record) { r.Streams[0].Total = Spread{} }},
		{"streams overlap over one", func(r *Record) { r.Streams[0].Overlap.Max = 1.5 }},
		{"no A/A", func(r *Record) { r.AA = AA{} }},
		{"A/A of an arm not measured", func(r *Record) { r.AA.Of = "alone/grid/dram/15" }},
		{"dirty commit", func(r *Record) { r.Provenance.Commit = "09b201f70+dirty" }},
		{"no date", func(r *Record) { r.Provenance.Date = time.Time{} }},
		{"raw is a path", func(r *Record) { r.Provenance.Raw = "/home/someone/samples.jsonl" }},
		{"short digest", func(r *Record) { r.Provenance.RawSHA256 = "abc" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := validRecord()
			tt.mutate(&r)
			data, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeRecord(data); err == nil {
				t.Error("decoded")
			}
			if _, err := r.Encode(); err == nil {
				t.Error("encoded")
			}
		})
	}
}

func TestDecodeRecordStrict(t *testing.T) {
	data, err := validRecord().Encode()
	if err != nil {
		t.Fatal(err)
	}
	extra := bytes.Replace(data, []byte(`"version"`), []byte(`"surprise": 1, "version"`), 1)
	if _, err := DecodeRecord(extra); err == nil {
		t.Error("a record with an unknown field decoded")
	}
	if _, err := DecodeRecord(append(data, []byte("{}")...)); err == nil {
		t.Error("a record followed by more data decoded")
	}
}
