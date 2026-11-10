package cudaotlp_test

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func iketRange(loc, region int, start, end uint64) cudaotlp.IKETRange {
	return cudaotlp.IKETRange{LocationID: loc, RegionID: region, StartTs: start, EndTs: end}
}

// appendIKET runs AppendIKETChildSpans on tr under one kernel span and
// checks that the export uses only registered attributes.
func appendIKET(t *testing.T, tr *cudaotlp.IKETTrace) (kernel cudaotlp.Span, stages []cudaotlp.Span) {
	t.Helper()
	in := []cudaotlp.Span{{
		TraceID: dagTraceID,
		SpanID:  dagKernelID,
		Name:    "k",
		Start:   1000,
		End:     2000,
		Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindKernel},
	}}
	out, _, err := cudaotlp.AppendIKETChildSpans(in, dagKernelID, tr, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cudaotlp.InspectExport(out); err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
	return out[0], out[1:]
}

// stageAt names a stage span by its stage, CTA, warp and start.
func stageAt(s cudaotlp.Span) string {
	return fmt.Sprintf("%s/%v/%v@%d", s.Name, s.Attrs["cta_x"], s.Attrs["warp_id"], s.Start)
}

func TestIKETBarrierAttrs(t *testing.T) {
	const (
		rmsnorm = iota + 1
		load
		reduce
		store
	)
	type barrier struct {
		prev  string
		gap   int64
		slack int64
		event bool
	}
	tests := []struct {
		name   string
		ranges []cudaotlp.IKETRange
		want   map[string]barrier
	}{
		{
			// Warp 0 finishes load 50 ns before warp 1 and waits for it
			// at the barrier before block_reduce.
			name: "rmsnorm",
			ranges: []cudaotlp.IKETRange{
				iketRange(0, rmsnorm, 1090, 1350),
				iketRange(0, load, 1100, 1200),
				iketRange(0, reduce, 1260, 1300),
				iketRange(0, store, 1300, 1340),
				iketRange(1, rmsnorm, 1090, 1350),
				iketRange(1, load, 1100, 1250),
				iketRange(1, reduce, 1255, 1300),
				iketRange(1, store, 1300, 1340),
				iketRange(2, rmsnorm, 1090, 1160),
				iketRange(2, load, 1100, 1120),
				iketRange(2, reduce, 1130, 1150),
			},
			want: map[string]barrier{
				"rmsnorm.block_reduce/0/0@1260":     {"rmsnorm.load_sum_sq", 60, 50, true},
				"rmsnorm.block_reduce/0/1@1255":     {"rmsnorm.load_sum_sq", 5, 0, false},
				"rmsnorm.scale_pack_store/0/0@1300": {"rmsnorm.block_reduce", 0, 0, false},
				"rmsnorm.scale_pack_store/0/1@1300": {"rmsnorm.block_reduce", 0, 0, false},
				"rmsnorm.block_reduce/1/0@1130":     {"rmsnorm.load_sum_sq", 10, 0, false},
			},
		},
		{
			// Two loop iterations: each block_reduce waits for the same
			// iteration of load_sum_sq on the other warp, not the latest.
			name: "loop",
			ranges: []cudaotlp.IKETRange{
				iketRange(0, rmsnorm, 1000, 1100),
				iketRange(0, load, 1000, 1010),
				iketRange(0, reduce, 1020, 1030),
				iketRange(0, load, 1040, 1050),
				iketRange(0, reduce, 1070, 1080),
				iketRange(1, rmsnorm, 1000, 1100),
				iketRange(1, load, 1000, 1015),
				iketRange(1, reduce, 1020, 1030),
				iketRange(1, load, 1040, 1065),
				iketRange(1, reduce, 1070, 1080),
			},
			want: map[string]barrier{
				"rmsnorm.block_reduce/0/0@1020": {"rmsnorm.load_sum_sq", 10, 5, false},
				"rmsnorm.load_sum_sq/0/0@1040":  {"rmsnorm.block_reduce", 10, 0, false},
				"rmsnorm.block_reduce/0/0@1070": {"rmsnorm.load_sum_sq", 20, 15, true},
				"rmsnorm.block_reduce/0/1@1020": {"rmsnorm.load_sum_sq", 5, 0, false},
				"rmsnorm.load_sum_sq/0/1@1040":  {"rmsnorm.block_reduce", 10, 0, false},
				"rmsnorm.block_reduce/0/1@1070": {"rmsnorm.load_sum_sq", 5, 0, false},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr := &cudaotlp.IKETTrace{
				RegionTable: map[int]string{
					rmsnorm: "rmsnorm",
					load:    "rmsnorm.load_sum_sq",
					reduce:  "rmsnorm.block_reduce",
					store:   "rmsnorm.scale_pack_store",
				},
				LocationTable: map[int]cudaotlp.IKETLocation{
					0: {SM: 0, Block: 0, Warp: 0},
					1: {SM: 0, Block: 0, Warp: 1},
					2: {SM: 1, Block: 1, Warp: 0},
				},
				TimerResolutionNs: 10,
				Launches:          map[string]cudaotlp.IKETLaunch{"0": {KernelName: "k", Ranges: tt.ranges}},
			}
			kernel, stages := appendIKET(t, tr)
			got := make(map[string]barrier)
			var wait int64
			for _, s := range stages {
				prev, ok := s.Attrs["prev_stage"].(string)
				if !ok {
					continue
				}
				b := barrier{
					prev:  prev,
					gap:   s.Attrs["prev_stage_gap_ns"].(int64),
					slack: s.Attrs["cta_barrier_slack_ns"].(int64),
				}
				wait += b.slack
				for _, e := range s.Events {
					if e.Name != "iket_barrier" {
						continue
					}
					b.event = true
					if e.Time != s.Start-uint64(b.gap) || e.Attrs["prev_stage_gap_ns"] != b.gap || e.Attrs["cta_barrier_slack_ns"] != b.slack {
						t.Errorf("%s: iket_barrier event at %d with %v, want at %d", stageAt(s), e.Time, e.Attrs, s.Start-uint64(b.gap))
					}
				}
				got[stageAt(s)] = b
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("barrier attributes:\n got %v\nwant %v", got, tt.want)
			}
			if kernel.Attrs["iket.total_barrier_wait_ns"] != wait {
				t.Errorf("iket.total_barrier_wait_ns = %v, want %d", kernel.Attrs["iket.total_barrier_wait_ns"], wait)
			}
		})
	}
}

func TestIKETWaveAttrs(t *testing.T) {
	type cta struct {
		sm         int
		start, end uint64
	}
	type stage struct {
		wave  int
		delay int64
	}
	tests := []struct {
		name   string
		ctas   []cta // CTA i has cta_x = i
		kernel map[string]any
		stages []stage // by CTA
	}{
		{
			// SM 0 runs a second wave while SMs 1 and 2 sit idle.
			name: "tail",
			ctas: []cta{{0, 1000, 1100}, {1, 1000, 1100}, {2, 1000, 1100}, {0, 1100, 1200}},
			kernel: map[string]any{
				"iket.active_sms":            3,
				"iket.total_ctas":            4,
				"iket.ctas_per_sm_min":       1,
				"iket.ctas_per_sm_max":       2,
				"iket.wave_count":            2,
				"iket.tail_wave_ns":          int64(100),
				"iket.sm_busy_imbalance_pct": 50.0,
				"iket.total_barrier_wait_ns": int64(0),
			},
			stages: []stage{{0, 0}, {0, 0}, {0, 0}, {1, 100}},
		},
		{
			// Every SM runs two waves; no tail.
			name: "full",
			ctas: []cta{{0, 1000, 1100}, {1, 1000, 1100}, {0, 1100, 1200}, {1, 1100, 1200}},
			kernel: map[string]any{
				"iket.active_sms":            2,
				"iket.total_ctas":            4,
				"iket.ctas_per_sm_min":       2,
				"iket.ctas_per_sm_max":       2,
				"iket.wave_count":            2,
				"iket.tail_wave_ns":          int64(0),
				"iket.sm_busy_imbalance_pct": 0.0,
				"iket.total_barrier_wait_ns": int64(0),
			},
			stages: []stage{{0, 0}, {0, 0}, {1, 100}, {1, 100}},
		},
		{
			// Every SM runs two waves, but SM 1 finishes 30 ns early.
			name: "ragged",
			ctas: []cta{{0, 1000, 1100}, {1, 1000, 1100}, {0, 1100, 1200}, {1, 1100, 1170}},
			kernel: map[string]any{
				"iket.active_sms":            2,
				"iket.total_ctas":            4,
				"iket.ctas_per_sm_min":       2,
				"iket.ctas_per_sm_max":       2,
				"iket.wave_count":            2,
				"iket.tail_wave_ns":          int64(30),
				"iket.sm_busy_imbalance_pct": imbalancePct(200, 170),
				"iket.total_barrier_wait_ns": int64(0),
			},
			stages: []stage{{0, 0}, {0, 0}, {1, 100}, {1, 100}},
		},
		{
			// SM 0's second CTA starts past the midpoint of the first,
			// before it ends: a second wave.
			name: "midpoint",
			ctas: []cta{{0, 1000, 1100}, {0, 1060, 1160}, {1, 1000, 1100}},
			kernel: map[string]any{
				"iket.active_sms":            2,
				"iket.total_ctas":            3,
				"iket.ctas_per_sm_min":       1,
				"iket.ctas_per_sm_max":       2,
				"iket.wave_count":            2,
				"iket.tail_wave_ns":          int64(100),
				"iket.sm_busy_imbalance_pct": imbalancePct(160, 100),
				"iket.total_barrier_wait_ns": int64(0),
			},
			stages: []stage{{0, 0}, {1, 60}, {0, 0}},
		},
		{
			// Two co-resident CTAs on SM 0 share a wave; the second
			// starts 10 ns late.
			name: "coresident",
			ctas: []cta{{0, 1000, 1100}, {0, 1010, 1110}, {1, 1000, 1080}},
			kernel: map[string]any{
				"iket.active_sms":            2,
				"iket.total_ctas":            3,
				"iket.ctas_per_sm_min":       1,
				"iket.ctas_per_sm_max":       2,
				"iket.wave_count":            1,
				"iket.tail_wave_ns":          int64(0),
				"iket.sm_busy_imbalance_pct": imbalancePct(110, 80),
				"iket.total_barrier_wait_ns": int64(0),
			},
			stages: []stage{{0, 0}, {0, 10}, {0, 0}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr := &cudaotlp.IKETTrace{
				RegionTable:       map[int]string{1: "body"},
				LocationTable:     make(map[int]cudaotlp.IKETLocation),
				TimerResolutionNs: 1,
			}
			var ranges []cudaotlp.IKETRange
			for i, c := range tt.ctas {
				tr.LocationTable[i] = cudaotlp.IKETLocation{SM: c.sm, Block: i}
				ranges = append(ranges, iketRange(i, 1, c.start, c.end))
			}
			tr.Launches = map[string]cudaotlp.IKETLaunch{"0": {KernelName: "k", Ranges: ranges}}
			kernel, stages := appendIKET(t, tr)
			for k, want := range tt.kernel {
				if got := kernel.Attrs[k]; got != want {
					t.Errorf("%s = %v (%T), want %v (%T)", k, got, got, want, want)
				}
			}
			if got := cudaotlp.IKETWaveAttrs(stages); !reflect.DeepEqual(got, tt.kernel) {
				t.Errorf("IKETWaveAttrs = %v, want %v", got, tt.kernel)
			}
			if len(stages) != len(tt.stages) {
				t.Fatalf("got %d stage spans, want %d", len(stages), len(tt.stages))
			}
			for _, s := range stages {
				want := tt.stages[s.Attrs["cta_x"].(int)]
				got := stage{s.Attrs["wave_index"].(int), s.Attrs["cta_start_delay_ns"].(int64)}
				if got != want {
					t.Errorf("%s: wave_index, cta_start_delay_ns = %v, want %v", stageAt(s), got, want)
				}
			}
		})
	}
}

// imbalancePct returns the percentage by which the largest of busy exceeds
// their mean, computed at run time as IKETWaveAttrs does.
func imbalancePct(busy ...float64) float64 {
	var sum, most float64
	for _, b := range busy {
		sum += b
		most = max(most, b)
	}
	return (most/(sum/float64(len(busy))) - 1) * 100
}

func TestIKETWaveAttrsNoStages(t *testing.T) {
	spans := []cudaotlp.Span{{Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "sm_id": 0}}}
	if got := cudaotlp.IKETWaveAttrs(spans); got != nil {
		t.Errorf("IKETWaveAttrs(kernel span) = %v, want nil", got)
	}
}
