package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
)

func TestProjectToRecordedDeviceWork(t *testing.T) {
	// Two 20 us compute kernels with a 100 us space between them.
	// A sample can overlap either kernel, another copy, or both.
	const gapStart, gapEnd = 1_020_000, 1_120_000
	activity := func(subtype string, peer bool, start, end uint64, id int) *profile.Sample {
		s := microKernelSample(subtype, 9, start, end, id)
		s.Label["subtype"] = []string{subtype}
		if peer {
			s.NumLabel["copy_kind"] = []int64{int64(cupti.ActivityMemcpyKindPtop)}
		}
		return s
	}
	tests := []struct {
		name                         string
		activities                   []*profile.Sample
		wantIdle, wantCopy, wantComm int64
	}{
		{
			name: "copy fills gap",
			activities: []*profile.Sample{
				activity("memcpy", false, gapStart, gapEnd, 3),
			},
			wantCopy: 100_000,
		},
		{
			name: "overlapping copies and memset",
			activities: []*profile.Sample{
				activity("memcpy", false, gapStart-5_000, gapStart+30_000, 3),
				activity("memcpy", false, gapStart+10_000, gapStart+40_000, 4),
				activity("memset", false, gapEnd-20_000, gapEnd+5_000, 5),
			},
			wantIdle: 40_000, wantCopy: 60_000,
		},
		{
			name: "peer overlap only charged once",
			activities: []*profile.Sample{
				activity("memcpy", true, gapStart+20_000, gapEnd, 3),
				activity("memcpy", false, gapStart, gapStart+60_000, 4),
			},
			wantCopy: 60_000, wantComm: 80_000,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := decodeCapture(2, 20_000, 100_000)
			c.Profile.Sample = append(c.Profile.Sample, tt.activities...)
			r := &Report{}
			if err := r.ProjectTo(c, "gb300"); err != nil {
				t.Fatal(err)
			}
			p := r.Target
			// The aggregate 100 us non-kernel interval is partitioned into
			// exposed transfer, exposed communication and actual device idle.
			if p.IdleNanos != tt.wantIdle || p.TransferNanos != tt.wantCopy || p.CommNanos != tt.wantComm ||
				p.ProjectedNanos != p.FloorNanos+100_000 || p.Launches != 2 || p.MeanGapNanos != tt.wantIdle {
				t.Errorf("projection = %+v, want idle %d, transfer %d, communication %d",
					p, tt.wantIdle, tt.wantCopy, tt.wantComm)
			}
			if tt.wantIdle == 0 && (p.Remedy != "none" ||
				!strings.Contains(r.Items[0].Finding, "exposed device copies and fills")) {
				t.Errorf("projection = %+v, finding %q, want copy accounting and no idle remedy", p, r.Items[0].Finding)
			}
		})
	}
}
