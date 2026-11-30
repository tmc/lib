package ptxsync

import "testing"

func TestBulkStoreSchedule(t *testing.T) {
	const prefix = `.entry initialize() {
		.shared .align 16 .b8 data[16];
		.reg .pred %p;
		st.bulk.weak.shared::cta [data], 16, 0;
	`
	for _, tt := range []struct {
		tail string
		want Status
	}{
		{"bar.sync 0; ret; }", Checked},
		{"ret; }", Unknown},
		{"@%p bar.sync 0; ret; }", Unknown},
		{"bar.sync 0, 32; ret; }", Unknown},
		{"cp.async.bulk.wait_group 0; ret; }", Unknown},
	} {
		reports, err := Check([]byte(prefix + tt.tail))
		if err != nil || len(reports) != 1 || reports[0].Status != tt.want {
			t.Errorf("%s: got %+v, %v, want %v", tt.tail, reports, err, tt.want)
		}
	}
}
