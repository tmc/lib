package capturefiles

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestMissingModuleCode(t *testing.T) {
	tests := []struct {
		name   string
		status string
		want   string
	}{
		{
			name:   "no status",
			status: ``,
			want:   "",
		},
		{
			name:   "every module stored",
			status: `{"status":{"modules":[{"module_id":21,"size":10,"file":"m.cubin","stored":true}]}}`,
			want:   "",
		},
		{
			name: "agent dropped modules",
			status: `{"status":{"modules":[
				{"module_id":21,"size":3000000,"file":"m.cubin","stored":true},
				{"module_id":23,"size":120980400,"stored":false,"reason":"over per-module budget"},
				{"module_id":80,"size":2000000,"stored":false,"reason":"over total module budget"},
				{"module_id":84,"size":1000000,"stored":false,"reason":"over total module budget"}]}}`,
			want: "3 loaded modules, 124.0 MB: 2 over total module budget (3.0 MB), 1 over per-module budget (121.0 MB)",
		},
		{
			name:   "capture omitted a cubin",
			status: `{"omitted_files":[{"name":"kernels.cubin","bytes":999,"reason":"exceeds capture file budget of 67108864 bytes"},{"name":"capture.journal","bytes":5,"reason":"exceeds capture file budget"}]}`,
			want:   "1 loaded module, 0.0 MB: 1 exceeds capture file budget of 67108864 bytes (0.0 MB)",
		},
		{
			name:   "dropped for another reason",
			status: `{"status":{"modules":[{"module_id":23,"size":10,"stored":false,"reason":"unreadable"}]}}`,
			want:   "",
		},
		{
			name: "over-file-bytes cubin in both modules and omitted_files is counted once",
			status: `{"status":{
				"modules":[{"module_id":7,"size":2000000,"file":"module-0000-id7.cubin","stored":false,"reason":"exceeds capture file budget of 1000000 bytes"}],
				"omitted_files":[{"name":"worker-process-1000-1-module-0000-id7.cubin","bytes":2000000,"reason":"exceeds capture file budget of 1000000 bytes"}]
			}}`,
			want: "1 loaded module, 2.0 MB: 1 exceeds capture file budget of 1000000 bytes (2.0 MB)",
		},
		{
			name: "over-file-bytes cubin with cleared module file deduplicates by driver id",
			status: `{"status":{
				"modules":[{"module_id":9,"size":3000000,"stored":false,"reason":"exceeds capture file budget of 1000000 bytes"}],
				"omitted_files":[{"name":"worker-process-1000-1-module-0000-id9.cubin","bytes":3000000,"reason":"exceeds capture file budget of 1000000 bytes"}]
			}}`,
			want: "1 loaded module, 3.0 MB: 1 exceeds capture file budget of 1000000 bytes (3.0 MB)",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &cudaprof.Capture{Files: map[string][]byte{}}
			if tt.status != "" {
				cap.Files["capture-status.json"] = []byte(tt.status)
			}
			if got := DescribeMissingCode(MissingModuleCode(cap)); got != tt.want {
				t.Errorf("DescribeMissingCode = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestDescribeMissingLaunches(t *testing.T) {
	missing := []MissingCode{
		{Module: 23, Bytes: 121e6, Reason: "over per-module budget"},
		{Module: 87, Bytes: 1e6, Reason: "over total module budget"},
		{Module: 88, Bytes: 2e6, Reason: "over total module budget"},
	}
	tests := []struct {
		name     string
		missing  []MissingCode
		launches *ModuleLaunches
		want     string
	}{
		{"no timeline", missing, nil, ""},
		{"no launches", missing, &ModuleLaunches{}, ""},
		{
			name:     "none ran",
			missing:  missing,
			launches: &ModuleLaunches{Total: 5, ByModule: map[uint32]int{21: 5}},
			want:     "no launch names any of those modules",
		},
		{
			name:     "some ran",
			missing:  missing,
			launches: &ModuleLaunches{Total: 9, ByModule: map[uint32]int{21: 5, 87: 2, 88: 2}},
			want:     "2 of those modules (3.0 MB) ran captured kernel launches",
		},
		{
			name:     "launches name no module",
			missing:  missing,
			launches: &ModuleLaunches{Total: 3904, ByModule: map[uint32]int{87: 5, 88: 5}, Unnamed: 3739, Graph: 3495},
			want:     "2 of those modules (3.0 MB) ran captured kernel launches; 3739 of 3904 launches (3495 in CUDA graphs) name no module and may have run from the others",
		},
		{
			name:     "no named launch reached them",
			missing:  missing,
			launches: &ModuleLaunches{Total: 10, ByModule: map[uint32]int{21: 4}, Unnamed: 6},
			want:     "no launch names any of those modules; 6 of 10 launches name no module and may have run from any of them",
		},
		{
			name:     "one module ran",
			missing:  missing[:1],
			launches: &ModuleLaunches{Total: 4, ByModule: map[uint32]int{23: 4}},
			want:     "it ran captured kernel launches",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := DescribeMissingLaunches(tt.missing, tt.launches); got != tt.want {
				t.Errorf("DescribeMissingLaunches = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestModuleCodeAccounting(t *testing.T) {
	cap := &cudaprof.Capture{Files: map[string][]byte{
		"capture-status.json": []byte(`{"status":{
			"module_code":{
				"budget_bytes":134217728,
				"max_entry_bytes":16777216,
				"filter":"flash_attn|moe",
				"active_modules_only":true,
				"total_modules":584,
				"total_bytes":769000000,
				"stored_modules":12,
				"stored_bytes":42300000,
				"skipped_by_filter_modules":570,
				"skipped_by_filter_bytes":718200000,
				"skipped_by_budget_modules":2,
				"skipped_by_budget_bytes":8500000
			},
			"modules":[
				{"module_id":1,"size":1000000,"stored":false,"reason":"skipped by active-module filter"},
				{"module_id":2,"size":8500000,"stored":false,"reason":"over total module budget"}
			]
		}}`),
	}}
	got := ReadModuleCodeAccounting(cap)
	if got == nil {
		t.Fatal("ReadModuleCodeAccounting returned nil")
	}
	if got.TotalModules != 584 || got.StoredModules != 12 || got.SkippedByFilterModules != 570 || got.SkippedByBudgetModules != 2 {
		t.Fatalf("accounting = %+v", got)
	}
	desc := DescribeModuleCodeAccounting(got)
	want := "stored 12/584 modules (42.3 MB, budget 134.2 MB); skipped 570 by filter (718.2 MB, active modules only, filter /flash_attn|moe/), skipped 2 by budget (8.5 MB)"
	if desc != want {
		t.Errorf("DescribeModuleCodeAccounting = %q, want %q", desc, want)
	}
	if filt := FilteredModuleCode(cap); len(filt) != 1 || filt[0].Module != 1 {
		t.Errorf("FilteredModuleCode = %+v, want module 1", filt)
	}
	if miss := MissingModuleCode(cap); len(miss) != 1 || miss[0].Module != 2 {
		t.Errorf("MissingModuleCode = %+v, want module 2", miss)
	}
}
