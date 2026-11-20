package advise

import (
	"encoding/hex"
	"os"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestRecordedDynamicSharedOccupancy(t *testing.T) {
	sample := func(bytes string) *profile.Sample {
		return &profile.Sample{Label: map[string][]string{"subtype": {"kernel"}, "name": {"k"}, "smem": {bytes}}}
	}
	cap := &obsprofcore.Capture{
		SystemInfo: &obsprofcore.SystemInfo{SMArch: "GB20B"},
		Profile:    &profile.Profile{Sample: []*profile.Sample{sample("65536")}},
	}
	if got := archFromParsedPTX(cap, parsedPTX{}); got != "sm_121" {
		t.Fatalf("architecture: %q", got)
	}
	k := kernelResource{KernelResourceInfo: sass.KernelResourceInfo{Name: "k", Registers: 32, ReqNTID: [3]int{256, 1, 1}}}
	var report Report
	auditCUBINResourceOccupancyWithPTX(cap, &report, []kernelResource{k}, nil, nil, nil, parsedPTX{})
	for _, item := range report.Items {
		if item.Rule == "occupancy" && strings.Contains(item.Finding, "recorded dynamic shared memory is 65536 bytes/block") {
			cap.Profile.Sample = append(cap.Profile.Sample, sample("0"))
			if n, ok := dynamicSharedByKernel(cap.Profile)["k"]; ok {
				t.Fatalf("conflicting amounts produced %d", n)
			}
			return
		}
	}
	t.Fatalf("missing launch-derived occupancy finding: %+v", report.Items)
}

func TestCodeSizeUsesTimedELFText(t *testing.T) {
	raw, err := os.ReadFile("../../../isa/sass/testdata/align/align.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	image, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatal(err)
	}
	var report Report
	images := []kernelImage{{file: "align", cubin: image}}
	times := map[string]int64{"scale4": 10}
	auditCodeSize(&report, images, times, nil, 1)
	if len(report.Items) != 1 || report.Items[0].Location.Kernel != "scale4" {
		t.Fatalf("got %+v", report.Items)
	}
	report.Items = nil
	auditCodeSize(&report, images, times, nil, ^uint64(0))
	if len(report.Items) != 0 {
		t.Fatalf("unexpected findings: %+v", report.Items)
	}
	auditCodeSize(&report, images, nil, nil, 1)
	if len(report.Items) != 0 {
		t.Fatalf("untimed code got findings: %+v", report.Items)
	}
}

func TestRepeatedGraphInstantiation(t *testing.T) {
	success := true
	events := []timeline.GraphEvent{
		{Kind: "create", Journal: "worker", Graph: 1, Success: &success},
		{Kind: "instantiate", Journal: "worker", Graph: 1, Executable: 2, Success: &success},
		{Kind: "instantiate", Journal: "worker", Graph: 1, Executable: 3, Success: &success},
	}
	var report Report
	auditGraphInstantiations(&report, events[:2])
	if len(report.Items) != 0 {
		t.Fatal("single instantiation reported")
	}
	auditGraphInstantiations(&report, events)
	if len(report.Items) != 1 || report.Items[0].Rule != "repeated-graph-instantiation" {
		t.Fatalf("got %+v", report.Items)
	}
}

func TestStreamSerializationRequiresOrderingReceipts(t *testing.T) {
	r := timeline.Records{Activities: []timeline.Activity{
		{Journal: "j", Sequence: 100, Subtype: "kernel", Correlation: 4, Context: 1, Stream: 1, Start: 30, End: 40},
		{Journal: "j", Sequence: 101, Subtype: "kernel", Correlation: 7, Context: 1, Stream: 2, Start: 50, End: 60},
	}}
	var report Report
	auditStreamSerialization(&report, r)
	if len(report.Items) != 0 {
		t.Fatal("timing alone established ordering")
	}
	success := true
	for i, e := range []timeline.DependencyEvent{
		{Kind: "create_stream", Stream: 1, Flags: 1},
		{Kind: "create_stream", Stream: 2, Flags: 1},
		{Kind: "create_event", Event: 3},
		{Kind: "launch", Stream: 1},
		{Kind: "event_record", Stream: 1, Event: 3},
		{Kind: "event_wait", Stream: 2, Event: 3},
		{Kind: "launch", Stream: 2},
	} {
		e.Journal, e.Domain, e.TimestampDomain = "j", "driver", "monotonic"
		e.Context, e.Correlation, e.CallbackID = 1, uint32(i+1), uint32(i+1)
		e.Site, e.Ordinal = "enter", uint64(2*i+1)
		e.Sequence = e.Ordinal
		r.Dependencies = append(r.Dependencies, e)
		e.Site, e.Ordinal, e.Success = "exit", e.Ordinal+1, &success
		e.Sequence = e.Ordinal
		r.Dependencies = append(r.Dependencies, e)
	}
	auditStreamSerialization(&report, r)
	if len(report.Items) != 1 || !strings.Contains(report.Items[0].Finding, "1 cross-stream kernel ordering edges") {
		t.Fatalf("got %+v", report.Items)
	}
}
