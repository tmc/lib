package advise

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestValidityClockTelemetry(t *testing.T) {
	tests := []struct {
		name string
		data ValidityClockThrottle
		want string
	}{
		{"missing", ValidityClockThrottle{}, "telemetry unavailable"},
		{"clocks only", ValidityClockThrottle{StartSMClockMHz: 2411}, "no throttle reasons recorded"},
		{"mask only", ValidityClockThrottle{ThrottleReasonsBitmask: 0x20}, "throttled mask=0x20"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := (Validity{ClockThrottle: test.data}).Normalized().ClockThrottle.Status
			if !strings.HasSuffix(got, "("+test.want+")") {
				t.Fatalf("clock status %q, want suffix %q", got, test.want)
			}
		})
	}
	if got := BuildValidity().ClockThrottle.Status; !strings.HasSuffix(got, "(telemetry unavailable)") {
		t.Fatalf("capture without clock evidence reported %q", got)
	}
}

// TestValidityEdgeClocks checks that the SM clocks a capture reads at its
// capture-range edges reach the validity block from one device, and that
// the status says they are edge readings. The file is the phase
// receipt of a capture of a Kernel Hub kernel on a GB10, less its device UUID.
func TestValidityEdgeClocks(t *testing.T) {
	recorded, err := os.ReadFile("testdata/kernelhub-edge-clocks.json")
	if err != nil {
		t.Fatal(err)
	}
	edges := func(edges string) []byte {
		return []byte(`{"status":{"phase_receipt":{"edges":[` + edges + `]}}}`)
	}
	tests := []struct {
		name       string
		status     []byte
		start, end uint32
		device     string
		want       string
	}{
		{"recorded capture", recorded, 2411, 2411, "0 (NVIDIA GB10)",
			"start=2411MHz end=2411MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 (NVIDIA GB10) at the capture-range edges and may predate the range"},
		// NVML held the idle clock at both edges of a short range.
		{"idle clock", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"name":"NVIDIA GB10","sm_clock_mhz":208}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"name":"NVIDIA GB10","sm_clock_mhz":208}]}}`), 208, 208, "0 (NVIDIA GB10)",
			"start=208MHz end=208MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 (NVIDIA GB10) at the capture-range edges and may predate the range"},
		{"clock fell", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2411}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":1800}]}}`), 2411, 1800, "0",
			"start=2411MHz end=1800MHz"},
		{"first start and last stop", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2400}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":2300}]}},
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2200}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":2100}]}}`), 2400, 2100, "0",
			"start=2400MHz end=2100MHz"},
		{"first device that reports", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"errors":{"sm_clock_mhz":"not supported"}},{"index":1,"sm_clock_mhz":2000}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"errors":{"sm_clock_mhz":"not supported"}},{"index":1,"sm_clock_mhz":1900}]}}`), 2000, 1900, "1",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 1 at the"},
		// Device 0 is read at the start edge only. Its start beside
		// device 1's stop would be a fall that neither device had.
		{"both edges from one device", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2400},{"index":1,"sm_clock_mhz":310}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"errors":{"sm_clock_mhz":"unknown error"}},{"index":1,"sm_clock_mhz":300}]}}`), 310, 300, "1",
			"start=310MHz end=300MHz"},
		{"lowest device read at both edges", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2400},{"index":1,"sm_clock_mhz":1000}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":2300},{"index":1,"sm_clock_mhz":900}]}}`), 2400, 2300, "0",
			"start=2400MHz end=2300MHz"},
		{"devices matched by index", edges(`
			{"edge":"start","gpu":{"devices":[{"index":1,"sm_clock_mhz":1000},{"index":0,"sm_clock_mhz":2400}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":2300},{"index":1,"sm_clock_mhz":900}]}}`), 2400, 2300, "0",
			"start=2400MHz end=2300MHz"},
		{"no device read at both edges", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2400},{"index":1,"errors":{"sm_clock_mhz":"unknown error"}}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"errors":{"sm_clock_mhz":"unknown error"}},{"index":1,"sm_clock_mhz":300}]}}`), 2400, 0, "0",
			"start=2400MHz end=unrecorded "},
		{"reading of 0 MHz", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2411}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":0}]}}`), 2411, 0, "0",
			"start=2411MHz end=unrecorded "},
		{"only readings of 0 MHz", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"name":"NVIDIA GB10","sm_clock_mhz":0}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"name":"NVIDIA GB10","sm_clock_mhz":0}]}}`), 0, 0, "",
			"SwPowerCap=false HwThermalSlowdown=false (telemetry unavailable)"},
		// An edge that is neither a start nor a stop supplies no clock,
		// and its device does not displace one read at a real edge.
		{"edge of another kind", edges(`
			{"edge":"flush","gpu":{"devices":[{"index":0,"sm_clock_mhz":2400}]}},
			{"edge":"start","gpu":{"devices":[{"index":1,"sm_clock_mhz":1000}]}}`), 1000, 0, "1",
			"start=1000MHz end=unrecorded "},
		{"only an edge of another kind", edges(`
			{"edge":"flush","gpu":{"devices":[{"index":0,"sm_clock_mhz":2400}]}}`), 0, 0, "",
			"SwPowerCap=false HwThermalSlowdown=false (telemetry unavailable)"},
		{"stop edge unread", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2411}]}},
			{"edge":"stop","gpu":{"unavailable":"nvml init: library not found"}}`), 2411, 0, "0",
			"start=2411MHz end=unrecorded "},
		{"no reading", edges(`
			{"edge":"start","gpu":{"devices":[{"index":0,"errors":{"sm_clock_mhz":"not supported"}}]}},
			{"edge":"stop"}`), 0, 0, "",
			"SwPowerCap=false HwThermalSlowdown=false (telemetry unavailable)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{Files: map[string][]byte{"capture-status.json": tt.status}}
			got := BuildValidity(cap).ClockThrottle
			if got.StartSMClockMHz != tt.start || got.EndSMClockMHz != tt.end {
				t.Errorf("clocks = %d, %d MHz, want %d, %d", got.StartSMClockMHz, got.EndSMClockMHz, tt.start, tt.end)
			}
			if got.EdgeDevice != tt.device {
				t.Errorf("edge device = %q, want %q", got.EdgeDevice, tt.device)
			}
			if tt.device == "" && !strings.HasSuffix(got.Status, tt.want) {
				t.Errorf("status = %q, want it to end with %q", got.Status, tt.want)
			}
			if !strings.Contains(got.Status, tt.want) {
				t.Errorf("status = %q, want it to contain %q", got.Status, tt.want)
			}
		})
	}
}

// TestValidityLegacyClocks checks that a capture that records its SM
// clocks as start_clocks and end_clocks, the form captures had before they
// recorded edges, keeps them, and that edge readings take precedence.
func TestValidityLegacyClocks(t *testing.T) {
	const (
		legacyStart = `"start_clocks":{"sm_mhz":2411}`
		legacyEnd   = `"end_clocks":{"sm_mhz":1800}`
		edges       = `"edges":[
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2000}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":1900}]}}]`
		startEdge = `"edges":[
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2000}]}}]`
		unreadEdges = `"edges":[
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":0}]}},
			{"edge":"stop","gpu":{"unavailable":"nvml init: library not found"}}]`
		malformedEdges = `"edges":"none"`
	)
	tests := []struct {
		name       string
		receipt    string
		start, end uint32
		device     string
		want       string
	}{
		{"legacy pair", legacyStart + "," + legacyEnd, 2411, 1800, "",
			"start=2411MHz end=1800MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"legacy start only", legacyStart, 2411, 0, "",
			"start=2411MHz end=unrecorded SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"legacy end only", legacyEnd, 0, 1800, "",
			"start=unrecorded end=1800MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"edges win", legacyStart + "," + legacyEnd + "," + edges, 2000, 1900, "0",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
		// One edge reading takes both clocks from the edges: a legacy end
		// beside it could be of another device.
		{"one edge wins", legacyStart + "," + legacyEnd + "," + startEdge, 2000, 0, "0",
			"start=2000MHz end=unrecorded SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
		{"edges without a reading", legacyStart + "," + legacyEnd + "," + unreadEdges, 2411, 1800, "",
			"start=2411MHz end=1800MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"malformed edges", legacyStart + "," + legacyEnd + "," + malformedEdges, 2411, 1800, "",
			"start=2411MHz end=1800MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"neither", `"status":"MEASURED"`, 0, 0, "",
			"start=0MHz end=0MHz SwPowerCap=false HwThermalSlowdown=false (telemetry unavailable)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{Files: map[string][]byte{
				"capture-status.json": []byte(`{"status":{"phase_receipt":{` + tt.receipt + `}}}`),
			}}
			got := BuildValidity(cap).ClockThrottle
			if got.StartSMClockMHz != tt.start || got.EndSMClockMHz != tt.end {
				t.Errorf("clocks = %d, %d MHz, want %d, %d", got.StartSMClockMHz, got.EndSMClockMHz, tt.start, tt.end)
			}
			if got.EdgeDevice != tt.device {
				t.Errorf("edge device = %q, want %q", got.EdgeDevice, tt.device)
			}
			if got.Status != tt.want {
				t.Errorf("status = %q, want %q", got.Status, tt.want)
			}
		})
	}
}
func TestExtractGPUTelemetryClocks(t *testing.T) {
	status := map[string]any{
		"gpu_telemetry": map[string]any{
			"sample_count": float64(4),
			"throttled":    true,
			"devices": []any{
				map[string]any{
					"index":                    float64(0),
					"start_sm_clock_mhz":       float64(2100),
					"end_sm_clock_mhz":         float64(2400),
					"max_sm_clock_mhz":         float64(2522),
					"throttle_reasons_bitmask": float64(0x4),
				},
			},
		},
	}
	start, end, maxClk, mask, ok := extractGPUTelemetryClocks(status)
	if !ok || start != 2100 || end != 2400 || maxClk != 2522 || mask != 0x4 {
		t.Fatalf("extractGPUTelemetryClocks = (%d, %d, %d, 0x%x, %v), want (2100, 2400, 2522, 0x4, true)", start, end, maxClk, mask, ok)
	}
	if _, _, _, _, ok := extractGPUTelemetryClocks(map[string]any{}); ok {
		t.Fatal("extractGPUTelemetryClocks(empty) = ok, want false")
	}
}

// TestValiditySystemInfoClocks checks that a system_info with a maximum
// clock or throttle reasons and no start or end clock does not end the
// clock search: the same capture's telemetry or edges, or a later
// capture, supply the clocks, and the maximum and the reasons are kept.
func TestValiditySystemInfoClocks(t *testing.T) {
	const (
		infoMax   = `"system_info":{"gpu_name":"NVIDIA L4","max_sm_clock_mhz":2522}`
		infoMask  = `"system_info":{"throttle_reasons_bitmask":4}`
		infoStart = `"system_info":{"gpu_name":"NVIDIA L4","start_sm_clock_mhz":2200,"max_sm_clock_mhz":2500}`
		infoBoth  = `"system_info":{"gpu_name":"NVIDIA L4","start_sm_clock_mhz":2200,"end_sm_clock_mhz":2300,"max_sm_clock_mhz":2500}`
		sampled   = `"phase_receipt":{"gpu_telemetry":{"devices":[
			{"index":0,"start_sm_clock_mhz":2100,"end_sm_clock_mhz":2400,"max_sm_clock_mhz":2450}]}}`
		edges = `"phase_receipt":{"edges":[
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2000}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":1900}]}}]}`
		edgeNote = "; clocks are NVML readings of device 0 at the capture-range edges and may predate the range"
	)
	tests := []struct {
		name            string
		statuses        []string
		start, end, max uint32
		device          string
		want            string
	}{
		{"maximum only", []string{infoMax}, 0, 0, 2522, "",
			"start=0MHz end=0MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"maximum only, edges", []string{infoMax + "," + edges}, 2000, 1900, 2522, "0",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)" + edgeNote},
		// Bit 2 of the mask is the software power cap.
		{"throttle reasons only, edges", []string{infoMask + "," + edges}, 2000, 1900, 0, "0",
			"start=2000MHz end=1900MHz SwPowerCap=true HwThermalSlowdown=false (throttled mask=0x4)" + edgeNote},
		{"maximum only, sampled telemetry", []string{infoMax + "," + sampled}, 2100, 2400, 2522, "",
			"start=2100MHz end=2400MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"maximum only, then edges", []string{infoMax, edges}, 2000, 1900, 2522, "0",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)" + edgeNote},
		{"maximum only, then system_info clocks", []string{infoMax, infoBoth}, 2200, 2300, 2522, "",
			"start=2200MHz end=2300MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		// One system_info clock ends the search: an edge clock beside
		// it could be of another device.
		{"one clock, edges", []string{infoStart + "," + edges}, 2200, 0, 2500, "",
			"start=2200MHz end=unrecorded SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"one clock, then edges", []string{infoStart, edges}, 2200, 0, 2500, "",
			"start=2200MHz end=unrecorded SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var caps []*obsprofcore.Capture
			for _, status := range tt.statuses {
				caps = append(caps, &obsprofcore.Capture{Files: map[string][]byte{
					"capture-status.json": []byte(`{"status":{` + status + `}}`),
				}})
			}
			got := BuildValidity(caps...).ClockThrottle
			if got.StartSMClockMHz != tt.start || got.EndSMClockMHz != tt.end || got.MaxSMClockMHz != tt.max {
				t.Errorf("clocks = %d, %d, max %d MHz, want %d, %d, max %d", got.StartSMClockMHz, got.EndSMClockMHz, got.MaxSMClockMHz, tt.start, tt.end, tt.max)
			}
			if got.EdgeDevice != tt.device {
				t.Errorf("edge device = %q, want %q", got.EdgeDevice, tt.device)
			}
			if got.Status != tt.want {
				t.Errorf("status = %q, want %q", got.Status, tt.want)
			}
		})
	}
}

// TestValidityClockSources checks which record supplies the clocks when a
// capture holds several: sampled telemetry first, and the edge or legacy
// clocks only when the telemetry has no start or end clock. Across
// captures the first one with a start or end clock supplies both.
func TestValidityClockSources(t *testing.T) {
	const (
		sampled = `"gpu_telemetry":{"devices":[
			{"index":0,"start_sm_clock_mhz":2100,"end_sm_clock_mhz":2400,"max_sm_clock_mhz":2522}]}`
		sampledEnd = `"gpu_telemetry":{"devices":[
			{"index":0,"end_sm_clock_mhz":2400}]}`
		maxOnly = `"gpu_telemetry":{"devices":[
			{"index":0,"max_sm_clock_mhz":2522}]}`
		maskOnly = `"gpu_telemetry":{"devices":[
			{"index":0,"throttle_reasons_bitmask":4}]}`
		edges = `"edges":[
			{"edge":"start","gpu":{"devices":[{"index":0,"sm_clock_mhz":2000}]}},
			{"edge":"stop","gpu":{"devices":[{"index":0,"sm_clock_mhz":1900}]}}]`
		legacy = `"start_clocks":{"sm_mhz":2411},"end_clocks":{"sm_mhz":1800}`
	)
	tests := []struct {
		name            string
		receipts        []string
		start, end, max uint32
		device          string
		want            string
	}{
		{"sampled telemetry wins", []string{sampled + "," + edges + "," + legacy}, 2100, 2400, 2522, "",
			"start=2100MHz end=2400MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		// One sampled clock is enough: an edge clock beside it could
		// be of another device.
		{"one sampled clock wins", []string{sampledEnd + "," + edges + "," + legacy}, 0, 2400, 0, "",
			"start=unrecorded end=2400MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		{"maximum only, edges", []string{maxOnly + "," + edges + "," + legacy}, 2000, 1900, 2522, "0",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
		{"maximum only, legacy", []string{maxOnly + "," + legacy}, 2411, 1800, 2522, "",
			"start=2411MHz end=1800MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		// Bit 2 of the mask is the software power cap.
		{"throttle reasons only, edges", []string{maskOnly + "," + edges}, 2000, 1900, 0, "0",
			"start=2000MHz end=1900MHz SwPowerCap=true HwThermalSlowdown=false (throttled mask=0x4); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
		{"maximum only", []string{maxOnly}, 0, 0, 2522, "",
			"start=0MHz end=0MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		// A capture with a maximum or throttle reasons and no start or
		// end clock does not end the search: a later capture supplies
		// the clocks, and the maximum and the reasons are kept.
		{"maximum only, then edges", []string{maxOnly, edges}, 2000, 1900, 2522, "0",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
		{"throttle reasons only, then edges", []string{maskOnly, edges}, 2000, 1900, 0, "0",
			"start=2000MHz end=1900MHz SwPowerCap=true HwThermalSlowdown=false (throttled mask=0x4); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
		{"maximum only, then sampled telemetry and edges", []string{maxOnly, sampledEnd + "," + edges}, 0, 2400, 2522, "",
			"start=unrecorded end=2400MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		// One sampled clock ends the search: a later capture's edge
		// clocks do not fill in the other.
		{"one sampled clock, then edges", []string{sampledEnd, edges}, 0, 2400, 0, "",
			"start=unrecorded end=2400MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded)"},
		// Edge clocks end the search too: a later capture's sampled
		// telemetry is not read, its maximum included.
		{"edges, then sampled telemetry", []string{edges, sampled}, 2000, 1900, 0, "0",
			"start=2000MHz end=1900MHz SwPowerCap=false HwThermalSlowdown=false (no throttle reasons recorded); clocks are NVML readings of device 0 at the capture-range edges and may predate the range"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var caps []*obsprofcore.Capture
			for _, receipt := range tt.receipts {
				caps = append(caps, &obsprofcore.Capture{Files: map[string][]byte{
					"capture-status.json": []byte(`{"status":{"phase_receipt":{` + receipt + `}}}`),
				}})
			}
			got := BuildValidity(caps...).ClockThrottle
			if got.StartSMClockMHz != tt.start || got.EndSMClockMHz != tt.end || got.MaxSMClockMHz != tt.max {
				t.Errorf("clocks = %d, %d, max %d MHz, want %d, %d, max %d", got.StartSMClockMHz, got.EndSMClockMHz, got.MaxSMClockMHz, tt.start, tt.end, tt.max)
			}
			if got.EdgeDevice != tt.device {
				t.Errorf("edge device = %q, want %q", got.EdgeDevice, tt.device)
			}
			if got.Status != tt.want {
				t.Errorf("status = %q, want %q", got.Status, tt.want)
			}
		})
	}
}
