package nativecontrol_test

import (
	"encoding/json"
	"maps"
	"strconv"
	"testing"
)

func TestCUPTIAblation(t *testing.T) {
	keys := []string{
		"KERNEL", "GRAPH_TRACE", "MEMCPY", "MEMCPY2", "MEMSET",
		"SYNCHRONIZATION", "OVERHEAD", "EXTERNAL_CORRELATION", "MARKER",
		"DRIVER_ACTIVITY", "RUNTIME_ACTIVITY",
		"DRIVER_CB", "RUNTIME_CB", "RESOURCE_CB", "SUBSCRIBE",
	}
	run := func(t *testing.T, settings map[string]string) {
		t.Helper()
		env := []string{
			"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi",
			"CUDAPROF_DORMANT=1",
			"CUDAPROF_API_CALLBACKS=all",
			"CUDAPROF_API_RECORDS=all",
			"CUDAPROF_MARKERS=1",
			"CUDAPROF_GRAPH_LIFECYCLE=1",
			"CUDAPROF_MEMSETS=1",
			"CUDAPROF_PENDING_RECORDS=",
			"CUDAPROF_KERNEL_MODE=" + settings["KERNEL_MODE"],
		}
		want := make(map[string]any)
		for _, key := range keys {
			name := "CUDAPROF_ABLATE_" + key
			env = append(env, name+"="+settings[key])
			if settings[key] == "0" {
				want[name] = false
			}
		}
		if km := settings["KERNEL_MODE"]; km == "concurrent" || km == "serial" {
			want["CUDAPROF_KERNEL_MODE"] = km
		}
		noSubscriber := settings["SUBSCRIBE"] == "0"
		if noSubscriber {
			// Exercise the early HES subscriber path as well.
			env = append(env, "CUDAPROF_HW_TRACE=1")
		}
		result, status, captures := runEnv(t, env, "ablation")
		if !status.Exited() || status.ExitStatus() != 0 {
			t.Fatalf("harness exited %v", status)
		}
		if len(result.Calls) != len(keys) {
			t.Fatalf("got %d call counts, want %d", len(result.Calls), len(keys))
		}
		for i, key := range keys {
			enabled := settings[key] != "0" && !(noSubscriber && i >= 11)
			if (result.Calls[i] > 0) != enabled {
				t.Errorf("%s: got %d CUPTI enable calls, want any = %v", key, result.Calls[i], enabled)
			}
		}
		c := only(t, captures)
		var cap struct {
			Ablation       map[string]any `json:"ablation"`
			KernelMode     string         `json:"kernel_mode"`
			GraphTraceMode string         `json:"graph_trace_mode"`
		}
		if err := json.Unmarshal(c.capabilityJSON, &cap); err != nil {
			t.Fatal(err)
		}
		if !maps.Equal(cap.Ablation, want) || len(want) == 0 && cap.Ablation != nil {
			t.Errorf("ablation capability = %v, want %v", cap.Ablation, want)
		}
		if settings["KERNEL"] == "0" && cap.KernelMode != "off" {
			t.Errorf("kernel mode = %q, want off", cap.KernelMode)
		}
		if settings["KERNEL"] != "0" && settings["KERNEL_MODE"] == "serial" && cap.KernelMode != "legacy_kernel" {
			t.Errorf("kernel mode = %q, want legacy_kernel", cap.KernelMode)
		}
		if settings["KERNEL"] != "0" && settings["KERNEL_MODE"] == "concurrent" && cap.KernelMode != "concurrent_kernel" {
			t.Errorf("kernel mode = %q, want concurrent_kernel", cap.KernelMode)
		}
		if settings["GRAPH_TRACE"] == "0" && cap.GraphTraceMode != "node" {
			t.Errorf("graph trace mode = %q, want node", cap.GraphTraceMode)
		}
		wantEdges := 4
		if noSubscriber {
			wantEdges = 0
		}
		if len(c.ranges) != wantEdges || result.Cycles != wantEdges/2 {
			t.Errorf("range edges = %v after %d cycles, want %d edges", c.ranges, result.Cycles, wantEdges)
		}
		if result.RingAfter != 1 || result.Capacity != 16384 || c.capability.QueueCapacity != 16384 {
			t.Errorf("active ring = %d at capacity %d (capability %d), want allocated at 16384",
				result.RingAfter, result.Capacity, c.capability.QueueCapacity)
		}
		if result.RingBefore != 1 {
			t.Error("ring must be allocated before the first range or activity")
		}
	}
	t.Run("defaults", func(t *testing.T) { run(t, nil) })
	t.Run("explicit-on", func(t *testing.T) { run(t, map[string]string{"KERNEL": "1"}) })
	t.Run("kernel-mode-concurrent", func(t *testing.T) { run(t, map[string]string{"KERNEL_MODE": "concurrent"}) })
	t.Run("kernel-mode-serial", func(t *testing.T) { run(t, map[string]string{"KERNEL_MODE": "serial"}) })
	for _, key := range keys {
		t.Run(key, func(t *testing.T) { run(t, map[string]string{key: "0"}) })
	}
	t.Run("combined", func(t *testing.T) {
		run(t, map[string]string{"MEMCPY": "0", "SYNCHRONIZATION": "0", "DRIVER_CB": "0", "KERNEL_MODE": "serial"})
	})
}

func TestGraphModeDefaults(t *testing.T) {
	for _, tt := range []struct {
		name, graph, markers, driver, annotate, records, domain string
		wantMarkers, wantDriver                                 bool
	}{
		{"implicit", "", "", "", "", "", "runtime", false, false},
		{"graph-driver-range", "graph", "", "", "", "", "driver", false, false},
		{"explicit", "graph", "1", "1", "", "", "runtime", true, true},
		{"feature-opt-ins", "graph", "", "", "1", "all", "driver", true, true},
		{"node", "node", "", "", "", "", "runtime", true, true},
		{"node-opt-out", "node", "0", "0", "", "", "runtime", false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, status, captures := runEnv(t, []string{
				"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi", "CUDAPROF_DORMANT=1",
				"CUDAPROF_GRAPH_TRACE=" + tt.graph, "CUDAPROF_MARKERS=" + tt.markers,
				"CUDAPROF_DRIVER_ACTIVITY=" + tt.driver, "CUDAPROF_ANNOTATE_GRAPHS=" + tt.annotate,
				"CUDAPROF_API_RECORDS=" + tt.records,
			}, "ablation", tt.domain)
			if status.ExitStatus() != 0 || len(r.Calls) != 15 || r.Cycles != 2 {
				t.Fatalf("range harness exited %v: %+v", status, r)
			}
			c := only(t, captures)
			if len(c.ranges) != 4 || c.finalized == nil {
				t.Fatalf("range evidence lost: edges=%v finalized=%v", c.ranges, c.finalized)
			}
			var cap struct {
				Deferred bool `json:"activity_init_deferred"`
				Markers  bool `json:"nvtx_markers"`
				Driver   bool `json:"driver_api"`
				Runtime  bool `json:"runtime_api"`
			}
			if err := json.Unmarshal(c.capabilityJSON, &cap); err != nil {
				t.Fatal(err)
			}
			if !cap.Deferred || cap.Markers || cap.Driver || cap.Runtime || r.Calls[10] != 2 ||
				(r.Calls[8] > 0) != tt.wantMarkers || (r.Calls[9] > 0) != tt.wantDriver {
				t.Fatalf("capability %+v, activity calls %v", cap, r.Calls)
			}
		})
	}
}

func TestCUPTIAblationInitProbes(t *testing.T) {
	for _, tt := range []struct {
		key   string
		calls []bool
	}{
		{"", []bool{true, true, true, true, true}},
		{"INIT", []bool{false, false, false, false, false}},
		{"CLOCK_UNIFY", []bool{true, false, true, true, true}},
		{"INIT_ATTRIBUTES", []bool{true, true, false, true, true}},
	} {
		t.Run(tt.key, func(t *testing.T) {
			env := []string{"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi", "CUDAPROF_DORMANT=1", "CUDAPROF_ABLATE_INIT=1", "CUDAPROF_ABLATE_CLOCK_UNIFY=1", "CUDAPROF_ABLATE_INIT_ATTRIBUTES=1"}
			if tt.key != "" {
				env = append(env, "CUDAPROF_ABLATE_"+tt.key+"=0")
			}
			r, status, captures := runEnv(t, env, "init-probe")
			if status.ExitStatus() != 0 || len(r.Calls) != len(tt.calls) {
				t.Fatalf("probe exited %v: %+v", status, r)
			}
			for i, want := range tt.calls {
				if (r.Calls[i] > 0) != want {
					t.Errorf("call counts %v, want activity mask %v", r.Calls, tt.calls)
				}
			}
			c := only(t, captures)
			if c.finalized == nil || (tt.key == "INIT" && r.RingAfter != 0) {
				t.Fatalf("finalized=%v, ring=%d", c.finalized, r.RingAfter)
			}
			var cap struct {
				Ablation map[string]bool `json:"ablation"`
			}
			if err := json.Unmarshal(c.capabilityJSON, &cap); err != nil {
				t.Fatal(err)
			}
			if tt.key == "INIT" {
				if r.FinalizeRC != -1 || c.finalized.State != "init_ablated" {
					t.Fatalf("preload control reported %+v", c.finalized)
				}
			} else if r.FinalizeRC != 0 {
				t.Fatalf("finalize returned %d", r.FinalizeRC)
			}
			if tt.key != "" {
				if value, ok := cap.Ablation["CUDAPROF_ABLATE_"+tt.key]; !ok || value {
					t.Fatalf("ablation receipt %+v", cap)
				}
			}
		})
	}
}

func TestDormantActivityInitialization(t *testing.T) {
	for _, mode := range []string{"node", "graph"} {
		for _, cycles := range []int{0, 2} {
			t.Run(mode+"-"+strconv.Itoa(cycles), func(t *testing.T) {
				graph := "0"
				if mode == "graph" {
					graph = "1"
				}
				r, status, captures := runEnv(t, []string{
					"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi", "CUDAPROF_DORMANT=1",
					"CUDAPROF_GRAPH_TRACE=" + mode, "CUDAPROF_MARKERS=0",
				}, "dormant-activity", strconv.Itoa(cycles), graph)
				if status.ExitStatus() != 0 || r.Cycles != cycles {
					t.Fatalf("native harness exited %v (%d), cycles %d, want %d", status, status.ExitStatus(), r.Cycles, cycles)
				}
				c := only(t, captures)
				if len(c.ranges) != 2*cycles || c.finalized == nil || c.finalized.Dropped != 0 ||
					c.finalized.ByKind["activity"].Retained != uint64(cycles) {
					t.Fatalf("range edges=%v, finalized=%+v, want %d edges and %d retained kernels without drops", c.ranges, c.finalized, 2*cycles, cycles)
				}
			})
		}
	}
}

// Graph granularity is a process-start choice. Do not change it across ranges.
func TestDormantGraphTraceStartupAblation(t *testing.T) {
	result, status, captures := runEnv(t, []string{
		"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi", "CUDAPROF_DORMANT=1",
		"CUDAPROF_GRAPH_TRACE=graph", "CUDAPROF_ABLATE_GRAPH_TRACE=0", "CUDAPROF_MARKERS=0",
	}, "dormant-activity", "0", "0")
	c := only(t, captures)
	if status.ExitStatus() != 0 || result.Cycles != 0 || c.capability.GraphTraceMode != "node" || len(c.graphs) != 0 {
		t.Fatalf("startup ablation: exit=%v result=%+v mode=%q graphs=%d", status, result, c.capability.GraphTraceMode, len(c.graphs))
	}
}
