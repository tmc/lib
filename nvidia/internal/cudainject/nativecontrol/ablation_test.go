package nativecontrol_test

import (
	"encoding/json"
	"maps"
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
		if result.RingBefore != 0 {
			t.Error("ring allocated before the first range or activity")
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
