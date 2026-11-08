package cuptiactivity_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

func TestDriverAPIFirewall(t *testing.T) {
	t.Run("default_excludes_getters_and_setters_retains_launch_and_memcpy", func(t *testing.T) {
		fw := cuptiactivity.DefaultDriverAPIFirewall()
		if err := fw.Validate(); err != nil {
			t.Fatalf("DefaultDriverAPIFirewall.Validate() = %v", err)
		}
		if err := fw.CheckLaunchCoverage(); err != nil {
			t.Fatalf("DefaultDriverAPIFirewall.CheckLaunchCoverage() = %v", err)
		}

		cbidNames := map[uint32]string{
			1:  "cuCtxGetCurrent",
			2:  "cuDeviceGetAttribute",
			3:  "cuStreamIsCapturing",
			4:  "cuCtxSetCurrent",
			5:  "cuFuncSetAttribute",
			6:  "cuMemcpyHtoD_v2",
			7:  "cuLaunchKernel",
			8:  "cuLaunchKernelEx",
			9:  "cuGraphLaunch",
			10: "cuMemcpyDtoH_v2",
			11: "cuStreamSynchronize",
		}
		resolve := func(cbid uint32) (string, error) {
			name, ok := cbidNames[cbid]
			if !ok {
				return "", fmt.Errorf("unknown cbid %d", cbid)
			}
			return name, nil
		}

		var input []cuptiactivity.Record
		// High-frequency getters/setters (100 iterations of 5 calls = 500 dropped driver APIs).
		for i := range 100 {
			for _, cbid := range []uint32{1, 2, 3, 4, 5} {
				input = append(input, cuptiactivity.Record{
					Kind:          cupti.ActivityKindDriver,
					CallbackID:    cbid,
					CorrelationID: uint32(1000 + i*10 + int(cbid)),
					Start:         100,
					End:           110,
					Complete:      true,
				})
			}
		}
		// 6 launch/memcpy/sync driver API calls + 3 device execution records.
		for idx, cbid := range []uint32{6, 7, 8, 9, 10, 11} {
			input = append(input, cuptiactivity.Record{
				Kind:          cupti.ActivityKindDriver,
				CallbackID:    cbid,
				CorrelationID: uint32(1 + idx),
				Start:         200,
				End:           250,
				Complete:      true,
			})
		}
		input = append(input,
			cuptiactivity.Record{Kind: cupti.ActivityKindMemcpy, CorrelationID: 1, Start: 210, End: 240, Bytes: 4096, Complete: true},
			cuptiactivity.Record{Kind: cupti.ActivityKindConcurrentKernel, Name: "vecAdd", CorrelationID: 2, Start: 260, End: 300, Complete: true},
			cuptiactivity.Record{Kind: cupti.ActivityKindMemcpy, CorrelationID: 5, Start: 310, End: 340, Bytes: 4096, Complete: true},
		)

		// Unfiltered baseline ("before").
		beforeRecords, beforeStats, err := cuptiactivity.ApplyDriverAPIFirewall(input, nil, resolve)
		if err != nil {
			t.Fatalf("unfiltered ApplyDriverAPIFirewall: %v", err)
		}
		if beforeStats.TotalDriverAPIs != 506 || beforeStats.KeptDriverAPIs != 506 || beforeStats.DroppedDriverAPIs != 0 {
			t.Fatalf("before stats = %+v, want total=506 kept=506 dropped=0", beforeStats)
		}
		if len(beforeRecords) != 509 {
			t.Fatalf("len(beforeRecords) = %d, want 509", len(beforeRecords))
		}

		// Default firewall ("after").
		afterRecords, afterStats, err := cuptiactivity.ApplyDriverAPIFirewall(input, fw, resolve)
		if err != nil {
			t.Fatalf("default ApplyDriverAPIFirewall: %v", err)
		}
		if afterStats.TotalDriverAPIs != 506 || afterStats.KeptDriverAPIs != 6 || afterStats.DroppedDriverAPIs != 500 {
			t.Fatalf("after stats = %+v, want total=506 kept=6 dropped=500", afterStats)
		}
		if len(afterRecords) != 9 {
			t.Fatalf("len(afterRecords) = %d, want 9 (6 driver APIs + 3 device records)", len(afterRecords))
		}

		keptNames := make(map[string]int)
		for _, r := range afterRecords {
			if r.Kind == cupti.ActivityKindDriver {
				keptNames[r.Name]++
			}
		}
		for _, want := range []string{"cuMemcpyHtoD_v2", "cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch", "cuMemcpyDtoH_v2", "cuStreamSynchronize"} {
			if keptNames[want] != 1 {
				t.Errorf("expected %s to be 100%% retained (count=%d)", want, keptNames[want])
			}
		}
		for _, dropped := range []string{"cuCtxGetCurrent", "cuDeviceGetAttribute", "cuStreamIsCapturing", "cuCtxSetCurrent", "cuFuncSetAttribute"} {
			if keptNames[dropped] != 0 {
				t.Errorf("expected %s to be excluded (count=%d)", dropped, keptNames[dropped])
			}
		}
	})

	t.Run("ordered_include_exclude_accept_reject_rules", func(t *testing.T) {
		fw := &cuptiactivity.DriverAPIFirewall{
			Rules: []cuptiactivity.FirewallRule{
				// 1. Short-circuit reject NVML calls.
				{
					Op:      cuptiactivity.FirewallReject,
					Modules: []cuptiactivity.DriverAPIModule{cuptiactivity.ModuleNvml},
				},
				// 2. Short-circuit accept cuLaunchKernel specifically.
				{
					Op:         cuptiactivity.FirewallAccept,
					Categories: []cuptiactivity.DriverAPICategory{cuptiactivity.CategoryLaunch},
					Names:      []string{"cuLaunchKernel"},
				},
				// 3. Exclude all Getters, Setters, and Launch calls.
				{
					Op: cuptiactivity.FirewallExclude,
					Categories: []cuptiactivity.DriverAPICategory{
						cuptiactivity.CategoryGetters,
						cuptiactivity.CategorySetters,
						cuptiactivity.CategoryLaunch,
					},
				},
				// 4. Re-include cuStreamIsCapturing and glob cuMemcpy*.
				{
					Op:      cuptiactivity.FirewallInclude,
					Modules: []cuptiactivity.DriverAPIModule{cuptiactivity.ModuleCuda},
					Names:   []string{"cuStreamIsCapturing", "cuMemcpy*"},
				},
			},
		}
		if err := fw.Validate(); err != nil {
			t.Fatalf("Validate() = %v", err)
		}

		cases := []struct {
			name string
			want bool
		}{
			{"nvmlDeviceGetTemperature", false},  // rejected by rule 1 (even if later rules match)
			{"cuLaunchKernel", true},             // accepted by rule 2 before rule 3 excludes Launch
			{"cuLaunchKernel_ptsz", true},        // suffix-normalized match in rule 2
			{"cuLaunchCooperativeKernel", false}, // excluded by rule 3, not re-included by rule 4
			{"cuCtxGetCurrent", false},           // excluded by rule 3
			{"cuDeviceGetAttribute", false},      // excluded by rule 3
			{"cuCtxSetCurrent", false},           // excluded by rule 3
			{"cuStreamIsCapturing", true},        // excluded by rule 3, re-included by rule 4
			{"cuMemcpyHtoD_v2", true},            // kept throughout and matched by rule 4
			{"cuStreamSynchronize", true},        // untouched by rules -> default traced=true
		}
		for _, tc := range cases {
			if got := fw.Allow(tc.name); got != tc.want {
				t.Errorf("fw.Allow(%q) = %v, want %v", tc.name, got, tc.want)
			}
		}
	})

	t.Run("nsight_perf_daemon_readme_rule_example", func(t *testing.T) {
		// Matches nsight-perf-daemon/README.md:299-304:
		// - firewallOp: exclude
		//   cudaApiCategories: [Initialization, Actions, Query, Synchronization, MemoryAllocation, Resource, Setup]
		// - firewallOp: include
		//   cudaApiModules: [MemoryManagement, StreamManagement]
		//   cudaApiNameContains: [Launch, Memcpy, Sync]
		fw := &cuptiactivity.DriverAPIFirewall{
			Rules: []cuptiactivity.FirewallRule{
				{
					Op: cuptiactivity.FirewallExclude,
					Categories: []cuptiactivity.DriverAPICategory{
						cuptiactivity.CategoryInitialization,
						cuptiactivity.CategoryActions,
						cuptiactivity.CategoryQuery,
						cuptiactivity.CategorySynchronization,
						cuptiactivity.CategoryMemoryAllocation,
						cuptiactivity.CategoryResource,
						cuptiactivity.CategorySetup,
					},
				},
				{
					Op:      cuptiactivity.FirewallInclude,
					Modules: []cuptiactivity.DriverAPIModule{cuptiactivity.ModuleMemoryManagement, cuptiactivity.ModuleStreamManagement},
					Names:   []string{"Launch", "Memcpy", "Sync"},
				},
			},
		}
		if err := fw.Validate(); err != nil {
			t.Fatalf("Validate() = %v", err)
		}
		// AND across Modules and Names:
		// cuMemcpyHtoD_v2 is in MemoryManagement AND contains "Memcpy" -> true.
		if !fw.Allow("cuMemcpyHtoD_v2") {
			t.Error("expected cuMemcpyHtoD_v2 to be included")
		}
		// cuStreamSynchronize is in StreamManagement AND contains "Sync" -> true.
		if !fw.Allow("cuStreamSynchronize") {
			t.Error("expected cuStreamSynchronize to be included")
		}
		// cuMemAlloc_v2 is in MemoryManagement, but does NOT contain Launch/Memcpy/Sync -> false.
		if fw.Allow("cuMemAlloc_v2") {
			t.Error("expected cuMemAlloc_v2 to remain excluded (fails AND with Names)")
		}
		// cuCtxSynchronize contains "Sync", but is in ContextManagement (not Memory/Stream) -> false.
		if fw.Allow("cuCtxSynchronize") {
			t.Error("expected cuCtxSynchronize to remain excluded (fails AND with Modules)")
		}
	})

	t.Run("blind_firewall_control_fails_with_ErrBlindAPIFirewall", func(t *testing.T) {
		blindAll := &cuptiactivity.DriverAPIFirewall{
			Rules: []cuptiactivity.FirewallRule{
				{Op: cuptiactivity.FirewallExclude}, // empty fields match all APIs
			},
		}
		if err := blindAll.CheckLaunchCoverage(); !errors.Is(err, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("CheckLaunchCoverage() = %v, want %v", err, cuptiactivity.ErrBlindAPIFirewall)
		}

		records := []cuptiactivity.Record{
			{Kind: cupti.ActivityKindDriver, Name: "cuCtxGetCurrent", CorrelationID: 1, Start: 10, End: 20, Complete: true},
			{Kind: cupti.ActivityKindDriver, Name: "cuLaunchKernel", CorrelationID: 2, Start: 30, End: 40, Complete: true},
			{Kind: cupti.ActivityKindConcurrentKernel, Name: "kernel", CorrelationID: 2, Start: 35, End: 50, Complete: true},
		}
		kept, stats, err := cuptiactivity.ApplyDriverAPIFirewall(records, blindAll, nil)
		if !errors.Is(err, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("ApplyDriverAPIFirewall(blindAll) err = %v, want %v", err, cuptiactivity.ErrBlindAPIFirewall)
		}
		if stats.TotalDriverAPIs != 2 || stats.KeptDriverAPIs != 0 || stats.DroppedDriverAPIs != 2 {
			t.Fatalf("blind stats = %+v, want total=2 kept=0 dropped=2", stats)
		}
		if len(kept) != 1 || kept[0].Kind != cupti.ActivityKindConcurrentKernel {
			t.Fatalf("kept = %+v, want only kernel record", kept)
		}

		res := cuptiactivity.Result{
			Records:           kept,
			Closed:            true,
			TotalDriverAPIs:   stats.TotalDriverAPIs,
			KeptDriverAPIs:    stats.KeptDriverAPIs,
			DroppedDriverAPIs: stats.DroppedDriverAPIs,
		}
		if err := res.CheckFirewall(); !errors.Is(err, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("Result.CheckFirewall() = %v, want %v", err, cuptiactivity.ErrBlindAPIFirewall)
		}
	})

	t.Run("validation_rejects_invalid_rules", func(t *testing.T) {
		bad := []*cuptiactivity.DriverAPIFirewall{
			{Rules: []cuptiactivity.FirewallRule{{Op: "not_an_op"}}},
			{Rules: []cuptiactivity.FirewallRule{{Op: cuptiactivity.FirewallExclude, Categories: []cuptiactivity.DriverAPICategory{"BogusCategory"}}}},
			{Rules: []cuptiactivity.FirewallRule{{Op: cuptiactivity.FirewallExclude, Modules: []cuptiactivity.DriverAPIModule{"BogusModule"}}}},
			{Rules: []cuptiactivity.FirewallRule{{Op: cuptiactivity.FirewallExclude, Names: []string{""}}}},
			{Rules: []cuptiactivity.FirewallRule{{Op: cuptiactivity.FirewallExclude, Names: []string{"cuLaunch["}}}},
		}
		for i, fw := range bad {
			if err := fw.Validate(); err == nil {
				t.Errorf("case %d: Validate() succeeded for invalid firewall %+v", i, fw)
			}
		}
	})
}

func ExampleDefaultDriverAPIFirewall() {
	fw := cuptiactivity.DefaultDriverAPIFirewall()
	fmt.Println(fw.Allow("cuCtxGetCurrent"), fw.Allow("cuCtxSetCurrent"), fw.Allow("cuLaunchKernel"), fw.Allow("cuMemcpyHtoD_v2"))
	// Output: false false true true
}
