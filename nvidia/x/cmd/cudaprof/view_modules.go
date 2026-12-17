package main

import (
	"encoding/json"
	"fmt"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func buildPipelineViewData(cap *cudaprof.Capture, name, kernel string) (*cudaview.PipelineViewData, error) {
	if len(cap.Modules) == 0 {
		return buildSinglePipelineViewData(cap, name, kernel)
	}
	if err := checkModuleIDs(cap.Modules); err != nil {
		return nil, err
	}
	// A sample the producer left unlabelled is given the one module that
	// defines its symbol, if one does; see inferModules.
	inferred := inferModules(cap)
	var root *cudaview.PipelineViewData
	drivers := map[uint32]int{}
	for _, m := range cap.Modules {
		drivers[m.DriverID]++
	}
	for _, mod := range cap.Modules {
		local := *cap
		local.Code = mod.Code
		local.Modules = []cudaprof.Module{mod}
		// A module name or a matching PC is insufficient to attribute observations.
		// Keep only explicitly identified samples when multiple modules are present.
		if len(cap.Modules) > 1 {
			local.Profile = &profile.Profile{}
			if cap.Profile != nil {
				local.Profile = cap.Profile.Copy()
				samples := local.Profile.Sample
				local.Profile.Sample = nil
				for _, sample := range samples {
					if ids := sample.Label["module_id"]; len(ids) == 1 && ids[0] == moduleLabel(mod) {
						local.Profile.Sample = append(local.Profile.Sample, sample)
					}
				}
			}
		}
		data, err := buildSinglePipelineViewData(&local, name, kernel)
		if err != nil {
			return nil, fmt.Errorf("module %s: %w", mod.ID, err)
		}
		if len(cap.Modules) > 1 && cap.Profile != nil && len(local.Profile.Sample) < len(cap.Profile.Sample) {
			data.Diagnostics = append(data.Diagnostics, fmt.Sprintf("%d profile records lack an explicit identity for this module and are not overlaid", len(cap.Profile.Sample)-len(local.Profile.Sample)))
		}
		if n := countInferred(local.Profile); n > 0 {
			data.Diagnostics = append(data.Diagnostics, fmt.Sprintf("%d profile records are attributed to this module by kernel symbol, not by the producer (%d unattributed capture-wide: %d with a symbol in no module, %d in several)", n, inferred.Absent+inferred.Ambiguous, inferred.Absent, inferred.Ambiguous))
		}
		if drivers[mod.DriverID] == 1 {
			addDebugListings(data, &local, mod)
		}
		if root == nil {
			root = data
		}
		label := mod.Name
		if label == "" && len(data.Kernels) == 1 {
			label = data.Kernels[0]
		}
		root.Modules = append(root.Modules, cudaview.PipelineModule{ID: mod.ID, Name: label, Data: data})
	}
	root.Recompile = recompileSources(cap, root.Architecture, recordedModuleOptions(cap))
	return root, nil
}

func recordedModuleOptions(cap *cudaprof.Capture) map[string][]string {
	var meta struct {
		Options map[string][]string `json:"nvrtc_options"`
	}
	_ = json.Unmarshal(cap.Metadata, &meta)
	return meta.Options
}

// countInferred is the number of samples in p that inferModules labelled.
func countInferred(p *profile.Profile) int {
	if p == nil {
		return 0
	}
	n := 0
	for _, s := range p.Sample {
		if v := s.Label["module_inferred"]; len(v) == 1 {
			n++
		}
	}
	return n
}
