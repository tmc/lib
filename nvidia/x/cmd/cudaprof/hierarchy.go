package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/cudashared"
)

// SharedPlanInput is a cudashared plan as a kernel report input records
// it: the limits and the requests, which the planner places again so that
// the offsets are its own.
type SharedPlanInput struct {
	Limits   cudashared.Limits    `json:"limits"`
	Requests []cudashared.Request `json:"requests"`
}

func (p *SharedPlanInput) plan() (*cudashared.Plan, error) {
	plan, err := cudashared.NewPlan(p.Limits)
	if err != nil {
		return nil, fmt.Errorf("shared plan: %w", err)
	}
	for _, r := range p.Requests {
		if _, err := plan.Add(r); err != nil {
			return nil, fmt.Errorf("shared plan region %s: %w", r.Name, err)
		}
	}
	return plan, nil
}

// buildKernelHierarchy builds the memory-hierarchy record of a kernel
// report input. Relative paths in the input are relative to dir.
func buildKernelHierarchy(in KernelReportInput, dir string) (*cudaoccupancy.Hierarchy, error) {
	path := func(p string) string {
		if filepath.IsAbs(p) {
			return p
		}
		return filepath.Join(dir, p)
	}
	h := cudaoccupancy.HierarchyInput{
		Name:       in.KernelName,
		Arch:       in.Arch,
		TMEM:       in.TMEMAllocations,
		DurationNs: in.DurationNs,
	}
	if in.CUBIN != "" {
		data, err := os.ReadFile(path(in.CUBIN))
		if err != nil {
			return nil, fmt.Errorf("read cubin: %w", err)
		}
		k, err := kernelResource(data, in.KernelName)
		if err != nil {
			return nil, err
		}
		h.Kernel = k
	}
	if in.SASS != "" {
		data, err := os.ReadFile(path(in.SASS))
		if err != nil {
			return nil, fmt.Errorf("read sass: %w", err)
		}
		fn, err := sassFunction(data, in.KernelName)
		if err != nil {
			return nil, err
		}
		h.SASS = fn
	}
	if cfg := in.OccupancyConfig; cfg != nil && cfg.BlockSize > 0 {
		h.Launch = &cudaoccupancy.Launch{Threads: cfg.BlockSize, DynamicShared: cfg.DynamicSharedBytes, Source: "occupancy_config"}
	}
	if in.SharedPlan != nil {
		plan, err := in.SharedPlan.plan()
		if err != nil {
			return nil, err
		}
		h.SharedPlan = plan
	}
	if len(in.Counters) > 0 || len(in.RangeResults) > 0 {
		h.Counters = mergeCounters(in.Counters, in.RangeResults)
	}
	if c := in.Ceiling; c != nil && c.MemoryBasis() == cudaroofline.HostMeasuredCeiling && c.PeakMemoryGBps > 0 {
		h.MemoryCeiling = &cudaoccupancy.MemoryCeiling{GBps: c.PeakMemoryGBps, Source: "host-measured bandwidth record of the " + c.Architecture + " ceiling"}
	}
	return cudaoccupancy.BuildHierarchy(h)
}

// kernelResource returns the resources of kernel in a CUBIN, which may be
// stored as hex.
func kernelResource(cubin []byte, kernel string) (*cudaoccupancy.KernelResource, error) {
	if !bytes.HasPrefix(cubin, []byte("\x7fELF")) {
		if b, err := hex.DecodeString(strings.TrimSpace(string(cubin))); err == nil {
			cubin = b
		}
	}
	ks, err := cudaoccupancy.InspectCubin(cubin)
	if err != nil {
		return nil, fmt.Errorf("inspect cubin: %w", err)
	}
	for i := range ks {
		if ks[i].Name == kernel {
			return &ks[i], nil
		}
	}
	return nil, fmt.Errorf("cubin has no kernel %q", kernel)
}

func sassFunction(sass []byte, kernel string) (*cudasass.Function, error) {
	d, err := cudasass.Parse(bytes.NewReader(sass))
	if err != nil {
		return nil, fmt.Errorf("parse sass: %w", err)
	}
	fn := d.Function(kernel)
	if fn == nil {
		return nil, fmt.Errorf("sass has no function %q", kernel)
	}
	return fn, nil
}

// captureHierarchies builds a memory-hierarchy record for each kernel of a
// capture module from its CUBIN and SASS. A capture holds no per-kernel
// range counters, so no record has a measured cell; a kernel the CUBIN does
// not define gets no record, and a failure to build one is a diagnostic.
func captureHierarchies(cap *cudacapture.Capture, arch, sass string, kernels []string) (map[string]json.RawMessage, []string) {
	cubin := cap.Files[cap.Code.CUBIN]
	if len(cubin) == 0 && sass == "" {
		return nil, nil
	}
	var disasm *cudasass.Disassembly
	if sass != "" {
		disasm, _ = cudasass.Parse(strings.NewReader(sass))
	}
	var resources map[string]*cudaoccupancy.KernelResource
	if len(cubin) > 0 {
		ks, err := cudaoccupancy.InspectCubin(cubin)
		if err != nil {
			return nil, []string{"memory hierarchy: " + err.Error()}
		}
		resources = make(map[string]*cudaoccupancy.KernelResource, len(ks))
		for i := range ks {
			resources[ks[i].Name] = &ks[i]
		}
	}
	out := make(map[string]json.RawMessage)
	var diags []string
	for _, name := range kernels {
		in := cudaoccupancy.HierarchyInput{Name: name, Arch: arch, Kernel: resources[name]}
		if disasm != nil {
			in.SASS = disasm.Function(name)
		}
		if in.Kernel == nil && in.SASS == nil {
			continue
		}
		h, err := cudaoccupancy.BuildHierarchy(in)
		if err != nil {
			diags = append(diags, fmt.Sprintf("memory hierarchy of %s: %v", name, err))
			continue
		}
		data, err := json.Marshal(h)
		if err != nil {
			diags = append(diags, fmt.Sprintf("memory hierarchy of %s: %v", name, err))
			continue
		}
		out[name] = data
	}
	return out, diags
}

// hierarchyHandler serves the memory-hierarchy record of the kernel named
// by the name parameter, from any module of data.
func hierarchyHandler(data *cudaview.PipelineViewData) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		name := r.URL.Query().Get("name")
		rec, ok := data.Hierarchy[name]
		for _, m := range data.Modules {
			if ok {
				break
			}
			if m.Data != nil {
				rec, ok = m.Data.Hierarchy[name]
			}
		}
		if !ok {
			http.Error(w, fmt.Sprintf("no hierarchy record for kernel %q", name), http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write(rec)
	}
}
