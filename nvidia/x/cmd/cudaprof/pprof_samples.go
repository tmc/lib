package main

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// addRawReasons expands CUPTI's original reasons alongside the portable
// buckets. Only commit the expansion if each PC accounts for exactly its
// measured count. A module can reuse another module's symbol and offset.
func addRawReasons(c *cudaprof.Capture) error {
	p := c.Profile
	pc, ok := resolveSampleIndex(p, pcSampleType)
	data := c.Files["capture-status.json"]
	if !ok || len(data) == 0 {
		return nil
	}
	var status struct {
		Status struct {
			PCs []capturePCSample `json:"pc_samples"`
		}
	}
	if err := json.Unmarshal(data, &status); err != nil {
		return err
	}
	if len(status.Status.PCs) == 0 {
		return nil
	}
	type key struct {
		module, function string
		offset           uint64
	}
	rows := make(map[key]capturePCSample)
	columns := make(map[string]int)
	for _, r := range status.Status.PCs {
		k := key{strconv.FormatUint(uint64(r.ModuleID), 10), r.Function, r.Offset}
		if _, dup := rows[k]; dup {
			return fmt.Errorf("duplicate CUPTI row for %v", k)
		}
		left := r.Samples
		for name, n := range r.Reasons {
			if n > left {
				return fmt.Errorf("excess CUPTI counts for %v", k)
			}
			left -= n
			if n > 0 {
				columns[name] = 0
			}
		}
		if left != 0 || r.Samples == 0 {
			return fmt.Errorf("incomplete CUPTI counts for %v", k)
		}
		rows[k] = r
	}
	if len(columns) > 128 {
		return fmt.Errorf("too many CUPTI reasons: %d", len(columns))
	}
	types := slices.Clone(p.SampleType)
	seen := make(map[string]bool)
	for _, reason := range slices.Sorted(maps.Keys(columns)) {
		name := "raw_" + strings.TrimPrefix(reason, "smsp__pcsamp_warps_issue_stalled_")
		if _, ok := resolveSampleIndex(p, name); ok || seen[name] {
			return fmt.Errorf("duplicate sample type %q", name)
		}
		seen[name] = true
		columns[reason] = len(types)
		types = append(types, &profile.ValueType{Type: name, Unit: "samples"})
	}
	matched := make(map[*profile.Sample]capturePCSample)
	for _, s := range p.Sample {
		if s.Value[pc] == 0 {
			continue
		}
		ids := s.Label["module_id"]
		off, present, valid := sampleOffset(s)
		if len(ids) != 1 || !present || !valid {
			return fmt.Errorf("missing module or PC offset")
		}
		k := key{ids[0], deviceFrames(s).kernel, off}
		r, ok := rows[k]
		if !ok || s.Value[pc] < 0 || r.Samples != uint64(s.Value[pc]) {
			return fmt.Errorf("CUPTI counts disagree for %v", k)
		}
		matched[s] = r
		delete(rows, k)
	}
	if len(rows) != 0 {
		return fmt.Errorf("%d unmatched CUPTI rows", len(rows))
	}
	for _, s := range p.Sample {
		values := make([]int64, len(types))
		copy(values, s.Value)
		for name, n := range matched[s].Reasons {
			if n > 0 {
				values[columns[name]] = int64(n)
			}
		}
		s.Value = values
	}
	p.SampleType = types
	return nil
}

// webSamples hides empty dimensions in the web menu. Explicit numeric
// selections keep the original layout, including empty columns.
func webSamples(p *profile.Profile, selected string) {
	if _, err := strconv.Atoi(selected); err == nil {
		return
	}
	var keep []int
	for i, t := range p.SampleType {
		carried, _ := measured(p, i)
		if carried || selected == t.Type {
			keep = append(keep, i)
		}
		if carried && t.Type == pcSampleType {
			p.DefaultSampleType = pcSampleType
		}
	}
	if len(keep) == 0 {
		return
	}
	for j, i := range keep {
		p.SampleType[j] = p.SampleType[i]
		for _, s := range p.Sample {
			s.Value[j] = s.Value[i]
		}
	}
	p.SampleType = p.SampleType[:len(keep)]
	for _, s := range p.Sample {
		s.Value = s.Value[:len(keep)]
	}
	if _, ok := resolveSampleIndex(p, p.DefaultSampleType); !ok {
		p.DefaultSampleType = p.SampleType[0].Type
	}
}
