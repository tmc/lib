package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaview"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// addDebugListings recovers the listings referenced by sampled frames. A
// SASS ordinal is local to one function, not a byte offset in the cubin.
func addDebugListings(data *cudaview.PipelineViewData, c *cudaprof.Capture, m cudaprof.Module) {
	if m.DriverID == 0 || c.Profile == nil || m.Code.Instructions == "" {
		return
	}
	var sass cudaview.PipelineTier
	for _, tier := range data.Tiers {
		if len(tier.Lines) == 0 {
			continue
		}
		switch tier.Language {
		case "go", "cuda":
		case "sass":
			if tier.FileName != m.Code.Instructions {
				return
			}
			sass = tier
		default:
			return
		}
	}
	table, err := cudaprof.ModuleInstructions(c, m)
	if err != nil {
		data.Diagnostics = append(data.Diagnostics, err.Error())
		return
	}
	if len(table.Functions) != 1 {
		return
	}
	fn := table.Functions[0]
	if len(fn.Instructions) == 0 {
		return
	}
	image := c.Files[m.Code.CUBIN]
	if fmt.Sprintf("%x", sha256.Sum256(image)) != m.ImageSHA256 {
		return
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return
	}
	defer f.Close()
	text := func(section string) string {
		s := f.Section(section)
		if s == nil || s.Size > 16<<20 {
			return ""
		}
		b, err := s.Data()
		if err != nil {
			return ""
		}
		return strings.ReplaceAll(string(b), "\x00", "\n")
	}
	var tiers []cudaview.PipelineTier
	names := []string{fn.Name}
	const prefix = ".nv.tileir.debug_txt."
	for _, s := range f.Sections {
		if strings.HasPrefix(s.Name, prefix) {
			if src := text(s.Name); src != "" {
				tiers = append(tiers, buildTier("Tile IR", strings.TrimPrefix(s.Name, prefix), "mlir", src, nil, fn.Name, nil, names, nil))
			}
		}
	}
	if src := text(".nv_debug_ptx_txt"); src != "" {
		tiers = append(tiers, buildTier("PTX", m.ID+".ptx", "ptx", src, nil, fn.Name, nil, names, nil))
	}
	// Reuse the annotated instruction rows, including stalls and source
	// locations. The table listing starts with a function header.
	if len(sass.Lines) == 0 {
		sass = instructionListing(m, table)
	}
	if len(sass.Lines) != len(fn.Instructions)+1 || sass.Lines[0].SemanticTag != "entry" {
		return
	}
	tiers = append(tiers, sass)
	bindSampleFrames(tiers, c, m, fn)
	withSource := func(old []cudaview.PipelineTier) []cudaview.PipelineTier {
		var out []cudaview.PipelineTier
		for _, t := range old {
			if (t.Language == "go" || t.Language == "cuda") && len(t.Lines) > 0 {
				out = append(out, t)
			}
		}
		return append(out, tiers...)
	}
	data.Tiers = withSource(data.Tiers)
	data.Kernels = names
	data.KernelTiers[fn.Name] = withSource(data.KernelTiers[fn.Name])
	data.Diagnostics = slices.DeleteFunc(data.Diagnostics, func(s string) bool { return strings.HasPrefix(s, "this module holds no source") })
}

// bindSampleFrames links only the literal file and line identities on one
// sampled stack. Reject a stale ordinal even if the function name matches.
func bindSampleFrames(tiers []cudaview.PipelineTier, c *cudaprof.Capture, m cudaprof.Module, fn cudaprof.InstructionBlock) {
	byFile := map[string][]cudaview.PipelineLine{}
	for _, t := range tiers {
		if t.Language == "sass" && t.FileName == m.Code.Instructions && len(t.Lines) > 0 && t.Lines[0].SemanticTag == "entry" {
			byFile[m.ID+".sass"] = t.Lines[1:]
			continue
		}
		byFile[t.FileName] = t.Lines
	}
	for _, sample := range c.Profile.Sample {
		ids, off := sample.Label["module_id"], sample.NumLabel["pc_offset"]
		if len(ids) != 1 || ids[0] != moduleLabel(m) || len(off) != 1 || off[0] < 0 || len(sample.Location) == 0 {
			continue
		}
		leaf := sample.Location[0].Line
		if len(leaf) == 0 || leaf[0].Function == nil || leaf[0].Function.Name != fn.Name+".SASS" || leaf[0].Function.Filename != m.ID+".sass" {
			continue
		}
		n := leaf[0].Line
		if n <= 0 || n > int64(len(fn.Instructions)) || fn.Instructions[n-1].Address != uint64(off[0]) {
			continue
		}
		key := fmt.Sprintf("sample:%d:%s:+0x%x", m.DriverID, fn.Name, off[0])
		for _, loc := range sample.Location {
			for _, frame := range loc.Line {
				if frame.Function == nil || frame.Line <= 0 {
					continue
				}
				lines := byFile[frame.Function.Filename]
				if frame.Line > int64(len(lines)) {
					continue
				}
				line := &lines[frame.Line-1]
				if !slices.Contains(line.TraceKeys, key) {
					line.TraceKeys = append(line.TraceKeys, key)
				}
			}
		}
	}
}
