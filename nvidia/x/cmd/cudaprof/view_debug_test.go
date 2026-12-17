package main

import (
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestStallLabelNotDuration(t *testing.T) {
	p := &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}, {Type: "pc_samples", Unit: "samples"}}, Sample: []*profile.Sample{{Value: []int64{500, 3}, Label: map[string][]string{"sass.stall": {"sleeping"}}, Location: []*profile.Location{{Line: []profile.Line{{Function: &profile.Function{Name: "K.SASS"}}}}}}}}
	for _, want := range []int64{3, 0} {
		m, _ := extractSASSStallMap(&cudaprof.Capture{Profile: p}, nil)
		if m.totalStalls != want {
			t.Errorf("got %d stalls, want %d", m.totalStalls, want)
		}
		p.SampleType = p.SampleType[:1]
		p.Sample[0].Value = p.Sample[0].Value[:1]
	}
}

func TestMixedExternalSites(t *testing.T) {
	c := &cudaprof.Capture{Files: map[string][]byte{cudaprof.ExternalStacksName: []byte(`{"stacks":[{"frames":["K (host.cpp:15)","run (app.py:21)"]},{"frames":["main (main.go:6)"]},{"frames":["unknown"]}]}`)}}
	sites, _, _, _ := readDynamicHostSites(c, "", nil, nil)
	if len(sites) != 3 || sites[0].Lang != "C++" || sites[1].Lang != "go" || sites[2].Lang != "host" {
		t.Fatalf("sites: %+v", sites)
	}
}

func TestSampleFrameLinks(t *testing.T) {
	m := cudaprof.Module{ID: "m", DriverID: 7}
	fn := cudaprof.InstructionBlock{Name: "K", Instructions: []cudaprof.TableInstruction{{Address: 16}}}
	loc := func(file, name string, line int64) *profile.Location {
		return &profile.Location{Line: []profile.Line{{Function: &profile.Function{Name: name, Filename: file}, Line: line}}}
	}
	s := &profile.Sample{Label: map[string][]string{"module_id": {"7"}}, NumLabel: map[string][]int64{"pc_offset": {16}}, Location: []*profile.Location{
		loc("m.sass", "K.SASS", 1), loc("m.ptx", "K.PTX", 1), loc("m.tile", "K.TileIR", 1), loc("other.cc", "caller", 1)}}
	c := &cudaprof.Capture{Profile: &profile.Profile{Sample: []*profile.Sample{s}}}
	tiers := []cudaview.PipelineTier{}
	for _, file := range []string{"m.sass", "m.ptx", "m.tile"} {
		tiers = append(tiers, cudaview.PipelineTier{FileName: file, Lines: []cudaview.PipelineLine{{Num: 1}}})
	}
	for _, tc := range []struct {
		id   string
		off  int64
		want int
	}{{"8", 16, 0}, {"7", 32, 0}, {"7", 16, 1}, {"7", 16, 1}} {
		s.Label["module_id"][0] = tc.id
		s.NumLabel["pc_offset"][0] = tc.off
		bindSampleFrames(tiers, c, m, fn)
		for _, tier := range tiers {
			got := tier.Lines[0].TraceKeys
			if len(got) != tc.want || tc.want == 1 && got[0] != "sample:7:K:+0x10" {
				t.Errorf("%s module %s +%d: %v", tier.FileName, tc.id, tc.off, got)
			}
		}
	}
}

func TestSampleFrameAfterHeader(t *testing.T) {
	var m cudaprof.Module
	m.ID = "m"
	m.DriverID = 7
	m.Code.Instructions = "listing.json"
	fn := cudaprof.InstructionBlock{Name: "K", Instructions: []cudaprof.TableInstruction{{Address: 16}}}
	tier := instructionListing(m, &cudaprof.InstructionTable{Functions: []cudaprof.InstructionBlock{fn}})
	s := &profile.Sample{Label: map[string][]string{"module_id": {"7"}}, NumLabel: map[string][]int64{"pc_offset": {16}}, Location: []*profile.Location{{Line: []profile.Line{{Function: &profile.Function{Name: "K.SASS", Filename: "m.sass"}, Line: 1}}}}}
	c := &cudaprof.Capture{Profile: &profile.Profile{Sample: []*profile.Sample{s}}}
	bindSampleFrames([]cudaview.PipelineTier{tier}, c, m, fn)
	if len(tier.Lines[0].TraceKeys) != 0 || len(tier.Lines[1].TraceKeys) != 1 {
		t.Fatalf("wrong instruction: %+v", tier.Lines)
	}
}

func TestDebugListingsLegacyCubin(t *testing.T) {
	image := syntheticCubinForRepro("K", 90, 16, 0, 8, 0, nil)
	// CUDA 12.6 writes the toolkit version to e_version.
	image[elf.EI_ABIVERSION] = 7
	binary.LittleEndian.PutUint32(image[20:24], 126)
	binary.LittleEndian.PutUint32(image[48:52], 90)

	m := cudaprof.Module{ID: "m", DriverID: 7, ImageSHA256: fmt.Sprintf("%x", sha256.Sum256(image))}
	m.Code.Instructions = "listing.json"
	m.Code.CUBIN = "m.cubin"
	fn := cudaprof.InstructionBlock{Name: "K", Instructions: []cudaprof.TableInstruction{{Opcode: "EXIT"}}}
	listing, err := json.Marshal(cudaprof.InstructionTable{ImageSHA256: m.ImageSHA256, Functions: []cudaprof.InstructionBlock{fn}})
	if err != nil {
		t.Fatal(err)
	}
	c := &cudaprof.Capture{Profile: &profile.Profile{}, Files: map[string][]byte{m.Code.CUBIN: image, m.Code.Instructions: listing}}
	data := &cudaview.PipelineViewData{KernelTiers: make(map[string][]cudaview.PipelineTier)}
	addDebugListings(data, c, m)
	if len(data.Tiers) != 1 || data.Tiers[0].Language != "sass" || len(data.Tiers[0].Lines) != 2 {
		t.Fatalf("got tiers %v, diagnostics %v, want SASS listing", data.Tiers, data.Diagnostics)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(image)); got != m.ImageSHA256 {
		t.Error("opening the cubin changed the captured image")
	}
}
