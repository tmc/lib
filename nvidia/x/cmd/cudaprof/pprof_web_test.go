package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestRawReasons(t *testing.T) {
	const prefix = "smsp__pcsamp_warps_issue_stalled_"
	rows := []capturePCSample{
		{3, "tile_add", 16, 2, map[string]uint64{prefix + "sleeping": 2}},
		{3, "tile_add", 0, 3, map[string]uint64{prefix + "sleeping": 2, prefix + "wait": 1}},
		{3, "tile_add", 24, 5, map[string]uint64{prefix + "wait": 5}},
	}
	for _, tt := range []struct {
		name   string
		change func([]capturePCSample)
	}{
		{"ok", nil},
		{"wrong module", func(r []capturePCSample) { r[0].ModuleID++ }},
		{"wrong PC", func(r []capturePCSample) { r[0].Offset++ }},
		{"incomplete", func(r []capturePCSample) { r[0].Reasons = nil }},
		{"duplicate", func(r []capturePCSample) { r[0] = r[1] }},
		{"wrong count", func(r []capturePCSample) { r[0].Samples = 4; r[0].Reasons = map[string]uint64{"wait": 4} }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := slices.Clone(rows)
			if tt.change != nil {
				tt.change(r)
			}
			data, err := json.Marshal(map[string]any{"status": map[string]any{"pc_samples": r}})
			if err != nil {
				t.Fatal(err)
			}
			p := nativeGoProfile()
			c := &cudaprof.Capture{Profile: p, Files: map[string][]byte{"capture-status.json": data}}
			err = addRawReasons(c)
			if tt.change != nil {
				if err == nil || len(p.SampleType) != 2 || len(p.Sample[0].Value) != 2 {
					t.Fatalf("partial or accepted expansion: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			i, ok := resolveSampleIndex(p, "raw_sleeping")
			if !ok {
				t.Fatal("missing raw_sleeping")
			}
			for _, s := range p.Sample {
				off, _, _ := sampleOffset(s)
				if s.Value[i] != map[uint64]int64{0: 2, 16: 2}[off] || s.Value[i]+s.Value[i+1] != s.Value[1] {
					t.Errorf("offset %d: %v", off, s.Value)
				}
			}
		})
	}
}

func TestWebSamples(t *testing.T) {
	p := &profile.Profile{DefaultSampleType: "kernel_time", SampleType: []*profile.ValueType{{Type: "kernel_time"}, {Type: "copy_bytes"}, {Type: pcSampleType}}, Sample: []*profile.Sample{{Value: []int64{10, 0, 3}}}}
	original := slices.Clone(p.SampleType)
	webSamples(p, "2")
	if len(p.SampleType) != 3 {
		t.Fatal("renumbered explicit selection")
	}
	webSamples(p, "")
	if p.DefaultSampleType != pcSampleType || len(p.SampleType) != 2 || p.SampleType[1].Type != pcSampleType || !slices.Equal(p.Sample[0].Value, []int64{10, 3}) {
		t.Fatal("incorrect web menu")
	}
	next := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("source text")) })
	for _, tt := range []struct{ metric, want string }{
		{"kernel_time", "f=MatMul&amp;si=pc_samples"}, {"copy_bytes", "no recorded values"}, {pcSampleType, "source text"}, {"", "source text"},
	} {
		w := httptest.NewRecorder()
		sampleGuide(p, p.SampleType, "", next).ServeHTTP(w, httptest.NewRequest("GET", "/source?f=MatMul&si="+tt.metric, nil))
		if !strings.Contains(w.Body.String(), tt.want) {
			t.Errorf("%s: %s", tt.metric, w.Body.String())
		}
	}
	for _, path := range []string{"/top?si=1", "/source?si=copy_bytes", "/flamegraph?si=copy_bytes"} {
		w := httptest.NewRecorder()
		sampleGuide(p, original, "", next).ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if !strings.Contains(w.Body.String(), "no recorded values") {
			t.Fatal(w.Body.String())
		}
	}
	p.Sample[0].Value[1] = 0
	w := httptest.NewRecorder()
	sampleGuide(p, p.SampleType, "kernel_time", next).ServeHTTP(w, httptest.NewRequest("GET", "/source", nil))
	if !strings.Contains(w.Body.String(), "--pcsampling") {
		t.Fatal(w.Body.String())
	}
}

func TestWebListings(t *testing.T) {
	var m cudaprof.Module
	m.ID = "../module"
	m.Code.Instructions = "instructions"
	m.ImageSHA256 = "same"
	p := &profile.Profile{Function: []*profile.Function{{Name: "a.SASS", Filename: "../module.sass"}, {Name: "b.SASS", Filename: "../module.sass"}}}
	c := &cudaprof.Capture{Profile: p, Modules: []cudaprof.Module{m}, Files: map[string][]byte{"instructions": []byte(`{"image_sha256":"same","functions":[{"name":"a","instructions":[{"opcode":"ADD"}]},{"name":"b","instructions":[{"opcode":"MUL"}]}]}`)}}
	dir := t.TempDir()
	if err := writeListings(c, dir); err != nil {
		t.Fatal(err)
	}
	for i, want := range []string{"ADD", "MUL"} {
		path := p.Function[i].Filename
		if filepath.Dir(path) != dir {
			t.Fatal(path)
		}
		b, err := os.ReadFile(path)
		if err != nil || strings.Count(string(b), "\n") != 1 || !strings.Contains(string(b), want) {
			t.Errorf("%s: %s %v", path, b, err)
		}
	}
}
