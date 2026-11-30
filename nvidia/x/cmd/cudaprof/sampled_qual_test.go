package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func sampledFixtureManifest() sampledQualManifest {
	p := sampledProvenance{"GB300 sm_103", "driver", "CUDA", "PL20 1x C32", "burst wall time"}
	m := sampledQualManifest{
		FullNode:    sampledControl{"full.cdw1", p},
		SampledNode: sampledControl{"sampled.cdw1", p},
	}
	m.Bursts.Provenance = p
	m.Bursts.Blocks = []sampledBurstBlock{{100, 102.6, 102.6, 100}, {100, 102.6, 102.6, 100}}
	return m
}

func TestQualifySampled(t *testing.T) {
	for _, tc := range []struct {
		name, verdict    string
		overhead         float64
		shift            int64
		bimodal, missing bool
	}{
		{"clean", "PASS", 2.6, 80, false, false},
		{"overhead", "FAIL", 4.5, 80, false, false},
		{"shares", "FAIL", 2.6, 240, false, false},
		{"below share boundary", "PASS", 2.6, 199, false, false},
		{"exact boundaries", "PASS", 4, 200, false, false},
		{"above share boundary", "FAIL", 2.6, 201, false, false},
		{"bimodal", "HOLD", 2.6, 80, true, false},
		{"missing journal provenance", "FAIL", 2.6, 80, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := sampledFixtureManifest()
			for i := range m.Bursts.Blocks {
				base := 100.0
				if tc.bimodal {
					base = []float64{184, 215}[i]
				}
				p := base * (1 + tc.overhead/100)
				m.Bursts.Blocks[i] = sampledBurstBlock{base, p, p, base}
			}
			got := qualifySampled(m, func(path string) (timeline.Records, error) {
				j := timeline.Journal{Name: path}
				a := int64(5000)
				if path == m.SampledNode.Path {
					a += tc.shift
					if !tc.missing {
						j.GraphNodeSampling = &timeline.GraphNodeSamplingConfig{SampleEvery: 32, SampleWindow: 4, TotalLaunches: 32}
					}
				}
				return timeline.Records{Journals: []timeline.Journal{j}, Activities: []timeline.Activity{
					{Journal: path, Name: "a", Subtype: "kernel", Start: 1, End: 1 + a, GraphNodeID: 1, Correlation: 1},
					{Journal: path, Name: "b", Subtype: "kernel", Start: 1, End: 10001 - a, GraphNodeID: 2, Correlation: 1},
				}}, nil
			})
			if got.Verdict != tc.verdict || len(got.Reasons) == 0 {
				t.Fatalf("got %+v, want %s", got, tc.verdict)
			}
		})
	}
}

func TestQualifySampledCLI(t *testing.T) {
	dir := t.TempDir()
	m := sampledFixtureManifest()
	for _, name := range []string{m.FullNode.Path, m.SampledNode.Path} {
		b := &journalBuilder{session: [16]byte{0x42}}
		b.append(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
		mode := "node"
		if name == m.SampledNode.Path {
			mode = "node-sampled"
		}
		b.append(wire.KindCapability, map[string]any{"kind": "capability", "graph_trace_mode": mode})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "name": "one", "valid": true,
			"start": 100, "end": 200, "graph_id": 2, "graph_node_id": 1, "correlation": 3,
		})
		final := map[string]any{"kind": "finalized", "state": "collected"}
		if name == m.SampledNode.Path {
			final["graph_node_sampling"] = timeline.GraphNodeSamplingConfig{SampleEvery: 32, SampleWindow: 4, TotalLaunches: 32}
		}
		b.append(wire.KindFinalized, final)
		if err := os.WriteFile(filepath.Join(dir, name), b.unfinalized(), 0600); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		name, verdict string
		exit          int
	}{
		{"pass", "PASS", 0}, {"bimodal", "HOLD", 3}, {"provenance", "FAIL", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := m
			input.Bursts.Blocks = append([]sampledBurstBlock(nil), m.Bursts.Blocks...)
			switch tc.name {
			case "bimodal":
				input.Bursts.Blocks[1].U1, input.Bursts.Blocks[1].U2 = 215, 215
			case "provenance":
				input.Bursts.Provenance.CUDA = ""
			}
			data, err := json.Marshal(input)
			if err != nil {
				t.Fatal(err)
			}
			manifest := filepath.Join(dir, tc.name+".json")
			md := filepath.Join(dir, tc.name+".md")
			if err := os.WriteFile(manifest, data, 0600); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			err = runSampledQual([]string{"-manifest", manifest, "-markdown", md}, &out)
			if tc.exit == 0 && err != nil {
				t.Fatal(err)
			}
			if tc.exit != 0 {
				var e *exitCodeError
				if !errors.As(err, &e) || e.Code != tc.exit {
					t.Fatalf("got %v, want exit %d", err, tc.exit)
				}
			}
			var got sampledQualReceipt
			if err := json.Unmarshal(out.Bytes(), &got); err != nil || got.Verdict != tc.verdict {
				t.Fatalf("got %s (%v), want %s", out.String(), err, tc.verdict)
			}
			text, err := os.ReadFile(md)
			if err != nil || !strings.Contains(string(text), "**"+tc.verdict+"**") {
				t.Fatalf("Markdown receipt = %q, %v", text, err)
			}
		})
	}
}
