package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

type stallmapJournalFixture struct {
	b     *journalBuilder
	mod   map[string]any
	row   map[string]any
	sum   map[string]any
	end   map[string]any
	extra func(*journalBuilder)
}

func kernelStallmapFixture(t *testing.T, alter func(*stallmapJournalFixture)) (*cudaprof.Capture, []byte, string) {
	t.Helper()
	data, err := os.ReadFile("../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(data)))
	if err != nil {
		t.Fatal(err)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(cubin))
	b := newProcessJournalBuilder(123, 2)
	w := &stallmapJournalFixture{
		b: b,
		mod: map[string]any{
			"kind": "module", "module_id": 12, "module_file": "module.cubin", "module_stored": true,
			"module_size": len(cubin), "module_sha256": digest,
		},
		row: map[string]any{
			"kind": "pcsample", "module_id": 12, "pc_function": "addk", "pc_offset": 0, "pc_samples": 3,
			"pc_reasons": map[string]uint64{"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 2, "stall_selected": 1},
		},
		sum: map[string]any{
			"kind": "pcsampling", "pc_total": 3, "pc_folded": 3, "pc_distinct": 1, "pc_written": 1,
			"pc_dropped": 0, "pc_hw_dropped": 0, "pc_unkeyed": 0, "pc_overflows": 0, "pc_non_user": 5,
		},
		end: map[string]any{"state": "collected", "dropped": 0},
	}
	if alter != nil {
		alter(w)
	}
	b.append(wire.KindModule, w.mod)
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "name": "addk", "valid": true,
		"start": 150, "end": 180, "correlation": 11, "module_id": 12,
	})
	b.append(wire.KindPCSample, w.row)
	b.append(wire.KindPCSample, w.sum)
	if w.extra != nil {
		w.extra(b)
	}
	b.append(wire.KindFinalized, w.end)
	status := completeStatus()
	status["session"] = hex.EncodeToString(b.session[:])
	status["modules"] = []captureModule{{ID: 12, Stored: true, SHA256: digest, File: "module.cubin"}}
	// The projected rows disagree by design. Replay needs the original wire
	// rows rather than this independently folded convenience projection.
	status["pc_samples"] = []capturePCSample{{ModuleID: 12, Function: "addk", Samples: 999}}
	cap := testCapture(map[string][]byte{
		"capture.journal.gz": gzipBytes(t, b.unfinalized()), "module.cubin": cubin,
	}, status)
	cap.Modules = []cudaprof.Module{{
		ID: "module-12", DriverID: 12, ImageSHA256: digest, Code: cudaprof.CodeFiles{CUBIN: "module.cubin"},
	}}
	return cap, cubin, digest
}

func fixtureStallmapDisassembly() *sass.Disassembly {
	return &sass.Disassembly{Functions: []*sass.Function{{Name: "addk", Instructions: []sass.Instruction{
		{Address: 0, Opcode: "MOV", SourceFile: "/device/kernels/kernel.cu", SourceLine: 9},
		{Address: 16, Opcode: "EXIT"},
	}}}}
}

func TestKernelStallmapReplay(t *testing.T) {
	cap, cubin, digest := kernelStallmapFixture(t, nil)
	path := filepath.Join(t.TempDir(), "capture.pprof")
	writeTestCaptureFile(t, path, cap)
	// Host-only fixture for the nvdisasm boundary. Assert the precise bytes
	// handed to the disassembler were recovered from the retained capture.
	prev := disassembleModule
	t.Cleanup(func() { disassembleModule = prev })
	disassembleModule = func(data []byte) (*sass.Disassembly, error) {
		if !bytes.Equal(data, cubin) {
			t.Fatal("disassembler did not receive the exact CUBIN")
		}
		return fixtureStallmapDisassembly(), nil
	}
	args := []string{"kernel", "stallmap", "-kernel", "addk", "-arch", "sm_121a", "-module-sha256", digest}
	var out bytes.Buffer
	if err := runKernelCLI(append(args, path), &out); err != nil {
		t.Fatal(err)
	}
	canonical := bytes.Clone(out.Bytes())
	var m stallmap.Map
	if err := json.Unmarshal(canonical, &m); err != nil {
		t.Fatal(err)
	}
	if m.Kernel != "addk" || m.Arch != "sm_121a" || m.CubinSHA256 != digest || m.TotalSamples != 3 ||
		m.UnknownSamples != 0 || m.UnlocatedSamples != 0 || m.Launches != 1 || m.GPUTimeNs != 30 ||
		len(m.PCs) != 2 || len(m.Lines) != 1 || m.Lines[0].File != "kernel.cu" || m.Lines[0].Line != 9 ||
		m.PCs[0].Stalls["selected"] != 1 || m.PCs[0].Stalls["long_scoreboard"] != 2 {
		t.Fatalf("map = %+v", m)
	}

	expect := filepath.Join(t.TempDir(), "expected.json")
	if err := os.WriteFile(expect, canonical, 0600); err != nil {
		t.Fatal(err)
	}
	check := append(args, "-expect", expect, path)
	out.Reset()
	if err := runKernelCLI(check, &out); err != nil || !bytes.Equal(out.Bytes(), canonical) {
		t.Fatalf("matching map replay: %q, %v", out.String(), err)
	}
	changed := bytes.Replace(canonical, []byte(`"long_scoreboard":2`), []byte(`"long_scoreboard":1`), 1)
	if err := os.WriteFile(expect, changed, 0600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runKernelCLI(check, &out); err == nil || !strings.Contains(err.Error(), "expected stall map differs") || out.Len() != 0 {
		t.Fatalf("changed map got %q, %v", out.String(), err)
	}
}

func TestKernelStallmapRefusesUnboundEvidence(t *testing.T) {
	for _, tt := range []struct {
		name string
		raw  func(*stallmapJournalFixture)
		cap  func(*cudaprof.Capture)
		code func(*sass.Disassembly)
		want string
	}{
		{name: "raw module mismatch", raw: func(w *stallmapJournalFixture) { w.mod["module_sha256"] = strings.Repeat("0", 64) }, want: "module receipt disagrees"},
		{name: "wrong PC module", raw: func(w *stallmapJournalFixture) { w.row["module_id"] = 13 }, want: "PC sample names another"},
		{name: "summary loss", raw: func(w *stallmapJournalFixture) { w.sum["pc_hw_dropped"] = 1 }, want: "nonzero loss counters"},
		{name: "missing loss counter", raw: func(w *stallmapJournalFixture) { delete(w.sum, "pc_overflows") }, want: "missing or nonzero loss counters"},
		{name: "summary total mismatch", raw: func(w *stallmapJournalFixture) { w.sum["pc_folded"] = 2 }, want: "complete loss-free"},
		{name: "summary row mismatch", raw: func(w *stallmapJournalFixture) { w.sum["pc_written"] = 2 }, want: "complete loss-free"},
		{name: "duplicate summary", raw: func(w *stallmapJournalFixture) {
			w.extra = func(b *journalBuilder) { b.append(wire.KindPCSample, w.sum) }
		}, want: "after its summary"},
		{name: "companion reasons", raw: func(w *stallmapJournalFixture) {
			w.row["pc_reasons"] = map[string]uint64{"long_scoreboard_not_issued": 3}
		}, want: "unsupported independent reason"},
		{name: "different session", raw: func(w *stallmapJournalFixture) {
			w.extra = func(b *journalBuilder) {
				b.session[0]++
				b.append(wire.KindHost, map[string]any{"kind": "host"})
				b.session[0]--
			}
		}, want: "session"},
		{name: "changed CUBIN", cap: func(c *cudaprof.Capture) { c.Files["module.cubin"] = []byte("not the retained image") }, want: "module bytes"},
		{name: "unknown PC", raw: func(w *stallmapJournalFixture) { w.row["pc_offset"] = 256 }, want: "unknown"},
		{name: "missing source line", code: func(d *sass.Disassembly) { d.Functions[0].Instructions[0].SourceLine = 0 }, want: "without source lines"},
		{name: "ambiguous SASS", code: func(d *sass.Disassembly) { d.Functions = append(d.Functions, d.Functions[0]) }, want: "ambiguous SASS"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cap, _, digest := kernelStallmapFixture(t, tt.raw)
			if tt.cap != nil {
				tt.cap(cap)
			}
			disassemble := func([]byte) (*sass.Disassembly, error) {
				d := fixtureStallmapDisassembly()
				if tt.code != nil {
					tt.code(d)
				}
				return d, nil
			}
			m, err := rebuildKernelStallmap(cap, "addk", "sm_121a", digest, disassemble)
			if err == nil || !strings.Contains(err.Error(), tt.want) || m != nil {
				t.Fatalf("got %+v (%v), want refusal containing %q", m, err, tt.want)
			}
		})
	}
}
