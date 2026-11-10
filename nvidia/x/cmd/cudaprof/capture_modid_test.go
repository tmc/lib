package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudasass"
)

// TestModuleDigestDecodes reads the image digest the agent writes on each
// module record into the census.
func TestModuleDigestDecodes(t *testing.T) {
	sum := strings.Repeat("ab", 32)
	journalPath := filepath.Join(t.TempDir(), "capture.journal")
	appendRecords(t, journalPath, moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
		{Kind: wire.KindModule, Payload: []byte(`{"kind":"module","module_id":22,"module_size":4096,"module_file":"","module_stored":false,"module_reason":"over per-module budget","module_unchecked":false,"module_sha256":"` + sum + `"}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":100,"end":200,"module_id":22}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
	})
	_, _, metrics, _, _, _, err := observeJournal(journalPath, moduleSession, 1234, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(metrics.modules) != 1 || metrics.modules[0].SHA256 != sum {
		t.Fatalf("census = %+v, want one module with sha256 %s", metrics.modules, sum)
	}
}

// modidCapture writes a one-worker capture whose stored image is image, with
// census as the agent's module records and one PC sample at each offset, and
// reads it back. The disassembly is fusedGateSASS, as nvdisasm on a GPU host
// would produce it.
func modidCapture(t *testing.T, image []byte, census []captureModule, offsets ...uint64) (*cudacapture.Capture, error) {
	t.Helper()
	old := disassembleModule
	t.Cleanup(func() { disassembleModule = old })
	disassembleModule = func([]byte) (*cudasass.Disassembly, error) { return cudasass.ParseString(fusedGateSASS) }

	scratch := t.TempDir()
	modules := filepath.Join(scratch, "process-1234-1", "modules")
	if err := os.MkdirAll(modules, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modules, "module-0000-id22.cubin"), image, 0o644); err != nil {
		t.Fatal(err)
	}
	result := captureResult{
		Session:    moduleSession,
		TargetPID:  1234,
		Outcome:    captureOutcomeCollected,
		ScratchDir: scratch,
		Modules:    census,
		Activities: []captureActivity{{Subtype: "kernel", Name: "fused_gate", Valid: true, Start: 100, End: 200, ModuleID: 22}},
		PCSampling: &capturePCSampling{Period: 10, Distinct: uint32(len(offsets)), Written: uint32(len(offsets)), Folded: 7 * uint64(len(offsets)), Total: 7 * uint64(len(offsets))},
	}
	for _, off := range offsets {
		result.PCSamples = append(result.PCSamples, capturePCSample{ModuleID: 22, Function: "fused_gate", Offset: off, Samples: 7})
	}
	out := filepath.Join(t.TempDir(), "capture.pprof")
	if err := writeCaptureStatus(out, result, captureArtifactBudget{}); err != nil {
		return nil, err
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	c, err := cudacapture.Read(f)
	if err != nil {
		t.Fatalf("read capture: %v", err)
	}
	return c, nil
}

// TestModuleIdentityReachesTheCapture runs a capture through to a reader that
// has no disassembler. The module carries the agent's digest; its samples
// carry the offset CUPTI reported, resolved or not; and the instruction table
// written beside it is what the line report reads.
func TestModuleIdentityReachesTheCapture(t *testing.T) {
	image := []byte("\x7fELFcubin-a")
	// A census entry for another worker's image under the same file name
	// comes first: the stored bytes, not the order, pick the entry.
	census := []captureModule{
		{ID: 99, Size: 12, File: "module-0000-id22.cubin", Stored: true, SHA256: digest([]byte("another image"))},
		{ID: 22, Size: uint64(len(image)), File: "module-0000-id22.cubin", Stored: true, SHA256: digest(image)},
	}
	c, err := modidCapture(t, image, census, 0x10, 0x18)
	if err != nil {
		t.Fatalf("write capture: %v", err)
	}
	if len(c.Modules) != 1 {
		t.Fatalf("modules = %+v, want 1", c.Modules)
	}
	m := c.Modules[0]
	if m.DriverID != 22 || m.ImageSHA256 != digest(image) {
		t.Errorf("module = driver %d sha256 %s, want driver 22 sha256 %s", m.DriverID, m.ImageSHA256, digest(image))
	}

	table, err := cudacapture.ModuleInstructions(c, m)
	if err != nil || table == nil {
		t.Fatalf("instruction table = %v, %v; want the module's", table, err)
	}
	if len(table.Functions) != 1 || table.Functions[0].Name != "fused_gate" || len(table.Functions[0].Instructions) != 4 {
		t.Errorf("table = %+v, want fused_gate with all 4 instructions", table.Functions)
	}

	// 0x18 is between instructions, so it resolves to no ordinal. Its
	// offset must survive anyway: a frame with neither read as PC 0.
	offsets := map[int64]bool{}
	for _, s := range c.Profile.Sample {
		for _, off := range s.NumLabel[pcOffsetLabel] {
			offsets[off] = true
		}
	}
	if !offsets[0x10] || !offsets[0x18] || len(offsets) != 2 {
		t.Errorf("pc_offset labels = %v, want 0x10 and 0x18", offsets)
	}

	// The image is not a real cubin, so a reader that fell back to
	// disassembling it would fail here, with nvdisasm or without it.
	var buf bytes.Buffer
	if err := printCaptureLines(&buf, c, "fused_gate", "pc_samples", "profile"); err != nil {
		t.Fatalf("lines: %v", err)
	}
	if !strings.Contains(buf.String(), "kernels.go:15") {
		t.Errorf("line report does not attribute the sample to kernels.go:15:\n%s", buf.String())
	}
}

// TestModuleIdentityRejectsAnotherImage fails a capture whose stored image
// hashes to no digest the agent recorded for that file. Samples read against
// it would be attributed to code the target did not run.
func TestModuleIdentityRejectsAnotherImage(t *testing.T) {
	census := []captureModule{{ID: 22, Size: 12, File: "module-0000-id22.cubin", Stored: true, SHA256: digest([]byte("the loaded image"))}}
	_, err := modidCapture(t, []byte("\x7fELFcubin-a"), census, 0x10)
	if err == nil || !strings.Contains(err.Error(), "not one the target loaded") {
		t.Fatalf("write capture = %v, want a digest mismatch", err)
	}
}

// TestModuleWithoutDigestHasNoTable keeps the capture an agent older than
// the digest produces: the module is declared, and no table is written,
// because a table must name the image it describes.
func TestModuleWithoutDigestHasNoTable(t *testing.T) {
	census := []captureModule{{ID: 22, Size: 12, File: "module-0000-id22.cubin", Stored: true}}
	c, err := modidCapture(t, []byte("\x7fELFcubin-a"), census, 0x10)
	if err != nil {
		t.Fatalf("write capture: %v", err)
	}
	if len(c.Modules) != 1 || c.Modules[0].DriverID != 22 || c.Modules[0].ImageSHA256 != "" || c.Modules[0].Code.Instructions != "" {
		t.Errorf("modules = %+v, want driver 22 with no digest and no table", c.Modules)
	}
}
