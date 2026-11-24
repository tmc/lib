package cudaprof_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func testMinimalCapture() *cudaprof.Capture {
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "device_time", Unit: "nanoseconds"}},
		TimeNanos:  1,
	}
	return &cudaprof.Capture{
		Profile: p,
		CodeUnavailable: map[string]string{
			"source": "test",
			"ptx":    "test",
			"cubin":  "test",
			"sass":   "test",
		},
		Files: map[string][]byte{
			"capture-status.json": []byte(`{"status":{"run_completeness":"complete"}}`),
		},
	}
}

func TestOpenPprofAndDir(t *testing.T) {
	dir := t.TempDir()
	pprofPath := filepath.Join(dir, "sample.pprof")
	f, err := os.Create(pprofPath)
	if err != nil {
		t.Fatal(err)
	}
	want := testMinimalCapture()
	if err := cudaprof.Write(f, want); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	got, err := cudaprof.Open(pprofPath)
	if err != nil {
		t.Fatalf("Open(%q): %v", pprofPath, err)
	}
	if got.Profile == nil {
		t.Fatal("Open returned nil Profile")
	}
	if string(got.Files["capture-status.json"]) != string(want.Files["capture-status.json"]) {
		t.Errorf("capture-status.json = %q, want %q", got.Files["capture-status.json"], want.Files["capture-status.json"])
	}

	extracted := filepath.Join(dir, "extracted")
	if err := cudaprof.WriteDir(extracted, want); err != nil {
		t.Fatal(err)
	}
	gotDir, err := cudaprof.Open(extracted)
	if err != nil {
		t.Fatalf("Open(%q): %v", extracted, err)
	}
	if string(gotDir.Files["capture-status.json"]) != string(want.Files["capture-status.json"]) {
		t.Errorf("dir capture-status.json = %q, want %q", gotDir.Files["capture-status.json"], want.Files["capture-status.json"])
	}
}

func TestOpenMissingAndLimits(t *testing.T) {
	if _, err := cudaprof.Open(filepath.Join(t.TempDir(), "missing.pprof")); err == nil {
		t.Fatal("Open on missing path succeeded")
	}

	dir := t.TempDir()
	pprofPath := filepath.Join(dir, "tiny.pprof")
	f, err := os.Create(pprofPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, testMinimalCapture()); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	// An explicit tiny InputBytes bound must reject the file.
	if _, err := cudaprof.OpenLimits(pprofPath, cudaprof.Limits{InputBytes: 8}); err == nil {
		t.Fatal("OpenLimits with InputBytes=8 succeeded")
	}
}
