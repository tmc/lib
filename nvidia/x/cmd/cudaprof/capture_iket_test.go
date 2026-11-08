package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

func TestCaptureIKETHelperProcess(t *testing.T) {
	if os.Getenv("CUDAPROF_PROTOCOL") == "" {
		return
	}
	mode := ""
	for i, arg := range os.Args {
		if arg == "--" && i+1 < len(os.Args) {
			mode = os.Args[i+1]
			break
		}
	}
	switch mode {
	case "write-one":
		out := os.Getenv("CUDAPROFILE_IKET_OUT")
		if out == "" {
			os.Exit(2)
		}
		trace := `{"schema_version":1,"device":"NVIDIA GB10","launches":[{"kernel_name":"megakernel","grid":[1,1,1],"block":[32,1,1],"events":[{"region_id":1,"region_name":"dma","block_x":0,"warp":0,"start_ts":1000,"end_ts":2000}]}]}` + "\n"
		if err := os.WriteFile(out, []byte(trace), 0600); err != nil {
			os.Exit(3)
		}
	case "write-two":
		dir := os.Getenv("CUDAPROFILE_IKET_OUT_DIR")
		if dir == "" {
			os.Exit(2)
		}
		for rank := 0; rank < 2; rank++ {
			trace := fmt.Sprintf(`{"schema_version":1,"device":"NVIDIA GB10","launches":[{"kernel_name":"megakernel_rank%d","grid":[1,1,1],"block":[32,1,1],"events":[{"region_id":1,"region_name":"dma","block_x":0,"warp":0,"rank":%d,"start_ts":%d,"end_ts":%d}]}]}`+"\n",
				rank, rank, 1000+rank*100, 2000+rank*100)
			name := filepath.Join(dir, fmt.Sprintf("rank%d.iket.json", rank))
			if err := os.WriteFile(name, []byte(trace), 0600); err != nil {
				os.Exit(3)
			}
		}
	case "write-nothing":
		// Intentionally write no IKET sidecar.
	}
	os.Exit(0)
}

func readCaptureAndManifest(t *testing.T, capturePath string) (*cudacapture.Capture, cudacapture.Manifest) {
	t.Helper()
	f, err := os.Open(capturePath)
	if err != nil {
		t.Fatalf("open capture: %v", err)
	}
	defer f.Close()
	cap, err := cudacapture.Read(f)
	if err != nil {
		t.Fatalf("cudacapture.Read: %v", err)
	}
	unpackDir := filepath.Join(t.TempDir(), "unpacked")
	if err := cudacapture.WriteDir(unpackDir, cap); err != nil {
		t.Fatalf("cudacapture.WriteDir: %v", err)
	}
	manifestBytes, err := os.ReadFile(filepath.Join(unpackDir, "manifest.json"))
	if err != nil {
		t.Fatalf("read manifest.json: %v", err)
	}
	var m cudacapture.Manifest
	if err := json.Unmarshal(manifestBytes, &m); err != nil {
		t.Fatalf("unmarshal manifest.json: %v", err)
	}
	return cap, m
}

func TestCaptureRecordIKETSidecar(t *testing.T) {
	t.Run("single_sidecar", func(t *testing.T) {
		tmp := t.TempDir()
		iketPath := filepath.Join(tmp, "trace.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")
		t.Setenv("CUDAPROFILE_IKET_OUT", iketPath)

		err := runCaptureCommand([]string{
			"--no-inject", "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-one",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		wantBytes, err := os.ReadFile(iketPath)
		if err != nil {
			t.Fatalf("child did not write %s: %v", iketPath, err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		gotBytes, ok := cap.Files["trace.iket.json"]
		if !ok {
			t.Fatalf("cap.Files missing trace.iket.json; keys = %v", slices.Sorted(maps.Keys(cap.Files)))
		}
		if !bytes.Equal(gotBytes, wantBytes) {
			t.Fatalf("cap.Files[trace.iket.json] mismatch: got %d bytes, want %d bytes", len(gotBytes), len(wantBytes))
		}
		wantSum := fmt.Sprintf("%x", sha256.Sum256(wantBytes))
		if gotSum := manifest.SHA256["trace.iket.json"]; gotSum != wantSum {
			t.Fatalf("manifest.json sha256[trace.iket.json] = %q, want %q", gotSum, wantSum)
		}
		if got := manifest.Unavailable["iket"]; got != "" {
			t.Fatalf("unexpected code_unavailable[iket] = %q", got)
		}
	})

	t.Run("child_writes_nothing", func(t *testing.T) {
		tmp := t.TempDir()
		iketPath := filepath.Join(tmp, "missing.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")
		t.Setenv("CUDAPROFILE_IKET_OUT", iketPath)

		err := runCaptureCommand([]string{
			"--no-inject", "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-nothing",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		const wantUnavailable = "iket: requested, none produced"
		if got := cap.CodeUnavailable["iket"]; got != wantUnavailable {
			t.Fatalf("cap.CodeUnavailable[iket] = %q, want %q", got, wantUnavailable)
		}
		if got := manifest.Unavailable["iket"]; got != wantUnavailable {
			t.Fatalf("manifest.json code_unavailable[iket] = %q, want %q", got, wantUnavailable)
		}
	})

	t.Run("glob_no_match", func(t *testing.T) {
		tmp := t.TempDir()
		globPattern := filepath.Join(tmp, "*.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")

		err := runCaptureCommand([]string{
			"--no-inject", "-iket", globPattern, "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-nothing",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		const wantUnavailable = "iket: requested, none produced"
		if got := cap.CodeUnavailable["iket"]; got != wantUnavailable {
			t.Fatalf("cap.CodeUnavailable[iket] = %q, want %q", got, wantUnavailable)
		}
		if got := manifest.Unavailable["iket"]; got != wantUnavailable {
			t.Fatalf("manifest.json code_unavailable[iket] = %q, want %q", got, wantUnavailable)
		}
	})

	t.Run("glob_two_matches", func(t *testing.T) {
		tmp := t.TempDir()
		globPattern := filepath.Join(tmp, "*.iket.json")
		outPath := filepath.Join(tmp, "capture.pprof")
		t.Setenv("CUDAPROFILE_IKET_OUT_DIR", tmp)

		err := runCaptureCommand([]string{
			"--no-inject", "-iket", globPattern, "-o", outPath, "--",
			os.Args[0], "-test.run=TestCaptureIKETHelperProcess", "--", "write-two",
		})
		if err != nil {
			t.Fatalf("runCaptureCommand: %v", err)
		}
		cap, manifest := readCaptureAndManifest(t, outPath)
		for _, name := range []string{"rank0.iket.json", "rank1.iket.json"} {
			diskBytes, err := os.ReadFile(filepath.Join(tmp, name))
			if err != nil {
				t.Fatalf("read %s: %v", name, err)
			}
			gotBytes, ok := cap.Files[name]
			if !ok {
				t.Fatalf("cap.Files missing %s; keys = %v", name, slices.Sorted(maps.Keys(cap.Files)))
			}
			if !bytes.Equal(gotBytes, diskBytes) {
				t.Fatalf("cap.Files[%s] bytes mismatch", name)
			}
			wantSum := fmt.Sprintf("%x", sha256.Sum256(diskBytes))
			if gotSum := manifest.SHA256[name]; gotSum != wantSum {
				t.Fatalf("manifest.json sha256[%s] = %q, want %q", name, gotSum, wantSum)
			}
		}
		if got := manifest.Unavailable["iket"]; got != "" {
			t.Fatalf("unexpected code_unavailable[iket] = %q", got)
		}
	})
}
