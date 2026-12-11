package egtunecmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	autotune "github.com/tmc/lib/nvidia/x/ir/rank"
)

var testWorkerSpecFlag = flag.String("worker-spec", "", "internal test flag for egtune subprocess helper")

func TestEGTuneSubprocessHelper(t *testing.T) {
	if os.Getenv("GO_WANT_EGTUNE_HELPER_PROCESS") != "1" {
		return
	}
	raw := strings.TrimSpace(*testWorkerSpecFlag)
	if raw == "" {
		os.Exit(2)
	}
	var out, errBuf bytes.Buffer
	code := run([]string{"-worker-spec", raw}, &out, &errBuf)
	if code != 0 {
		_, _ = os.Stderr.Write(errBuf.Bytes())
		os.Exit(code)
	}
	_, _ = os.Stdout.Write(out.Bytes())
	os.Exit(0)
}

func TestEGTuneBucketsDryRunNoFakeCubin(t *testing.T) {
	t.Setenv("EGTUNE_FORCE_STATIC_PTXAS", "1")
	cacheDir := filepath.Join(t.TempDir(), "pgo-cache")

	// 1. Run across -buckets 1,2,4,8 with -json and -pgo-cache-dir.
	// Without real GPU measurement and real ELF cubin compilation, egtune must
	// report a dry run, never promote a winner, and never persist fake cubins.
	var out, errBuf bytes.Buffer
	code := run([]string{
		"-arch", "sm_121a",
		"-device", "NVIDIA GB10",
		"-sms", "48",
		"-buckets", "1,2,4,8",
		"-cross-layer",
		"-ptxas-loop",
		"-pgo-cache-dir", cacheDir,
		"-json",
	}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("dry run exit %d: %s", code, errBuf.String())
	}
	if strings.Contains(out.String(), "ELF-CUBIN-EGTUNE") {
		t.Fatalf("output contains fake ELF-CUBIN-EGTUNE placeholder:\n%s", out.String())
	}

	var results []autotune.TuneJobResult
	if err := json.Unmarshal(out.Bytes(), &results); err != nil {
		t.Fatalf("unmarshal dry-run JSON: %v\n%s", err, out.String())
	}
	wantBuckets := []int{1, 2, 4, 8}
	if len(results) != len(wantBuckets) {
		t.Fatalf("len(results) = %d, want %d", len(results), len(wantBuckets))
	}
	for i, m := range wantBuckets {
		r := results[i]
		if r.Spec.BucketM != m {
			t.Fatalf("results[%d].Spec.BucketM = %d, want %d", i, r.Spec.BucketM, m)
		}
		if !r.DryRun {
			t.Fatalf("results[%d] (M=%d) expected DryRun=true, got %+v", i, m, r)
		}
		if !strings.Contains(r.DryRunReason, "dry run") {
			t.Fatalf("results[%d] (M=%d) expected DryRunReason mentioning dry run, got %q", i, m, r.DryRunReason)
		}
		if r.Promoted {
			t.Fatalf("results[%d] (M=%d) unexpected Promoted=true in dry run: %+v", i, m, r)
		}
		if r.WinningSchedule != "" {
			t.Fatalf("results[%d] (M=%d) unexpected WinningSchedule=%q in dry run", i, m, r.WinningSchedule)
		}
		if r.CacheHit || r.CacheStored {
			t.Fatalf("results[%d] (M=%d) unexpected cache flags CacheHit=%v CacheStored=%v", i, m, r.CacheHit, r.CacheStored)
		}
		if r.RegistersPerTh != 0 || r.PTXASIterations != 0 {
			t.Fatalf("results[%d] (M=%d) fabricated ptxas stats without real ptxas: regs=%d iters=%d",
				i, m, r.RegistersPerTh, r.PTXASIterations)
		}
		if r.Proof.CubinSHA256 != ([32]byte{}) {
			t.Fatalf("results[%d] (M=%d) unexpected non-zero CubinSHA256 %x in dry run", i, m, r.Proof.CubinSHA256)
		}
	}

	// Verify VerifiedPGOCache has zero persisted entries and no fake cubin bytes on disk.
	cache := autotune.NewVerifiedPGOCache(cacheDir)
	keys, err := cache.List()
	if err != nil {
		t.Fatalf("cache.List: %v", err)
	}
	if len(keys) != 0 {
		t.Fatalf("len(cache.List()) = %d, want 0 (dry run must not persist fake cubins)", len(keys))
	}
	_ = filepath.WalkDir(cacheDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil || d.IsDir() {
			return nil
		}
		data, readErr := os.ReadFile(path)
		if readErr == nil && bytes.Contains(data, []byte("ELF-CUBIN-EGTUNE")) {
			t.Errorf("persisted cache file %s contains fake ELF-CUBIN-EGTUNE bytes", path)
		}
		return nil
	})
}

func TestEGTuneVerifiedELFCacheHit(t *testing.T) {
	t.Setenv("EGTUNE_FORCE_STATIC_PTXAS", "1")
	cacheDir := filepath.Join(t.TempDir(), "verified-cache")

	spec := autotune.TuneJobSpec{
		Arch:          "sm_121a",
		Device:        "NVIDIA GB10",
		DeviceSMs:     48,
		DriverVersion: "580.173.02",
		CUDAVersion:   "13.4",
		BucketM:       1,
		HiddenSize:    256,
		InterSize:     512,
		Heads:         4,
		KVHeads:       2,
		BeamWidth:     4,
		CrossLayer:    true,
		PTXASLoop:     true,
		CacheDir:      cacheDir,
	}.Norm()
	key := spec.PGOCacheKey()
	realELF := []byte("\x7fELF\x02\x01\x01\x33\x00\x00\x00\x00\x00\x00\x00\x00")
	proof := autotune.PGOPromotionProof{
		Key:            key,
		CandidateName:  "verified_mega_m1",
		CubinSHA256:    sha256.Sum256(realELF),
		SourceSHA256:   sha256.Sum256([]byte("// verified")),
		ScreenBlocks:   3,
		HoldoutBlocks:  6,
		ScreenRatio:    1.15,
		HoldoutRatio:   1.12,
		AANullRatio:    1.0,
		OneSidedPValue: 0.015625,
		TokensMatched:  true,
		PromotedAt:     time.Now().UTC(),
	}
	cache := autotune.NewVerifiedPGOCache(cacheDir)
	if err := cache.Store(key, proof, realELF); err != nil {
		t.Fatalf("cache.Store: %v", err)
	}

	var out, errBuf bytes.Buffer
	code := run([]string{
		"-arch", "sm_121a",
		"-device", "NVIDIA GB10",
		"-sms", "48",
		"-buckets", "1",
		"-cross-layer",
		"-ptxas-loop",
		"-pgo-cache-dir", cacheDir,
		"-json",
	}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("cache-hit run exit %d: %s", code, errBuf.String())
	}

	var results []autotune.TuneJobResult
	if err := json.Unmarshal(out.Bytes(), &results); err != nil {
		t.Fatalf("unmarshal cache-hit JSON: %v", err)
	}
	if len(results) != 1 {
		t.Fatalf("len(results) = %d, want 1", len(results))
	}
	r := results[0]
	if !r.CacheHit || r.CacheStored || !r.Promoted || r.DryRun {
		t.Fatalf("unexpected cache-hit result: %+v", r)
	}
	if r.RegistersPerTh != 0 {
		t.Fatalf("RegistersPerTh = %d, want 0 (must not fabricate 96 on cache hit)", r.RegistersPerTh)
	}
	if r.Proof.CubinSHA256 != proof.CubinSHA256 {
		t.Fatalf("CubinSHA256 = %x, want %x", r.Proof.CubinSHA256, proof.CubinSHA256)
	}
}

func TestEGTuneSubprocessAndTextOutput(t *testing.T) {
	t.Setenv("EGTUNE_FORCE_STATIC_PTXAS", "1")
	cacheDir := filepath.Join(t.TempDir(), "subproc-cache")

	// Dry run with -subprocess and human-readable text output.
	var textOut, errBuf bytes.Buffer
	code := run([]string{
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-buckets", "1,4",
		"-pgo-cache-dir", cacheDir,
		"-subprocess",
	}, &textOut, &errBuf)
	if code != 0 {
		t.Fatalf("subprocess text run exit %d: %s", code, errBuf.String())
	}
	outStr := textOut.String()
	for _, want := range []string{
		"bucket M=1 status=dry_run",
		"bucket M=4 status=dry_run",
		"cache_stored=false",
		"dry run: no cubin compiled or measured on GPU; no winner promoted",
	} {
		if !strings.Contains(outStr, want) {
			t.Errorf("text output missing %q:\n%s", want, outStr)
		}
	}
	for _, forbid := range []string{"status=promoted", "ELF-CUBIN-EGTUNE"} {
		if strings.Contains(outStr, forbid) {
			t.Errorf("text output contains forbidden %q:\n%s", forbid, outStr)
		}
	}

	// Subprocess run with -json.
	var jsonOut bytes.Buffer
	errBuf.Reset()
	code = run([]string{
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-buckets", "1,4",
		"-pgo-cache-dir", cacheDir,
		"-subprocess",
		"-json",
	}, &jsonOut, &errBuf)
	if code != 0 {
		t.Fatalf("subprocess json run exit %d: %s", code, errBuf.String())
	}
	if strings.Contains(jsonOut.String(), "ELF-CUBIN-EGTUNE") {
		t.Fatalf("subprocess json output contains fake ELF-CUBIN-EGTUNE:\n%s", jsonOut.String())
	}
	var res []autotune.TuneJobResult
	if err := json.Unmarshal(jsonOut.Bytes(), &res); err != nil {
		t.Fatalf("unmarshal subprocess json: %v", err)
	}
	if len(res) != 2 {
		t.Fatalf("len(res) = %d, want 2", len(res))
	}
	for i, r := range res {
		if !r.DryRun || r.Promoted || r.CacheHit || r.CacheStored || r.RegistersPerTh != 0 {
			t.Fatalf("subprocess res[%d] = %+v, want DryRun=true Promoted=false CacheHit=false CacheStored=false RegistersPerTh=0", i, r)
		}
	}
}

func TestEGTuneErrors(t *testing.T) {
	for _, args := range [][]string{
		{"-buckets", "bad"},
		{"-buckets", "0"},
		{"-beam", "0"},
		{"-hidden", "0"},
		{"-worker-spec", "{bad-json"},
		{"-sms", "-1"},
		{"-device", "NVIDIA No Such GPU"}, // no SM count to take

		{"positional-arg"},
	} {
		var out, errBuf bytes.Buffer
		if code := run(args, &out, &errBuf); code == 0 {
			t.Errorf("args %v succeeded, want non-zero exit code", args)
		}
	}
}

// TestEGTuneDefaultDevice checks that egtune derives -arch from -device
// without silently defaulting to a single GPU SKU.
func TestEGTuneDefaultDevice(t *testing.T) {
	t.Setenv("EGTUNE_FORCE_STATIC_PTXAS", "1")
	var out, errOut bytes.Buffer
	if code := run([]string{"-device", "NVIDIA H200", "-buckets", "1", "-json"}, &out, &errOut); code != 0 {
		t.Fatalf("run with -device NVIDIA H200: exit %d: %s", code, errOut.String())
	}
}

// TestBuildBucketCrossLayerPlansSMs checks that the bucket plans' skinny
// gemms take the spec's SM count, and that a spec without one is refused.
func TestBuildBucketCrossLayerPlansSMs(t *testing.T) {
	tests := []struct {
		sms     int
		wantErr bool
	}{
		{48, false},
		{20, false},
		{0, true},
	}
	for _, tt := range tests {
		spec := autotune.TuneJobSpec{BucketM: 1}.Norm()
		spec.DeviceSMs = tt.sms
		_, _, post, next, err := buildBucketCrossLayerPlans(spec)
		if (err != nil) != tt.wantErr {
			t.Errorf("SMs %d: error %v, want error %t", tt.sms, err, tt.wantErr)
			continue
		}
		if err != nil {
			continue
		}
		n := 0
		for _, p := range []*cudalower.Plan{post, next} {
			if p.SMs != tt.sms {
				t.Errorf("SMs %d: plan %s has %d SMs", tt.sms, p.Name, p.SMs)
			}
			for _, k := range p.Kernels {
				if k.GEMM == nil {
					continue
				}
				n++
				if k.GEMM.SMs != tt.sms {
					t.Errorf("SMs %d: %s has %d SMs", tt.sms, k.GEMM.Name, k.GEMM.SMs)
				}
			}
		}
		if n == 0 {
			t.Errorf("SMs %d: no skinny gemms", tt.sms)
		}
	}
}
