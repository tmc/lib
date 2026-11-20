package parityproduce

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver/paritydrivertest"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
)

func TestHelperDriver(t *testing.T) {
	if i := slices.Index(os.Args, "--"); i >= 0 {
		os.Exit(paritydrivertest.Main(os.Args[i+1:]))
	}
}

const testSpec = `{
 "inputs": {
  "tensors": [{"name": "x", "dtype": "bf16", "dims": ["N"]}],
  "outputs": [{"name": "o", "dtype": "bf16", "dims": ["N"]}]
 },
 "cases": [
  {"id": "s0/nominal", "role": "nominal", "dims": {"N": 4}, "dir": "cases/nominal"},
  {"id": "s0/big", "role": "adversarial", "dims": {"N": 4}, "dir": "cases/big", "derived_from": "s0/nominal",
   "transform": {"ops": [{"op": "scale", "tensor": "x", "k": 2, "compute": "f32"}]}}
 ],
 "candidate": {"file": "cand.py", "source_hint": "cand.py", "entry": "Model", "init": ["$N"],
  "port": {"reason": "arch", "edits": [{"line": 1, "old": "A = 120", "new": "A = 121"}]},
  "env": {"K": "16"}, "calls": 2, "recorded_call": 1},
 "controls": [{"id": "ctl", "must_pass": true,
  "subject": {"file": "ctl.py", "source_hint": "ctl.py", "entry": "Model", "init": ["$N"], "env": {}, "calls": 2, "recorded_call": 1}}],
 "oracles": [
  {"id": "fp64", "role": "primary", "origin": "checker", "precision": "f64", "file": "oracle.py", "hint": "oracle.py",
   "source": "bundle", "entry": "f", "device": "gpu", "outputs": [{"name": "o", "dtype": "bf16", "dims": ["N"]}],
   "rerun_bound": {"o": {"max_abs": 1e-9}}},
  {"id": "author", "role": "cross_check", "origin": "author", "precision": "f32", "file": "ref.py", "hint": "ref.py",
   "source": "environment", "entry": "Model", "init": ["$N"], "device": "cpu", "outputs": [{"name": "o", "dtype": "bf16", "dims": ["N"]}]}
 ],
 "receipt": {"oracle_agreement": "all_verdicts", "parity": {"compare": {"formula": "allclose_rtol_cand_v1"}}}
}`

func writeTestSpec(t *testing.T) string {
	dir := t.TempDir()
	files := map[string]string{
		"spec.json":           testSpec,
		"cand.py":             "A = 120\nclass Model: pass\n",
		"ctl.py":              "class Model: pass\n",
		"oracle.py":           "def f(x): return {'o': x}\n",
		"ref.py":              "class Model: pass\n",
		"cases/nominal/x.bin": "\x01\x00\x02\x00\x03\x00\x04\x00",
		"cases/big/x.bin":     "\x02\x00\x04\x00\x06\x00\x08\x00",
	}
	for name, data := range files {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return filepath.Join(dir, "spec.json")
}

func testOptions(t *testing.T, out string) Options {
	return Options{Out: out, Phase: "all", Run: parityrun.Options{
		WorkDir:    t.TempDir(),
		RunTimeout: 10 * time.Second,
		CheckLock:  func() error { return nil },
		Command:    []string{os.Args[0], "-test.run=^TestHelperDriver$", "--"},
	}}
}

func TestProduce(t *testing.T) {
	spec, err := ReadSpec(writeTestSpec(t))
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	var log bytes.Buffer
	opts := testOptions(t, out)
	opts.Log = &log
	p, err := New(spec, opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Collect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "6 gpu runs, 2 cpu runs") {
		t.Errorf("log = %q, want 6 gpu and 2 cpu runs", log.String())
	}

	// A second producer resumes from the evidence cache.
	log.Reset()
	p2, err := New(spec, opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := p2.Collect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "0 gpu runs, 0 cpu runs") {
		t.Errorf("resume log = %q, want no runs", log.String())
	}

	if err := p2.WriteSkeleton(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(out, "receipt.skeleton.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r struct {
		Candidate struct {
			SHA256   string `json:"sha256"`
			Original struct {
				SHA256 string `json:"sha256"`
				Source string `json:"source"`
			} `json:"original"`
			Driver  string            `json:"driver_sha256"`
			Runtime map[string]string `json:"runtime"`
		} `json:"candidate"`
		Oracles []struct {
			ID      string                       `json:"id"`
			Program struct{ SHA256 string }      `json:"program"`
			Outputs map[string][]json.RawMessage `json:"outputs"`
		} `json:"oracles"`
		Parity struct {
			Device           map[string]string            `json:"device"`
			CandidateOutputs map[string][]json.RawMessage `json:"candidate_outputs"`
			Compare          map[string]string            `json:"compare"`
		} `json:"parity"`
		OracleAgreement string `json:"oracle_agreement"`
	}
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	cand, _ := os.ReadFile(filepath.Join(filepath.Dir(writeTestSpec(t)), "cand.py"))
	if got, want := r.Candidate.Original.SHA256, parityrun.Digest(cand); got != want {
		t.Errorf("original = %s, want %s", got, want)
	}
	ported := parityrun.Digest([]byte("A = 121\nclass Model: pass\n"))
	if r.Candidate.SHA256 != ported {
		t.Errorf("candidate sha256 = %s, want ported %s", r.Candidate.SHA256, ported)
	}
	if r.Candidate.Driver != paritydriver.Digest() {
		t.Errorf("driver_sha256 = %s", r.Candidate.Driver)
	}
	if r.Candidate.Runtime["torch"] != "2.14.0+cu130" {
		t.Errorf("runtime = %v", r.Candidate.Runtime)
	}
	if len(r.Oracles) != 2 || len(r.Oracles[0].Outputs) != 2 {
		t.Fatalf("oracles = %+v", r.Oracles)
	}
	if r.Parity.Device["name"] != "Fake GPU" || len(r.Parity.CandidateOutputs) != 2 {
		t.Errorf("parity = %+v", r.Parity)
	}
	if r.Parity.Compare["formula"] != "allclose_rtol_cand_v1" || r.OracleAgreement != "all_verdicts" {
		t.Errorf("passthrough sections lost: %+v %q", r.Parity.Compare, r.OracleAgreement)
	}
	// The bundle-sourced oracle program ships as a blob.
	if _, err := os.Stat(filepath.Join(out, "blobs", "sha256", strings.TrimPrefix(r.Oracles[0].Program.SHA256, "sha256:"))); err != nil {
		t.Errorf("oracle program blob: %v", err)
	}
	// No host path reaches the skeleton.
	if bytes.Contains(data, []byte(filepath.Dir(out))) {
		t.Errorf("skeleton contains a host path")
	}
}

func TestProduceRunError(t *testing.T) {
	spec, err := ReadSpec(writeTestSpec(t))
	if err != nil {
		t.Fatal(err)
	}
	opts := testOptions(t, t.TempDir())
	opts.Run.CheckLock = func() error { return os.ErrPermission }
	p, err := New(spec, opts)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Collect(context.Background()); err == nil {
		t.Fatal("Collect without the GPU lock succeeded")
	}
	if err := p.WriteSkeleton(); err == nil || !strings.Contains(err.Error(), "no evidence") {
		t.Fatalf("WriteSkeleton after failed runs: %v", err)
	}
}
