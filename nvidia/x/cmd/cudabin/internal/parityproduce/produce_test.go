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
 "candidate": {"file": "cand.py", "source_hint": "cand.py", "entry": "Model", "init": [{"dim": "N"}],
  "port": {"reason": "arch", "edits": [{"line": 1, "old": "A = 120", "new": "A = 121"}]},
  "env": {"K": "16"}, "calls": 2, "recorded_call": 1},
 "controls": [{"id": "ctl", "must_pass": true,
  "subject": {"file": "ctl.py", "source_hint": "ctl.py", "entry": "Model", "init": [{"dim": "N"}], "env": {}, "calls": 2, "recorded_call": 1}}],
 "oracles": [
  {"id": "fp64", "role": "primary", "origin": "checker", "precision": "f64", "file": "oracle.py", "hint": "oracle.py",
   "source": "bundle", "entry": "f", "device": "gpu", "outputs": [{"name": "o", "dtype": "bf16", "dims": ["N"]}],
   "rerun_bound": {"o": {"max_abs": 1e-9}}},
  {"id": "author", "role": "cross_check", "origin": "author", "precision": "f32", "file": "ref.py", "hint": "ref.py",
   "source": "environment", "entry": "Model", "init": [{"dim": "N"}], "device": "cpu", "outputs": [{"name": "o", "dtype": "bf16", "dims": ["N"]}]}
 ],
 "receipt": {"oracle_agreement": "all_verdicts", "parity": {"compare": {"formula": "allclose_rtol_cand_v1"}}}
}`

// testFiles returns the files of the test spec, by path relative to it.
func testFiles(spec string) map[string]string {
	return map[string]string{
		"spec.json":           spec,
		"cand.py":             "A = 120\nclass Model: pass\n",
		"ctl.py":              "class Model: pass\n",
		"oracle.py":           "def f(x): return {'o': x}\n",
		"ref.py":              "class Model: pass  # author\n",
		// bf16 1, 2, 3, 4 and, scaled by 2, 2, 4, 6, 8.
		"cases/nominal/x.bin": "\x80\x3f\x00\x40\x40\x40\x80\x40",
		"cases/big/x.bin":     "\x00\x40\x80\x40\xc0\x40\x00\x41",
	}
}

// writeFiles writes files under dir and returns the spec's path.
func writeFiles(dir string, files map[string]string) (string, error) {
	for name, data := range files {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return "", err
		}
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			return "", err
		}
	}
	return filepath.Join(dir, "spec.json"), nil
}

func writeTestSpec(t *testing.T) string {
	p, err := writeFiles(t.TempDir(), testFiles(testSpec))
	if err != nil {
		t.Fatal(err)
	}
	return p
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

func TestWriteBundle(t *testing.T) {
	spec, err := ReadSpec(writeTestSpec(t))
	if err != nil {
		t.Fatal(err)
	}
	full := t.TempDir()
	p, err := New(spec, testOptions(t, full))
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Collect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := p.WriteSkeleton(); err != nil {
		t.Fatal(err)
	}
	sk, err := p.Skeleton()
	if err != nil {
		t.Fatal(err)
	}
	sk["parity"].(map[string]any)["refutes"] = []string{"s0/big"}
	data, _ := json.Marshal(sk)
	if err := os.WriteFile(filepath.Join(full, "receipt.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	es, err := p.evidence()
	if err != nil {
		t.Fatal(err)
	}
	out := func(id, c string, call int) string { return es.runs[id][c].Outputs[call][0].SHA256 }
	in := func(c string) string {
		for _, pc := range p.cases {
			if pc.ID == c {
				return pc.Inputs[0].SHA256
			}
		}
		t.Fatalf("no case %s", c)
		return ""
	}
	oracleProg := p.job("fp64").oracle.SHA256

	tests := []struct {
		kind    string
		want    []string
		notWant []string
	}{
		{BundleMinimal,
			[]string{in("s0/nominal"), in("s0/big"), out("candidate", "s0/big", 1), out("candidate", "s0/big", 2), out("ctl", "s0/big", 1), oracleProg},
			[]string{out("candidate", "s0/nominal", 1), out("fp64", "s0/big", 1), out("author", "s0/big", 1)}},
		{BundleMinimalOracle,
			[]string{out("fp64", "s0/big", 1), out("author", "s0/big", 1), out("ctl", "s0/big", 1)},
			[]string{out("fp64", "s0/nominal", 1), out("ctl", "s0/nominal", 1)}},
		{BundleFull,
			[]string{out("fp64", "s0/nominal", 1), out("candidate", "s0/nominal", 2), in("s0/big")},
			[]string{p.job("author").oracle.SHA256, p.job("candidate").subject.SHA256}},
	}
	for _, tt := range tests {
		t.Run(tt.kind, func(t *testing.T) {
			dst := t.TempDir()
			if _, err := WriteBundle(full, dst, tt.kind); err != nil {
				t.Fatal(err)
			}
			has := func(d string) bool {
				_, err := parityrun.BlobDir(filepath.Join(dst, "blobs")).Open(d)
				return err == nil
			}
			for _, d := range tt.want {
				if !has(d) {
					t.Errorf("missing %s", d)
				}
			}
			for _, d := range tt.notWant {
				if has(d) {
					t.Errorf("has %s", d)
				}
			}
		})
	}

	// A blob the bundle needs but the source lacks is an error naming it.
	gone := out("candidate", "s0/big", 2)
	os.Remove(filepath.Join(full, "blobs", "sha256", strings.TrimPrefix(gone, "sha256:")))
	if _, err := WriteBundle(full, t.TempDir(), BundleMinimal); err == nil || !strings.Contains(err.Error(), gone) {
		t.Fatalf("missing blob: err = %v", err)
	}
}

// TestRedaction runs the SLICE1 §20.5 vector through the producer: no
// username, home path or IP from the producer's environment reaches the
// evidence, the skeleton or the bundle. (The env_observed half of §20.5
// waits for the receipt package's env_norm_v1.)
func TestRedaction(t *testing.T) {
	t.Setenv("HOME", "/home/someone")
	t.Setenv("USER", "someone")
	t.Setenv("LLAMA_MODEL", "/home/someone/models/x.gguf")
	t.Setenv("CUDA_HOME", "/home/someone/cuda-13.5")
	t.Setenv("GPU_LOCK_LABEL", "someone@dgx-someone")
	t.Setenv("LLAMA_URL", "http://someone:pw@10.1.2.3:8080/v1")
	t.Setenv("NSA_DIRECT_MAX_BLOCKS", "16")

	spec, err := ReadSpec(writeTestSpec(t))
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	p, err := New(spec, testOptions(t, out))
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Collect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := p.WriteSkeleton(); err != nil {
		t.Fatal(err)
	}
	err = filepath.WalkDir(out, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		for _, bad := range []string{"someone", "10.1.2.3", "/home/", "/Users/"} {
			if bytes.Contains(data, []byte(bad)) {
				t.Errorf("%s contains %q", strings.TrimPrefix(path, out), bad)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
