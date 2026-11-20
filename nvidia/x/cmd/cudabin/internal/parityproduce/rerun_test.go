package parityproduce

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// The receipt runner re-runs a produced skeleton and gets the same
// outputs, with the bundle and the environment as its only file sources.
func TestSkeletonRerun(t *testing.T) {
	specPath := writeTestSpec(t)
	spec, err := ReadSpec(specPath)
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
	sk, err := p.Skeleton()
	if err != nil {
		t.Fatal(err)
	}
	sk["parity"].(map[string]any)["refutes"] = []string{"s0/big"}
	data, err := json.Marshal(sk)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.WriteSkeleton(); err != nil { // ships the bundle-sourced oracle
		t.Fatal(err)
	}
	var r receipt.Receipt
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}

	// The environment holds the authors' files: the unported candidate,
	// the control and the author oracle. The bundle holds the rest.
	ro := testOptions(t, out).Run
	pr := parityrun.NewParityRunner(parityrun.VerifyOptions{Options: ro, EnvDirs: []string{filepath.Dir(specPath)}})
	run, err := pr.RunParity(context.Background(), &r, &receipt.Bundle{Dir: filepath.Join(out, "blobs")})
	if err != nil {
		t.Fatal(err)
	}
	if run.Driver != paritydriver.Digest() || run.Device.Name != "Fake GPU" {
		t.Errorf("driver %s device %+v", run.Driver, run.Device)
	}
	if obs := run.EnvObserved["candidate"]; obs == nil || obs.Norm != receipt.EnvNormV1 {
		t.Errorf("env_observed = %+v", obs)
	} else if obs.Hashed["TORCH_EXTENSIONS_DIR"] == "" {
		t.Errorf("env_observed = %+v, want TORCH_EXTENSIONS_DIR hashed", obs)
	}
	if !run.Ports["candidate"] {
		t.Errorf("ports = %v", run.Ports)
	}
	want := p.evidenceFor(t, "candidate", "s0/big")
	if got := run.Subjects["candidate"]["s0/big"][1][0].Data; !bytes.Equal(got, want) {
		t.Errorf("re-run candidate output differs from the produced one")
	}
	if len(run.Oracles["author"]["s0/big"]) != 1 || len(run.Oracles["fp64"]["s0/big"]) != 1 {
		t.Errorf("oracles = %v", run.Oracles)
	}
	if _, ok := run.Subjects["candidate"]["s0/nominal"]; ok {
		t.Errorf("re-ran a case outside refutes")
	}

	// Without the environment, the author's files are missing: an error.
	os.RemoveAll(filepath.Join(filepath.Dir(specPath), "ref.py"))
	if _, err := pr.RunParity(context.Background(), &r, &receipt.Bundle{Dir: filepath.Join(out, "blobs")}); err == nil {
		t.Fatal("re-run without the author oracle succeeded")
	}
}

func (p *Producer) evidenceFor(t *testing.T, id, caseID string) []byte {
	es, err := p.evidence()
	if err != nil {
		t.Fatal(err)
	}
	d := es.runs[id][caseID].Outputs[1][0].SHA256
	data, err := parityrun.BlobDir(filepath.Join(p.opts.Out, "blobs")).Open(d)
	if err != nil {
		t.Fatal(err)
	}
	return data
}
