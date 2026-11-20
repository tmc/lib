package verifycmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// writeParityBundle writes a minimal refutation receipt and its bundle to
// dir using only the exported producer API (RecordParity, ParityGateDigest):
// one case, an f64 checker oracle, an author oracle supplied by the
// environment, a candidate that fails and a control that passes. It
// returns the receipt path and the environment directory.
func writeParityBundle(t *testing.T, dir string) (string, string) {
	t.Helper()
	b := &receipt.Bundle{Dir: receipt.DefaultBlobsDir(filepath.Join(dir, "r.json"))}
	blob := func(data []byte) string {
		d := receipt.DigestBytes(data)
		p, err := b.Path(d)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
		return d
	}
	shape := []int64{1, 4}
	rec := func(name string, d receipt.DType, v ...float64) receipt.TensorRecord {
		data, err := receipt.EncodeF64(d, v)
		if err != nil {
			t.Fatal(err)
		}
		return receipt.TensorRecord{Name: name, DType: d, Shape: shape, SHA256: blob(data)}
	}
	env := t.TempDir()
	ref := []byte("class Model: pass\n")
	if err := os.WriteFile(filepath.Join(env, "reference.py"), ref, 0o644); err != nil {
		t.Fatal(err)
	}
	f := func(x float64) *float64 { return &x }
	yes := true
	subject := func(src string) receipt.KernelArtifact {
		return receipt.KernelArtifact{SHA256: blob([]byte(src)), SourceHint: src, RunFields: receipt.RunFields{
			Kind: receipt.SubjectProgram, Runtime: receipt.Runtime{"python": "3.12"}, DriverSHA256: receipt.DigestBytes([]byte("driver.py")),
			Entry: "Model", Init: receipt.InitArgs{}, Env: receipt.Env{},
			Process: &receipt.Process{Mode: receipt.ProcessFreshPerCase, Calls: 1, RecordedCall: 1}, Replay: receipt.ReplayRun}}
	}
	decl := []receipt.TensorDecl{{Name: "x", DType: receipt.DTypeF32, Dims: []string{"B", "N"}}}
	out := []receipt.TensorDecl{{Name: "o", DType: receipt.DTypeF32, Dims: []string{"B", "N"}}}
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-12-04T00:00:00Z", Verdict: receipt.Fail, Scope: receipt.ScopeIsolatedKernel,
		Candidate:  subject("cand.py"),
		Controls:   []receipt.Control{{ID: "ctl", Subject: subject("ctl.py"), MustPass: &yes}},
		ClaimScope: &receipt.ClaimScope{CasesOnly: true, ProcessModel: receipt.ProcessFreshPerCase, Statement: "covers the listed case only"},
		Claim:      &receipt.Claim{Source: "test", Subject: "cand", Relation: receipt.RelationAuthorContractPlusAdversarial},
		Inputs: &receipt.Inputs{Tensors: decl, Outputs: out, Cases: []receipt.Case{{ID: "c0", Role: receipt.RoleAdversarial,
			Dims: map[string]int64{"B": 1, "N": 4}, Values: []receipt.TensorRecord{rec("x", receipt.DTypeF32, 1, 2, 3, 4)}}}},
		Oracles: []receipt.Oracle{
			{ID: "spec", Role: receipt.OracleRolePrimary, Origin: receipt.OriginChecker, Precision: receipt.DTypeF64, Device: "cpu",
				Program: receipt.Program{SHA256: blob([]byte("oracle.py")), Source: receipt.SourceBundle, Entry: "ref"},
				Outputs: map[string][]receipt.TensorRecord{"c0": {rec("o", receipt.DTypeF64, 2, 4, 6, 8)}}},
			{ID: "author", Role: receipt.OracleRoleCrossCheck, Origin: receipt.OriginAuthor, Precision: receipt.DTypeF32, Device: "cpu",
				Program: receipt.Program{SHA256: receipt.DigestBytes(ref), Hint: "reference.py", Source: receipt.SourceEnvironment, Entry: "Model"},
				Outputs: map[string][]receipt.TensorRecord{"c0": {rec("o", receipt.DTypeF32, 2, 4, 6, 8)}}},
		},
		OracleAgreement: receipt.OracleAgreementAllVerdicts,
		Parity: &receipt.Parity{
			Device: receipt.ParityDevice{Name: "Test GPU"},
			Compare: receipt.Compare{Mode: receipt.ToleranceAbsRel, Formula: receipt.FormulaAllcloseRtolCand, Against: "o",
				ATol: f(0.01), RTol: f(0.01), NonfiniteCandidate: receipt.NonfiniteBad, Source: receipt.OriginAuthor},
			Regions:          []receipt.Region{{Name: "all", Select: receipt.RegionSelect{All: true}, CarriesVerdict: true}},
			Discrimination:   receipt.DiscriminationAll,
			Cases:            []receipt.ParityCase{{ID: "c0"}},
			CandidateOutputs: map[string][]receipt.TensorRecord{"c0": {rec("o", receipt.DTypeF32, 2, 4, 6, 9)}},
			ControlOutputs:   map[string]map[string][]receipt.TensorRecord{"ctl": {"c0": {rec("o", receipt.DTypeF32, 2, 4, 6, 8.01)}}},
			Refutes:          []string{"c0"},
		},
	}
	if err := receipt.RecordParity(r, b); err != nil {
		t.Fatal(err)
	}
	d, err := receipt.ParityGateDigest(r)
	if err != nil {
		t.Fatal(err)
	}
	r.Checks = []receipt.Check{{Name: receipt.CheckDeviceParity, DefinitionDigest: d, Tool: "cudabin",
		ToolSHA256: receipt.DigestBytes([]byte("cudabin")), Verdict: receipt.Fail}}
	data, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "r.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path, env
}

func TestVerifyCLIParity(t *testing.T) {
	path, env := writeParityBundle(t, t.TempDir())
	verify := func(args ...string) (int, string, string) {
		var stdout, stderr bytes.Buffer
		code := run(append(args, path), &stdout, &stderr)
		return code, stdout.String(), stderr.String()
	}

	// Without an embedded driver, -static cannot check driver_sha256. The
	// test sets driverDigest itself, so it holds whatever cudabin embeds.
	defer func(d string) { driverDigest = d }(driverDigest)
	driverDigest = ""
	code, out, _ := verify("-static", "-env", env)
	if code != 0 || !strings.Contains(out, "correctness=unverified") || !strings.Contains(out, "missing: 1 blobs: "+receipt.DigestBytes([]byte("driver.py"))) {
		t.Fatalf("no driver: exit %d\n%s", code, out)
	}

	driverDigest = receipt.DigestBytes([]byte("driver.py"))
	code, out, _ = verify("-static", "-env", env)
	t.Logf("cudabin verify -static -env:\n%s", out)
	for _, want := range []string{
		"verify: AGREE (receipt=FAIL, parity recomputed from stored outputs (not re-run)) scope: covers the listed case only",
		"claims: timing=not_claimed correctness=recomputed",
		"claim: contract_failed_here (on Test GPU)",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("exit %d, missing %q in\n%s", code, want, out)
		}
	}

	code, out, _ = verify("-static", "-json", "-env", env)
	var rep receipt.VerifyReport
	if err := json.Unmarshal([]byte(out), &rep); err != nil || code != 0 || rep.Correctness != "recomputed" || rep.ClaimAssessment == "" {
		t.Errorf("-json: exit %d, err %v, correctness %q\n%s", code, err, rep.Correctness, out)
	}

	// Without the environment the author oracle is missing: unverified.
	code, out, _ = verify("-static")
	if code != 0 || !strings.Contains(out, "correctness=unverified") || !strings.Contains(out, "parity unverified (1 blobs missing)") {
		t.Errorf("no env: exit %d\n%s", code, out)
	}

	// Plain verify needs the parity runner.
	if code, _, errOut := verify("-env", env); code != 2 || !strings.Contains(errOut, "use -static") {
		t.Errorf("plain: exit %d, stderr %q", code, errOut)
	}

	// A forged recorded metric disagrees.
	data, _ := os.ReadFile(path)
	forged := bytes.Replace(data, []byte(`"mean_abs": 0.25`), []byte(`"mean_abs": 0.2`), 1)
	if bytes.Equal(forged, data) {
		t.Fatalf("no mean_abs 0.25 in\n%s", data)
	}
	if err := os.WriteFile(path, forged, 0o644); err != nil {
		t.Fatal(err)
	}
	if code, out, _ := verify("-static", "-env", env); code != 1 || !strings.Contains(out, "DISAGREE  parity.cases.c0.metrics.all.mean_abs") {
		t.Errorf("forged metric: exit %d\n%s", code, out)
	}
}
