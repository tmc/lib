package receipt

import (
	"bytes"
	"encoding/json"
	"flag"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

var updateGateVectors = flag.Bool("update-gate-vectors", false, "rewrite testdata/parity/vectors from the fixture")

// A gateVector is one conformance vector: a receipt file and either its
// device-parity gate parameters and definition digest, or the substring
// of the error Parse must return.
type gateVector struct {
	Name             string            `json:"name"`
	File             string            `json:"file"`
	Params           map[string]string `json:"params,omitempty"`
	DefinitionDigest string            `json:"definition_digest,omitempty"`
	Error            string            `json:"error,omitempty"`
}

const vectorsDir = "testdata/parity/vectors"

// gateVectorTexts derives the vector receipts from the fixture's honest
// receipt: the canonical bytes, an equivalent respelling, the same with
// an observed env (outside the digest), and eleven
// non-canonical edits Parse must reject.
func gateVectorTexts(t *testing.T) []struct {
	v    gateVector
	text []byte
} {
	canon, err := newFixture(t).receipt().MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, canon); err != nil {
		t.Fatal(err)
	}
	c := compact.String()
	edit := func(name, old, new string) []byte {
		if strings.Count(c, old) < 1 {
			t.Fatalf("vector %s: %q not in the fixture receipt", name, old)
		}
		return []byte(strings.Replace(c, old, new, 1))
	}
	// Respelled: other whitespace, member order and number spellings.
	resp := strings.Replace(c, `{"format":"kernelreceipt/v0",`, `{`, 1)
	resp = strings.TrimSuffix(resp, "}") + `,"format":"kernelreceipt/v0"}`
	resp = strings.ReplaceAll(resp, `"threshold":0.0001`, `"threshold":1E-4`)
	resp = strings.ReplaceAll(resp, `"atol":0.1,`, `"atol":0.10,`)
	resp = strings.ReplaceAll(resp, `,"`, ",\n  \"")
	return []struct {
		v    gateVector
		text []byte
	}{
		{gateVector{Name: "canonical", File: "canonical.json"}, canon},
		{gateVector{Name: "respelled", File: "respelled.json"}, []byte(resp)},
		{gateVector{Name: "env-observed", File: "env-observed.json"},
			edit("env-observed", `"candidate":{`, `"candidate":{"env_observed":{"prefixes":["CUDA_"],"norm":"env_norm_v1","values":{"CUDA_VISIBLE_DEVICES":"0"}},`)},
		{gateVector{Name: "unknown-member", File: "unknown-member.json", Error: `unknown field "note"`},
			edit("unknown-member", `"compare":{`, `"compare":{"note":"x",`)},
		{gateVector{Name: "explicit-default", File: "explicit-default.json", Error: "parity.regions[2].carries_verdict: member not in canonical form"},
			edit("explicit-default", `{"name":"all","select":{"all":true}}`, `{"name":"all","select":{"all":true},"carries_verdict":false}`)},
		{gateVector{Name: "missing-required", File: "missing-required.json", Error: "parity.compare.nonfinite_candidate: required member is absent"},
			edit("missing-required", `"nonfinite_candidate":"bad",`, ``)},
		{gateVector{Name: "explicit-zero", File: "explicit-zero.json", Error: "nonfinite: member not in canonical form"},
			edit("explicit-zero", `"bad":0,"max_abs"`, `"bad":0,"nonfinite":0,"max_abs"`)},
		{gateVector{Name: "explicit-null", File: "explicit-null.json", Error: "nonfinite: member not in canonical form"},
			edit("explicit-null", `"bad":0,"max_abs"`, `"bad":0,"nonfinite":null,"max_abs"`)},
		{gateVector{Name: "inexact-integer", File: "inexact-integer.json", Error: "number 9007199254740993 is not exact"},
			edit("inexact-integer", `"n":64,`, `"n":9007199254740993,`)},
		{gateVector{Name: "number-overflow", File: "number-overflow.json", Error: "number 1e400"},
			edit("number-overflow", `"max_abs":0.00390625`, `"max_abs":1e400`)},
		{gateVector{Name: "invalid-utf8", File: "invalid-utf8.json", Error: "invalid UTF-8"},
			edit("invalid-utf8", `"name":"all"`, "\"name\":\"all\xff\"")},
		{gateVector{Name: "unpaired-surrogate", File: "unpaired-surrogate.json", Error: "unpaired surrogate"},
			edit("unpaired-surrogate", `"name":"all"`, `"name":"all\ud800"`)},
		{gateVector{Name: "duplicate-member", File: "duplicate-member.json", Error: `duplicate member "source"`},
			edit("duplicate-member", `"compare":{`, `"compare":{"source":"checker",`)},
		{gateVector{Name: "wrong-case", File: "wrong-case.json", Error: "parity.compare.Formula: member not in canonical form"},
			edit("wrong-case", `"formula":`, `"Formula":`)},
	}
}

// TestGateVectors checks the conformance vectors a non-Go producer runs
// (testdata/parity/vectors/MANIFEST.json): each accepted receipt parses
// and has the recorded gate parameters and digest, and each rejected one
// fails Parse with the recorded error.
func TestGateVectors(t *testing.T) {
	if *updateGateVectors {
		writeGateVectors(t)
	}
	data, err := os.ReadFile(filepath.Join(vectorsDir, "MANIFEST.json"))
	if err != nil {
		t.Fatal(err)
	}
	var vs []gateVector
	if err := json.Unmarshal(data, &vs); err != nil {
		t.Fatal(err)
	}
	if len(vs) == 0 {
		t.Fatal("no vectors")
	}
	for _, v := range vs {
		t.Run(v.Name, func(t *testing.T) {
			text, err := os.ReadFile(filepath.Join(vectorsDir, v.File))
			if err != nil {
				t.Fatal(err)
			}
			r, err := Parse(text)
			if v.Error != "" {
				if err == nil || !strings.Contains(err.Error(), v.Error) {
					t.Fatalf("Parse = %v, want error containing %q", err, v.Error)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			params, err := r.evidence().gateParams(r.ClaimScope)
			if err != nil {
				t.Fatal(err)
			}
			for k, want := range v.Params {
				if params[k] != want {
					t.Errorf("param %s = %s, want %s", k, params[k], want)
				}
			}
			if len(params) != len(v.Params) {
				t.Errorf("params %v, want %v", params, v.Params)
			}
			if d, _ := ParityGateDigest(r); d != v.DefinitionDigest {
				t.Errorf("definition digest %s, want %s", d, v.DefinitionDigest)
			}
			// SLICE1 §8.1: the definition digest is DigestJCS of
			// {"name", "params"}; GateDefinitionDigest gives the same bytes
			// for these ASCII params.
			if j, err := DigestJCS(struct {
				Name   string            `json:"name"`
				Params map[string]string `json:"params"`
			}{CheckDeviceParity, params}); err != nil || j != v.DefinitionDigest {
				t.Errorf("DigestJCS definition %s (%v), want %s", j, err, v.DefinitionDigest)
			}
			if raw := rawGateParams(t, text); !maps.Equal(raw, params) {
				t.Errorf("params over the parsed receipt %v, over the producer's bytes %v", params, raw)
			}
		})
	}
	// Respelling and env_observed do not move the digest.
	for _, v := range vs[1:] {
		if v.Error == "" && v.DefinitionDigest != vs[0].DefinitionDigest {
			t.Errorf("%s: digest %s, canonical %s", v.Name, v.DefinitionDigest, vs[0].DefinitionDigest)
		}
	}
	// The derivation is part of the contract: the vectors are what the
	// fixture produces today.
	for _, x := range gateVectorTexts(t) {
		got, err := os.ReadFile(filepath.Join(vectorsDir, x.v.File))
		if err != nil || !bytes.Equal(got, x.text) {
			t.Errorf("%s is stale; rerun with -update-gate-vectors", x.v.File)
		}
	}
}

func writeGateVectors(t *testing.T) {
	var vs []gateVector
	for _, x := range gateVectorTexts(t) {
		v := x.v
		if v.Error == "" {
			r, err := Parse(x.text)
			if err != nil {
				t.Fatalf("%s: %v", v.Name, err)
			}
			if v.Params, err = r.evidence().gateParams(r.ClaimScope); err != nil {
				t.Fatal(err)
			}
			if v.DefinitionDigest, err = ParityGateDigest(r); err != nil {
				t.Fatal(err)
			}
		}
		if err := os.WriteFile(filepath.Join(vectorsDir, v.File), x.text, 0o644); err != nil {
			t.Fatal(err)
		}
		vs = append(vs, v)
	}
	data, err := json.MarshalIndent(vs, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(vectorsDir, "MANIFEST.json"), append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestGateVectorsPython runs the stdlib Python reference
// (testdata/parity/gate_digest.py) over the vectors when
// RECEIPT_PYTHON names an interpreter. It is the cross-implementation
// check: the reference reads only the receipt bytes and the SPEC rules.
func TestGateVectorsPython(t *testing.T) {
	py := os.Getenv("RECEIPT_PYTHON")
	if py == "" {
		t.Skip("set RECEIPT_PYTHON to run the Python reference")
	}
	out, err := exec.Command(py, "-I", "testdata/parity/gate_digest.py", "--check", filepath.Join(vectorsDir, "MANIFEST.json")).CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	t.Logf("%s", out)
}

// rawGateParams computes the gate parameters from the receipt bytes alone,
// with no Go receipt types: JCS over each member as the producer wrote it
// (SLICE1 §8). It is what makes the digest independent of Go's struct
// layout: reordering or adding Go fields cannot move it.
func rawGateParams(t *testing.T, text []byte) map[string]string {
	var r map[string]json.RawMessage
	if err := json.Unmarshal(text, &r); err != nil {
		t.Fatal(err)
	}
	obj := func(data json.RawMessage) map[string]json.RawMessage {
		var m map[string]json.RawMessage
		if err := json.Unmarshal(data, &m); err != nil {
			t.Fatal(err)
		}
		return m
	}
	digest := func(v any) string {
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		c, err := CanonicalizeJSON(data)
		if err != nil {
			t.Fatal(err)
		}
		return DigestBytes(c)
	}
	or := func(k string) json.RawMessage {
		if v, ok := r[k]; ok {
			return v
		}
		return json.RawMessage("null")
	}
	parity := obj(r["parity"])
	spec := map[string]json.RawMessage{}
	for _, k := range []string{"compare", "per_case", "regions", "masks", "discrimination", "comparative", "detection"} {
		if v, ok := parity[k]; ok {
			spec[k] = v
		}
	}
	if d, ok := spec["detection"]; ok {
		m := obj(d)
		delete(m, "e_min")
		b, _ := json.Marshal(m)
		spec["detection"] = b
	}
	cand := obj(r["candidate"])
	delete(cand, "env_observed")
	subjects := map[string]any{"candidate": cand}
	if c, ok := r["controls"]; ok {
		var cs []map[string]json.RawMessage
		if err := json.Unmarshal(c, &cs); err != nil {
			t.Fatal(err)
		}
		for _, c := range cs {
			s := obj(c["subject"])
			delete(s, "env_observed")
			c["subject"], _ = json.Marshal(s)
		}
		subjects["controls"] = cs
	}
	oracles := map[string]json.RawMessage{}
	for _, k := range []string{"oracles", "oracle_agreement"} {
		if v, ok := r[k]; ok {
			oracles[k] = v
		}
	}
	return map[string]string{
		"gate_version": "2",
		"grading":      "f64_unfused_fsum_v1",
		"inputs":       digest(or("inputs")),
		"oracles":      digest(oracles),
		"spec":         digest(spec),
		"subjects":     digest(subjects),
		"claim_scope":  digest(or("claim_scope")),
	}
}
