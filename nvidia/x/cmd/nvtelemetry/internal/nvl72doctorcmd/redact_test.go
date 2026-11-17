package nvl72doctorcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

// plantedNode returns rackNode facts holding a host name, an address,
// a home path and this host's name.
func plantedNode(t *testing.T) Facts {
	t.Helper()
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	f := rackNode()
	f.Host = "gpu-node-17.example.com"
	f.NVCC.Path = "/home/alice/cuda/bin/nvcc"
	f.FabricManager.Error = "connect 10.20.30.40:6666 from " + host + ": connection refused"
	for i := range f.GPUs {
		f.GPUs[i].UUID = "GPU-00000000-0000-4000-8000-00000000000" + string(rune('0'+i))
		f.GPUs[i].BusID = "00000009:01:00.0"
		f.CUDA[i].BusID = "0009:01:00.0" // cuDeviceGetPCIBusId spelling
	}
	return f
}

func leaked(t *testing.T, data []byte) []string {
	t.Helper()
	host, _ := os.Hostname()
	host, _, _ = strings.Cut(host, ".")
	var bad []string
	for _, v := range []string{"gpu-node-17", "10.20.30.40", "alice", "4000-8000", "00000009:01", "0009:01:00", "0a0b0c0d", host} {
		if bytes.Contains(data, []byte(v)) {
			bad = append(bad, v)
		}
	}
	return bad
}

// TestSaveFactsRedacts probes planted facts with -save-facts: nothing
// identifying may reach the file, and the file must evaluate as the facts
// did, including a clique split, which needs equal IDs to stay equal and
// unequal ones unequal.
func TestSaveFactsRedacts(t *testing.T) {
	split := plantedNode(t)
	split.GPUs[2].Fabric.CliqueID = 8
	for _, tt := range []struct {
		name string
		f    Facts
		code int
	}{
		{"rack", plantedNode(t), 0},
		{"clique split", split, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			defer func(p func(context.Context, *Facts, string, string)) { probeFacts = p }(probeFacts)
			// Like probeNode, the fake leaves the schema run set.
			probeFacts = func(_ context.Context, f *Facts, _, _ string) {
				schema := f.Schema
				*f = tt.f
				f.Schema = schema
			}
			file := filepath.Join(t.TempDir(), "facts.json")
			var out, errout bytes.Buffer
			if code := run([]string{"-nccl=false", "-compile=false", "-save-facts", file}, &out, &errout); code != tt.code {
				t.Fatalf("probe exit %d, want %d\n%s%s", code, tt.code, &out, &errout)
			}
			data, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			if bad := leaked(t, data); len(bad) > 0 {
				t.Errorf("saved facts hold %q:\n%s", bad, data)
			}
			var saved Facts
			if err := json.Unmarshal(data, &saved); err != nil || !saved.Redacted {
				t.Fatalf("saved facts: redacted=%v, %v", saved.Redacted, err)
			}
			want := statuses(Evaluate(tt.f, profiles["gb300-nvl72"]))
			got := statuses(Evaluate(saved, profiles["gb300-nvl72"]))
			for name, st := range want {
				if got[name] != st {
					t.Errorf("check %s: %s from saved facts, %s from the probe", name, got[name], st)
				}
			}
			out.Reset()
			if code := run([]string{"-facts", file}, &out, &errout); code != tt.code {
				t.Errorf("-facts exit %d, want %d\n%s%s", code, tt.code, &out, &errout)
			}
		})
	}
}

func TestSaveFactsNoRedact(t *testing.T) {
	defer func(p func(context.Context, *Facts, string, string)) { probeFacts = p }(probeFacts)
	planted := plantedNode(t)
	probeFacts = func(_ context.Context, f *Facts, _, _ string) { *f = planted }
	file := filepath.Join(t.TempDir(), "facts.json")
	var out, errout bytes.Buffer
	if code := run([]string{"-nccl=false", "-compile=false", "-no-redact", "-save-facts", file}, &out, &errout); code != 0 {
		t.Fatalf("exit %d\n%s", code, &errout)
	}
	data, _ := os.ReadFile(file)
	if !bytes.Contains(data, []byte("gpu-node-17")) || bytes.Contains(data, []byte(`"redacted"`)) {
		t.Errorf("-no-redact changed the facts:\n%s", data)
	}
}

// TestSaveFactsRefusesSecret plants a private key in an error string:
// redaction does not replace secrets, so nothing may be written.
func TestSaveFactsRefusesSecret(t *testing.T) {
	f := plantedNode(t)
	f.NVCC.Error = "-----BEGIN RSA PRIVATE KEY-----"
	file := filepath.Join(t.TempDir(), "facts.json")
	r := redactorFor(t)
	if err := writeFacts(file, f, r); err == nil || !strings.Contains(err.Error(), "secret") {
		t.Fatalf("writeFacts: %v, want a secret refusal", err)
	}
	if _, err := os.Stat(file); err == nil {
		t.Error("wrote facts holding a secret")
	}
}

func redactorFor(t *testing.T) *sys.Redactor {
	t.Helper()
	return sys.NewRedactor([]byte("0123456789abcdef"), sys.HostValues(), nil)
}
