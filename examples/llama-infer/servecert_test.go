package main

import (
	"bytes"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/servecert"
)

// certFixture writes a model directory and a certificate covering it at
// precision f32 and the cudasass sm_90 effects cubin. It returns the
// model directory, the certificate's path and ID, and the cubin.
func certFixture(t *testing.T) (modelDir, path, id string, cubin []byte) {
	t.Helper()
	text, err := os.ReadFile("../../nvidia/x/cudasass/testdata/effects-sm90.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err = hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile("../../nvidia/x/cudasass/testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	dis, err := cudasass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	modelDir = filepath.Join(dir, "model")
	if err := os.Mkdir(modelDir, 0o777); err != nil {
		t.Fatal(err)
	}
	config := []byte(`{"hidden_size":2048}`)
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), config, 0o666); err != nil {
		t.Fatal(err)
	}
	m := &servecert.Manifest{
		Version:  servecert.Version,
		Model:    servecert.Bind(config, nil, servecert.Tested),
		Settings: servecert.Bind(servingCertSettings("f32"), nil, servecert.Tested),
	}
	if m.Kernels, err = servecert.NewModule(cubin, dis); err != nil {
		t.Fatal(err)
	}
	m.Sort()
	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	if id, err = m.ID(); err != nil {
		t.Fatal(err)
	}
	path = filepath.Join(dir, "cert.json")
	if err := os.WriteFile(path, buf.Bytes(), 0o666); err != nil {
		t.Fatal(err)
	}
	return modelDir, path, id, cubin
}

func TestServingCert(t *testing.T) {
	modelDir, path, id, cubin := certFixture(t)
	m, err := loadServingCert(path, id, modelDir, "f32")
	if err != nil {
		t.Fatal(err)
	}
	other := bytes.Clone(cubin)
	other[len(other)/2] ^= 1
	var r cudaadmit.Registry
	if err := r.Register(m.Clause()); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name  string
		cubin []byte
		ok    bool
	}{
		{"certified cubin", cubin, true},
		{"other cubin", other, false},
		{"PTX only", nil, false},
	} {
		if err := admitModule(&r, tt.cubin); (err == nil) != tt.ok {
			t.Errorf("%s: admitModule = %v, want ok=%v", tt.name, err, tt.ok)
		}
	}
	if err := admitModule(new(cudaadmit.Registry), other); err != nil {
		t.Errorf("with no certificate: admitModule = %v", err)
	}
}

func TestLoadServingCertRefuses(t *testing.T) {
	modelDir, path, id, _ := certFixture(t)
	otherModel := t.TempDir()
	if err := os.WriteFile(filepath.Join(otherModel, "config.json"), []byte(`{"hidden_size":4096}`), 0o666); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name                    string
		id, modelDir, precision string
	}{
		{"no ID", "", modelDir, "f32"},
		{"other ID", strings.Repeat("0", 64), modelDir, "f32"},
		{"other model", id, otherModel, "f32"},
		{"other precision", id, modelDir, "bf16"},
		{"no model config", id, t.TempDir(), "f32"},
	} {
		if _, err := loadServingCert(path, tt.id, tt.modelDir, tt.precision); err == nil {
			t.Errorf("%s: loadServingCert succeeded", tt.name)
		}
	}
}
