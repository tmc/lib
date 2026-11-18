package hubcheckcmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/kernelhub"
)

func digestOf(b []byte) string {
	s := sha256.Sum256(b)
	return base64.StdEncoding.EncodeToString(s[:])
}

func testFatbin(imgs []kernelhub.Image) []byte {
	var body bytes.Buffer
	for _, im := range imgs {
		h := make([]byte, 64)
		kind := uint16(2)
		if im.PTX {
			kind = 1
		}
		padded := (len(im.Data) + 7) &^ 7
		binary.LittleEndian.PutUint16(h[0:], kind)
		binary.LittleEndian.PutUint16(h[2:], 0x0101)
		binary.LittleEndian.PutUint32(h[4:], 64)
		binary.LittleEndian.PutUint64(h[8:], uint64(padded))
		binary.LittleEndian.PutUint16(h[24:], 8)
		binary.LittleEndian.PutUint16(h[26:], 1)
		binary.LittleEndian.PutUint32(h[28:], uint32(im.SM))
		flags := uint64(0x11)
		if im.ArchSpecific {
			flags |= 0x100000
		}
		binary.LittleEndian.PutUint64(h[40:], flags)
		body.Write(h)
		body.Write(im.Data)
		body.Write(make([]byte, padded-len(im.Data)))
	}
	out := make([]byte, 16)
	binary.LittleEndian.PutUint32(out[0:], 0xBA55ED50)
	binary.LittleEndian.PutUint16(out[4:], 1)
	binary.LittleEndian.PutUint16(out[6:], 16)
	binary.LittleEndian.PutUint64(out[8:], uint64(body.Len()))
	return append(out, body.Bytes()...)
}

func testModule(name string, data []byte) []byte {
	shstrtab := []byte("\x00.shstrtab\x00" + name + "\x00")
	const ehsize, shentsize = 64, 64
	dataOff := ehsize
	strOff := dataOff + len(data)
	shOff := (strOff + len(shstrtab) + 7) &^ 7
	b := make([]byte, shOff+3*shentsize)
	copy(b, "\x7fELF\x02\x01\x01")
	le := binary.LittleEndian
	le.PutUint16(b[16:], 3)
	le.PutUint16(b[18:], 0xb7)
	le.PutUint32(b[20:], 1)
	le.PutUint64(b[40:], uint64(shOff))
	le.PutUint16(b[52:], ehsize)
	le.PutUint16(b[58:], shentsize)
	le.PutUint16(b[60:], 3)
	le.PutUint16(b[62:], 1)
	copy(b[dataOff:], data)
	copy(b[strOff:], shstrtab)
	sh := func(i int, nameOff, typ uint32, off, size int) {
		p := b[shOff+i*shentsize:]
		le.PutUint32(p[0:], nameOff)
		le.PutUint32(p[4:], typ)
		le.PutUint64(p[24:], uint64(off))
		le.PutUint64(p[32:], uint64(size))
		le.PutUint64(p[48:], 1)
	}
	sh(1, 1, 3, strOff, len(shstrtab))
	sh(2, 11, 1, dataOff, len(data))
	return b
}

func alignCubinAndFakeNvdisasm(t *testing.T) ([]byte, string) {
	t.Helper()
	raw, err := os.ReadFile("../../../../isa/sass/testdata/align/align.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	sassPath, err := filepath.Abs("../../../../isa/sass/testdata/align/align.sass")
	if err != nil {
		t.Fatal(err)
	}
	binDir := t.TempDir()
	nvdisasm := filepath.Join(binDir, "nvdisasm")
	script := "#!/bin/sh\ncat " + sassPath + "\n"
	if err := os.WriteFile(nvdisasm, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return cubin, nvdisasm
}

func TestHubcheck(t *testing.T) {
	cubin, nvdisasm := alignCubinAndFakeNvdisasm(t)
	fat := testFatbin([]kernelhub.Image{
		{SM: 121, ArchSpecific: true, Data: cubin},
	})
	mod := testModule(".nv_fatbin", fat)

	const cuVariant = "torch213-cxx11-cu130-aarch64-linux"
	const cpuVariant = "torch213-cpu-x86_64-linux"

	makeVariantFiles := func(archs []string, backendType string) map[string][]byte {
		files := map[string][]byte{
			"__init__.py": []byte("pass\n"),
		}
		if backendType == "cuda" {
			files["_k_cuda.so"] = mod
		}
		md := kernelhub.Metadata{
			Name:    "k",
			ID:      "_k_cuda",
			Version: 1,
			License: "Apache-2.0",
			Backend: kernelhub.Backend{Type: backendType, Archs: archs},
			Digest:  kernelhub.Digest{Algorithm: "sha256", Files: map[string]string{}},
		}
		for n, b := range files {
			md.Digest.Files[n] = digestOf(b)
		}
		mb, _ := json.Marshal(md)
		files["metadata.json"] = mb
		return files
	}

	var trusted bool
	var tamper bool
	var variantFiles map[string]map[string][]byte

	mux := http.NewServeMux()
	mux.HandleFunc("/api/kernels/org/k", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(kernelhub.Repo{ID: "org/k", Author: "org", TrustedPublisher: trusted})
	})
	mux.HandleFunc("/api/kernels/org/k/refs", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"branches":[{"name":"v1","targetCommit":"c1"}]}`))
	})
	mux.HandleFunc("/api/kernels/org/k/tree/c1/build", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`[{"type":"directory","path":"build/` + cuVariant + `"},{"type":"directory","path":"build/` + cpuVariant + `"}]`))
	})
	mux.HandleFunc("/kernels/org/k/resolve/c1/build/", func(w http.ResponseWriter, r *http.Request) {
		rest := strings.TrimPrefix(r.URL.Path, "/kernels/org/k/resolve/c1/build/")
		vName, name, ok := strings.Cut(rest, "/")
		if !ok {
			http.NotFound(w, r)
			return
		}
		files, ok := variantFiles[vName]
		if !ok {
			http.NotFound(w, r)
			return
		}
		b, ok := files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		if tamper && name == "_k_cuda.so" {
			b = append([]byte(nil), b...)
			b[len(b)-1] ^= 1
		}
		w.Write(b)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	tests := []struct {
		name     string
		trusted  bool
		tamper   bool
		archs    []string
		args     []string
		wantCode int
		check    func(t *testing.T, out string)
	}{
		{
			name:     "valid_variant_json",
			trusted:  true,
			archs:    []string{"12.1a"},
			args:     []string{"org/k", "v1", "-variant", cuVariant, "-json", "-hub", srv.URL, "-nvdisasm", nvdisasm},
			wantCode: 0,
			check: func(t *testing.T, out string) {
				var rep Report
				if err := json.Unmarshal([]byte(out), &rep); err != nil {
					t.Fatalf("json.Unmarshal: %v\n%s", err, out)
				}
				if !rep.TrustedPublisher || len(rep.Variants) != 1 {
					t.Fatalf("rep = %+v", rep)
				}
				v := rep.Variants[0]
				if !v.DigestOK || !v.TrustedOK || !v.ArchsMatch {
					t.Errorf("variant = %+v", v)
				}
				if len(v.Cubins) != 1 || len(v.Cubins[0].Kernels) == 0 {
					t.Fatalf("cubins = %+v", v.Cubins)
				}
				foundAligned := false
				for _, k := range v.Cubins[0].Kernels {
					if k.Name == "scale4" {
						if k.Registers == 0 {
							t.Errorf("scale4 registers = 0, want > 0")
						}
						if len(k.AlignedAccesses) > 0 {
							foundAligned = true
						}
					}
				}
				if !foundAligned {
					t.Errorf("expected AlignedAccesses findings for scale4, got %+v", v.Cubins[0].Kernels)
				}
			},
		},
		{
			name:     "all_variants_text",
			trusted:  true,
			archs:    []string{"12.1a"},
			args:     []string{"org/k", "1", "-all", "-hub", srv.URL, "-nvdisasm", nvdisasm},
			wantCode: 0,
			check: func(t *testing.T, out string) {
				if !strings.Contains(out, cuVariant) || !strings.Contains(out, cpuVariant) {
					t.Errorf("expected both variants in output:\n%s", out)
				}
				if !strings.Contains(out, "scale4") || !strings.Contains(out, "alignment") {
					t.Errorf("expected kernel and alignment findings in output:\n%s", out)
				}
			},
		},
		{
			name:     "untrusted_publisher",
			trusted:  false,
			archs:    []string{"12.1a"},
			args:     []string{"org/k", "v1", "-variant", cuVariant, "-json", "-hub", srv.URL, "-nvdisasm", nvdisasm},
			wantCode: 1,
			check: func(t *testing.T, out string) {
				var rep Report
				if err := json.Unmarshal([]byte(out), &rep); err != nil {
					t.Fatal(err)
				}
				if rep.Variants[0].TrustedOK {
					t.Errorf("expected TrustedOK=false")
				}
			},
		},
		{
			name:     "tampered_digest",
			trusted:  true,
			tamper:   true,
			archs:    []string{"12.1a"},
			args:     []string{"org/k", "v1", "-variant", cuVariant, "-json", "-hub", srv.URL, "-nvdisasm", nvdisasm},
			wantCode: 1,
			check: func(t *testing.T, out string) {
				var rep Report
				if err := json.Unmarshal([]byte(out), &rep); err != nil {
					t.Fatal(err)
				}
				if rep.Variants[0].DigestOK {
					t.Errorf("expected DigestOK=false")
				}
			},
		},
		{
			name:     "arch_mismatch",
			trusted:  true,
			archs:    []string{"9.0"},
			args:     []string{"org/k", "v1", "-variant", cuVariant, "-json", "-hub", srv.URL, "-nvdisasm", nvdisasm},
			wantCode: 1,
			check: func(t *testing.T, out string) {
				var rep Report
				if err := json.Unmarshal([]byte(out), &rep); err != nil {
					t.Fatal(err)
				}
				v := rep.Variants[0]
				if v.ArchsMatch {
					t.Errorf("expected ArchsMatch=false")
				}
				if len(v.MissingArchs) != 1 || v.MissingArchs[0] != "9.0" {
					t.Errorf("MissingArchs = %v, want [9.0]", v.MissingArchs)
				}
				if len(v.ExtraArchs) != 1 || v.ExtraArchs[0] != "sm_121a" {
					t.Errorf("ExtraArchs = %v, want [sm_121a]", v.ExtraArchs)
				}
			},
		},
		{
			name:     "usage_error",
			trusted:  true,
			archs:    []string{"12.1a"},
			args:     []string{"org/k"},
			wantCode: 2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			trusted = tt.trusted
			tamper = tt.tamper
			variantFiles = map[string]map[string][]byte{
				cuVariant:  makeVariantFiles(tt.archs, "cuda"),
				cpuVariant: makeVariantFiles(nil, "cpu"),
			}
			var stdout, stderr bytes.Buffer
			code := run(tt.args, &stdout, &stderr)
			if code != tt.wantCode {
				t.Fatalf("run(%v) = %d, want %d\nstdout:\n%s\nstderr:\n%s", tt.args, code, tt.wantCode, stdout.String(), stderr.String())
			}
			if tt.check != nil {
				tt.check(t, stdout.String())
			}
		})
	}
}
