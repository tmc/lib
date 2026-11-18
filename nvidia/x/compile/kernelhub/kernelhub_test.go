package kernelhub

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
)

// The activation fixture is kernels-community/activation version 1
// (Apache-2.0), variant torch213-cxx11-cu130-aarch64-linux at commit
// 4dda2c1b98787580263dc14c192780df9d0bd487: its metadata.json and the
// Python files it lists. The extension module is not recorded.
func TestParseMetadataActivation(t *testing.T) {
	b, err := os.ReadFile("testdata/activation/metadata.json")
	if err != nil {
		t.Fatal(err)
	}
	m, err := ParseMetadata(b)
	if err != nil {
		t.Fatal(err)
	}
	if m.ID != "_activation_cuda_8a730d9" || m.Version != 1 || m.License != "Apache-2.0" || m.Backend.Type != "cuda" {
		t.Errorf("metadata = %+v", m)
	}
	if got := m.Backend.Archs[len(m.Backend.Archs)-1]; !strings.Contains(strings.Join(m.Backend.Archs, " "), "12.1+PTX") {
		t.Errorf("archs = %v (last %s), want 12.1+PTX among them", m.Backend.Archs, got)
	}
	// Published files spell the commit "sha".
	if m.Provenance.Kernel.Commit != "8a730d96c37560ccf1d3e09f7bbccdc886818f33" || m.Provenance.Kernel.Dirty {
		t.Errorf("kernel provenance = %+v", m.Provenance.Kernel)
	}
	for _, name := range []string{"__init__.py", "_ops.py", "layers.py", "activation/__init__.py"} {
		data, err := os.ReadFile(filepath.Join("testdata/activation", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := checkDigest(name, data, m.Digest.Files[name]); err != nil {
			t.Error(err)
		}
	}
}

func TestRevisionCommitSpellings(t *testing.T) {
	tests := []struct {
		name, json, want string
		wantErr          bool
	}{
		{"commit", `{"commit":"abc","dirty":true}`, "abc", false},
		{"sha", `{"sha":"abc"}`, "abc", false},
		{"both agree", `{"sha":"abc","commit":"abc"}`, "abc", false},
		{"both differ", `{"sha":"abc","commit":"def"}`, "", true},
	}
	for _, tt := range tests {
		var r Revision
		err := json.Unmarshal([]byte(tt.json), &r)
		if (err != nil) != tt.wantErr || r.Commit != tt.want {
			t.Errorf("%s: Revision = %+v, err %v", tt.name, r, err)
		}
	}
}

func digestOf(b []byte) string {
	s := sha256.Sum256(b)
	return base64.StdEncoding.EncodeToString(s[:])
}

func TestVerify(t *testing.T) {
	fsys := fstest.MapFS{
		"a.py":     {Data: []byte("print(1)\n")},
		"m.so":     {Data: []byte("\x7fELF module")},
		"pkg/b.py": {Data: []byte("")},
	}
	good := func() *Metadata {
		return &Metadata{ID: "k", Digest: Digest{Algorithm: "sha256", Files: map[string]string{
			"a.py": digestOf(fsys["a.py"].Data), "m.so": digestOf(fsys["m.so"].Data), "pkg/b.py": digestOf(nil),
		}}}
	}
	tests := []struct {
		name   string
		edit   func(*Metadata)
		target error
	}{
		{"good", func(*Metadata) {}, nil},
		{"changed byte", func(m *Metadata) { m.Digest.Files["m.so"] = digestOf([]byte("\x7fELF modulf")) }, ErrDigest},
		{"missing file", func(m *Metadata) { m.Digest.Files["gone.py"] = digestOf(nil) }, os.ErrNotExist},
		{"algorithm", func(m *Metadata) { m.Digest.Algorithm = "md5" }, nil},
		{"no files", func(m *Metadata) { m.Digest.Files = nil }, nil},
	}
	for _, tt := range tests {
		m := good()
		tt.edit(m)
		err := m.Verify(fsys)
		if tt.name == "good" {
			if err != nil {
				t.Errorf("%s: %v", tt.name, err)
			}
			continue
		}
		if err == nil {
			t.Errorf("%s: Verify succeeded", tt.name)
		} else if tt.target != nil && !errors.Is(err, tt.target) {
			t.Errorf("%s: err = %v, want %v", tt.name, err, tt.target)
		}
	}
}

func TestParseVariant(t *testing.T) {
	tests := []struct {
		name string
		want Variant
		cuda [2]int
	}{
		{"torch213-cxx11-cu132-aarch64-linux", Variant{Framework: "torch213", Backend: "cu132", Arch: "aarch64", OS: "linux"}, [2]int{13, 2}},
		{"torch215-cu134-x86_64-linux", Variant{Framework: "torch215", Backend: "cu134", Arch: "x86_64", OS: "linux"}, [2]int{13, 4}},
		{"torch-stable-abi29-cu126-x86_64-linux", Variant{Framework: "torch-stable-abi29", Backend: "cu126", Arch: "x86_64", OS: "linux"}, [2]int{12, 6}},
		{"torch210-cu128-x86_64-windows", Variant{Framework: "torch210", Backend: "cu128", Arch: "x86_64", OS: "windows"}, [2]int{12, 8}},
		{"torch214-rocm72-x86_64-linux", Variant{Framework: "torch214", Backend: "rocm72", Arch: "x86_64", OS: "linux"}, [2]int{}},
		{"torch212-metal-aarch64-darwin", Variant{Framework: "torch212", Backend: "metal", Arch: "aarch64", OS: "darwin"}, [2]int{}},
		{"torch-cuda", Variant{Framework: "torch", Backend: "cuda"}, [2]int{}},
		{"torch-universal", Variant{Framework: "torch", Backend: "universal"}, [2]int{}},
	}
	for _, tt := range tests {
		v, err := ParseVariant(tt.name)
		if err != nil {
			t.Errorf("ParseVariant(%q): %v", tt.name, err)
			continue
		}
		tt.want.Name = tt.name
		if v != tt.want {
			t.Errorf("ParseVariant(%q) = %+v, want %+v", tt.name, v, tt.want)
		}
		major, minor, ok := v.CUDA()
		if [2]int{major, minor} != tt.cuda || ok != (tt.cuda != [2]int{}) {
			t.Errorf("%s: CUDA() = %d.%d %v", tt.name, major, minor, ok)
		}
	}
	for _, bad := range []string{"", "torch-ext", "torch213-cu130", "jax05-cu130-x86_64-linux"} {
		if _, err := ParseVariant(bad); err == nil {
			t.Errorf("ParseVariant(%q) succeeded", bad)
		}
	}
}

func TestSelectVariant(t *testing.T) {
	names := []string{
		"torch212-cxx11-cu130-aarch64-linux", "torch213-cxx11-cu130-aarch64-linux",
		"torch213-cxx11-cu132-aarch64-linux", "torch213-cxx11-cu132-x86_64-linux",
		"torch215-cu134-aarch64-linux", "torch-cuda", "torch-ext",
	}
	tests := []struct {
		driver [2]int
		want   string
	}{
		{[2]int{13, 5}, "torch215-cu134-aarch64-linux"},
		{[2]int{13, 2}, "torch213-cxx11-cu132-aarch64-linux"},
		{[2]int{13, 1}, "torch213-cxx11-cu130-aarch64-linux"},
		{[2]int{12, 8}, ""},
	}
	for _, tt := range tests {
		v, err := SelectVariant(names, "aarch64", "linux", tt.driver[0], tt.driver[1])
		if tt.want == "" {
			if err == nil {
				t.Errorf("driver %v: selected %s, want none", tt.driver, v.Name)
			}
			continue
		}
		if err != nil || v.Name != tt.want {
			t.Errorf("driver %v: %s, %v; want %s", tt.driver, v.Name, err, tt.want)
		}
	}
}

// testFatbin returns a fatbin container holding one uncompressed entry per
// image, in the layout nvfatbinx.Inspect reads.
func testFatbin(imgs []Image) []byte {
	var body bytes.Buffer
	for _, im := range imgs {
		h := make([]byte, 64)
		kind := uint16(2) // cubin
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

// testModule returns a little-endian ELF64 shared object with one section,
// named name and holding data, after the null section and .shstrtab.
func testModule(name string, data []byte) []byte {
	shstrtab := append([]byte("\x00.shstrtab\x00"+name+"\x00"), make([]byte, 0)...)
	const ehsize, shentsize = 64, 64
	dataOff := ehsize
	strOff := dataOff + len(data)
	shOff := (strOff + len(shstrtab) + 7) &^ 7
	b := make([]byte, shOff+3*shentsize)
	copy(b, "\x7fELF\x02\x01\x01")
	le := binary.LittleEndian
	le.PutUint16(b[16:], 3)    // ET_DYN
	le.PutUint16(b[18:], 0xb7) // EM_AARCH64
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
	sh(1, 1, 3, strOff, len(shstrtab)) // .shstrtab, SHT_STRTAB
	sh(2, 11, 1, dataOff, len(data))   // name, SHT_PROGBITS
	return b
}

func TestImagesAndSelect(t *testing.T) {
	want := []Image{
		{SM: 90, Data: []byte("sm90 cubin")},
		{SM: 100, ArchSpecific: true, Data: []byte("sm100a cubin")},
		{SM: 120, Data: []byte("sm120 cubin")},
		{SM: 121, PTX: true, Data: []byte(".version 9.2")},
	}
	fat := append(testFatbin(want), make([]byte, 24)...) // section padding
	imgs, err := Images(testModule(".nv_fatbin", fat))
	if err != nil {
		t.Fatal(err)
	}
	if len(imgs) != len(want) {
		t.Fatalf("Images = %d entries, want %d", len(imgs), len(want))
	}
	for i := range want {
		if imgs[i].SM != want[i].SM || imgs[i].PTX != want[i].PTX || imgs[i].ArchSpecific != want[i].ArchSpecific || !bytes.Equal(bytes.TrimRight(imgs[i].Data, "\x00"), want[i].Data) {
			t.Errorf("image %d = %+v, want %+v", i, imgs[i], want[i])
		}
	}
	tests := []struct {
		sm, want int
	}{
		{121, 120}, // same major, older minor; the PTX entry is not a cubin
		{120, 120},
		{100, 100}, // sm_100a on sm_100
		{103, 0},   // sm_100a runs only on sm_100
		{90, 90},
		{89, 0},
	}
	for _, tt := range tests {
		im, ok := Select(imgs, tt.sm)
		if got := map[bool]int{true: im.SM}[ok]; got != tt.want {
			t.Errorf("Select(sm_%d) = sm_%d (%v), want sm_%d", tt.sm, im.SM, ok, tt.want)
		}
	}
	if _, err := Images(testModule(".text", []byte("code"))); err == nil {
		t.Error("Images of a module without .nv_fatbin succeeded")
	}
}

// TestImagesModule reads a real extension module, such as
// _activation_cuda_8a730d9.abi3.so, named by KERNELHUB_TEST_MODULE.
func TestImagesModule(t *testing.T) {
	p := os.Getenv("KERNELHUB_TEST_MODULE")
	if p == "" {
		t.Skip("KERNELHUB_TEST_MODULE not set")
	}
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	imgs, err := Images(b)
	if err != nil {
		t.Fatal(err)
	}
	im, ok := Select(imgs, 121)
	if !ok {
		t.Fatal("no cubin for sm_121")
	}
	ks, err := Kernels(im.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, im := range imgs {
		t.Logf("sm_%d ptx=%v compressed=%v %d bytes", im.SM, im.PTX, im.Compressed, len(im.Data))
	}
	t.Logf("sm_%d cubin: %d kernels; first %s", im.SM, len(ks), ks[0].Demangled)
}

func TestFetch(t *testing.T) {
	files := map[string][]byte{
		"__init__.py": []byte("from ._ops import ops\n"),
		"_ops.py":     []byte("ops = None\n"),
		"_k_cuda.so":  []byte("\x7fELF stand-in"),
	}
	md := Metadata{Name: "k", ID: "_k_cuda", Version: 1, License: "Apache-2.0", Backend: Backend{Type: "cuda"},
		Digest: Digest{Algorithm: "sha256", Files: map[string]string{}}}
	for n, b := range files {
		md.Digest.Files[n] = digestOf(b)
	}
	mb, _ := json.Marshal(md)
	files["metadata.json"] = mb
	const variant = "torch213-cxx11-cu130-aarch64-linux"
	trusted := true
	tamper := false
	mux := http.NewServeMux()
	mux.HandleFunc("/api/kernels/org/k", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(Repo{ID: "org/k", Author: "org", TrustedPublisher: trusted})
	})
	mux.HandleFunc("/api/kernels/org/k/refs", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"branches":[{"name":"main","targetCommit":"m0"},{"name":"v1","targetCommit":"c1"}]}`))
	})
	mux.HandleFunc("/api/kernels/org/k/tree/c1/build", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`[{"type":"directory","path":"build/` + variant + `"},{"type":"file","path":"build/README.md"}]`))
	})
	mux.HandleFunc("/kernels/org/k/resolve/c1/build/"+variant+"/", func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/kernels/org/k/resolve/c1/build/"+variant+"/")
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
	ctx := context.Background()

	c := &Client{BaseURL: srv.URL, CacheDir: t.TempDir()}
	vs, err := c.Variants(ctx, "org/k", "c1")
	if err != nil || len(vs) != 1 || vs[0] != variant {
		t.Fatalf("Variants = %v, %v", vs, err)
	}
	f, err := c.Fetch(ctx, "org/k", 1, variant)
	if err != nil {
		t.Fatal(err)
	}
	if f.Commit != "c1" || f.Variant.Backend != "cu130" {
		t.Errorf("Fetch = %+v", f)
	}
	if mod, err := f.Module(); err != nil || filepath.Base(mod) != "_k_cuda.so" {
		t.Errorf("Module = %s, %v", mod, err)
	}
	if _, err := c.Fetch(ctx, "org/k", 2, variant); err == nil {
		t.Error("Fetch of a missing version succeeded")
	}

	// A changed byte fails verification.
	tamper = true
	c2 := &Client{BaseURL: srv.URL, CacheDir: t.TempDir()}
	if _, err := c2.Fetch(ctx, "org/k", 1, variant); !errors.Is(err, ErrDigest) {
		t.Errorf("tampered Fetch: err = %v, want ErrDigest", err)
	}
	// So does a changed byte in the cache.
	tamper = false
	so := filepath.Join(c.CacheDir, "org", "k", "c1", variant, "_k_cuda.so")
	if err := os.WriteFile(so, []byte("\x7fELF stand-iN"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Fetch(ctx, "org/k", 1, variant); !errors.Is(err, ErrDigest) {
		t.Errorf("Fetch over a changed cache: err = %v, want ErrDigest", err)
	}

	// An untrusted publisher is refused unless listed.
	trusted = false
	c3 := &Client{BaseURL: srv.URL, CacheDir: t.TempDir()}
	if _, err := c3.Fetch(ctx, "org/k", 1, variant); !errors.Is(err, ErrUntrusted) {
		t.Errorf("untrusted Fetch: err = %v, want ErrUntrusted", err)
	}
	c3.Trust = []string{"org/k"}
	if _, err := c3.Fetch(ctx, "org/k", 1, variant); err != nil {
		t.Errorf("allowlisted Fetch: %v", err)
	}
}

func TestValidName(t *testing.T) {
	for name, want := range map[string]bool{
		"a.py": true, "pkg/b.py": true, "": false, "/etc/passwd": false, "../x": false, "a/../../x": false, `a\b`: false,
	} {
		if validName(name) != want {
			t.Errorf("validName(%q) = %v", name, !want)
		}
	}
}
