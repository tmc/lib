package rank

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	ptxasinfo "github.com/tmc/lib/nvidia/x/isa/ptx"
)

// cuobjdumpDir holds cubins built by nvcc and ptxas 13.5 with cuobjdump's
// description of each (see its build.sh).
const cuobjdumpDir = "../../host/elf/testdata/cuobjdump"

// fixtureCubin returns the cubin named name in cuobjdumpDir.
func fixtureCubin(t *testing.T, name string) []byte {
	t.Helper()
	h, err := os.ReadFile(filepath.Join(cuobjdumpDir, name+".cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(h)))
	if err != nil {
		t.Fatal(err)
	}
	return cubin
}

// cuobjdumpCode returns the executable PROGBITS sections that cuobjdump -elf
// listed for the cubin named name: the rows of its section table whose
// flags have SHF_EXECINSTR.
func cuobjdumpCode(t *testing.T, name string) []CodeSection {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(cuobjdumpDir, name+".nvinfo.txt"))
	if err != nil {
		t.Fatal(err)
	}
	var secs []CodeSection
	for _, line := range strings.Split(string(data), "\n") {
		// Index Offset Size ES Align Type Flags Link Info Name
		f := strings.Fields(line)
		if len(f) != 10 || f[5] != "PROGBITS" {
			continue
		}
		size, err1 := strconv.ParseUint(f[2], 16, 64)
		flags, err2 := strconv.ParseUint(f[6], 16, 64)
		if err1 != nil || err2 != nil {
			t.Fatalf("%s: bad section row %q", name, line)
		}
		if elf.SectionFlag(flags)&elf.SHF_EXECINSTR != 0 {
			secs = append(secs, CodeSection{Name: f[9], Bytes: int(size)})
		}
	}
	return secs
}

// TestCubinCodeSize checks the code size of four compiled cubins against
// the section sizes cuobjdump printed for them.
func TestCubinCodeSize(t *testing.T) {
	tests := []struct {
		name     string
		bytes    int
		sections int
	}{
		{"kernels_sm90a", 0x280 + 0x180 + 0x200 + 0x200, 4},
		{"kernels_sm121a", 0x280 + 0x180 + 0x200 + 0x200, 4},
		{"reqntid_sm90a", 0x100, 1},
		{"reqntid_sm121a", 0x100, 1},
	}
	for _, tt := range tests {
		got, err := CubinCodeSize(fixtureCubin(t, tt.name))
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		if got.Bytes != tt.bytes || len(got.Sections) != tt.sections {
			t.Errorf("%s: %d bytes in %d sections, want %d in %d", tt.name, got.Bytes, len(got.Sections), tt.bytes, tt.sections)
		}
		if want := cuobjdumpCode(t, tt.name); !slices.Equal(got.Sections, want) {
			t.Errorf("%s: sections %v, cuobjdump lists %v", tt.name, got.Sections, want)
		}
	}
}

func TestCubinCodeSizeErrors(t *testing.T) {
	// header returns a 64-bit little-endian ELF header with no sections.
	header := func(machine elf.Machine) []byte {
		h := elf.Header64{Type: uint16(elf.ET_EXEC), Machine: uint16(machine), Version: uint32(elf.EV_CURRENT), Ehsize: 64}
		copy(h.Ident[:], elf.ELFMAG)
		h.Ident[elf.EI_CLASS] = byte(elf.ELFCLASS64)
		h.Ident[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
		h.Ident[elf.EI_VERSION] = byte(elf.EV_CURRENT)
		var b bytes.Buffer
		if err := binary.Write(&b, binary.LittleEndian, h); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	// The one code section of this cubin is its 13th header (index 12).
	oversized := fixtureCubin(t, "reqntid_sm90a")
	shoff := binary.LittleEndian.Uint64(oversized[40:])
	binary.LittleEndian.PutUint64(oversized[shoff+12*64+32:], 1<<40)

	tests := []struct {
		name  string
		cubin []byte
		want  string
	}{
		{"empty", nil, "cubin code size"},
		{"not an ELF image", []byte("not a cubin"), "cubin code size"},
		{"not a CUDA image", header(elf.EM_AARCH64), "is not CUDA"},
		{"no executable section", header(elf.EM_CUDA), "no executable section"},
		{"section larger than the image", oversized, "claims 1099511627776 bytes"},
	}
	for _, tt := range tests {
		got, err := CubinCodeSize(tt.cubin)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: size %+v, error %v; want an error containing %q", tt.name, got, err, tt.want)
		}
	}
}

// TestCompileCubin runs CompileCubin against a stand-in for nvcc that
// records its arguments and writes a fixed cubin where -o names.
func TestCompileCubin(t *testing.T) {
	dir := t.TempDir()
	cubin := fixtureCubin(t, "reqntid_sm90a")
	fixture := filepath.Join(dir, "fixture.cubin")
	if err := os.WriteFile(fixture, cubin, 0o600); err != nil {
		t.Fatal(err)
	}
	argsPath := filepath.Join(dir, "args")
	script := `#!/bin/sh
echo "$@" > '` + argsPath + `'
for a; do
	if [ "$prev" = -o ]; then out=$a; fi
	if [ "$a" = -DFAIL ]; then echo "no such kernel" >&2; exit 1; fi
	prev=$a
done
cp '` + fixture + `' "$out"
`
	nvcc := filepath.Join(dir, "fake_nvcc.sh")
	if err := os.WriteFile(nvcc, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	c := NVCCPTXASCompiler{NVCC: nvcc, ExtraFlags: []string{"-O3"}}
	got, err := c.CompileCubin(t.Context(), ("__" + "global__ void k() {}"), "sm_90a")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, cubin) {
		t.Errorf("CompileCubin returned %d bytes, want the %d nvcc wrote", len(got), len(cubin))
	}
	args, err := os.ReadFile(argsPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(args), "--cubin -arch=sm_90a -O3 ") {
		t.Errorf("nvcc ran with %q, want --cubin -arch=sm_90a -O3 first", args)
	}

	c.ExtraFlags = []string{"-DFAIL"}
	if _, err := c.CompileCubin(t.Context(), ("__" + "global__ void k() {}"), "sm_90a"); err == nil || !strings.Contains(err.Error(), "no such kernel") {
		t.Errorf("failing nvcc: error %v, want its output", err)
	}
	if _, err := c.CompileCubin(t.Context(), ("__" + "global__ void k() {}"), ""); err == nil || !strings.Contains(err.Error(), "no arch") {
		t.Errorf("no arch: error %v, want a refusal", err)
	}
	if _, err := c.CompileCubin(t.Context(), " ", "sm_90a"); err == nil || !strings.Contains(err.Error(), "empty CUDA source") {
		t.Errorf("empty source: error %v, want a refusal", err)
	}
}

// A cubinFunc is a [CubinCompiler] that calls itself.
type cubinFunc func(src, arch string) ([]byte, error)

func (f cubinFunc) CompileCubin(_ context.Context, src, arch string) ([]byte, error) {
	return f(src, arch)
}

func TestRecordBeamCodeBytes(t *testing.T) {
	mega := implTestCandidate(t, "moe")
	plain := implTestCandidate(t, "plain")
	plain.Megakernel = nil
	megaSrc, _, err := mega.Source()
	if err != nil {
		t.Fatal(err)
	}
	plainSrc, _, err := plain.Source()
	if err != nil {
		t.Fatal(err)
	}
	// The megakernel's source compiles to the four-kernel cubin and the
	// plan's to the one-kernel cubin.
	compile := cubinFunc(func(src, arch string) ([]byte, error) {
		switch {
		case arch != "sm_121a":
			return nil, errors.New("wrong arch " + arch)
		case src == megaSrc:
			return fixtureCubin(t, "kernels_sm121a"), nil
		case src == plainSrc:
			return fixtureCubin(t, "reqntid_sm121a"), nil
		}
		return nil, errors.New("unknown source")
	})
	beam := []StructuralBeamCandidate{mega, plain}
	got, err := RecordBeamCodeBytes(t.Context(), beam, compile, "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].CodeBytes != 0x800 || got[1].CodeBytes != 0x100 {
		t.Errorf("recorded %d and %d code bytes, want 2048 and 256", got[0].CodeBytes, got[1].CodeBytes)
	}
	// The most registers of any kernel in each image, as cuobjdump lists them.
	if got[0].Registers != 22 || got[1].Registers != 8 {
		t.Errorf("recorded %d and %d registers, want 22 and 8", got[0].Registers, got[1].Registers)
	}
	if got[0].Name != "moe" || got[1].Name != "plain" || beam[0].CodeBytes != 0 || beam[1].CodeBytes != 0 {
		t.Errorf("RecordBeamCodeBytes reordered or changed its argument")
	}

	errTests := []struct {
		name    string
		beam    []StructuralBeamCandidate
		compile CubinCompiler
		want    string
	}{
		{"nil compiler", beam, nil, "nil compiler"},
		{"compile error", beam, cubinFunc(func(string, string) ([]byte, error) { return nil, errors.New("ptxas fatal") }), "moe: ptxas fatal"},
		{"cubin without code", beam, cubinFunc(func(string, string) ([]byte, error) { return []byte("junk"), nil }), "moe: cubin code size"},
		{"candidate without source", []StructuralBeamCandidate{{Name: "empty"}}, compile, "empty: "},
	}
	for _, tt := range errTests {
		if got, err := RecordBeamCodeBytes(t.Context(), tt.beam, tt.compile, "sm_121a"); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: beam %v, error %v; want an error containing %q", tt.name, got, err, tt.want)
		}
	}
}

// TestStaticGateMaxCodeBytes checks that the code-size limit rejects a
// candidate above it and one with no recorded size, keeps one at it, and
// does nothing at its zero value.
func TestStaticGateMaxCodeBytes(t *testing.T) {
	sized := func(name string, n int) StructuralBeamCandidate {
		c := implTestCandidate(t, name)
		c.CodeBytes = n
		return c
	}
	beam := []StructuralBeamCandidate{sized("under", 1000), sized("at", 2048), sized("over", 2049), sized("unmeasured", 0)}
	reports := map[string]ptxasinfo.Report{}
	for _, c := range beam {
		reports[c.Name] = cleanReport(t, c.Variants())
	}
	tests := []struct {
		name     string
		gate     StaticGate
		kept     []string
		rejected map[string]string
	}{
		{"off", StaticGate{}, []string{"under", "at", "over", "unmeasured"}, nil},
		{"negative is off", StaticGate{MaxCodeBytes: -1}, []string{"under", "at", "over", "unmeasured"}, nil},
		{"limit", StaticGate{MaxCodeBytes: 2048}, []string{"under", "at"}, map[string]string{
			"over":       "code bytes 2049 > max 2048",
			"unmeasured": "code bytes not recorded, max 2048",
		}},
		{"limit below all", StaticGate{MaxCodeBytes: 1}, nil, map[string]string{
			"under":      "code bytes 1000 > max 1",
			"at":         "code bytes 2048 > max 1",
			"over":       "code bytes 2049 > max 1",
			"unmeasured": "code bytes not recorded, max 1",
		}},
	}
	for _, tt := range tests {
		kept, rejected := FilterStructuralBeamByPTXAS(beam, reports, "sm_90a", tt.gate)
		var names []string
		for _, c := range kept {
			names = append(names, c.Name)
		}
		if !slices.Equal(names, tt.kept) {
			t.Errorf("%s: kept %v, want %v", tt.name, names, tt.kept)
		}
		if len(rejected) != len(tt.rejected) {
			t.Errorf("%s: rejected %d candidates, want %d", tt.name, len(rejected), len(tt.rejected))
		}
		for _, r := range rejected {
			if want := tt.rejected[r.Candidate.Name]; r.Reason() != want {
				t.Errorf("%s: %s rejected for %q, want %q", tt.name, r.Candidate.Name, r.Reason(), want)
			}
		}
	}
}
