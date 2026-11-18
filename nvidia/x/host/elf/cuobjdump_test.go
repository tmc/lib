package elf

import (
	"bufio"
	"bytes"
	"debug/elf"
	"encoding/hex"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// The cubins in testdata/cuobjdump were built by build.sh with the toolkit
// named in VERSIONS, and each .nvinfo.txt is that toolkit's cuobjdump -elf
// output for the cubin, cut by trim.py to the header, the section table,
// the .nv.info sections and the .text headers.

// cuobjdumpFixtures returns the base paths of the fixtures.
func cuobjdumpFixtures(t testing.TB) []string {
	m, err := filepath.Glob("testdata/cuobjdump/*.cubin.hex")
	if err != nil || len(m) == 0 {
		t.Fatalf("no cuobjdump fixtures: %v", err)
	}
	for i := range m {
		m[i] = strings.TrimSuffix(m[i], ".cubin.hex")
	}
	return m
}

func readHexCubin(t testing.TB, path string) []byte {
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

var (
	cuobjdumpSM    = regexp.MustCompile(`^\d+-bit ELF: .* sm=(\d+)`)
	cuobjdumpSect  = regexp.MustCompile(`^\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s.*\s(\S+)$`)
	cuobjdumpField = regexp.MustCompile(`(\w+)\s*:\s*(0x[0-9a-f]+)`)
	cuobjdumpText  = regexp.MustCompile(`(?m)^\.text\.(\S+)$`)
	cuobjdumpRegs  = regexp.MustCompile(`function: (\S+)\(0x[0-9a-f]+\)\tregister count: (\d+)`)
	cuobjdumpFrame = regexp.MustCompile(`function: (\S+)\(0x[0-9a-f]+\)\tframe size: (0x[0-9a-f]+)`)
)

// parseCuobjdump returns the SM and kernels cuobjdump -elf output reports,
// in the order of their .text sections.
func parseCuobjdump(t *testing.T, text string) (int, []Kernel) {
	var (
		sm      int
		ks      []Kernel
		sizes   = map[string]int{}
		section string
		attr    string
	)
	byName := func(name string) *Kernel {
		for i := range ks {
			if ks[i].Name == name {
				return &ks[i]
			}
		}
		return nil
	}
	hexes := func(s string) []int {
		var v []int
		for _, f := range strings.Fields(s) {
			n, err := strconv.ParseInt(f, 0, 64)
			if err != nil {
				t.Fatalf("cuobjdump value %q: %v", s, err)
			}
			v = append(v, int(n))
		}
		return v
	}
	// cuobjdump prints the .text sections after the .nv.info ones.
	for _, m := range cuobjdumpText.FindAllStringSubmatch(text, -1) {
		ks = append(ks, Kernel{Name: m[1], FrameBytes: -1})
	}
	inTable := false
	sc := bufio.NewScanner(strings.NewReader(text))
	for sc.Scan() {
		l := sc.Text()
		switch {
		case cuobjdumpSM.MatchString(l):
			sm, _ = strconv.Atoi(cuobjdumpSM.FindStringSubmatch(l)[1])
			continue
		case l == "Sections:":
			inTable = true
			continue
		case l == "":
			inTable = false
			continue
		case inTable:
			if m := cuobjdumpSect.FindStringSubmatch(l); m != nil {
				n, _ := strconv.ParseInt(m[1], 16, 64)
				sizes[m[2]] = int(n)
			}
			continue
		case !strings.HasPrefix(l, "\t") && !strings.HasPrefix(l, "lmem="):
			section = l
			if name, ok := strings.CutPrefix(l, ".text."); ok {
				byName(name).SharedBytes = sizes[".nv.shared."+name]
			}
			continue
		}
		key, val, _ := strings.Cut(strings.TrimSpace(l), ":\t")
		switch key {
		case "Attribute":
			attr = val
			continue
		case "Value":
		default:
			continue
		}
		if section == ".nv.info" {
			if m := cuobjdumpRegs.FindStringSubmatch(val); m != nil && attr == "EIATTR_REGCOUNT" {
				if k := byName(m[1]); k != nil {
					k.Registers, _ = strconv.Atoi(m[2])
				}
			}
			if m := cuobjdumpFrame.FindStringSubmatch(val); m != nil && attr == "EIATTR_FRAME_SIZE" {
				if k := byName(m[1]); k != nil {
					k.FrameBytes = hexes(m[2])[0]
				}
			}
			continue
		}
		name, ok := strings.CutPrefix(section, ".nv.info.")
		k := byName(name)
		if !ok || k == nil {
			continue
		}
		switch attr {
		case "EIATTR_REQNTID":
			copy(k.ReqNTID[:], hexes(val))
		case "EIATTR_MAX_THREADS":
			copy(k.MaxNTID[:], hexes(val))
		case "EIATTR_MAXREG_COUNT":
			k.MaxReg = hexes(val)[0]
		case "EIATTR_CBANK_PARAM_SIZE":
			k.ParamBytes = hexes(val)[0]
		case "EIATTR_PARAM_CBANK":
			// The section symbol, then the size and offset as one word.
			k.ParamBank = hexes(val)[1] & 0xffff
		case "EIATTR_KPARAM_INFO":
			f := map[string]int{}
			for _, m := range cuobjdumpField.FindAllStringSubmatch(val, -1) {
				f[m[1]] = hexes(m[2])[0]
			}
			k.Params = append(k.Params, Param{Ordinal: f["Ordinal"], Offset: f["Offset"], Size: f["Size"]})
		}
	}
	for _, k := range ks {
		slices.SortFunc(k.Params, func(a, b Param) int { return a.Ordinal - b.Ordinal })
	}
	return sm, ks
}

// TestKernelsCuobjdump checks Arch and Kernels against what cuobjdump
// reports for the same cubins: every decoded field of every kernel.
func TestKernelsCuobjdump(t *testing.T) {
	for _, base := range cuobjdumpFixtures(t) {
		t.Run(filepath.Base(base), func(t *testing.T) {
			text, err := os.ReadFile(base + ".nvinfo.txt")
			if err != nil {
				t.Fatal(err)
			}
			wantSM, want := parseCuobjdump(t, string(text))
			if wantSM == 0 || len(want) == 0 {
				t.Fatalf("cuobjdump output names sm %d and %d kernels", wantSM, len(want))
			}
			cubin := readHexCubin(t, base+".cubin.hex")
			sm, err := Arch(bytes.NewReader(cubin))
			if err != nil || sm != wantSM {
				t.Errorf("Arch = %d, %v; cuobjdump says sm_%d", sm, err, wantSM)
			}
			f, err := OpenCubin(bytes.NewReader(cubin))
			if err != nil {
				t.Fatal(err)
			}
			got, err := Kernels(f)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("Kernels:\n got %+v\nwant %+v (cuobjdump)", got, want)
			}
		})
	}
}

// TestParseCuobjdumpSeesEveryAttribute guards the differential test: the
// fixtures must exercise each attribute Kernels decodes, with a value
// that differs from the zero value, or a decoder that drops it would pass.
func TestParseCuobjdumpSeesEveryAttribute(t *testing.T) {
	seen := map[string]bool{}
	for _, base := range cuobjdumpFixtures(t) {
		text, err := os.ReadFile(base + ".nvinfo.txt")
		if err != nil {
			t.Fatal(err)
		}
		_, ks := parseCuobjdump(t, string(text))
		for _, k := range ks {
			seen["reqntid"] = seen["reqntid"] || k.ReqNTID[1] > 1
			seen["maxntid"] = seen["maxntid"] || k.MaxNTID[0] > 0
			seen["maxreg"] = seen["maxreg"] || k.MaxReg > 0 && k.MaxReg < 255
			seen["registers"] = seen["registers"] || k.Registers > 0
			seen["frame"] = seen["frame"] || k.FrameBytes > 0
			seen["shared"] = seen["shared"] || k.SharedBytes > 0
			seen["params"] = seen["params"] || len(k.Params) > 2
			seen["parambytes"] = seen["parambytes"] || k.ParamBytes > 0
		}
	}
	for _, a := range []string{"reqntid", "maxntid", "maxreg", "registers", "frame", "shared", "params", "parambytes"} {
		if !seen[a] {
			t.Errorf("no fixture kernel sets %s", a)
		}
	}
}

// cuobjdumpSections returns the .nv.info sections of the fixture cubins,
// as fuzz seeds.
func cuobjdumpSections(t testing.TB) [][]byte {
	var secs [][]byte
	for _, base := range cuobjdumpFixtures(t) {
		f, err := OpenCubin(bytes.NewReader(readHexCubin(t, base+".cubin.hex")))
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range f.Sections {
			if s.Type == elf.SHT_NOBITS || !strings.HasPrefix(s.Name, ".nv.info") {
				continue
			}
			b, err := s.Data()
			if err != nil {
				t.Fatal(err)
			}
			secs = append(secs, b)
		}
	}
	return secs
}
