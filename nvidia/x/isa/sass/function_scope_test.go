package sass_test

import (
	"bytes"
	"debug/elf"
	"errors"
	"os/exec"
	"reflect"
	"slices"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// textSections returns the kernel names of cubin's .text.<name> sections.
func textSections(t *testing.T, cubin []byte) []string {
	t.Helper()
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var names []string
	for _, s := range f.Sections {
		if name, ok := strings.CutPrefix(s.Name, ".text."); ok && s.Flags&elf.SHF_EXECINSTR != 0 {
			names = append(names, name)
		}
	}
	if len(names) < 2 {
		t.Fatalf("want a multi-kernel cubin, have %d kernels", len(names))
	}
	return names
}

func TestFunctionIndex(t *testing.T) {
	cubin := readCubinHexFile(t, "testdata/kernels.cubin.hex")
	im, err := sass.OpenCubin(cubin)
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	seen := map[int]string{}
	for _, name := range textSections(t, cubin) {
		idx, err := im.FunctionIndex(name)
		if err != nil {
			t.Fatalf("FunctionIndex(%s): %v", name, err)
		}
		// Symbol-table index idx is debug/elf's syms[idx-1]: it omits the null symbol.
		s := syms[idx-1]
		if s.Name != name || elf.ST_TYPE(s.Info) != elf.STT_FUNC || f.Sections[s.Section].Name != ".text."+name {
			t.Errorf("FunctionIndex(%s) = %d, which is %s (type %v, section %d)", name, idx, s.Name, elf.ST_TYPE(s.Info), s.Section)
		}
		if other, ok := seen[idx]; ok {
			t.Errorf("FunctionIndex(%s) = FunctionIndex(%s) = %d", name, other, idx)
		}
		seen[idx] = name
	}

	name := textSections(t, cubin)[0]
	for _, tt := range []struct {
		name, fn, want string
	}{
		{"missing", "no_such_kernel", "no function symbol"},
		{"section symbol", ".text." + name, "no function symbol"},
		{"empty", "", "invalid symbol name"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := im.FunctionIndex(tt.fn)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("FunctionIndex(%q) error = %v, want %q", tt.fn, err, tt.want)
			}
		})
	}
}

// TestDisassembleFunction checks that listing one function gives the same
// function as listing the whole cubin, for every kernel of a multi-kernel cubin.
func TestDisassembleFunction(t *testing.T) {
	if _, err := exec.LookPath("nvdisasm"); err != nil {
		t.Skip("nvdisasm not in PATH")
	}
	cubin := readCubinHexFile(t, "testdata/kernels.cubin.hex")
	var src sass.NvdisasmSource
	whole, err := src.DisassembleCUBIN(cubin)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range textSections(t, cubin) {
		one, err := src.DisassembleFunction(cubin, name)
		if err != nil {
			t.Fatalf("DisassembleFunction(%s): %v", name, err)
		}
		if len(one.Functions) != 1 {
			t.Errorf("DisassembleFunction(%s) lists %d functions, want 1", name, len(one.Functions))
		}
		got, want := one.Function(name), whole.Function(name)
		if got == nil || want == nil {
			t.Fatalf("%s: scoped %v, whole %v", name, got != nil, want != nil)
		}
		if g, w := listingFacts(got), listingFacts(want); !reflect.DeepEqual(g, w) {
			t.Errorf("%s: scoped listing differs from the whole-cubin listing\nscoped: %+v\nwhole:  %+v", name, g, w)
		}
	}
	if _, err := src.DisassembleFunction(cubin, "no_such_kernel"); err == nil {
		t.Error("DisassembleFunction(no_such_kernel) succeeded")
	}
}

// fnFacts is what a listing says about a function, without what depends on
// what else nvdisasm listed: the column padding of each line (Raw) and the
// numbering of .L_x_N labels, which is global to the listing. Branch targets
// are compared as addresses.
type fnFacts struct {
	Name, ELFSection string
	BaseAddress      uint64
	Symbols          []sass.Symbol
	Labels           []uint64 // label addresses, sorted
	Insts            []instFacts
}

type instFacts struct {
	Address                     uint64
	Predicate, Opcode, Operands string
	Encoding                    sass.Encoding
}

func listingFacts(fn *sass.Function) fnFacts {
	f := fnFacts{Name: fn.Name, ELFSection: fn.ELFSection, BaseAddress: fn.BaseAddress, Symbols: fn.Symbols}
	for _, a := range fn.Labels {
		f.Labels = append(f.Labels, a)
	}
	slices.Sort(f.Labels)
	for _, in := range fn.Instructions {
		f.Insts = append(f.Insts, instFacts{in.Address, in.Predicate, in.Opcode, normalizeListingTargets(in.Operands, fn), in.Encoding})
	}
	return f
}

func TestDecodeCUBINFunction(t *testing.T) {
	cubin := readCubinHexFile(t, "testdata/kernels.cubin.hex")
	whole, err := sass.DecodeCUBIN(cubin)
	if errors.Is(err, sass.ErrNoISATables) {
		sass.SkipWithoutISATables(t, err)
	}
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range textSections(t, cubin) {
		one, err := sass.DecodeCUBINFunction(cubin, name)
		if err != nil {
			t.Fatalf("DecodeCUBINFunction(%s): %v", name, err)
		}
		if len(one.Functions) != 1 || !reflect.DeepEqual(one.Function(name), whole.Function(name)) {
			t.Errorf("%s: scoped decode differs from the whole-cubin decode", name)
		}
	}
	if _, err := sass.DecodeCUBINFunction(cubin, "no_such_kernel"); err == nil {
		t.Error("DecodeCUBINFunction(no_such_kernel) succeeded")
	}
}

func TestDisassemblerOutputLimit(t *testing.T) {
	if _, err := exec.LookPath("nvdisasm"); err != nil {
		t.Skip("nvdisasm not in PATH")
	}
	cubin := readCubinHexFile(t, "testdata/kernels.cubin.hex")
	src := sass.NvdisasmSource{Disassembler: sass.Disassembler{MaxOutputBytes: 1}}
	if _, err := src.DisassembleCUBIN(cubin); !errors.Is(err, sass.ErrOutputLimit) {
		t.Fatalf("DisassembleCUBIN with a 1-byte budget: error %v, want ErrOutputLimit", err)
	}
	name := textSections(t, cubin)[0]
	if _, err := src.DisassembleFunction(cubin, name); !errors.Is(err, sass.ErrOutputLimit) {
		t.Fatalf("DisassembleFunction with a 1-byte budget: error %v, want ErrOutputLimit", err)
	}
}
