package kernelbudget

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// entryKey returns the key a function name is matched by: the name itself
// for an extern "C" function, and for a C++ (Itanium-mangled) one the name
// with the 64-bit integer types folded together. nvcc's host headers define
// int64_t and uint64_t as long and unsigned long (mangled l and m), while
// NVRTC defines them as long long and unsigned long long (x and y), so one
// kernel has two names. Source names (length-prefixed identifiers), template
// and substitution indexes, array bounds and literal values are copied
// unchanged; every other l becomes x and every other m becomes y.
//
// Folding can make two distinct overloads collide; checkUnit refuses a unit
// with two functions under one key.
func entryKey(name string) string {
	if !strings.HasPrefix(name, "_Z") {
		return name
	}
	b := []byte(name)
	out := make([]byte, 0, len(b))
	out = append(out, "_Z"...)
	digits := func(i int) int {
		for i < len(b) && b[i] >= '0' && b[i] <= '9' {
			i++
		}
		return i
	}
	// index copies [0-9A-Z]* and the closing _ of a substitution,
	// template parameter, array or vector bound.
	index := func(i int) int {
		for i < len(b) && (b[i] >= '0' && b[i] <= '9' || b[i] >= 'A' && b[i] <= 'Z') {
			i++
		}
		if i < len(b) && b[i] == '_' {
			i++
		}
		return i
	}
	for i := 2; i < len(b); {
		c := b[i]
		switch {
		case c >= '0' && c <= '9': // <source-name>: length, then the identifier
			j := digits(i)
			n := 0
			fmt.Sscan(string(b[i:j]), &n)
			end := min(j+n, len(b))
			out = append(out, b[i:end]...)
			i = end
		case c == 'S' && i+1 < len(b) && b[i+1] >= 'a' && b[i+1] <= 'z': // St, Sa, Ss, ...
			out = append(out, b[i:i+2]...)
			i += 2
		case c == 'S' || c == 'T' || c == 'A':
			j := index(i + 1)
			out = append(out, b[i:j]...)
			i = j
		case c == 'D' && i+1 < len(b) && b[i+1] == 'v': // vector: Dv<n>_
			j := index(i + 2)
			out = append(out, b[i:j]...)
			i = j
		case c == 'L': // literal: L<type><value>E, or L_Z<encoding>E
			j := strings.IndexByte(name[i:], 'E')
			if j < 0 {
				j = len(b) - i - 1
			}
			lit := []byte(name[i : i+j+1])
			if len(lit) > 1 {
				lit[1] = fold(lit[1])
			}
			out = append(out, lit...)
			i += j + 1
		default:
			out = append(out, fold(c))
			i++
		}
	}
	return string(out)
}

// fold maps the 64-bit integer builtin type codes, l and m, to x and y.
func fold(c byte) byte {
	switch c {
	case 'l':
		return 'x'
	case 'm':
		return 'y'
	}
	return c
}

func TestEntryKey(t *testing.T) {
	const (
		nvcc  = "_Z44eg_multirack_straggler_resilient_moe_combineiijtP21eg_ibgda_wqe_ctrl_segPmPKmmPKfS5_S5_fPfPj"
		nvrtc = "_Z44eg_multirack_straggler_resilient_moe_combineiijtP21eg_ibgda_wqe_ctrl_segPyPKyyPKfS5_S5_fPfPj"
	)
	same := []struct{ name, a, b string }{
		{"multirack nvcc vs nvrtc", nvcc, nvrtc},
		{"int64_t", "_Z1fl", "_Z1fx"},
		{"template literal", "_Z1fILm32EEvv", "_Z1fILy32EEvv"},
		{"pointer to const", "_Z4copyPKmPm", "_Z4copyPKyPy"},
	}
	for _, tt := range same {
		if ka, kb := entryKey(tt.a), entryKey(tt.b); ka != kb {
			t.Errorf("%s: entryKey(%q) = %q, entryKey(%q) = %q, want equal", tt.name, tt.a, ka, tt.b, kb)
		}
	}
	differ := []struct{ name, a, b string }{
		{"int vs long", "_Z1fi", "_Z1fl"},
		{"substitution index", "_Z1fP1aS_", "_Z1fP1aS0_"},
		{"array bound", "_Z1fPA12_f", "_Z1fPA13_f"},
		{"literal value", "_Z1fILi32EEvv", "_Z1fILi64EEvv"},
		{"extern C", "kernel_l", "kernel_x"},
	}
	for _, tt := range differ {
		if ka, kb := entryKey(tt.a), entryKey(tt.b); ka == kb {
			t.Errorf("%s: entryKey(%q) = entryKey(%q) = %q, want different", tt.name, tt.a, tt.b, ka)
		}
	}
	exact := []struct{ in, want string }{
		{"Llama1BDecodeMegakernel", "Llama1BDecodeMegakernel"},
		{"_Z5small2mlv", "_Z5small2mlv"},
		{"_Z1fl", "_Z1fx"},
		{"_Z1fPA12_lDv4_mSt", "_Z1fPA12_xDv4_ySt"},
		{"_Z1fILm32EEvl", "_Z1fILy32EEvx"},
	}
	for _, tt := range exact {
		if got := entryKey(tt.in); got != tt.want {
			t.Errorf("entryKey(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

// recorder collects the errors checkUnit reports, so a test can require a
// failure without failing itself.
type recorder struct {
	testing.TB
	errs []string
}

func (r *recorder) Helper()           {}
func (r *recorder) Error(args ...any) { r.errs = append(r.errs, fmt.Sprint(args...)) }
func (r *recorder) Errorf(format string, args ...any) {
	r.errs = append(r.errs, fmt.Sprintf(format, args...))
}
func (r *recorder) Fatal(args ...any) { r.Error(args...); runtime.Goexit() }
func (r *recorder) Fatalf(format string, args ...any) {
	r.Errorf(format, args...)
	runtime.Goexit()
}

// check runs checkUnit against a recorder and returns what it reported.
func check(t *testing.T, h *header, r *record, u unit, arch string) []string {
	rec := &recorder{TB: t}
	done := make(chan struct{})
	go func() {
		defer close(done)
		checkUnit(rec, h, r, u, arch)
	}()
	<-done
	return rec.errs
}

// TestCheckUnitNameMangling checks that a kernel row matches its function
// under either compiler's mangling, and that a row matching no function, or
// a function matching no row, is an error rather than a silent pass.
func TestCheckUnitNameMangling(t *testing.T) {
	h, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatal(err)
	}
	const name, arch = "nvl72/multirack_ibgda", "sm_121a"
	i := slices.IndexFunc(units(), func(u unit) bool { return u.name == name })
	if i < 0 {
		t.Fatalf("no unit %s", name)
	}
	u := units()[i]
	r := recs[name+"@"+arch]
	if r == nil {
		t.Fatalf("no census record %s@%s", name, arch)
	}
	if len(u.kernels) != 1 || !strings.Contains(u.kernels[0].entry, "PmPKmm") {
		t.Fatalf("%s: want one kernel row with nvcc's 64-bit mangling, got %+v", name, u.kernels)
	}
	// nvrtc is the census record as NVRTC names the kernel.
	nvrtc := *r
	nvrtc.PTXAS = nil
	for _, l := range r.PTXAS {
		nvrtc.PTXAS = append(nvrtc.PTXAS, strings.ReplaceAll(l, "PmPKmm", "PyPKyy"))
	}
	if slices.Equal(nvrtc.PTXAS, r.PTXAS) {
		t.Fatal("rewriting the mangling changed no ptxas line")
	}
	nvrtc.Extern = make(map[string]bool)
	for k, v := range r.Extern {
		nvrtc.Extern[strings.ReplaceAll(k, "PmPKmm", "PyPKyy")] = v
	}
	nvrtc.Text = make(map[string]int)
	for k, v := range r.Text {
		nvrtc.Text[strings.ReplaceAll(k, "PmPKmm", "PyPKyy")] = v
	}
	// missing names a kernel the unit does not compile.
	missing := u
	missing.kernels = slices.Clone(u.kernels)
	missing.kernels[0].entry = strings.Replace(u.kernels[0].entry, "combine", "combinf", 1)

	tests := []struct {
		name string
		r    *record
		u    unit
		want []string // substrings, one per reported error
	}{
		{"nvcc mangling", r, u, nil},
		{"nvrtc mangling", &nvrtc, u, nil},
		{"row matches nothing", r, missing, []string{"entry function with no kernel row", "kernel row names no compiled entry function"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			errs := check(t, h, tt.r, tt.u, arch)
			if len(errs) != len(tt.want) {
				t.Fatalf("checkUnit reported %q, want %d errors containing %q", errs, len(tt.want), tt.want)
			}
			for _, w := range tt.want {
				if !slices.ContainsFunc(errs, func(e string) bool { return strings.Contains(e, w) }) {
					t.Errorf("checkUnit reported %q, want one containing %q", errs, w)
				}
			}
		})
	}
}
