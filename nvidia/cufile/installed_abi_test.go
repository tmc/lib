//go:build linux

package cufile

import (
	_ "embed"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"github.com/tmc/lib/nvidia/internal/abistub"
)

//go:embed init.gen.go
var initSource string

// installedLayouts pairs each Go struct with the C type it mirrors. A
// field's C name is its Go name in snake case unless fields names it. A
// name of "-" skips a field that has no single C counterpart.
var installedLayouts = []struct {
	c      string
	typ    reflect.Type
	fields map[string]string
	extra  map[string]uintptr // offsets of C members reached through opaque Go fields
}{
	{c: "CUfileError_t", typ: reflect.TypeFor[Error]()},
	{c: "CUfileDrvProps_t", typ: reflect.TypeFor[DrvProps](),
		// nvfs is an anonymous struct that the binding holds as four words.
		// Code that decodes it depends on these member offsets.
		extra: map[string]uintptr{
			"nvfs.major_version": 0, "nvfs.minor_version": 4, "nvfs.poll_thresh_size": 8,
			"nvfs.max_direct_io_size": 16, "nvfs.dstatusflags": 24, "nvfs.dcontrolflags": 28,
		}},
	{c: "cufileRDMAInfo_t", typ: reflect.TypeFor[CufileRDMAInfo]()},
	{c: "CUfileDescr_t", typ: reflect.TypeFor[Descr]()},
	{c: "CUfileIOParams_t", typ: reflect.TypeFor[IOParams](), fields: map[string]string{"Data": "-"},
		// The offsets the IOParams accessors read and write.
		extra: map[string]uintptr{
			"mode": 0, "u.batch.devPtr_base": 8, "u.batch.size": 32, "fh": 40, "opcode": 48, "cookie": 56,
		}},
	{c: "CUfileIOEvents_t", typ: reflect.TypeFor[IOEvents]()},
	{c: "CUfileIOVec_t", typ: reflect.TypeFor[IOVec]()},
	{c: "CUfileOpCounter_t", typ: reflect.TypeFor[OpCounter]()},
	{c: "CUfileStatsLevel1_t", typ: reflect.TypeFor[StatsLevel1]()},
	{c: "CUfileStatsLevel2_t", typ: reflect.TypeFor[StatsLevel2]()},
	{c: "CUfilePerGpuStats_t", typ: reflect.TypeFor[PerGpuStats]()},
	{c: "CUfileStatsLevel3_t", typ: reflect.TypeFor[StatsLevel3]()},
}

// installedConstants are the header constants that code outside the
// generated calls depends on, with the binding's value for each.
var installedConstants = []struct {
	c   string
	val int64
}{
	{"CU_FILE_HANDLE_TYPE_OPAQUE_FD", int64(HandleTypeOpaqueFd)},
	{"CU_FILE_ALLOW_COMPAT_MODE", int64(AllowCompatMode)},
	{"CU_FILE_MAX_TARGET_TYPES", int64(MaxTargetTypes)},
	{"CU_FILE_NVME_SUPPORTED", int64(NvmeSupported)},
	{"CU_FILE_P2P_FLAG_NVFS", int64(P2PFlagNvfs)},
	{"CU_FILE_P2P_FLAG_PCI_P2PDMA", int64(P2PFlagPciP2pdma)},
	{"CUFILE_GPU_UUID_LEN", CufileGpuUuidLen},
	{"CUFILEOP_BASE_ERR", CufileopBaseErr},
}

func snake(s string) string {
	var b strings.Builder
	for i, r := range s {
		if unicode.IsUpper(r) && i > 0 {
			b.WriteByte('_')
		}
		b.WriteRune(unicode.ToLower(r))
	}
	return b.String()
}

// TestInstalledABI checks the generated binding against the cuFile that is
// installed on this host, and logs what it compared:
//
//   - every struct's size and alignment, and every field's offset, against
//     the installed cufile.h as the host's C compiler lays it out;
//   - the constants hand-written callers depend on, against the header;
//   - every symbol the binding binds, against the installed libcufile,
//     whose version it logs.
//
// It needs no GPU. It skips when the header or a C compiler is absent, and
// its library half skips when libcufile is absent; a skip checks nothing.
// TestGeneratedLayouts, by contrast, compares the binding with the layouts
// recorded when it was generated, on any host.
func TestInstalledABI(t *testing.T) {
	t.Run("header", testInstalledHeader)
	t.Run("library", testInstalledLibrary)
}

func testInstalledHeader(t *testing.T) {
	inc := abistub.CUDAInclude("cufile.h")
	if inc == "" {
		t.Skip("no installed cufile.h under $CUDA_HOME, $CUDA_PATH, /usr/local/cuda or /usr")
	}
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	if _, err := exec.LookPath(cc); err != nil {
		t.Skip("no C compiler")
	}
	want := make(map[string]uint64) // what Go has, keyed as the C program prints it
	var prog strings.Builder
	prog.WriteString("#include <stdio.h>\n#include <stddef.h>\n#include <cufile.h>\nint main(void) {\n")
	for _, l := range installedLayouts {
		fmt.Fprintf(&prog, "\tprintf(\"sizeof(%s) %%zu\\n\", sizeof(%s));\n\tprintf(\"alignof(%s) %%zu\\n\", _Alignof(%s));\n", l.c, l.c, l.c, l.c)
		want["sizeof("+l.c+")"] = uint64(l.typ.Size())
		want["alignof("+l.c+")"] = uint64(l.typ.Align())
		member := func(name string, off uintptr) {
			key := "offsetof(" + l.c + ", " + name + ")"
			fmt.Fprintf(&prog, "\tprintf(\"%s %%zu\\n\", offsetof(%s, %s));\n", key, l.c, name)
			want[key] = uint64(off)
		}
		for i := range l.typ.NumField() {
			f := l.typ.Field(i)
			name := snake(f.Name)
			if n, ok := l.fields[f.Name]; ok {
				name = n
			}
			if name != "-" {
				member(name, f.Offset)
			}
		}
		for name, off := range l.extra {
			member(name, off)
		}
	}
	for _, c := range installedConstants {
		fmt.Fprintf(&prog, "\tprintf(\"%s %%lld\\n\", (long long)(%s));\n", c.c, c.c)
		want[c.c] = uint64(c.val)
	}
	prog.WriteString("\treturn 0;\n}\n")

	dir := t.TempDir()
	src, bin := filepath.Join(dir, "layout.c"), filepath.Join(dir, "layout")
	if err := os.WriteFile(src, []byte(prog.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(cc, "-I", inc, "-o", bin, src).CombinedOutput(); err != nil {
		t.Fatalf("the binding names a type, member or constant that %s/cufile.h does not have:\n%s", inc, out)
	}
	out, err := exec.Command(bin).Output()
	if err != nil {
		t.Fatal(err)
	}
	seen := 0
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		i := strings.LastIndexByte(line, ' ')
		key := line[:i]
		got, err := strconv.ParseInt(line[i+1:], 10, 64)
		if err != nil {
			t.Fatalf("layout program printed %q", line)
		}
		w, ok := want[key]
		if !ok {
			t.Fatalf("layout program printed unexpected %q", line)
		}
		seen++
		if uint64(got) != w {
			t.Errorf("%s = %d in the installed header, %d in the binding", key, got, w)
		}
	}
	if seen != len(want) || seen < 150 {
		t.Fatalf("compared %d of %d values", seen, len(want))
	}
	if t.Failed() {
		return
	}
	t.Logf("%s/cufile.h: %d sizes, alignments, member offsets and constants of %d structs agree with the binding", inc, seen, len(installedLayouts))
}

func testInstalledLibrary(t *testing.T) {
	symbols := regexp.MustCompile(`registerSym\("(\w+)"\)`).FindAllStringSubmatch(initSource, -1)
	if len(symbols) < 40 {
		t.Fatalf("found %d bound symbols in init.gen.go", len(symbols))
	}
	if err := Load(os.Getenv("CUFILE_LIB_PATH")); err != nil {
		t.Skipf("no installed libcufile: %v", err)
	}
	var missing []string
	for _, m := range symbols {
		if !Has(m[1]) {
			missing = append(missing, m[1])
		}
	}
	sort.Strings(missing)
	if len(missing) > 0 {
		t.Errorf("the installed libcufile lacks %d of the %d symbols the binding binds: %s", len(missing), len(symbols), strings.Join(missing, " "))
	}
	for _, f := range BindFailures() {
		t.Errorf("symbol %s is exported and could not be bound: %v", f.Symbol, f.Err)
	}
	v, err := GetVersion()
	if err != nil {
		t.Errorf("cuFileGetVersion: %v", err)
	}
	t.Logf("%s: cuFile %d.%d (cuFileGetVersion %d) exports %d of the %d symbols the binding binds", libPath, v/1000, v%1000/10, v, len(symbols)-len(missing), len(symbols))
}
