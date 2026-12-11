package ikettrace_test

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func TestFormatPTXMetadataSection(t *testing.T) {
	got, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, map[int]string{
		7: "swiglu",
		0: "embed",
		2: "rmsnorm",
	})
	if err != nil {
		t.Fatal(err)
	}
	want := `.metadata_section {
	.metadata_domain 1
	.metadata 0 { "embed", .b32 0, .metadata_label "iket_stage_0" }
	.metadata 2 { "rmsnorm", .b32 2, .metadata_label "iket_stage_2" }
	.metadata 7 { "swiglu", .b32 7, .metadata_label "iket_stage_7" }
}
`
	if got != want {
		t.Errorf("FormatPTXMetadataSection =\n%s\nwant\n%s", got, want)
	}
}

func TestFormatPTXMetadataSectionErrors(t *testing.T) {
	tests := []struct {
		name   string
		domain int
		stages map[int]string
		want   string
	}{
		{"empty", 1, nil, "at least one stage"},
		{"negative domain", -1, map[int]string{1: "a"}, "domain -1"},
		{"negative id", 1, map[int]string{-1: "a"}, "stage id -1"},
		{"id over 12 bits", 1, map[int]string{4096: "a"}, "stage id 4096"},
		{"empty name", 1, map[int]string{1: ""}, "empty stage name"},
		{"quote", 1, map[int]string{1: `a"b`}, "printable ASCII"},
		{"backslash", 1, map[int]string{1: `a\b`}, "printable ASCII"},
		{"non-ascii", 1, map[int]string{1: "é"}, "printable ASCII"},
		{"control", 1, map[int]string{1: "a\nb"}, "control byte"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := iket.FormatPTXMetadataSection(tt.domain, tt.stages)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want containing %q", err, tt.want)
			}
		})
	}
	// The largest event-id is accepted.
	if _, err := iket.FormatPTXMetadataSection(1, map[int]string{iket.MaxTraceMarkEventID: "last"}); err != nil {
		t.Errorf("id %d: %v", iket.MaxTraceMarkEventID, err)
	}
}

func TestParsePTXMetadataSectionRoundTrip(t *testing.T) {
	stages := map[int]string{0: "embed", 1: "rmsnorm", 2: "qkv_gemm", 31: "pop_id_ok", 4095: "lm_head"}
	section, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, stages)
	if err != nil {
		t.Fatal(err)
	}
	got, err := iket.ParsePTXMetadataSection([]byte(traceMarkModule("sm_107f", section)))
	if err != nil {
		t.Fatal(err)
	}
	if !maps.Equal(got, stages) {
		t.Errorf("ParsePTXMetadataSection = %v, want %v", got, stages)
	}
}

func TestInsertPTXMetadataSection(t *testing.T) {
	stages := map[int]string{1: "rmsnorm", 2: "qkv_gemm", 3: "attention"}
	// Stage 3 is not marked, so the section names only 1 and 2.
	section, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, map[int]string{1: "rmsnorm", 2: "qkv_gemm"})
	if err != nil {
		t.Fatal(err)
	}
	const body = `
.visible .entry k()
{
	// trace.mark 3, %r1, iket_stage_3 is not a mark: no semicolon
	trace.mark.b32 1, %r1, iket_stage_1;
	trace.mark.cond.b32 2, %p1, %r1, iket_stage_2 ;
	trace.mark.b64 1, %rd1, iket_stage_1;
	ret;
}
`
	tests := []struct {
		name string
		ptx  string
		want string
	}{
		{
			"after address_size",
			"// .address_size in a comment\n.version 9.5\n.target sm_107f\n.address_size 64\n" + body,
			"// .address_size in a comment\n.version 9.5\n.target sm_107f\n.address_size 64\n\n" + section + body,
		},
		{
			"after target",
			".version 9.5\n.target sm_107f\n" + body,
			".version 9.5\n.target sm_107f\n\n" + section + body,
		},
		{
			"no trace.mark",
			".version 9.5\n.target sm_107f\n.address_size 64\n",
			".version 9.5\n.target sm_107f\n.address_size 64\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := iket.InsertPTXMetadataSection([]byte(tt.ptx), stages)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tt.want {
				t.Errorf("InsertPTXMetadataSection =\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}

func TestInsertPTXMetadataSectionErrors(t *testing.T) {
	stages := map[int]string{1: "rmsnorm", 2: "qkv_gemm", 3: "attention"}
	section, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, stages)
	if err != nil {
		t.Fatal(err)
	}
	const mark = "\ttrace.mark.b32 1, %r1, iket_stage_1;\n"
	tests := []struct {
		name   string
		ptx    string
		stages map[int]string
		want   string
	}{
		{"unnamed stage", ".target sm_107f\n" + mark, map[int]string{2: "qkv_gemm"}, "iket_stage_1 has no stage name"},
		{"bad stage name", ".target sm_107f\n" + mark, map[int]string{1: "a\"b"}, "printable ASCII"},
		{"already has one", traceMarkModule("sm_107f", section), stages, "already has"},
		{"no target", ".version 9.5\n// .target sm_107f\n" + mark, stages, "no .target"},
		{"bad ptx", ".metadata_section { /* ", stages, "unterminated comment"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := iket.InsertPTXMetadataSection([]byte(tt.ptx), tt.stages)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want containing %q", err, tt.want)
			}
		})
	}
}

// isaExample is the .metadata_section example of PTX ISA 9.5 section
// 9.7.21.6 (trace.mark), with a module around it.
const isaExample = `//
// Generated by hand
// .metadata_section { not this one }
//
.version 9.5
.target sm_107f
.address_size 64
.file 1 "kernel.cu"
/* .metadata_section
   { also not this one } */
.metadata_section {
  .metadata_domain 1
  .metadata 1 { "kernel: event1", "init portion", .b32 1 }
  .metadata 2 { "kernel: event2", "compute intense portion" }
  .metadata 3 { "kernel: event3", "epilogue portion", .b32 3, .b32 8, .b32 64 }
  .metadata 4 { "associate_label1_event1", .b32 0, .metadata_label "event_label1", .metadata_index 1 }
  .metadata 5 { "associate_label2_event2", .b32 0, .metadata_label "event_label2", .metadata_index 2 }
  .metadata 6 { "associate_label3_event3", .b32 0, .metadata_label "event_label3", .metadata_index 3 }
}
.entry kernel()
{
    .reg .b32 a32;
    trace.mark 0 event_label1;
    trace.mark.b32 1, a32, event_label2;
}
`

func TestParsePTXMetadataSectionISAExample(t *testing.T) {
	got, err := iket.ParsePTXMetadataSection([]byte(isaExample))
	if err != nil {
		t.Fatal(err)
	}
	want := map[int]string{
		1: "kernel: event1",
		2: "kernel: event2",
		3: "kernel: event3",
		4: "associate_label1_event1",
		5: "associate_label2_event2",
		6: "associate_label3_event3",
	}
	if !maps.Equal(got, want) {
		t.Errorf("ParsePTXMetadataSection = %v, want %v", got, want)
	}
}

func TestParsePTXMetadataSectionErrors(t *testing.T) {
	sec := func(body string) string {
		return ".version 9.5\n.target sm_107f\n.metadata_section {\n.metadata_domain 1\n" + body + "\n}\n"
	}
	tests := []struct {
		name string
		ptx  string
		want string
	}{
		{"none", ".version 9.5\n.target sm_107f\n", "no .metadata_section"},
		{"only in comment", "// .metadata_section { .metadata_domain 1 .metadata 1 { \"a\", .b32 1 } }\n", "no .metadata_section"},
		{"two sections", sec(`.metadata 1 { "a", .b32 1 }`) + sec(`.metadata 2 { "b", .b32 2 }`), "more than one"},
		{"no domain", ".metadata_section { .metadata 1 { \"a\", .b32 1 } }", `want ".metadata_domain"`},
		{"bad domain", ".metadata_section { .metadata_domain x .metadata 1 { \"a\", .b32 1 } }", "bad integer"},
		{"no elements", sec(""), "no .metadata elements"},
		{"no values", sec(`.metadata 1 { "a" }`), "no values"},
		{"no string", sec(`.metadata 1 { .b32 1 }`), "want string"},
		{"duplicate index", sec(`.metadata 1 { "a", .b32 1 }` + "\n" + `.metadata 1 { "b", .b32 2 }`), "duplicate element index 1"},
		{"duplicate label", sec(`.metadata 1 { "a", .metadata_label "x" }` + "\n" + `.metadata 2 { "b", .metadata_label "x" }`), `label "x" already defined by element 1`},
		{"forward index", sec(`.metadata 1 { "a", .metadata_index 2 }` + "\n" + `.metadata 2 { "b", .b32 2 }`), ".metadata_index 2 does not refer"},
		{"self index", sec(`.metadata 1 { "a", .metadata_index 1 }`), ".metadata_index 1 does not refer"},
		{"empty label", sec(`.metadata 1 { "a", .metadata_label "" }`), "empty .metadata_label"},
		{"unknown value", sec(`.metadata 1 { "a", .b8 1 }`), `unexpected value ".b8"`},
		{"missing comma", sec(`.metadata 1 { "a" .b32 1 }`), "want , or }"},
		{"index too large", sec(`.metadata 4294967296 { "a", .b32 1 }`), "bad integer"},
		{"b32 too small", sec(`.metadata 1 { "a", .b32 -2147483649 }`), "out of range"},
		{"unterminated string", sec(`.metadata 1 { "a, .b32 1 }`), "newline in string"},
		{"escape", sec(`.metadata 1 { "a\"b", .b32 1 }`), "escape in string"},
		{"unterminated comment", ".metadata_section { /* ", "unterminated comment"},
		{"unterminated section", ".metadata_section { .metadata_domain 1 .metadata 1 { \"a\", .b32 1 }", "want .metadata or }"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := iket.ParsePTXMetadataSection([]byte(tt.ptx))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("ParsePTXMetadataSection = %v, %v; want error containing %q", got, err, tt.want)
			}
		})
	}
	if _, err := iket.ParsePTXMetadataSection(nil); !errors.Is(err, iket.ErrNoPTXMetadataSection) {
		t.Errorf("ParsePTXMetadataSection(nil) err = %v, want ErrNoPTXMetadataSection", err)
	}
}

func TestParsePTXMetadataSectionIntegers(t *testing.T) {
	ptx := `.metadata_section { .metadata_domain 0x1
		.metadata 0x10 { "hex", .b32 -1 }
		.metadata 010 { "octal", .b32 0b101 }
		.metadata 9U { "suffix", .metadata_index 16, .metadata_index 8 } }`
	got, err := iket.ParsePTXMetadataSection([]byte(ptx))
	if err != nil {
		t.Fatal(err)
	}
	want := map[int]string{16: "hex", 8: "octal", 9: "suffix"}
	if !maps.Equal(got, want) {
		t.Errorf("ParsePTXMetadataSection = %v, want %v", got, want)
	}
}

// TestHWTraceMarkFallbackHostEmu checks that iket_hw_trace_mark_b32 and _b64
// record iket markers on targets without trace.mark, and that a table
// parsed from the module's .metadata_section names them.
func TestHWTraceMarkFallbackHostEmu(t *testing.T) {
	stages := map[int]string{3: "rmsnorm", 4095: "lm_head"}
	section, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, stages)
	if err != nil {
		t.Fatal(err)
	}
	names, err := iket.ParsePTXMetadataSection([]byte(section))
	if err != nil {
		t.Fatal(err)
	}
	info := iket.LaunchInfo{
		ContextID:  1,
		GridID:     1,
		KernelName: "iket_hw_mark_kernel",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      make(map[uint16]string),
	}
	for id, name := range names {
		info.Names[uint16(id)] = name
	}
	src := `#include "iket.cuh"
#if IKET_PTX95_TRACE_MARK
#error IKET_PTX95_TRACE_MARK set under CUDAHOSTEMU
#endif
__global__ void iket_hw_mark_kernel(unsigned char* prof) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int mask = 0xFFFFFF00u;
    if (((mask >> lane) & 1u) != 0u) {
        iket_hostemu_set_activemask(mask);
        iket_hw_trace_mark_b32(prof, 3, 100u + lane, iket_stage_3);
        iket_hw_trace_mark_b64(prof, 4095, 0x100000000ull + lane, iket_stage_4095);
        iket_hostemu_set_activemask(0u);
    }
}`
	cfg := iket.Config{Grid: info.Grid, Block: info.Block, MaxEventsPerWarp: 8}
	it, err := runIKETHostEmu(t, cfg, info, src, "eg_emu_launch(dim3(1), dim3(32), 0, iket_hw_mark_kernel, prof)")
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	ms := it.Launches[0].Markers
	if len(ms) != 2 {
		t.Fatalf("markers = %d, want 2", len(ms))
	}
	want := []struct {
		name string
		typ  iket.PayloadType
		val  int64
	}{
		{"rmsnorm", iket.PayloadUI32, 108},
		{"lm_head", iket.PayloadI64, 0x100000008},
	}
	for i, w := range want {
		m := ms[i]
		got, err := m.PayloadVal.Int()
		if name := it.StringTable[m.MarkerNameIdx]; name != w.name || m.PayloadType != w.typ || err != nil || got != w.val {
			t.Errorf("Markers[%d] = (%q, type=%d, %d, %v), want (%q, type=%d, %d)", i, name, m.PayloadType, got, err, w.name, w.typ, w.val)
		}
	}
}

func TestHWTraceMarkEventIDRangeHostEmu(t *testing.T) {
	src := `#include "iket.cuh"
__global__ void iket_hw_mark_bad_kernel(unsigned char* prof) {
    iket_hw_trace_mark_b32(prof, 4096, 1u, iket_stage_4096);
}`
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := iket.NewBuffer(iket.Config{Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 8})
	if err != nil {
		t.Fatal(err)
	}
	_, err = hostemu.Run(context.Background(), dir, hostemu.Program{
		Source:  src,
		Flags:   []string{"-I", dir},
		Launch:  "eg_emu_launch(dim3(1), dim3(32), 0, iket_hw_mark_bad_kernel, prof)",
		Buffers: []hostemu.Buffer{{Name: "prof", CType: "unsigned char", Data: buf}},
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err == nil || !strings.Contains(err.Error(), "trace.mark event-id outside [0, 4095]") {
		t.Fatalf("compile with event-id 4096: err = %v, want static_assert failure", err)
	}
}

// traceMarkModule returns a PTX 9.5 module for target with section and one
// kernel that marks stages 1, 2 and 3 when they appear in section, or a
// kernel without trace.mark when section is empty.
func traceMarkModule(target, section string) string {
	var marks string
	if section != "" {
		marks = `
	trace.mark.b32 1, %r1, iket_stage_1;
	trace.mark.b64 2, %rd1, iket_stage_2;
	trace.mark.cond.b32 3, %p1, %r1, iket_stage_3;`
	}
	return fmt.Sprintf(`.version 9.5
.target %s
.address_size 64

%s
.visible .entry iket_trace_mark(.param .u32 iket_trace_mark_param_0)
{
	.reg .pred %%p<2>;
	.reg .b32 %%r<2>;
	.reg .b64 %%rd<2>;

	ld.param.u32 %%r1, [iket_trace_mark_param_0];
	cvt.u64.u32 %%rd1, %%r1;
	setp.ne.u32 %%p1, %%r1, 0;%s
	ret;
}
`, target, section, marks)
}

// traceMarkSASSRE matches the instruction nvdisasm 13.5 prints for
// trace.mark: a UIADD3 into URZ whose immediate holds the kind in bits 13-15
// (b32 0x4000, cond.b32 0x6000, b64 0x8000) and the event-id in bits 0-11.
// The .nv.metadata.trace_mark section points at it.
var traceMarkSASSRE = regexp.MustCompile(`UIADD3 URZ, UPT, UPT, UR[0-9]+, 0x([0-9a-f]+), URZ`)

// traceMarkSASS returns the trace.mark immediates in sass, in order, and
// whether sass has a .nv.metadata.trace_mark section.
func traceMarkSASS(sass string) (imms []uint64, section bool) {
	for _, m := range traceMarkSASSRE.FindAllStringSubmatch(sass, -1) {
		v, err := strconv.ParseUint(m[1], 16, 32)
		if err != nil {
			panic(err) // the pattern admits only hex digits
		}
		imms = append(imms, v)
	}
	return imms, strings.Contains(sass, ".section\t.nv.metadata.trace_mark,")
}

func TestTraceMarkSASS(t *testing.T) {
	tests := []struct {
		file        string
		want        []uint64
		wantSection bool
	}{
		{"trace_mark_sm_107f.sass", []uint64{0x4001, 0x8002, 0x6003}, true},
		{"trace_mark_control_sm_107f.sass", nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			sass, err := os.ReadFile(filepath.Join("testdata", tt.file))
			if err != nil {
				t.Fatal(err)
			}
			got, section := traceMarkSASS(string(sass))
			if !slices.Equal(got, tt.want) || section != tt.wantSection {
				t.Errorf("traceMarkSASS = %#x, %v; want %#x, %v", got, section, tt.want, tt.wantSection)
			}
		})
	}
}

// TestAssemblePTX95TraceMark is a CPU-only CUDA 13.5 toolkit gate: it
// assembles a module carrying a FormatPTXMetadataSection section and
// trace.mark for sm_107f, requires one trace.mark instruction per mark in
// the SASS (see traceMarkSASSRE) and none in a control module without
// trace.mark, requires sm_121a to reject the module, and checks that
// iket.cuh lowers iket_hw_trace_mark_b32 and _b64 to trace.mark on sm_107f
// and to the iket ring on sm_121a. Sources, logs and
// disassembly stay in IKET_PTX95_ASSEMBLY_DIR.
func TestAssemblePTX95TraceMark(t *testing.T) {
	dir := os.Getenv("IKET_PTX95_ASSEMBLY_DIR")
	if dir == "" {
		t.Skip("set IKET_PTX95_ASSEMBLY_DIR for the CUDA 13.5 compiler gate")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	root := os.Getenv("IKET_CUDA_TOOLKIT")
	tool := func(name string) string {
		if root != "" {
			return filepath.Join(root, "bin", name)
		}
		p, err := sys.LookCUDATool(name, "")
		if err != nil {
			t.Fatalf("look up %s: %v", name, err)
		}
		return p
	}
	run := func(log string, name string, args ...string) ([]byte, error) {
		out, err := exec.Command(tool(name), args...).CombinedOutput()
		if werr := os.WriteFile(filepath.Join(dir, log), out, 0o644); werr != nil {
			t.Fatal(werr)
		}
		return out, err
	}
	version, err := run("ptxas-version.txt", "ptxas", "--version")
	if err != nil {
		t.Fatalf("ptxas --version: %v\n%s", err, version)
	}
	if !strings.Contains(string(version), "release 13.5") {
		t.Fatalf("requires CUDA 13.5 ptxas: %s", version)
	}
	// assemble writes stem.ptx, assembles it for arch and returns the SASS.
	assemble := func(t *testing.T, stem, arch, ptx string) (string, error) {
		t.Helper()
		path := filepath.Join(dir, stem)
		if err := os.WriteFile(path+".ptx", []byte(ptx), 0o644); err != nil {
			t.Fatal(err)
		}
		if out, err := run(stem+".ptxas.log", "ptxas", "-arch="+arch, path+".ptx", "-o", path+".cubin"); err != nil {
			return "", fmt.Errorf("ptxas %s: %v\n%s", arch, err, out)
		}
		out, err := run(stem+".sass", "nvdisasm", path+".cubin")
		if err != nil {
			t.Fatalf("nvdisasm %s: %v\n%s", stem, err, out)
		}
		return string(out), nil
	}

	stages := map[int]string{1: "rmsnorm", 2: "qkv_gemm", 3: "attention"}
	section, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, stages)
	if err != nil {
		t.Fatal(err)
	}
	module := traceMarkModule("sm_107f", section)

	t.Run("ptx/sm_107f", func(t *testing.T) {
		sass, err := assemble(t, "trace_mark_sm_107f", "sm_107f", module)
		if err != nil {
			t.Fatal(err)
		}
		// b32 1, b64 2, cond.b32 3.
		if imms, section := traceMarkSASS(sass); !slices.Equal(imms, []uint64{0x4001, 0x8002, 0x6003}) || !section {
			t.Errorf("trace.mark SASS = %#x, metadata section %v; want [0x4001 0x8002 0x6003], true", imms, section)
		}
		got, err := iket.ParsePTXMetadataSection([]byte(module))
		if err != nil {
			t.Fatal(err)
		}
		if !maps.Equal(got, stages) {
			t.Errorf("ParsePTXMetadataSection = %v, want %v", got, stages)
		}
	})
	t.Run("ptx/control", func(t *testing.T) {
		sass, err := assemble(t, "trace_mark_control_sm_107f", "sm_107f", traceMarkModule("sm_107f", ""))
		if err != nil {
			t.Fatal(err)
		}
		if imms, section := traceMarkSASS(sass); imms != nil || section {
			t.Errorf("control trace.mark SASS = %#x, metadata section %v; want none", imms, section)
		}
	})
	t.Run("ptx/sm_121a rejects", func(t *testing.T) {
		if _, err := assemble(t, "trace_mark_sm_121a", "sm_121a", traceMarkModule("sm_121a", section)); err == nil {
			t.Errorf("ptxas sm_121a accepted trace.mark; the iket.cuh fallback guard may be unnecessary")
		}
	})

	// iket.cuh through nvcc: the hardware path on sm_107f, the fallback on sm_121a.
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		t.Fatal(err)
	}
	cu := `#include "iket.cuh"
extern "C" __global__ void iket_hw_mark(unsigned char* prof, unsigned int v) {
    iket_hw_trace_mark_b32(prof, 1, v, iket_stage_1);
    iket_hw_trace_mark_b64(prof, 2, (unsigned long long)v << 1, iket_stage_2);
}
`
	cuPath := filepath.Join(dir, "iket_hw_mark.cu")
	if err := os.WriteFile(cuPath, []byte(cu), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		arch      string
		wantTrace bool
		wantImms  []uint64 // b32 1, b64 2
	}{
		{"sm_107f", true, []uint64{0x4001, 0x8002}},
		{"sm_121a", false, nil},
	} {
		t.Run("cuh/"+tc.arch, func(t *testing.T) {
			stem := "iket_hw_mark_" + tc.arch
			ptxPath := filepath.Join(dir, stem+".nvcc.ptx")
			// nvcc -ptx runs ptxas as a semantics check, which rejects the
			// trace.mark labels until the section is spliced in.
			if out, err := run(stem+".nvcc.log", "nvcc", "-arch="+tc.arch, "-ptx", "-skip-ptx-semantics-check", "-I", dir, cuPath, "-o", ptxPath); err != nil {
				t.Fatalf("nvcc: %v\n%s", err, out)
			}
			ptx, err := os.ReadFile(ptxPath)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := iket.ParsePTXMetadataSection(ptx); !errors.Is(err, iket.ErrNoPTXMetadataSection) {
				t.Errorf("nvcc ptx: ParsePTXMetadataSection err = %v, want ErrNoPTXMetadataSection", err)
			}
			if tc.wantTrace {
				// The trace.mark labels need the section; nvcc cannot emit
				// it. Stage 3 is not marked and must be left out.
				if ptx, err = iket.InsertPTXMetadataSection(ptx, stages); err != nil {
					t.Fatal(err)
				}
				want := map[int]string{1: stages[1], 2: stages[2]}
				names, err := iket.ParsePTXMetadataSection(ptx)
				if err != nil || !maps.Equal(names, want) {
					t.Errorf("ParsePTXMetadataSection(spliced ptx) = %v, %v; want %v", names, err, want)
				}
			}
			sass, err := assemble(t, stem, tc.arch, string(ptx))
			if err != nil {
				t.Fatal(err)
			}
			if imms, section := traceMarkSASS(sass); !slices.Equal(imms, tc.wantImms) || section != tc.wantTrace {
				t.Errorf("trace.mark SASS = %#x, metadata section %v; want %#x, %v", imms, section, tc.wantImms, tc.wantTrace)
			}
		})
	}
}
