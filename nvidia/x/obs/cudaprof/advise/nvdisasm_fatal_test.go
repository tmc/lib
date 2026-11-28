package advise

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// synthesizeTestCubinWithSymbols builds a minimal 64-bit little-endian EM_CUDA
// ELF containing .text.<name> sections and matching STT_FUNC symbols in .symtab
// so sass.OpenCubin(cubin).FunctionIndex(name) and sass.ReadKernelInfoBytes work.
func synthesizeTestCubinWithSymbols(names []string) []byte {
	var shstrtab bytes.Buffer
	shstrtab.WriteByte(0)
	addShStr := func(s string) uint32 {
		off := uint32(shstrtab.Len())
		shstrtab.WriteString(s)
		shstrtab.WriteByte(0)
		return off
	}

	var strtab bytes.Buffer
	strtab.WriteByte(0)
	addStr := func(s string) uint32 {
		off := uint32(strtab.Len())
		strtab.WriteString(s)
		strtab.WriteByte(0)
		return off
	}

	type secSpec struct {
		nameOff uint32
		typ     elf.SectionType
		flags   elf.SectionFlag
		link    uint32
		info    uint32
		align   uint64
		entsize uint64
		data    []byte
	}

	// Section indices:
	// 0: NULL
	// 1..N: .text.<name>
	// N+1: .strtab
	// N+2: .symtab
	// N+3: .shstrtab
	strtabIdx := uint32(len(names) + 1)
	shstrtabIdx := uint32(len(names) + 3)

	var specs []secSpec
	var symtab bytes.Buffer
	// Symbol 0: STN_UNDEF
	_ = binary.Write(&symtab, binary.LittleEndian, elf.Sym64{})
	for i, name := range names {
		secIdx := uint16(i + 1)
		specs = append(specs, secSpec{
			nameOff: addShStr(".text." + name),
			typ:     elf.SHT_PROGBITS,
			flags:   elf.SHF_ALLOC | elf.SHF_EXECINSTR,
			align:   128,
			data:    make([]byte, 32),
		})
		_ = binary.Write(&symtab, binary.LittleEndian, elf.Sym64{
			Name:  addStr(name),
			Info:  elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC),
			Shndx: secIdx,
			Size:  32,
		})
	}
	specs = append(specs, secSpec{
		nameOff: addShStr(".strtab"),
		typ:     elf.SHT_STRTAB,
		align:   1,
		data:    strtab.Bytes(),
	})
	specs = append(specs, secSpec{
		nameOff: addShStr(".symtab"),
		typ:     elf.SHT_SYMTAB,
		link:    strtabIdx,
		info:    1, // first global symbol index
		align:   8,
		entsize: 24,
		data:    symtab.Bytes(),
	})
	specs = append(specs, secSpec{
		nameOff: addShStr(".shstrtab"),
		typ:     elf.SHT_STRTAB,
		align:   1,
		data:    shstrtab.Bytes(),
	})

	const ehdrSize = 64
	const shdrSize = 64
	var body bytes.Buffer
	offsets := make([]uint64, len(specs))
	for i, s := range specs {
		for (ehdrSize+body.Len())%8 != 0 {
			body.WriteByte(0)
		}
		offsets[i] = uint64(ehdrSize + body.Len())
		body.Write(s.data)
	}
	for (ehdrSize+body.Len())%8 != 0 {
		body.WriteByte(0)
	}
	shoff := uint64(ehdrSize + body.Len())

	var out bytes.Buffer
	ehdr := elf.Header64{
		Ident:     [elf.EI_NIDENT]byte{0x7f, 'E', 'L', 'F', byte(elf.ELFCLASS64), byte(elf.ELFDATA2LSB), byte(elf.EV_CURRENT)},
		Type:      uint16(elf.ET_EXEC),
		Machine:   uint16(elf.EM_CUDA),
		Version:   uint32(elf.EV_CURRENT),
		Shoff:     shoff,
		Ehsize:    ehdrSize,
		Shentsize: shdrSize,
		Shnum:     uint16(len(specs) + 1),
		Shstrndx:  uint16(shstrtabIdx),
	}
	_ = binary.Write(&out, binary.LittleEndian, ehdr)
	out.Write(body.Bytes())
	// Section 0: NULL
	_ = binary.Write(&out, binary.LittleEndian, elf.Section64{})
	for i, s := range specs {
		_ = binary.Write(&out, binary.LittleEndian, elf.Section64{
			Name:      s.nameOff,
			Type:      uint32(s.typ),
			Flags:     uint64(s.flags),
			Off:       offsets[i],
			Size:      uint64(len(s.data)),
			Link:      s.link,
			Info:      s.info,
			Addralign: s.align,
			Entsize:   s.entsize,
		})
	}
	return out.Bytes()
}

// TestAnalyze_NvdisasmInvalidRegisterCount255 verifies that when nvdisasm exits
// non-zero with "nvdisasm fatal   : Invalid register count : 255" on one kernel
// (and therefore also on a whole-cubin disassembly), Analyze still succeeds,
// disassembles and reports findings for the other kernel, and records the
// failure as a non-fatal diagnostic in PressureUnread.
func TestAnalyze_NvdisasmInvalidRegisterCount255(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX subprocess fixture")
	}

	// Build a two-kernel CUBIN with .text.moe_255reg and .text.good_kernel.
	cubin := synthesizeTestCubinWithSymbols([]string{"moe_255reg", "good_kernel"})

	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.Mkdir(bin, 0o700); err != nil {
		t.Fatal(err)
	}

	// Fake nvdisasm:
	// - Whole-cubin call (no -fun): fails with "Invalid register count : 255"
	//   because moe_255reg is in the cubin.
	// - Per-function call (-fun <idx>): find which symbol index was requested;
	//   fail for moe_255reg's index, succeed for good_kernel's index.
	// In synthesizeTestELFForAdvise, sections are sorted alphabetically:
	// .text.good_kernel comes first, .text.moe_255reg comes second.
	// Let's check the actual ELF symbol indices dynamically via sass.OpenCubin.
	script := `#!/bin/sh
fun=""
prev=""
for arg do
	case "$arg" in
	--cuda-function-index=*)
		fun="${arg#--cuda-function-index=}"
		;;
	esac
	if [ "$prev" = "--cuda-function-index" ] || [ "$prev" = "-fun" ]; then
		fun="$arg"
	fi
	prev="$arg"
done
if [ -z "$fun" ]; then
	printf 'nvdisasm fatal   : Invalid register count : 255\n' >&2
	exit 1
fi
if [ "$fun" = "$BAD_FUN_IDX" ]; then
	printf 'nvdisasm fatal   : Invalid register count : 255\n' >&2
	exit 1
fi
for arg do
	if [ "$arg" = "--print-life-ranges" ]; then
		printf '//--------------------- .text.good_kernel --------------------------\n'
		printf '/*0000*/ STL [R1], R2 ;  // | 4 | 0 | 0 | 0 |\n'
		printf '/*0010*/ EXIT ;          // | 4 | 0 | 0 | 0 |\n'
		exit 0
	fi
done
printf '.section .text.good_kernel,"ax",@progbits\ngood_kernel:\n/*0000*/ STL [R1], R2 ;\n/*0010*/ EXIT ;\n'
`
	if err := os.WriteFile(filepath.Join(bin, "nvdisasm"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	// Determine the ELF symbol index of moe_255reg.
	im, err := sass.OpenCubin(cubin)
	if err != nil {
		t.Fatalf("open test cubin: %v", err)
	}
	badIdx, err := im.FunctionIndex("moe_255reg")
	if err != nil {
		t.Fatalf("FunctionIndex(moe_255reg): %v", err)
	}

	t.Setenv("CUDA_HOME", dir)
	t.Setenv("CUDA_PATH", "")
	t.Setenv("CUDA_ROOT", "")
	t.Setenv("PATH", bin)
	t.Setenv("BAD_FUN_IDX", strconv.Itoa(badIdx))

	t.Run("compile_only_falls_back_per_kernel", func(t *testing.T) {
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
			Files:    map[string][]byte{"kernels.cubin": cubin},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze returned error on nvdisasm fatal: %v", err)
		}
		var sawGoodSpill bool
		for _, it := range rep.Items {
			if it.Rule == "spill" && it.Location.Kernel == "good_kernel" {
				sawGoodSpill = true
			}
		}
		if !sawGoodSpill {
			t.Errorf("expected spill finding for good_kernel despite moe_255reg nvdisasm fatal; items=%+v pressureUnread=%q", rep.Items, rep.PressureUnread)
		}
		var sawDiag bool
		for _, u := range rep.PressureUnread {
			if strings.Contains(u, "moe_255reg") && strings.Contains(u, "Invalid register count : 255") {
				sawDiag = true
			}
		}
		if !sawDiag {
			t.Errorf("PressureUnread = %q, want diagnostic mentioning moe_255reg and Invalid register count : 255", rep.PressureUnread)
		}
		if !strings.Contains(rep.Markdown(), "Invalid register count : 255") {
			t.Errorf("Markdown report missing non-fatal nvdisasm diagnostic:\n%s", rep.Markdown())
		}
	})

	t.Run("timed_profile_skips_failing_kernel", func(t *testing.T) {
		cap := &obsprofcore.Capture{
			Metadata: []byte(`{"architecture":"sm_103a"}`),
			Code:     obsprofcore.CodeFiles{CUBIN: "kernels.cubin"},
			Files:    map[string][]byte{"kernels.cubin": cubin},
			Profile: &profile.Profile{
				SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
				Sample: []*profile.Sample{
					{Value: []int64{10_000_000}, Label: map[string][]string{"kernel": {"moe_255reg"}}},
					{Value: []int64{20_000_000}, Label: map[string][]string{"kernel": {"good_kernel"}}},
				},
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze returned error on nvdisasm fatal: %v", err)
		}
		var sawGoodSpill bool
		for _, it := range rep.Items {
			if it.Rule == "spill" && it.Location.Kernel == "good_kernel" {
				sawGoodSpill = true
			}
		}
		if !sawGoodSpill {
			t.Errorf("expected spill finding for good_kernel; items=%+v", rep.Items)
		}
		var sawDiag bool
		for _, u := range rep.PressureUnread {
			if strings.Contains(u, "moe_255reg") && strings.Contains(u, "Invalid register count : 255") {
				sawDiag = true
			}
		}
		if !sawDiag {
			t.Errorf("PressureUnread = %q, want diagnostic mentioning moe_255reg and Invalid register count : 255", rep.PressureUnread)
		}
	})
}
