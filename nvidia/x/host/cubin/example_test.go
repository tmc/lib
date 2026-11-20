package cubin_test

import (
	"bytes"
	"debug/elf"
	"encoding/hex"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/cubin"
)

// readCubin reads a hex-encoded cubin from the elf package's testdata.
func readCubin(name string) []byte {
	raw, err := os.ReadFile("../elf/testdata/cuobjdump/" + name)
	if err != nil {
		log.Fatal(err)
	}
	data, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		log.Fatal(err)
	}
	return data
}

func Example() {
	data := readCubin("kernels_sm121a.cubin.hex")
	f, err := cubin.Parse(data)
	if err != nil {
		log.Fatal(err)
	}
	for _, s := range f.Sections {
		if name, ok := strings.CutPrefix(s.Name, ".text."); ok {
			fmt.Printf("%s: %d bytes of code\n", name, len(s.Data))
		}
	}
	out, err := f.Bytes()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("unchanged:", bytes.Equal(out, data))
	// Output:
	// bigparam: 640 bytes of code
	// capped: 384 bytes of code
	// shared_k: 512 bytes of code
	// bounded: 512 bytes of code
	// unchanged: true
}

func ExampleParse() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	sym := f.Symbol("capped")
	fmt.Println(sym.Type(), sym.Bind(), f.Sections[sym.Shndx].Name, sym.Size)
	for _, r := range f.Section(".nv.info.capped").Attrs {
		if r.Attr == 0x1b { // EIATTR_MAXREG_COUNT
			fmt.Println("register ceiling", r.Value[0])
		}
	}
	// Output:
	// STT_FUNC STB_GLOBAL .text.capped 384
	// register ceiling 40
}

// This example gives one kernel the code of another, as an editor
// replacing a kernel's SASS would.
func ExampleFile_ReplaceText() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	f.StripCapmerc() // the kernels' capmerc copies would go stale
	t, err := f.Text("bounded")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("bounded: %d bytes, EXIT at % x\n", len(t.Code), t.CodeAttrs[cubin.AttrExitOffsets])
	if err := f.ReplaceText("capped", t); err != nil {
		log.Fatal(err)
	}
	sym := f.Symbol("capped")
	fmt.Printf("capped: %d bytes, symbol size %d\n", len(f.Sections[sym.Shndx].Data), sym.Size)
	// Output:
	// bounded: 512 bytes, EXIT at 70 00 00 00 00 01 00 00
	// capped: 512 bytes, symbol size 512
}

func ExampleFile_SetKernelAttr() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	// Require 64x2x1 threads per block and cap registers at 32.
	if err := f.SetKernelAttr("capped", cubin.SVal(cubin.AttrReqNTID, 64, 2, 1)); err != nil {
		log.Fatal(err)
	}
	if err := f.SetKernelAttr("capped", cubin.HVal(cubin.AttrMaxRegCount, 32)); err != nil {
		log.Fatal(err)
	}
	printKernel(f, "capped")
	// Output:
	// capped: reqntid [64 2 1], maxreg 32, registers 10
}

func ExampleFile_SetModuleAttr() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	if err := f.SetModuleAttr("capped", cubin.AttrRegCount, 24); err != nil {
		log.Fatal(err)
	}
	printKernel(f, "capped")
	// Output:
	// capped: reqntid [0 0 0], maxreg 40, registers 24
}

func printKernel(f *cubin.File, name string) {
	ks, err := f.Kernels()
	if err != nil {
		log.Fatal(err)
	}
	for _, k := range ks {
		if k.Name == name {
			fmt.Printf("%s: reqntid %v, maxreg %d, registers %d\n", k.Name, k.ReqNTID, k.MaxReg, k.Registers)
		}
	}
}

// This example adds an initialized device global, as a tool injecting a
// configuration block into a kernel module would.
func ExampleFile_AddSection() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	i := f.AddSection(&cubin.Section{
		Name:  ".nv.global.init",
		Type:  elf.SHT_PROGBITS,
		Flags: elf.SHF_ALLOC | elf.SHF_WRITE,
		Align: 8,
		Data:  make([]byte, 16),
	})
	if _, err := f.AddSymbol(cubin.Symbol{
		Name:  "config",
		Info:  elf.ST_INFO(elf.STB_GLOBAL, elf.STT_OBJECT),
		Shndx: elf.SectionIndex(i),
		Size:  16,
	}); err != nil {
		log.Fatal(err)
	}
	// The driver allocates the global only if a segment maps it.
	if _, err := f.AddSegment(elf.PT_LOAD, elf.PF_R|elf.PF_W, i); err != nil {
		log.Fatal(err)
	}
	b, err := f.Bytes()
	if err != nil {
		log.Fatal(err)
	}
	g, err := cubin.Parse(b)
	if err != nil {
		log.Fatal(err)
	}
	sym := g.Symbol("config")
	fmt.Println(g.Sections[sym.Shndx].Name, sym.Size, len(g.Progs))
	// Output:
	// .nv.global.init 16 6
}

func ExampleFile_RenameKernel() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	if err := f.RenameKernel("capped", "capped_v2"); err != nil {
		log.Fatal(err)
	}
	fmt.Println(f.Section(".text.capped_v2") != nil, f.Section(".nv.info.capped_v2") != nil, f.Symbol("capped") != nil)
	// Output:
	// true true false
}

func ExampleFile_RemoveSymbol() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(f.RemoveSymbol("capped"))
	if _, err := f.AddSymbol(cubin.Symbol{Name: "scratch", Info: elf.ST_INFO(elf.STB_GLOBAL, elf.STT_NOTYPE), Shndx: elf.SHN_ABS}); err != nil {
		log.Fatal(err)
	}
	fmt.Println(f.RemoveSymbol("scratch"), f.Symbol("scratch") != nil)
	// Output:
	// cubin: symbol capped is referenced
	// <nil> false
}

func ExampleFile_StripCapmerc() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(f.StripCapmerc("capped", "bounded"))
	// Output:
	// [.nv.capmerc.text.capped .nv.capmerc.text.bounded]
}

// This example links two objects that nvcc -rdc built: a.cu's kernel k
// calls helper and counts into hits, which b.cu defines.
func ExampleLink() {
	var objs []*cubin.File
	for _, name := range []string{"a", "b"} {
		raw, err := os.ReadFile("testdata/link/" + name + ".cubin.hex")
		if err != nil {
			log.Fatal(err)
		}
		data, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
		if err != nil {
			log.Fatal(err)
		}
		f, err := cubin.Parse(data)
		if err != nil {
			log.Fatal(err)
		}
		objs = append(objs, f)
	}
	f, err := cubin.Link(objs...)
	if err != nil {
		log.Fatal(err)
	}
	for _, name := range []string{"k", "_Z6helperf", "hits", "bias", "scale"} {
		s := f.Symbol(name)
		fmt.Println(name, f.Sections[s.Shndx].Name, s.Value)
	}
	// Output:
	// k .text.k 0
	// _Z6helperf .text._Z6helperf 0
	// hits .nv.global 0
	// bias .nv.constant3 0
	// scale .nv.constant3 4
}

func ExampleFile_Symbol() {
	f, err := cubin.Parse(readCubin("kernels_sm121a.cubin.hex"))
	if err != nil {
		log.Fatal(err)
	}
	if s := f.Symbol("capped"); s != nil {
		fmt.Println(s.Type(), f.Symbols[f.SymbolIndex("capped")].Name)
	}
	fmt.Println(f.Symbol("missing") == nil, f.SymbolIndex("missing"))
	// Output:
	// STT_FUNC capped
	// true -1
}
