package cubin_test

import (
	"bytes"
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
	sym := f.Symbols[f.Symbol("capped")]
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
