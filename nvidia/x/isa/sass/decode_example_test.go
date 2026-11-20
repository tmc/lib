package sass_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleDecode() {
	const listing = "\t.target sm_121a\n\t.section .text.k,\"ax\",@progbits\nk:\n" +
		"\t/*0000*/ LDC R1, c[0x0][0x37c] ; /* 0x0000df00ff017b82 */\n" +
		"\t                                 /* 0x000fe40000000800 */\n"
	dis, err := sass.ParseString(listing)
	if err != nil {
		panic(err)
	}
	in := dis.Functions[0].Instructions[0]

	inst, err := sass.Decode("sm_121a", in.Encoding.Bytes())
	switch {
	case err == nil:
		fmt.Printf("%s %s\n", inst.Opcode, inst.Instruction(0, in.Encoding).Operands)
	case errors.Is(err, sass.ErrNoISATables):
		// Without locally generated ISA tables, fall back to the parsed listing.
		fmt.Printf("%s %s\n", in.Opcode, in.Operands)
	default:
		panic(err)
	}
	// Output:
	// LDC R1, c[0x0][0x37c]
}

func ExampleDecodeCUBIN() {
	raw, err := os.ReadFile("testdata/effects-sm90.cubin.hex")
	if err != nil {
		panic(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		panic(err)
	}
	dis, err := sass.DecodeCUBIN(cubin)
	if errors.Is(err, sass.ErrNoISATables) {
		sidecar, sErr := os.ReadFile("testdata/effects-sm90.sass")
		if sErr != nil {
			panic(sErr)
		}
		dis, err = sass.Parse(bytes.NewReader(sidecar))
	}
	if err != nil {
		panic(err)
	}
	fn := dis.Function("fill")
	fmt.Printf("target=%s kernel=%s first=%s\n", dis.Target, fn.Name, fn.Instructions[0].Opcode)
	// Output:
	// target=sm_90 kernel=fill first=LDC
}

func ExampleErrNoISATables() {
	fmt.Println(errors.Is(sass.ErrNoISATables, cuda.ErrUnsupported))
	// Output:
	// true
}

func ExampleSM121aLatencies() {
	lat := sass.SM121aLatencies()
	fmt.Printf("FFMA=%d MUFU=%d\n", lat.Result["FFMA"], lat.Result["MUFU"])
	// Output:
	// FFMA=4 MUFU=18
}

func ExampleMeasuredLatencies() {
	lat, err := sass.MeasuredLatencies("sm_121a")
	if err != nil {
		panic(err)
	}
	_, err90 := sass.MeasuredLatencies("sm_90a")
	fmt.Printf("LDG=%d sm_90a_pending=%v\n", lat.Result["LDG"], errors.Is(err90, cuda.ErrHardwarePending))
	// Output:
	// LDG=37 sm_90a_pending=true
}

func ExampleDecodeCUBINFunction() {
	raw, err := os.ReadFile("testdata/effects-sm90.cubin.hex")
	if err != nil {
		panic(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		panic(err)
	}
	// Only fill is decoded, however many kernels the cubin holds.
	// Without native tables, NvdisasmSource.DisassembleFunction lists the
	// one kernel through nvdisasm; this example reads a listing instead.
	dis, err := sass.DecodeCUBINFunction(cubin, "fill")
	if errors.Is(err, sass.ErrNoISATables) {
		sidecar, sErr := os.ReadFile("testdata/effects-sm90.sass")
		if sErr != nil {
			panic(sErr)
		}
		dis, err = sass.Parse(bytes.NewReader(sidecar))
	}
	if err != nil {
		panic(err)
	}
	fn := dis.Function("fill")
	fmt.Printf("kernel=%s first=%s\n", fn.Name, fn.Instructions[0].Opcode)
	// Output:
	// kernel=fill first=LDC
}
