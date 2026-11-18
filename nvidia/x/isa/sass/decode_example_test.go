//go:build !release

package sass_test

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleDecode() {
	var word [16]byte
	binary.LittleEndian.PutUint64(word[0:8], 0x0000df00ff017b82)
	binary.LittleEndian.PutUint64(word[8:16], 0x000fe40000000800)

	inst, err := sass.Decode("sm_121a", word)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s %s (stall=%d)\n", inst.Opcode, inst.Instruction(0, sass.Encoding{}).Operands, inst.Control.Stall)
	// Output:
	// LDC R1, c[0x0][0x37c] (stall=2)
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
	if err != nil {
		panic(err)
	}
	fn := dis.Function("fill")
	fmt.Printf("target=%s kernel=%s first=%s\n", dis.Target, fn.Name, fn.Instructions[0].Opcode)
	// Output:
	// target=sm_90 kernel=fill first=LDC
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
