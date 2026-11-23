package nvdisasmoracle_test

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func ExampleWrapCUBIN() {
	nop := nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000)
	exit := nvdisasmoracle.EncodeWord(0x000000000000794d, 0x000fea0003800000)
	var code []byte
	code = append(code, nop[:]...)
	code = append(code, exit[:]...)

	cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "probe", code)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		fmt.Println("elf error:", err)
		return
	}
	defer ef.Close()
	sec := ef.Section(".text.probe")
	eflags := binary.LittleEndian.Uint32(cubin[48:52])
	fmt.Printf("machine=%v flags=%#x text=%d\n", ef.Machine, eflags, sec.Size)
	// Output:
	// machine=EM_CUDA flags=0x7908 text=32
}

func ExampleEncodeWord() {
	w := nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000)
	fmt.Printf("%x %x\n", w[:2], w[13:15])
	// Output:
	// 1879 c00f
}

func ExampleWordResult_Normalized() {
	r := nvdisasmoracle.WordResult{
		OK:        true,
		Predicate: "PR",
		Opcode:    "P2R",
		Operands:  "@P0,R11,R0,RZ",
	}
	pred, op, args := r.Normalized()
	fmt.Printf("%s | %s | %s\n", pred, op, args)
	fmt.Println(r.String())
	// Output:
	// @P0 | P2R | PR,R11,R0,RZ
	// @P0 P2R PR,R11,R0,RZ
}

func ExampleFromEnv() {
	os.Unsetenv(nvdisasmoracle.EnvCommand)
	_, ok := nvdisasmoracle.FromEnv()
	fmt.Println("configured:", ok)
	// Output:
	// configured: false
}
