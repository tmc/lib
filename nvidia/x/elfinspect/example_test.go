package elfinspect

import (
	"bytes"
	"encoding/hex"
	"fmt"
)

func ExampleRead() {
	image, err := Read(bytes.NewReader(fixture()))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(image.TableState, len(image.Tables), len(image.Segments))
	symbol := image.Tables[0].Symbols[0]
	fmt.Printf("%s binding=%d section=%d\n", symbol.Name, symbol.Binding, symbol.Section.Index)
	// Output:
	// present 2 1
	// cache binding=10 section=1
}

func ExampleKernels() {
	sec, _ := hex.DecodeString(tileirasNVInfo[1].hex)
	cubin := testCubin(129, // CUDA 12.9 legacy header; debug/elf alone rejects it
		testSection{".text.mm_decode_2048_unrolled", make([]byte, 64)},
		testSection{".nv.info.mm_decode_2048_unrolled", sec})
	f, err := OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		fmt.Println(err)
		return
	}
	kernels, err := Kernels(f)
	if err != nil {
		fmt.Println(err)
		return
	}
	k := kernels[0]
	fmt.Println(k.Name, k.ReqNTID, k.MaxReg, k.ParamBytes, len(k.Params))
	// Output:
	// mm_decode_2048_unrolled [128 1 1] 255 24 3
}
