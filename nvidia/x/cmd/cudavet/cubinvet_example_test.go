package main

import (
	"bytes"
	"encoding/json"
	"fmt"
)

func Example_cubinVet() {
	var stdout, stderr bytes.Buffer
	code := runCubinVet([]string{"-json", "-offsets", "4,0,0", "../testdata/thirdparty/triton_add_vec4.cubin.hex"}, &stdout, &stderr)
	var rep CubinVetReport
	_ = json.Unmarshal(stdout.Bytes(), &rep)
	fmt.Println("exit:", code, "ok:", rep.OK)
	fmt.Println(rep.Kernels[0].Diagnostics[0])
	// Output:
	// exit: 1 ok: false
	// param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120 in triton_add_vec4.cubin.hex
}
