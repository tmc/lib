package cudahotswap_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudahotswap"
)

func ExampleDeriveContract() {
	ptx := `.version 8.0
.target sm_89
.address_size 64
.visible .entry copy4(.param .u64 copy4_param_0, .param .u64 copy4_param_1)
{
	.reg .f32 %f<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd1, [copy4_param_0];
	ld.param.u64 %rd2, [copy4_param_1];
	cvta.to.global.u64 %rd3, %rd1;
	cvta.to.global.u64 %rd4, %rd2;
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd3];
	st.global.v4.f32 [%rd4], {%f1, %f2, %f3, %f4};
	ret;
}`
	c, err := cudahotswap.DeriveContract(ptx, "copy4")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%+v\n", c.Alignment)

	// An allocation base is aligned; a sub-slice one float in is not.
	base := driver.DevicePtr(0x7f0000000000)
	fmt.Println(cudahotswap.CheckContract(c, []any{base, base + 256}))
	fmt.Println(cudahotswap.CheckContract(c, []any{base + 4, base + 256}))
	// Output:
	// [{Param:0 Bytes:16 Derived:true} {Param:1 Bytes:16 Derived:true}]
	// <nil>
	// cudahotswap: copy4: parameter 0 address 0x7f0000000004 is not 16-byte aligned (derived alignment clause)
}

func ExampleCheckIdentity() {
	built := cudahotswap.Contract{Kernel: "decode_gemm", Identity: cudahotswap.ConfigIdentity{Model: "llama-3.1-8b", DType: "bf16", Bucket: "8"}}
	graph := cudahotswap.ConfigIdentity{Model: "llama-3.1-8b", DType: "bf16", Bucket: "4"}
	fmt.Println(cudahotswap.CheckIdentity(built, graph))
	fmt.Println(cudahotswap.CheckIdentity(built, cudahotswap.ConfigIdentity{}))
	// Output:
	// cudahotswap: decode_gemm: generated for {Model:llama-3.1-8b DType:bf16 Bucket:8}, binding captured for {Model:llama-3.1-8b DType:bf16 Bucket:4}
	// <nil>
}
