package otlp_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

func Example_spanschema() {
	for _, key := range []string{"kernel.role", "serve.decode_rows", "op_gemm_ms", "iket.bogus"} {
		fmt.Println(key, otlp.Valid(key))
	}
	// Output:
	// kernel.role true
	// serve.decode_rows true
	// op_gemm_ms true
	// iket.bogus false
}

func ExampleServeKeys() {
	fmt.Println(otlp.ServeKeys()[0])
	// Output: serve.context_tokens
}

func ExampleIsFloat() {
	fmt.Println(otlp.IsFloat("serve.request.ttft_ms"), otlp.IsFloat("serve.decode_rows"))
	// Output: true false
}
