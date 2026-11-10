package spanschema_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

func Example() {
	for _, key := range []string{"kernel.role", "serve.decode_rows", "op_gemm_ms", "iket.bogus"} {
		fmt.Println(key, spanschema.Valid(key))
	}
	// Output:
	// kernel.role true
	// serve.decode_rows true
	// op_gemm_ms true
	// iket.bogus false
}

func ExampleServeKeys() {
	fmt.Println(spanschema.ServeKeys()[0])
	// Output: serve.context_tokens
}

func ExampleIsFloat() {
	fmt.Println(spanschema.IsFloat("serve.request.ttft_ms"), spanschema.IsFloat("serve.decode_rows"))
	// Output: true false
}
