package bisect_test

import (
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/host/bisect"
)

func Example() {
	m, err := bisect.New("vy")
	if err != nil {
		panic(err)
	}
	allow := bisect.Gate(
		m,
		os.Stdout,
		func() string { return "nn.layer layer=17 op=attn variant=fast_fp8" },
		"nn.layer", 17, "attn", "fast_fp8",
	)
	fmt.Println("allow:", allow)
	// Output:
	// [bisect-match 0x81b052ddeba03687] nn.layer layer=17 op=attn variant=fast_fp8
	// allow: true
}
