package redact_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/redact"
)

func Example() {
	r := redact.New([]byte("example key 0123"), []string{"gpu-node-17"}, nil)
	out := r.Replace([]byte(`{"span":"step","peer":"10.1.2.3","note":"ran on gpu-node-17"}`))
	fmt.Printf("%s\n", out)
	fmt.Println(r.Scan(out))
	// Output:
	// {"span":"step","peer":"[ipv4-b1ef73dc]","note":"ran on [site-963ee284]"}
	// map[]
}

func ExampleRedactor_Scan() {
	r := redact.New(nil, nil, []string{"ProjectRedwood"})
	fmt.Println(r.Scan([]byte("codename projectredwood\n-----BEGIN OPENSSH PRIVATE KEY-----")))
	// Output: map[deny:1 secret:1]
}
