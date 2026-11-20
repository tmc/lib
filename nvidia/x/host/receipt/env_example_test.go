package receipt_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func ExampleNormalizeEnv() {
	id := receipt.Identity{Home: "/home/ada", User: "ada", Host: "gpu7.lab.example"}
	for _, v := range []string{"/home/ada/cuda-13.5", "http://ada:pw@10.0.0.2:8080/v1", "lock-gpu7"} {
		n, err := receipt.NormalizeEnv(v, id)
		fmt.Println(n, err)
	}
	// Output:
	// ~/cuda-13.5 <nil>
	// http://<host>/v1 <nil>
	// lock-<host> <nil>
}

func ExampleObserveEnv() {
	id := receipt.Identity{Home: "/home/ada", User: "ada", Host: "gpu7.lab.example"}
	environ := map[string]string{
		"CUDA_VISIBLE_DEVICES": "0",
		"CUDA_HOME":            "/home/ada/cuda-13.5",
		"PATH":                 "/usr/bin",
	}
	o, err := receipt.ObserveEnv(environ, []string{"CUDA_"}, nil, id)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(o.Values)
	fmt.Println(len(o.Hashed["CUDA_HOME"]))
	// Output:
	// map[CUDA_VISIBLE_DEVICES:0]
	// 71
}

func ExampleResidualCheck() {
	id := receipt.Identity{User: "ada", Host: "gpu7.lab.example"}
	fmt.Println(receipt.ResidualCheck(map[string]string{"note": "built on a GB10"}, id))
	fmt.Println(receipt.ResidualCheck(map[string]string{"note": "built on gpu7"}, id))
	// Output:
	// <nil>
	// $.note: residual hostname remains
}
