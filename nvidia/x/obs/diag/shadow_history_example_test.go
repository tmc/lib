package diag_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"strings"
)

func ExampleWriteHistory() {
	var data bytes.Buffer
	if err := diag.WriteHistory(&data, nil); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(data.String())
	// Output: {"version":1,"snapshots":null}
}

func ExampleReadHistory() {
	history, err := diag.ReadHistory(strings.NewReader(`{"version":1,"snapshots":[]}`))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(history))
	// Output: 0
}
