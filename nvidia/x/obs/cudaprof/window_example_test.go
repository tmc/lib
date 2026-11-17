package cudaprof_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"strings"
)

func Example_window() {
	set, err := cudaprof.ParseWindow(strings.NewReader("warmup 100 200\ndecode 200 500\n"))
	if err != nil {
		fmt.Println(err)
		return
	}
	sel, err := set.Select("decode")
	if err != nil {
		fmt.Println(err)
		return
	}
	acts := []timeline.Activity{
		{Name: "compile", Start: 120, End: 180},
		{Name: "attention", Start: 210, End: 300},
		{Name: "sample", Start: 480, End: 520},
	}
	inside, straddlers, outside, err := sel.Activities(acts)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(inside[0].Name, straddlers, outside, sel.Nanos())
	// Output: attention 1 1 300
}
