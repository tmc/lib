// Nvjitlink links relocatable cubins with nvJitLink, for comparing
// with cubin.Link.
//
// Usage:
//
//	go run ./testdata/nvjitlink -arch sm_121a -o out.cubin in.o...
package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
)

func main() {
	arch := flag.String("arch", "", "target architecture, such as sm_121a")
	out := flag.String("o", "", "output file")
	flag.Parse()
	log.SetFlags(0)
	log.SetPrefix("nvjitlink: ")
	var in []nvjitlink.Input
	for _, p := range flag.Args() {
		b, err := os.ReadFile(p)
		if err != nil {
			log.Fatal(err)
		}
		in = append(in, nvjitlink.Input{Name: p, Kind: rawnvjitlink.InputCubin, Data: b})
	}
	r, err := nvjitlink.Link(in, "-arch="+*arch)
	if err != nil {
		if r != nil {
			fmt.Fprint(os.Stderr, r.ErrorLog)
		}
		log.Fatal(err)
	}
	if err := os.WriteFile(*out, r.CUBIN, 0o644); err != nil {
		log.Fatal(err)
	}
}
