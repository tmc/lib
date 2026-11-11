// Loadprofile prints the load recorded in a llama-infer step log as JSON.
//
// Usage:
//
//	loadprofile [-commit c -model m -device d] [-window d] steps.jsonl
//
// The output is a [loadprofile.Profile]: the log's provenance, each
// request's arrival and lengths, the step shapes, the decode rows by
// context length, and the inputs the log does not record. The -commit,
// -model and -device flags record the run's identity, which the log does
// not carry. With -window, the output also holds the load features of
// each window of that span.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/loadprofile"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "loadprofile: %v\n", err)
		os.Exit(2)
	}
}

type output struct {
	*loadprofile.Profile
	Window  string                 `json:"window,omitempty"`
	Windows []loadprofile.Features `json:"windows,omitempty"`
}

func run(args []string) error {
	fs := flag.NewFlagSet("loadprofile", flag.ContinueOnError)
	var r loadprofile.Run
	fs.StringVar(&r.Commit, "commit", "", "engine commit of the run")
	fs.StringVar(&r.Model, "model", "", "model and revision of the run")
	fs.StringVar(&r.Device, "device", "", "GPU, driver and CUDA version of the run")
	window := fs.Duration("window", 0, "also report load features per `span`")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: loadprofile [flags] steps.jsonl")
	}
	if *window < 0 {
		return fmt.Errorf("-window %v: not positive", *window)
	}
	p, err := loadprofile.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	if r != (loadprofile.Run{}) {
		p.Identify(r)
	}
	out := output{Profile: p}
	if *window > 0 {
		out.Window = window.String()
		out.Windows = p.Windows(*window)
	}
	b, err := json.MarshalIndent(out, "", "\t")
	if err != nil {
		return err
	}
	_, err = os.Stdout.Write(append(b, '\n'))
	return err
}
