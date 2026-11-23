// Loadprofile prints the load recorded in a llama-infer step log as JSON.
//
// Usage:
//
//	loadprofile [-commit c -model m -device d] [-window d] steps.jsonl
//
// The output is a [timing.LoadProfile]: the log's provenance, each
// request's arrival and lengths, the step shapes, the decode rows by
// context length, and the inputs the log does not record. The -commit,
// -model and -device flags record the run's identity, which the log does
// not carry. With -window, the output also holds the load features of
// each window of that span.
package loadprofilecmd

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func Run(args []string) int {
	if err := run(args, os.Stdout); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		fmt.Fprintf(os.Stderr, "loadprofile: %v\n", err)
		return 2
	}
	return 0
}

type output struct {
	*timing.LoadProfile
	Window  string            `json:"window,omitempty"`
	Windows []timing.Features `json:"windows,omitempty"`
}

func run(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("loadprofile", flag.ContinueOnError)
	var r timing.LoadRun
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
	p, err := timing.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	if r != (timing.LoadRun{}) {
		p.Identify(r)
	}
	out := output{LoadProfile: p}
	if *window > 0 {
		out.Window = window.String()
		out.Windows = p.Windows(*window)
	}
	b, err := json.MarshalIndent(out, "", "\t")
	if err != nil {
		return err
	}
	_, err = stdout.Write(append(b, '\n'))
	return err
}
