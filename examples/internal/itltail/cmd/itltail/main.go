// Command itltail attributes the ITL tail of a llama-infer servebench run.
//
// Usage:
//
//	itltail -steps steps.jsonl [-c n] servebench.json
//
// It joins the servebench point at concurrency -c (by default the
// record's only point) to the step log the server wrote with
// -serve-step-log, and prints the point's attribution as JSON in the
// schema of lane 58's itl_attribution.json. An invalid point is an error.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/examples/internal/itltail"
)

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "itltail:", err)
		os.Exit(1)
	}
}

type point struct {
	Concurrency int               `json:"concurrency"`
	Valid       bool              `json:"valid"`
	Invalid     string            `json:"invalid"`
	Requests    []itltail.Request `json:"requests"`
}

func run(args []string, w io.Writer) error {
	flags := flag.NewFlagSet("itltail", flag.ContinueOnError)
	stepsPath := flags.String("steps", "", "llama-infer step log (JSONL)")
	c := flags.Int("c", 0, "concurrency of the point to attribute (default: the only point)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *stepsPath == "" || flags.NArg() != 1 {
		return fmt.Errorf("usage: itltail -steps steps.jsonl [-c n] servebench.json")
	}
	data, err := os.ReadFile(flags.Arg(0))
	if err != nil {
		return err
	}
	var rec struct {
		Points []point `json:"points"`
	}
	if err := json.Unmarshal(data, &rec); err != nil {
		return fmt.Errorf("decode %s: %w", flags.Arg(0), err)
	}
	var pts []point
	for _, p := range rec.Points {
		if *c == 0 || p.Concurrency == *c {
			pts = append(pts, p)
		}
	}
	if len(pts) != 1 {
		return fmt.Errorf("%s has %d points matching -c %d, want 1", flags.Arg(0), len(pts), *c)
	}
	p := pts[0]
	if !p.Valid {
		return fmt.Errorf("point c=%d is invalid: %s", p.Concurrency, p.Invalid)
	}
	f, err := os.Open(*stepsPath)
	if err != nil {
		return err
	}
	defer f.Close()
	steps, err := itltail.ReadSteps(f)
	if err != nil {
		return err
	}
	samples := itltail.Join(p.Requests)
	base := itltail.Baseline(steps, p.Concurrency)
	itltail.Classify(samples, steps, base)
	a, err := itltail.Summarize(samples, base, p.Concurrency)
	if err != nil {
		return fmt.Errorf("point c=%d: %w", p.Concurrency, err)
	}
	out, err := json.MarshalIndent(a, "", " ")
	if err != nil {
		return err
	}
	_, err = w.Write(append(out, '\n'))
	return err
}
