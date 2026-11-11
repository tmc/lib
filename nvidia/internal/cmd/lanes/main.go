package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"time"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

const usage = `usage:
	lanes check [-f lanes.json]
	lanes extract -prompts dir
	lanes status [-f lanes.json] id status [evidence...]`

// now is the clock lanes status dates entries by.
var now = time.Now

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, usage)
		return 2
	}
	fs := flag.NewFlagSet("lanes "+args[0], flag.ContinueOnError)
	fs.SetOutput(stderr)
	file := fs.String("f", "lanes.json", "lane graph `file`")
	prompts := fs.String("prompts", "", "lane prompts `dir`, for extract")
	if err := fs.Parse(args[1:]); err != nil {
		return 2
	}
	var err error
	switch cmd, n := args[0], fs.NArg(); {
	case cmd == "check" && n == 0:
		var g *Graph
		if g, err = readGraph(*file); err != nil {
			break
		}
		probs := g.check()
		for _, p := range probs {
			fmt.Fprintln(stdout, p)
		}
		if len(probs) > 0 {
			return 1
		}
		fmt.Fprintf(stdout, "%d lanes, %d dependencies: ok\n", len(g.Lanes), countDeps(g))
	case cmd == "extract" && n == 0 && *prompts != "":
		var g *Graph
		if g, err = extract(*prompts); err == nil {
			err = g.write(stdout)
		}
	case cmd == "status" && n >= 2:
		err = setStatus(*file, fs.Arg(0), fs.Arg(1), fs.Args()[2:])
	default:
		fmt.Fprintln(stderr, usage)
		return 2
	}
	if err != nil {
		fmt.Fprintf(stderr, "lanes %s: %v\n", args[0], err)
		return 1
	}
	return 0
}

func countDeps(g *Graph) int {
	n := 0
	for _, l := range g.Lanes {
		n += len(l.Deps)
	}
	return n
}

// setStatus records lane id's status, dated today, with evidence, and
// rewrites file only if the result still checks.
func setStatus(file, id, status string, evidence []string) error {
	g, err := readGraph(file)
	if err != nil {
		return err
	}
	i := slices.IndexFunc(g.Lanes, func(l *Lane) bool { return l.ID == id })
	if i < 0 {
		return fmt.Errorf("no lane %s", id)
	}
	l := g.Lanes[i]
	l.Status, l.StatusDate, l.Evidence = status, now().Format(time.DateOnly), evidence
	if probs := g.check(); len(probs) > 0 {
		return errors.New("not written; the graph would not check:\n\t" + strings.Join(probs, "\n\t"))
	}
	var b bytes.Buffer
	if err := g.write(&b); err != nil {
		return err
	}
	return os.WriteFile(file, b.Bytes(), 0o644)
}
