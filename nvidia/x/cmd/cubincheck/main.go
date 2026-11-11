package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// A cubin is the report on one file.
type cubin struct {
	File    string   `json:"file"`
	SM      int      `json:"sm,omitempty"`
	Kernels []kernel `json:"kernels,omitempty"`
	Error   string   `json:"error,omitempty"`
}

type kernel struct {
	Name        string `json:"name"`
	ReqNTID     [3]int `json:"reqntid"`
	Registers   int    `json:"registers"`
	SharedBytes int    `json:"shared_bytes"`
	ParamBytes  int    `json:"param_bytes"`
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cubincheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	sm := fs.Int("sm", 0, "fail a cubin whose header records another SM, such as 121")
	asJSON := fs.Bool("json", false, "print JSON")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: cubincheck [-sm N] [-json] path...")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() == 0 {
		fs.Usage()
		return 2
	}
	files, err := expand(fs.Args())
	if err != nil {
		fmt.Fprintf(stderr, "cubincheck: %v\n", err)
		return 2
	}
	var reps []cubin
	failed := false
	for _, f := range files {
		r := check(f, *sm)
		failed = failed || r.Error != ""
		reps = append(reps, r)
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		enc.Encode(reps)
	} else {
		printText(stdout, reps)
	}
	if failed {
		return 1
	}
	return 0
}

// expand returns the files paths name: each file, and the *.cubin files of
// each directory. A directory with none is an error.
func expand(paths []string) ([]string, error) {
	var files []string
	for _, p := range paths {
		info, err := os.Stat(p)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			files = append(files, p)
			continue
		}
		m, err := filepath.Glob(filepath.Join(p, "*.cubin"))
		if err != nil {
			return nil, err
		}
		if len(m) == 0 {
			return nil, fmt.Errorf("%s: no *.cubin files", p)
		}
		files = append(files, m...)
	}
	return files, nil
}

// check reads the cubin in file and, if sm is not 0, requires it be for sm.
func check(file string, sm int) cubin {
	r := cubin{File: file}
	if err := r.read(file, sm); err != nil {
		r.Error = err.Error()
	}
	return r
}

func (r *cubin) read(file string, sm int) error {
	data, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	if r.SM, err = elfinspect.Arch(bytes.NewReader(data)); err != nil {
		return err
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return err
	}
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		return err
	}
	for _, k := range ks {
		r.Kernels = append(r.Kernels, kernel{k.Name, k.ReqNTID, k.Registers, k.SharedBytes, k.ParamBytes})
	}
	if len(ks) == 0 {
		return errors.New("no kernels")
	}
	if sm != 0 && r.SM != sm {
		return fmt.Errorf("built for sm_%d, want sm_%d", r.SM, sm)
	}
	return nil
}

func printText(w io.Writer, reps []cubin) {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "file\tsm\tkernel\treqntid\tregs\tshared\tparams")
	for _, r := range reps {
		arch := "-"
		if r.SM != 0 {
			arch = fmt.Sprintf("sm_%d", r.SM)
		}
		if r.Error != "" {
			fmt.Fprintf(tw, "%s\t%s\tFAIL: %s\t\t\t\t\n", r.File, arch, r.Error)
		}
		for _, k := range r.Kernels {
			ntid := "-"
			if k.ReqNTID != [3]int{} {
				ntid = strings.Trim(strings.Join(strings.Fields(fmt.Sprint(k.ReqNTID)), ","), "[]")
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%d\t%d\n", r.File, arch, k.Name, ntid, k.Registers, k.SharedBytes, k.ParamBytes)
		}
	}
	tw.Flush()
}
