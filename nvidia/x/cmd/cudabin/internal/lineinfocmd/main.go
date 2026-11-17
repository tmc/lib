// Cudalineinfo reports which program lines a compiled kernel came from.
//
// The input is one compilation unit: generated CUDA C++ annotated with #line
// directives that name the program's own files, or the JSON form of a
// [cudalineinfo.Unit], which also carries the function and callers of every
// line. The tool compiles the unit with NVRTC and disassembles it with
// nvdisasm, or reads artifacts already built, and prints how each line fared.
//
// Usage:
//
//	cudalineinfo -arch sm_121 kernel.cu                 instructions per line
//	cudalineinfo -arch sm_121 -format listing unit.json  every instruction under its line
//	cudalineinfo -arch sm_121 -format rollup unit.json   lines charged to their callers
//	cudalineinfo -arch sm_121 -diff -use_fast_math k.cu  opcodes a second build adds and drops
//	cudalineinfo -sass k.sass -ptx k.ptx k.cu            attribute artifacts without compiling
//	cudalineinfo -cubin k.cubin -ptx k.ptx k.cu          disassemble a CUBIN instead
//
// The formats digraph and dot print the unit as a call graph: program
// functions to the functions they called, down to the line that built each
// operation, the line to the kernel, and lines and kernel to the SASS
// subroutines their instructions call. The digraph form is what
// golang.org/x/tools/cmd/digraph reads, so
//
//	cudalineinfo -format digraph unit.json | digraph somepath main.main '$__internal_0_$__cuda_sm3x_div_rn_noftz_f32_slowpath'
//
// names the Go line that pulled the division slowpath into the kernel. The
// graph holds the paths that built the unit, not every path the program
// has; golang.org/x/tools/cmd/callgraph -format digraph prints those, and
// the two outputs concatenate, since the program's functions are named the
// same way in both.
package lineinfocmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	compilenvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	isasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func newString(s string) *string { return &s }

var (
	arch     = newString("")
	nvdisasm = newString("")
	nvrtc    = newString("")
	sassFile = newString("")
	ptxFile  = newString("")
	cubin    = newString("")
	format   = newString("table")
	diff     = newString("")
)

func Run(args []string) int {
	fs := flag.NewFlagSet("cudalineinfo", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.StringVar(arch, "arch", "", "physical architecture to compile for, such as sm_121")
	fs.StringVar(nvdisasm, "nvdisasm", "", "path to nvdisasm (default: search PATH)")
	fs.StringVar(nvrtc, "nvrtc", "", "further NVRTC flags, space separated")
	fs.StringVar(sassFile, "sass", "", "nvdisasm output to attribute instead of compiling")
	fs.StringVar(ptxFile, "ptx", "", "PTX to attribute with -sass or -cubin")
	fs.StringVar(cubin, "cubin", "", "CUBIN to disassemble instead of compiling; needs -ptx")
	fs.StringVar(format, "format", "table", "output: table, listing, rollup, digraph, or dot")
	fs.StringVar(diff, "diff", "", "NVRTC flags of a second build to compare with, such as -use_fast_math")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: cudalineinfo [flags] unit.cu|unit.json")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return 2
	}
	if err := run(context.Background(), fs.Arg(0), os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "cudalineinfo:", err)
		return 1
	}
	return 0
}

func run(ctx context.Context, path string, w io.Writer) error {
	unit, err := readUnit(path)
	if err != nil {
		return err
	}
	// The refusals come before the artifacts are read, so that asking for a
	// comparison the tool cannot make is reported as that, rather than as
	// whatever the first file it opened had to say.
	if *diff != "" && (*sassFile != "" || *cubin != "") {
		return errors.New("-diff compiles a second build and needs -arch, not -sass or -cubin")
	}
	a, err := attribute(ctx, unit, nil)
	if err != nil {
		return err
	}
	if *diff != "" {
		target, err := attribute(ctx, unit, strings.Fields(*diff))
		if err != nil {
			return fmt.Errorf("second build: %w", err)
		}
		return lineinfo.WriteDiff(w, lineinfo.Side{Attribution: a, Label: "default"}, lineinfo.Side{Attribution: target, Label: *diff})
	}
	switch *format {
	case "table":
		return lineinfo.WriteTable(w, a)
	case "listing":
		return lineinfo.WriteListing(w, a)
	case "rollup":
		return lineinfo.WriteRollup(w, a)
	case "digraph":
		return lineinfo.WriteDigraph(w, a)
	case "dot":
		return lineinfo.WriteDot(w, a)
	}
	return fmt.Errorf("unknown format %q", *format)
}

// readUnit reads a unit from its JSON form or from annotated source, which
// is named after the file.
func readUnit(path string) (lineinfo.Unit, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return lineinfo.Unit{}, err
	}
	if filepath.Ext(path) == ".json" {
		var u lineinfo.Unit
		if err := json.Unmarshal(data, &u); err != nil {
			return lineinfo.Unit{}, fmt.Errorf("decode %s: %w", path, err)
		}
		if u.Name == "" {
			return lineinfo.Unit{}, fmt.Errorf("%s: unit has no name", path)
		}
		return u, nil
	}
	name := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	return lineinfo.ParseUnit(name, string(data)), nil
}

// attribute joins the unit to its artifacts: the SASS and PTX given, the
// CUBIN given after disassembling it, or a fresh compilation with the extra
// NVRTC flags.
func attribute(ctx context.Context, unit lineinfo.Unit, extra []string) (*lineinfo.Attribution, error) {
	switch {
	case *sassFile != "":
		sass, err := os.ReadFile(*sassFile)
		if err != nil {
			return nil, err
		}
		dis, err := isasass.ParseString(string(sass))
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", *sassFile, err)
		}
		var ptx []byte
		if *ptxFile != "" {
			if ptx, err = os.ReadFile(*ptxFile); err != nil {
				return nil, err
			}
		}
		return lineinfo.Attribute(unit, string(ptx), dis), nil
	case *cubin != "":
		// A CUBIN is one tier below PTX and carries none of it, so without
		// -ptx every line's PTX count would be zero -- which reads as a line
		// that no PTX names, not as PTX nobody supplied.
		if *ptxFile == "" {
			return nil, errors.New("-cubin holds no PTX; give -ptx too, or compile with -arch")
		}
		data, err := os.ReadFile(*cubin)
		if err != nil {
			return nil, err
		}
		out, err := isasass.Disassembler{Path: *nvdisasm}.Disassemble(ctx, data, isasass.Options{PrintCode: true, SourceLines: true})
		if err != nil {
			return nil, fmt.Errorf("disassemble %s: %w", *cubin, err)
		}
		dis, err := isasass.ParseString(string(out.Stdout))
		if err != nil {
			return nil, fmt.Errorf("parse disassembly of %s: %w", *cubin, err)
		}
		var ptx []byte
		if *ptxFile != "" {
			if ptx, err = os.ReadFile(*ptxFile); err != nil {
				return nil, err
			}
		}
		return lineinfo.Attribute(unit, string(ptx), dis), nil
	}
	if *arch == "" {
		return nil, errors.New("compiling needs -arch; or give -sass or -cubin")
	}
	opts := lineinfo.Options{Arch: *arch, Nvdisasm: *nvdisasm}
	for _, f := range append(strings.Fields(*nvrtc), extra...) {
		opts.NVRTC = append(opts.NVRTC, compilenvrtc.WithFlag(f))
	}
	return lineinfo.Compile(ctx, unit, opts)
}
