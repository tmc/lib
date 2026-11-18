// Command sassequiv reports whether two SASS listings or CUBINs of the same
// kernels compute the same values.
//
// Usage:
//
//	sassequiv [-json] before.{sass,cubin} after.{sass,cubin}
//
// Inputs may be cuobjdump -sass / nvdisasm text listings or raw .cubin /
// .cubin.hex binaries (decoded natively on sm_90+, falling back to nvdisasm
// on older targets). For each function the command prints equal, different
// (with the first expressions that differ and their instruction addresses) or
// unknown (with the reason), as package github.com/tmc/lib/nvidia/x/isa/sass
// decides. An equal that holds only if both compilations find the same values
// in registers they read before writing names them: "equal (assumes identical
// uninitialized R24, R25)". It exits 0 when every function is equal, 1 when
// any differs, and 3 when none differs but some are unknown.
//
// The -json flag prints each result as a JSON object with fields
// function, verdict, and, when set, reason, before and after (hex
// instruction addresses) and assumes (register names).
package sassequivcmd

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func Run(args []string) int {
	log.SetFlags(0)
	log.SetPrefix("sassequiv: ")
	fs := flag.NewFlagSet("sassequiv", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: sassequiv [-json] before.sass after.sass\n")
	}
	asJSON := fs.Bool("json", false, "print results as JSON objects")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return 2
	}
	before, err := parse(fs.Arg(0))
	if err != nil {
		log.Print(err)
		return 1
	}
	after, err := parse(fs.Arg(1))
	if err != nil {
		log.Print(err)
		return 1
	}
	code := 0
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	for _, r := range sass.CompareAll(before, after) {
		if *asJSON {
			if err := enc.Encode(result(r)); err != nil {
				log.Print(err)
				return 1
			}
		} else {
			fmt.Println(r)
		}
		switch {
		case r.Verdict == sass.Different:
			code = 1
		case r.Verdict == sass.Unknown && code == 0:
			code = 3
		}
	}
	return code
}

func parse(path string) (*sass.Disassembly, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	lower := strings.ToLower(path)
	if strings.HasSuffix(lower, ".cubin.hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		return parseCubin(path, raw)
	}
	if strings.HasSuffix(lower, ".cubin") || bytes.HasPrefix(data, []byte("\x7fELF")) {
		return parseCubin(path, data)
	}
	d, err := sass.Parse(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return d, nil
}

func parseCubin(path string, data []byte) (*sass.Disassembly, error) {
	d, err := sass.DecodeCUBIN(data)
	if err == nil {
		return d, nil
	}
	if !errors.Is(err, cuda.ErrUnsupported) {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	res, disErr := (sass.Disassembler{}).Disassemble(context.Background(), data, sass.Options{PrintCode: true, PrintHex: true})
	if disErr != nil {
		return nil, fmt.Errorf("%s: %w", path, errors.Join(err, disErr))
	}
	d, parseErr := sass.ParseString(string(res.Stdout))
	if parseErr != nil {
		return nil, fmt.Errorf("%s: %w", path, parseErr)
	}
	return d, nil
}

type jsonResult struct {
	Function string   `json:"function"`
	Verdict  string   `json:"verdict"`
	Reason   string   `json:"reason,omitempty"`
	Before   string   `json:"before,omitempty"`
	After    string   `json:"after,omitempty"`
	Assumes  []string `json:"assumes,omitempty"`
}

func result(r sass.Result) jsonResult {
	j := jsonResult{Function: r.Function, Verdict: r.Verdict.String(), Reason: r.Reason, Assumes: r.Assumes}
	if r.Verdict == sass.Different {
		j.Before, j.After = fmt.Sprintf("%#x", r.Before), fmt.Sprintf("%#x", r.After)
	}
	return j
}
