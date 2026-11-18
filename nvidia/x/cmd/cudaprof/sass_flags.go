package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// sassFlags holds the uniform flags shared across SASS subcommands.
type sassFlags struct {
	json   bool
	kernel string
	arch   string
}

// registerSASSFlags adds the uniform SASS subcommand flags (-json, -kernel, -arch)
// to fs and returns the populated sassFlags.
func registerSASSFlags(fs *flag.FlagSet) *sassFlags {
	f := &sassFlags{}
	fs.BoolVar(&f.json, "json", false, "emit structured JSON output")
	fs.StringVar(&f.kernel, "kernel", "", "kernel name filter")
	fs.StringVar(&f.arch, "arch", "", "target SASS architecture (e.g. sm_121a)")
	return f
}

// resolveSASSArch returns the target architecture from the -arch flag if set,
// otherwise from dis.Target, or SM121a if neither specifies one.
func resolveSASSArch(flagArch string, dis *cudasass.Disassembly) (cudasass.Arch, error) {
	if flagArch != "" {
		if _, err := cudasass.ParseTarget(flagArch); err != nil {
			return "", err
		}
		return cudasass.Arch(flagArch), nil
	}
	if dis != nil && dis.Target != "" {
		return cudasass.Arch(dis.Target), nil
	}
	return cudasass.SM121a, nil
}

// loadSASSDisassembly loads a SASS disassembly from a .sass text file, a .cubin
// ELF binary, or a .cubin.hex file.
func loadSASSDisassembly(path string) (*cudasass.Disassembly, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	lower := strings.ToLower(path)
	if strings.HasSuffix(lower, ".cubin.hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return nil, fmt.Errorf("decode cubin hex %s: %w", path, err)
		}
		return disassembleSASSCubin(path, raw)
	}
	if strings.HasSuffix(lower, ".cubin") || bytes.HasPrefix(data, []byte("\x7fELF")) {
		return disassembleSASSCubin(path, data)
	}
	dis, err := cudasass.Parse(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("parse sass %s: %w", path, err)
	}
	if len(dis.Functions) == 0 {
		return nil, fmt.Errorf("parse sass %s: no functions found", path)
	}
	return dis, nil
}

func disassembleSASSCubin(path string, data []byte) (*cudasass.Disassembly, error) {
	if _, err := cudasass.OpenCubin(data); err != nil {
		return nil, fmt.Errorf("load cubin %s: %w", path, err)
	}
	dis, err := cudasass.DecodeCUBIN(data)
	if err == nil {
		if len(dis.Functions) == 0 {
			return nil, fmt.Errorf("disassemble cubin %s: no functions found", path)
		}
		return dis, nil
	}
	if !errors.Is(err, cuda.ErrUnsupported) {
		return nil, fmt.Errorf("disassemble cubin %s: %w", path, err)
	}
	res, disErr := (cudasass.Disassembler{}).Disassemble(context.Background(), data, cudasass.Options{PrintCode: true, PrintHex: true})
	if disErr != nil {
		return nil, fmt.Errorf("disassemble cubin %s: %w", path, errors.Join(err, disErr))
	}
	dis, err = cudasass.ParseString(string(res.Stdout))
	if err != nil {
		return nil, fmt.Errorf("parse disassembled cubin %s: %w", path, err)
	}
	if len(dis.Functions) == 0 {
		return nil, fmt.Errorf("disassemble cubin %s: no functions found", path)
	}
	return dis, nil
}

// selectSASSFunctions returns the functions in dis matching kernel, or all
// functions when kernel is empty.
func selectSASSFunctions(dis *cudasass.Disassembly, kernel string) ([]*cudasass.Function, error) {
	if dis == nil || len(dis.Functions) == 0 {
		return nil, errors.New("no functions in disassembly")
	}
	if kernel == "" {
		return dis.Functions, nil
	}
	var out []*cudasass.Function
	for _, fn := range dis.Functions {
		if matchesKernel(kernel, fn.Name) {
			out = append(out, fn)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("kernel %q not found", kernel)
	}
	return out, nil
}

// selectSASSFunction returns the first function in dis matching kernel.
func selectSASSFunction(dis *cudasass.Disassembly, kernel string) (*cudasass.Function, error) {
	fns, err := selectSASSFunctions(dis, kernel)
	if err != nil {
		return nil, err
	}
	return fns[0], nil
}

func writeSASSJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}
