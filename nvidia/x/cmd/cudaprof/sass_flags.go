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
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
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
// otherwise from dis.Target. It returns an error when neither specifies a
// valid architecture.
func resolveSASSArch(flagArch string, dis *cudasass.Disassembly) (cudasass.Arch, error) {
	if flagArch != "" {
		if _, err := cudasass.ParseTarget(flagArch); err != nil {
			return "", err
		}
		return cudasass.Arch(flagArch), nil
	}
	if dis != nil && dis.Target != "" {
		if _, err := cudasass.ParseTarget(dis.Target); err != nil {
			return "", err
		}
		return cudasass.Arch(dis.Target), nil
	}
	return "", errors.New("sass: target architecture is unknown; pass -arch (e.g. -arch sm_90a)")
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
	sidecar := sassCubinSidecarPath(path)
	if text, sErr := os.ReadFile(sidecar); sErr == nil {
		sd, pErr := cudasass.ParseString(string(text))
		if pErr != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(sidecar), pErr)
		}
		if vErr := verifySASSCubinSidecar(data, sd); vErr != nil {
			return nil, fmt.Errorf("%s does not match %s: %w", filepath.Base(sidecar), filepath.Base(path), vErr)
		}
		if len(sd.Functions) == 0 {
			return nil, fmt.Errorf("disassemble cubin %s: no functions found", path)
		}
		return sd, nil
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

func sassCubinSidecarPath(path string) string {
	base := path
	if strings.HasSuffix(strings.ToLower(base), ".hex") {
		base = base[:len(base)-len(".hex")]
	}
	if strings.HasSuffix(strings.ToLower(base), ".cubin") {
		base = base[:len(base)-len(".cubin")]
	}
	return base + ".sass"
}

func verifySASSCubinSidecar(cubin []byte, dis *cudasass.Disassembly) error {
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return err
	}
	defer ef.Close()
	sm, _ := elfinspect.Arch(bytes.NewReader(cubin))
	stride := uint64(16)
	if sm > 0 && sm < 70 {
		stride = 8
	}
	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return err
	}
	for _, k := range ks {
		fn := dis.Function(k.Name)
		if fn == nil {
			return fmt.Errorf("missing function %s", k.Name)
		}
		sec := ef.Section(".text." + k.Name)
		if sec == nil {
			return fmt.Errorf("missing .text.%s", k.Name)
		}
		code, err := sec.Data()
		if err != nil {
			return err
		}
		if uint64(len(fn.Instructions))*stride != uint64(len(code)) {
			return fmt.Errorf("%s lists %d instructions, .text.%s has %d", fn.Name, len(fn.Instructions), k.Name, uint64(len(code))/stride)
		}
		for i, in := range fn.Instructions {
			wantAddr := uint64(i) * stride
			if in.Address != wantAddr {
				return fmt.Errorf("%s[%d] address %#x, want %#x", fn.Name, i, in.Address, wantAddr)
			}
			if stride == 16 {
				if !in.Encoding.Present() {
					return fmt.Errorf("%s+%#x missing 16-byte encoding", fn.Name, in.Address)
				}
				b := in.Encoding.Bytes()
				if !bytes.Equal(code[wantAddr:wantAddr+16], b[:]) {
					return fmt.Errorf("%s+%#x encoding disagrees with .text.%s", fn.Name, in.Address, k.Name)
				}
			}
		}
	}
	return nil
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
