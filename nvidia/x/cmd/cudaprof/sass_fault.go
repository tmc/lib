package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const sassFaultUsage = "usage: cudaprof sass-fault [-json] [-kernel NAME] [-arch ARCH] -pc HEX [-cubin FILE] [-param-bank HEX] [-params FILE] [-layout FILE] <file.sass|file.cubin>"

type sassFaultJSON struct {
	Function     string                    `json:"function"`
	Arch         cudasass.Arch             `json:"arch"`
	FaultPC      uint64                    `json:"fault_pc"`
	Opcode       string                    `json:"opcode"`
	Operands     string                    `json:"operands"`
	AddrOperands []string                  `json:"addr_operands"`
	ParamBank    int                       `json:"param_bank"`
	ParamOrdinal int                       `json:"param_ordinal"`
	ParamOffset  int                       `json:"param_offset"`
	Field        *cudasass.FieldLayout     `json:"field,omitempty"`
	Slice        []cudasass.FaultSliceStep `json:"slice"`
}

func runSASSFaultCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-fault", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	pcFlag := fs.String("pc", "", "faulting instruction PC (hex or decimal)")
	cubinPath := fs.String("cubin", "", "optional .cubin or .cubin.hex for parameter bank/layout metadata")
	paramBankFlag := fs.String("param-bank", "", "override EIATTR_PARAM_CBANK base (e.g. 0x160 or 0x380)")
	paramsPath := fs.String("params", "", "JSON file of elfinspect.Param entries")
	layoutPath := fs.String("layout", "", "JSON file of cudasass.FieldLayout entries")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassFaultUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-fault: %w", err)
	}
	if fs.NArg() != 1 || *pcFlag == "" {
		return errors.New(sassFaultUsage)
	}

	faultPC, err := strconv.ParseUint(*pcFlag, 0, 64)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-fault: invalid -pc %q: %w", *pcFlag, err)
	}

	inputPath := fs.Arg(0)
	dis, err := loadSASSDisassembly(inputPath)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-fault: %w", err)
	}
	fn, err := selectSASSFunction(dis, sf.kernel)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-fault: %w", err)
	}
	arch, err := resolveSASSArch(sf.arch, dis)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-fault: %w", err)
	}

	k := elfinspect.Kernel{Name: fn.Name}
	metaPath := *cubinPath
	if metaPath == "" && isCubinPath(inputPath) {
		metaPath = inputPath
	}
	if metaPath != "" {
		loaded, err := loadKernelFromCubin(metaPath, fn.Name)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-fault: %w", err)
		}
		k = loaded
	}

	if *paramBankFlag != "" {
		bank, err := strconv.ParseInt(*paramBankFlag, 0, 0)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-fault: invalid -param-bank %q: %w", *paramBankFlag, err)
		}
		k.ParamBank = int(bank)
	}
	if *paramsPath != "" {
		params, err := loadJSONFile[[]elfinspect.Param](*paramsPath, "params")
		if err != nil {
			return fmt.Errorf("cudaprof: sass-fault: %w", err)
		}
		k.Params = params
	}

	var layout []cudasass.FieldLayout
	if *layoutPath != "" {
		layout, err = loadJSONFile[[]cudasass.FieldLayout](*layoutPath, "layout")
		if err != nil {
			return fmt.Errorf("cudaprof: sass-fault: %w", err)
		}
	}

	diag, err := cudasass.DiagnoseFaultPC(fn, faultPC, k, layout)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-fault: %w", err)
	}

	if sf.json {
		return writeSASSJSON(stdout, sassFaultJSON{
			Function:     fn.Name,
			Arch:         arch,
			FaultPC:      diag.FaultPC,
			Opcode:       diag.Instruction.Opcode,
			Operands:     diag.Instruction.Operands,
			AddrOperands: diag.AddrOperands,
			ParamBank:    k.ParamBank,
			ParamOrdinal: diag.ParamOrdinal,
			ParamOffset:  diag.ParamOffset,
			Field:        diag.Field,
			Slice:        diag.Slice,
		})
	}

	if _, err := fmt.Fprintf(stdout, "Function: %s  Arch: %s  FaultPC: %#04x  Instruction: %s %s\n",
		fn.Name, arch, diag.FaultPC, diag.Instruction.Opcode, diag.Instruction.Operands); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(stdout, "ParamBank: %#x  ParamOrdinal: %d  ParamOffset: %#x\n",
		k.ParamBank, diag.ParamOrdinal, diag.ParamOffset); err != nil {
		return err
	}
	if diag.Field != nil {
		if _, err := fmt.Fprintf(stdout, "Field: %s (%s)\n", diag.Field.Name, diag.Field.GoType); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(stdout, "Slice (%d steps):\n", len(diag.Slice)); err != nil {
		return err
	}
	for _, s := range diag.Slice {
		if s.ParamOffset >= 0 {
			if _, err := fmt.Fprintf(stdout, "  %#04x %s %s [param_offset=%#x]\n", s.PC, s.Opcode, s.Operands, s.ParamOffset); err != nil {
				return err
			}
		} else {
			if _, err := fmt.Fprintf(stdout, "  %#04x %s %s\n", s.PC, s.Opcode, s.Operands); err != nil {
				return err
			}
		}
	}
	return nil
}

func isCubinPath(path string) bool {
	lower := strings.ToLower(path)
	return strings.HasSuffix(lower, ".cubin") || strings.HasSuffix(lower, ".cubin.hex")
}

func loadKernelFromCubin(path, kernelName string) (elfinspect.Kernel, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return elfinspect.Kernel{}, fmt.Errorf("read cubin %s: %w", path, err)
	}
	if strings.HasSuffix(strings.ToLower(path), ".cubin.hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return elfinspect.Kernel{}, fmt.Errorf("decode cubin hex %s: %w", path, err)
		}
		data = raw
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return elfinspect.Kernel{}, fmt.Errorf("open cubin %s: %w", path, err)
	}
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		return elfinspect.Kernel{}, fmt.Errorf("read kernels from %s: %w", path, err)
	}
	for _, k := range ks {
		if k.Name == kernelName || matchesKernel(kernelName, k.Name) {
			return k, nil
		}
	}
	return elfinspect.Kernel{}, fmt.Errorf("kernel %q not found in %s", kernelName, path)
}

func loadJSONFile[T any](path, label string) (T, error) {
	var zero T
	data, err := os.ReadFile(path)
	if err != nil {
		return zero, fmt.Errorf("read %s %s: %w", label, path, err)
	}
	var out T
	if err := json.Unmarshal(data, &out); err != nil {
		return zero, fmt.Errorf("parse %s %s: %w", label, path, err)
	}
	return out, nil
}
