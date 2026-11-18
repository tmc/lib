// Vet-triton-cubin loads a public-source Triton sm_121a cubin, checks its
// .nv.info launch ABI and 6-clause SASS contract, runs bounded SASS parity
// (plus live GPU float32 numerical parity when -device is enabled under
// gpu-lock), and prints a verdict.
//
// Run from examples/:
//
//	go run ./nvidia/vet-triton-cubin
package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Verdict summarizes static vetting and parity checks for one cubin kernel.
type Verdict struct {
	Cubin             string   `json:"cubin"`
	Kernel            string   `json:"kernel"`
	Target            string   `json:"target"`
	Registers         int      `json:"registers"`
	ParamBytes        int      `json:"param_bytes"`
	ParamCount        int      `json:"param_count"`
	ReqNTID           [3]int   `json:"req_ntid"`
	RequiredAlign     []int    `json:"required_align"`
	EncodingsVerified bool     `json:"encodings_verified"`
	ContractComplete  bool     `json:"contract_complete"`
	LaunchOK          bool     `json:"launch_ok"`
	Diagnostics       []string `json:"diagnostics,omitempty"`
	MisalignedControl string   `json:"misaligned_control"`
	SASSParity        string   `json:"sass_parity"`
	DeviceParity      string   `json:"device_parity"`
}

func main() {
	code := runMain(os.Args[1:], os.Stdout, os.Stderr)
	os.Exit(code)
}

func runMain(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vet-triton-cubin", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cubinFlag := fs.String("cubin", "", "path to .cubin or .cubin.hex (default: bundled Triton add_kernel)")
	sassFlag := fs.String("sass", "", "path to nvdisasm -hex .sass sidecar")
	offsetFlag := fs.Int64("offset", 0, "byte offset into param 0 allocation to check")
	deviceFlag := fs.Bool("device", false, "run live sm_121a numerical parity under gpu-lock")
	elemsFlag := fs.Int("elems-per-program", 512, "elements each program handles (the kernel's BLOCK_SIZE); sets the grid")
	threadsFlag := fs.Int("threads", 128, "threads per block (32 × num_warps)")
	jsonFlag := fs.Bool("json", false, "emit verdict as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *elemsFlag <= 0 || *threadsFlag <= 0 {
		fmt.Fprintln(stderr, "vet-triton-cubin: -elems-per-program and -threads must be positive")
		return 2
	}
	if *offsetFlag < 0 {
		fmt.Fprintln(stderr, "vet-triton-cubin: -offset must be non-negative")
		return 2
	}

	cubinPath, sassPath, err := resolvePaths(*cubinFlag, *sassFlag)
	if err != nil {
		fmt.Fprintf(stderr, "vet-triton-cubin: %v\n", err)
		return 2
	}

	shape := launchShape{ElemsPerProgram: *elemsFlag, Threads: *threadsFlag}
	v, err := evaluateCubin(cubinPath, sassPath, *offsetFlag, *deviceFlag, shape)
	if err != nil {
		fmt.Fprintf(stderr, "vet-triton-cubin: %v\n", err)
		return 2
	}

	if *jsonFlag {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(v); err != nil {
			fmt.Fprintf(stderr, "vet-triton-cubin: %v\n", err)
			return 2
		}
	} else {
		fmt.Fprintf(stdout, "cubin:              %s (%s, kernel %s)\n", v.Cubin, v.Target, v.Kernel)
		fmt.Fprintf(stdout, "abi:                %d params (%dB), %d regs, req_ntid=%v\n", v.ParamCount, v.ParamBytes, v.Registers, v.ReqNTID)
		fmt.Fprintf(stdout, "encodings_verified: %v\n", v.EncodingsVerified)
		fmt.Fprintf(stdout, "contract_complete:  %v (required_align=%v)\n", v.ContractComplete, v.RequiredAlign)
		fmt.Fprintf(stdout, "misaligned_control: %s\n", v.MisalignedControl)
		fmt.Fprintf(stdout, "sass_parity:        %s\n", v.SASSParity)
		fmt.Fprintf(stdout, "device_parity:      %s\n", v.DeviceParity)
		if v.LaunchOK {
			fmt.Fprintf(stdout, "verdict:            PASS\n")
		} else {
			fmt.Fprintf(stdout, "verdict:            FAIL (%s)\n", strings.Join(v.Diagnostics, "; "))
		}
	}
	if !v.LaunchOK {
		return 1
	}
	return 0
}

func resolvePaths(cubinFlag, sassFlag string) (string, string, error) {
	if cubinFlag != "" {
		sassPath := sassFlag
		if sassPath == "" {
			base := cubinFlag
			if strings.HasSuffix(strings.ToLower(base), ".hex") {
				base = base[:len(base)-len(".hex")]
			}
			if strings.HasSuffix(strings.ToLower(base), ".cubin") {
				base = base[:len(base)-len(".cubin")]
			}
			cand := base + ".sass"
			if _, err := os.Stat(cand); err == nil {
				sassPath = cand
			}
		}
		return cubinFlag, sassPath, nil
	}
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		return "", "", errors.New("cannot locate default Triton fixture; pass -cubin")
	}
	dir := filepath.Join(filepath.Dir(thisFile), "..", "..", "..", "nvidia", "x", "cmd", "testdata", "thirdparty")
	cubinPath := filepath.Join(dir, "triton_add_vec4.cubin.hex")
	sassPath := sassFlag
	if sassPath == "" {
		sassPath = filepath.Join(dir, "triton_add_vec4.sass")
	}
	return cubinPath, sassPath, nil
}

func readCubin(path string) ([]byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(strings.ToLower(path), ".hex") {
		return hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	}
	return raw, nil
}

// A launchShape is how the kernel is launched: each program (block)
// handles ElemsPerProgram elements with Threads threads.
type launchShape struct {
	ElemsPerProgram int
	Threads         int
}

// errParityMismatch reports that the kernel ran but computed a wrong
// answer: a verdict on the candidate, not a setup error.
var errParityMismatch = errors.New("parity mismatch")

func evaluateCubin(cubinPath, sassPath string, param0Offset int64, runDevice bool, shape launchShape) (*Verdict, error) {
	cubinBytes, err := readCubin(cubinPath)
	if err != nil {
		return nil, err
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubinBytes))
	if err != nil {
		return nil, fmt.Errorf("open cubin: %w", err)
	}
	defer ef.Close()

	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("read .nv.info: %w", err)
	}
	if len(kernels) == 0 {
		return nil, errors.New("cubin contains no kernels")
	}
	k := kernels[0]

	im, err := sass.OpenCubin(cubinBytes)
	if err != nil {
		return nil, err
	}

	var dis *sass.Disassembly
	if sassPath != "" {
		text, err := os.ReadFile(sassPath)
		if err != nil {
			return nil, err
		}
		dis, err = sass.ParseString(string(text))
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(sassPath), err)
		}
	} else {
		dis, err = sass.DecodeCUBIN(cubinBytes)
		if errors.Is(err, cuda.ErrUnsupported) {
			dis, err = (sass.NvdisasmSource{}).DisassembleCUBIN(cubinBytes)
		}
		if err != nil {
			return nil, fmt.Errorf("disassemble cubin: %w (pass -sass on toolkit-free hosts)", err)
		}
	}

	fn := dis.Function(k.Name)
	if fn == nil {
		return nil, fmt.Errorf("disassembly has no function %s", k.Name)
	}
	if err := verifyEncodings(ef.Section(".text."+k.Name), fn); err != nil {
		return nil, err
	}

	contract, err := im.Contract(fn, k.Name)
	if err != nil {
		return nil, err
	}
	accesses, err := sass.AlignedAccesses(fn, k)
	if err != nil && k.ParamBank != 0 {
		return nil, err
	}

	var reqAlign []int
	if contract.Effects != nil {
		for _, pe := range contract.Effects.Params {
			reqAlign = append(reqAlign, pe.Required())
		}
	}

	checkOffset0 := func(off int64) []string {
		var diags []string
		for _, a := range accesses {
			if a.ParamOrdinal == 0 && !a.Guarded && off%int64(a.Width) != 0 {
				diags = append(diags, fmt.Sprintf("param 0 offset %dB is not %d-byte aligned: %s at %s+%#x",
					off, a.Width, a.Opcode, k.Name, a.Address))
				return diags
			}
		}
		if contract.Effects != nil {
			for _, pe := range contract.Effects.Params {
				lp, ok := contract.Layout.Param(pe.Offset)
				if !ok || lp.Ordinal != 0 {
					continue
				}
				req := pe.Required()
				if req > 1 && off%int64(req) != 0 {
					msg := fmt.Sprintf("param 0 offset %dB is not %d-byte aligned", off, req)
					if pc, op, ok := firstParamFaultPC(fn, k, 0, req); ok {
						msg = fmt.Sprintf("%s: %s at %s+%#x", msg, op, k.Name, pc)
					}
					diags = append(diags, msg)
				}
			}
		}
		return diags
	}

	diags := checkOffset0(param0Offset)
	misaligned := checkOffset0(4)
	misalignedSummary := "not applicable (param 0 requires <= 4B alignment)"
	if len(misaligned) > 0 {
		misalignedSummary = "caught (" + misaligned[0] + ")"
	}

	// Static SASS bounded-equivalence self-parity (and cross-check against native
	// DecodeCUBIN when ISA tables are compiled in).
	otherFn := fn
	if nativeDis, nErr := sass.DecodeCUBIN(cubinBytes); nErr == nil {
		if nf := nativeDis.Function(k.Name); nf != nil {
			otherFn = nf
		}
	}
	eqRes := sass.CompareEquiv(fn, otherFn)

	devParity, err := checkDeviceParity(cubinBytes, k.Name, contract.Target.String(), runDevice, shape)
	switch {
	case errors.Is(err, errParityMismatch):
		devParity = "measured FAIL: " + err.Error()
		diags = append(diags, "device "+err.Error())
	case err != nil && !errors.Is(err, cuda.ErrHardwarePending):
		return nil, err
	}

	targetStr := contract.Target.String()
	if targetStr == "" {
		if t, tErr := sass.ReadTarget(bytes.NewReader(cubinBytes)); tErr == nil {
			targetStr = t.String()
		}
	}

	return &Verdict{
		Cubin:             filepath.Base(cubinPath),
		Kernel:            k.Name,
		Target:            targetStr,
		Registers:         k.Registers,
		ParamBytes:        k.ParamBytes,
		ParamCount:        len(k.Params),
		ReqNTID:           k.ReqNTID,
		RequiredAlign:     reqAlign,
		EncodingsVerified: true,
		ContractComplete:  contract.Complete(),
		LaunchOK:          len(diags) == 0,
		Diagnostics:       diags,
		MisalignedControl: misalignedSummary,
		SASSParity:        eqRes.Verdict.String(),
		DeviceParity:      devParity,
	}, nil
}

func firstParamFaultPC(fn *sass.Function, k elfinspect.Kernel, ord, width int) (uint64, string, bool) {
	for _, in := range fn.Instructions {
		if !strings.Contains(in.Opcode, fmt.Sprintf(".%d", width*8)) {
			continue
		}
		diag, err := sass.DiagnoseFaultPC(fn, in.Address, k, nil)
		if err == nil && diag.ParamOrdinal == ord {
			return in.Address, in.Opcode, true
		}
	}
	return 0, "", false
}

func verifyEncodings(sec interface{ Data() ([]byte, error) }, fn *sass.Function) error {
	if sec == nil {
		return fmt.Errorf("missing .text.%s section", fn.Name)
	}
	code, err := sec.Data()
	if err != nil {
		return err
	}
	if len(fn.Instructions)*16 != len(code) {
		return fmt.Errorf("SASS listing has %d instructions, .text.%s has %d", len(fn.Instructions), fn.Name, len(code)/16)
	}
	for i, in := range fn.Instructions {
		wantAddr := uint64(i) * 16
		if in.Address != wantAddr {
			return fmt.Errorf("%s[%d] address %#x, want %#x", fn.Name, i, in.Address, wantAddr)
		}
		if !in.Encoding.Present() {
			return fmt.Errorf("%s+%#x missing 16-byte encoding", fn.Name, in.Address)
		}
		b := in.Encoding.Bytes()
		if !bytes.Equal(code[wantAddr:wantAddr+16], b[:]) {
			return fmt.Errorf("%s+%#x encoding disagrees with .text.%s", fn.Name, in.Address, fn.Name)
		}
	}
	return nil
}

func checkDeviceParity(cubin []byte, kernelName, target string, runDevice bool, shape launchShape) (string, error) {
	if !runDevice {
		return "hardware-pending (pass -device under gpu-lock on " + target + ")", fmt.Errorf("live parity on %s: %w", target, cuda.ErrHardwarePending)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		return "", fmt.Errorf("-device requires an inherited gpu-lock lease: %w", err)
	}
	if err := driver.Load(""); err != nil {
		return "", fmt.Errorf("load CUDA driver: %w", err)
	}
	if err := driver.Init(0); err != nil {
		return "", fmt.Errorf("cuInit: %w", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return "", err
	}
	defer func() { _ = dev.Close() }()

	const n = 4096
	hostA := make([]float32, n)
	hostB := make([]float32, n)
	nanFill := make([]float32, n)
	nan := float32(math.NaN())
	for i := range n {
		hostA[i] = float32(i)*0.25 + 1.0
		hostB[i] = float32(i)*0.5 - 3.0
		nanFill[i] = nan
	}

	a, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return "", err
	}
	b, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return "", err
	}
	out, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return "", err
	}
	scratch, err := cuda.Alloc[uint8](dev, 64)
	if err != nil {
		return "", err
	}
	if err := a.CopyFromHost(hostA); err != nil {
		return "", err
	}
	if err := b.CopyFromHost(hostB); err != nil {
		return "", err
	}
	if err := out.CopyFromHost(nanFill); err != nil {
		return "", err
	}

	mod, err := cuda.LoadModule(dev, cubin)
	if err != nil {
		return "", err
	}
	fn, err := mod.Function(kernelName)
	if err != nil {
		return "", err
	}
	if err := dev.WithContext(func() error {
		grid := (n + shape.ElemsPerProgram - 1) / shape.ElemsPerProgram
		return cuda.RawKernel(fn.Raw()).Grid(uint32(grid), 1, 1).Block(uint32(shape.Threads), 1, 1).
			Launch(a, b, out, int32(n), scratch, scratch)
	}); err != nil {
		return "", err
	}
	got := make([]float32, n)
	if err := out.CopyToHost(got); err != nil {
		return "", err
	}
	for i := range n {
		want := hostA[i] + hostB[i]
		if math.Float32bits(got[i]) != math.Float32bits(want) {
			return "", fmt.Errorf("%w at [%d]: got %v, want %v", errParityMismatch, i, got[i], want)
		}
	}
	devName, _ := dev.Name()
	return fmt.Sprintf("measured PASS (%d float32 elements, 0 ULP on %s)", n, devName), nil
}
