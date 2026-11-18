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
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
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
	os.Exit(runMain(os.Args[1:], os.Stdout, os.Stderr))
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

	lp := kernelcheck.LaunchParams{
		ElemsPerProgram: *elemsFlag,
		Threads:         *threadsFlag,
		Offset:          int(*offsetFlag),
	}
	v, err := evaluateCubin(cubinPath, sassPath, *deviceFlag, lp)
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
		return cubinFlag, kernelcheck.ResolveSASSSidecar(cubinFlag, sassFlag), nil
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
	return kernelcheck.ReadCubin(path)
}

func evaluateCubin(cubinPath, sassPath string, runDevice bool, lp kernelcheck.LaunchParams) (*Verdict, error) {
	lc := lp.LaunchContract()
	cubinBytes, st, err := kernelcheck.CheckStaticFiles(cubinPath, sassPath, "", lc)
	if err != nil {
		return nil, err
	}

	diags := slices.Clone(st.Diagnostics)
	launchOK := st.Facts.LaunchOK
	devParity := "hardware-pending (pass -device under gpu-lock on " + st.Target + ")"
	if runDevice {
		corr, devInfo, err := kernelcheck.CheckDeviceParity(
			context.Background(),
			cubinBytes,
			st.Kernel,
			lc,
			receipt.InputSpec{
				Generator: kernelcheck.GeneratorModularF32V1,
				Seed:      0,
				N:         4096,
				DType:     "f32",
			},
			receipt.Tolerance{Mode: receipt.ToleranceBitExact},
		)
		if err != nil {
			return nil, err
		}
		if corr.Verdict == receipt.Pass {
			devParity = fmt.Sprintf("measured PASS (%d float32 elements, 0 ULP on %s)", corr.Input.N, devInfo.Name)
		} else {
			devParity = "measured FAIL: " + corr.Detail
			diags = append(diags, "device "+corr.Detail)
			launchOK = false
		}
	}

	return &Verdict{
		Cubin:             filepath.Base(cubinPath),
		Kernel:            st.Kernel,
		Target:            st.Target,
		Registers:         st.Facts.Registers,
		ParamBytes:        st.Facts.ParamBytes,
		ParamCount:        st.Facts.ParamCount,
		ReqNTID:           st.Facts.ReqNTID,
		RequiredAlign:     st.Facts.RequiredAlign,
		EncodingsVerified: st.Facts.EncodingsVerified,
		ContractComplete:  st.Facts.ContractComplete,
		LaunchOK:          launchOK,
		Diagnostics:       diags,
		MisalignedControl: st.Facts.MisalignedControl,
		SASSParity:        st.Facts.SASSParity,
		DeviceParity:      devParity,
	}, nil
}
