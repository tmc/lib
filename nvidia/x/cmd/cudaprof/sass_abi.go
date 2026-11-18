package main

import (
	"bytes"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"text/tabwriter"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

const sassABIUsage = "usage: cudaprof sass-abi [-json] [-kernel NAME] [-params SIZES] [-param-bytes N] [-smem N] [-regs N] [-block DIM] <file.cubin>"

// HostLaunchSpec describes host-side expectations for a CUDA kernel launch.
type HostLaunchSpec struct {
	KernelName     string
	ParamSizes     []int
	ParamBytes     int
	SharedMemLimit int
	MaxRegs        int
	BlockDim       [3]int
}

// CheckLaunchABI compares host-side launch expectations against ELF metadata.
func CheckLaunchABI(host HostLaunchSpec, k elfinspect.Kernel) []string {
	var errs []string
	if host.ParamBytes > 0 && k.ParamBytes > 0 && host.ParamBytes != k.ParamBytes {
		errs = append(errs, fmt.Sprintf("kernel %s: host param bytes %d != cubin EIATTR_CBANK_PARAM_SIZE %d",
			k.Name, host.ParamBytes, k.ParamBytes))
	}
	if len(host.ParamSizes) > 0 && len(k.Params) > 0 {
		if len(host.ParamSizes) != len(k.Params) {
			errs = append(errs, fmt.Sprintf("kernel %s: host passes %d params, cubin .nv.info has %d",
				k.Name, len(host.ParamSizes), len(k.Params)))
		} else {
			for i, want := range host.ParamSizes {
				got := k.Params[i].Size
				if want != got {
					errs = append(errs, fmt.Sprintf("kernel %s param #%d: host size %dB != cubin EIATTR_KPARAM_INFO size %dB (offset %#x)",
						k.Name, k.Params[i].Ordinal, want, got, k.Params[i].Offset))
				}
			}
		}
	}
	if host.SharedMemLimit > 0 && k.SharedBytes > host.SharedMemLimit {
		errs = append(errs, fmt.Sprintf("kernel %s: static .nv.shared.%s (%dB) exceeds host shared-memory limit (%dB)",
			k.Name, k.Name, k.SharedBytes, host.SharedMemLimit))
	}
	if host.MaxRegs > 0 && k.Registers > host.MaxRegs {
		errs = append(errs, fmt.Sprintf("kernel %s: cubin EIATTR_REGCOUNT=%d exceeds host register limit %d",
			k.Name, k.Registers, host.MaxRegs))
	}
	if k.ReqNTID != [3]int{} && host.BlockDim != [3]int{} && host.BlockDim != k.ReqNTID {
		errs = append(errs, fmt.Sprintf("kernel %s: host block %v != cubin EIATTR_REQNTID %v",
			k.Name, host.BlockDim, k.ReqNTID))
	}
	return errs
}

// ABIKernelReport describes the launch ABI verification result for one kernel.
type ABIKernelReport struct {
	Kernel      string   `json:"kernel"`
	Registers   int      `json:"registers"`
	SharedBytes int      `json:"shared_bytes"`
	ParamBytes  int      `json:"param_bytes"`
	ReqNTID     [3]int   `json:"req_ntid"`
	Status      string   `json:"status"`
	Mismatches  []string `json:"mismatches,omitempty"`
}

func runSASSABICommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-abi", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	kernelFlag := fs.String("kernel", "", "kernel name filter")
	paramsFlag := fs.String("params", "", "expected param sizes, comma-separated (e.g. 8,8,4)")
	paramBytesFlag := fs.Int("param-bytes", 0, "expected total param bytes")
	smemFlag := fs.Int("smem", 0, "max shared memory limit")
	regsFlag := fs.Int("regs", 0, "max register count limit")
	blockFlag := fs.String("block", "", "expected block dim X,Y,Z or X")
	jsonFlag := fs.Bool("json", false, "emit structured JSON")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassABIUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-abi: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(sassABIUsage)
	}

	data, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("cudaprof: sass-abi: read %s: %w", fs.Arg(0), err)
	}
	if !bytes.HasPrefix(data, []byte("\x7fELF")) {
		clean := strings.Join(strings.Fields(string(data)), "")
		if decoded, err := hex.DecodeString(clean); err == nil && bytes.HasPrefix(decoded, []byte("\x7fELF")) {
			data = decoded
		}
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("cudaprof: sass-abi: open cubin %s: %w", fs.Arg(0), err)
	}
	defer ef.Close()

	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-abi: inspect kernels %s: %w", fs.Arg(0), err)
	}
	if len(kernels) == 0 {
		return fmt.Errorf("cudaprof: sass-abi: no kernels found in %s", fs.Arg(0))
	}

	var hostSpec HostLaunchSpec
	hostSpec.KernelName = *kernelFlag
	hostSpec.ParamBytes = *paramBytesFlag
	hostSpec.SharedMemLimit = *smemFlag
	hostSpec.MaxRegs = *regsFlag
	if *paramsFlag != "" {
		for _, part := range strings.Split(*paramsFlag, ",") {
			n, err := strconv.Atoi(strings.TrimSpace(part))
			if err != nil {
				return fmt.Errorf("cudaprof: sass-abi: invalid -params %q: %w", *paramsFlag, err)
			}
			hostSpec.ParamSizes = append(hostSpec.ParamSizes, n)
		}
	}
	if *blockFlag != "" {
		parts := strings.Split(*blockFlag, ",")
		if len(parts) == 1 {
			x, err := strconv.Atoi(strings.TrimSpace(parts[0]))
			if err != nil {
				return fmt.Errorf("cudaprof: sass-abi: invalid -block %q: %w", *blockFlag, err)
			}
			hostSpec.BlockDim = [3]int{x, 1, 1}
		} else if len(parts) == 3 {
			for i := 0; i < 3; i++ {
				v, err := strconv.Atoi(strings.TrimSpace(parts[i]))
				if err != nil {
					return fmt.Errorf("cudaprof: sass-abi: invalid -block %q: %w", *blockFlag, err)
				}
				hostSpec.BlockDim[i] = v
			}
		} else {
			return fmt.Errorf("cudaprof: sass-abi: invalid -block %q (want X or X,Y,Z)", *blockFlag)
		}
	}

	var reports []ABIKernelReport
	failCount := 0
	foundKernel := false

	for _, k := range kernels {
		if *kernelFlag != "" && k.Name != *kernelFlag {
			continue
		}
		foundKernel = true
		errs := CheckLaunchABI(hostSpec, k)
		status := "PASS"
		if len(errs) > 0 {
			status = "FAIL"
			failCount++
		}
		reports = append(reports, ABIKernelReport{
			Kernel:      k.Name,
			Registers:   k.Registers,
			SharedBytes: k.SharedBytes,
			ParamBytes:  k.ParamBytes,
			ReqNTID:     k.ReqNTID,
			Status:      status,
			Mismatches:  errs,
		})
	}

	if *kernelFlag != "" && !foundKernel {
		return fmt.Errorf("cudaprof: sass-abi: kernel %q not found in %s", *kernelFlag, fs.Arg(0))
	}

	if *jsonFlag {
		if err := writeSASSJSON(stdout, reports); err != nil {
			return err
		}
	} else {
		tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
		fmt.Fprintln(tw, "KERNEL\tREGISTERS\tSHARED_BYTES\tPARAM_BYTES\tREQNTID\tSTATUS\tDETAILS")
		for _, rep := range reports {
			details := "clean"
			if len(rep.Mismatches) > 0 {
				details = strings.Join(rep.Mismatches, "; ")
			}
			fmt.Fprintf(tw, "%s\t%d\t%d\t%d\t%v\t%s\t%s\n",
				rep.Kernel, rep.Registers, rep.SharedBytes, rep.ParamBytes, rep.ReqNTID, rep.Status, details)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	if failCount > 0 {
		return fmt.Errorf("cudaprof: sass-abi: %d kernel(s) failed launch ABI verification", failCount)
	}
	return nil
}
