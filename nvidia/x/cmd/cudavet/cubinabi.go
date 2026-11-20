package main

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/tools/go/analysis"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// HostLaunchSpec describes the host-side expectations for a CUDA kernel launch.
type HostLaunchSpec struct {
	KernelName     string
	ParamSizes     []int  // expected parameter sizes in ordinal order, if non-empty
	ParamBytes     int    // expected total parameter buffer bytes, if > 0
	SharedMemLimit int    // host-declared shared memory budget in bytes, if > 0
	MaxRegs        int    // host-declared register ceiling per thread, if > 0
	BlockDim       [3]int // host block shape, if non-zero
	PDL            bool   // check SASS CFG.LoadsBeforeWait for PDL safety
}

// CheckLaunchABI compares host-side launch expectations against the ELF metadata
// decoded from .nv.info and .nv.shared.<kernel> by [elfinspect.Kernels].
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

var cubinABIAnalyzer = &analysis.Analyzer{
	Name: "cubinabi",
	Doc:  "check host launch declarations against .nv.info metadata in a referenced cubin",
	Run:  runCubinABI,
}

func runCubinABI(pass *analysis.Pass) (any, error) {
	for _, f := range pass.Files {
		fileDir := filepath.Dir(pass.Fset.File(f.Pos()).Name())
		for _, cg := range f.Comments {
			for _, c := range cg.List {
				checkCubinComment(pass, fileDir, c)
			}
		}
	}
	return nil, nil
}

// checkCubinComment parses directives of the form:
//
//	//cuda:cubin path/to/file.cubin kernel=name params=8,8,4 smem=4096 regs=64
func checkCubinComment(pass *analysis.Pass, fileDir string, c *ast.Comment) {
	const prefix = "//cuda:cubin "
	if !strings.HasPrefix(c.Text, prefix) {
		return
	}
	fields := strings.Fields(strings.TrimPrefix(c.Text, prefix))
	if len(fields) == 0 {
		return
	}
	cubinPath := fields[0]
	if !filepath.IsAbs(cubinPath) {
		cubinPath = filepath.Join(fileDir, cubinPath)
	}
	var spec HostLaunchSpec
	for _, kv := range fields[1:] {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		switch k {
		case "kernel":
			spec.KernelName = v
		case "params":
			for _, part := range strings.Split(v, ",") {
				if n, err := strconv.Atoi(strings.TrimSpace(part)); err == nil {
					spec.ParamSizes = append(spec.ParamSizes, n)
				}
			}
		case "smem":
			spec.SharedMemLimit, _ = strconv.Atoi(v)
		case "regs":
			spec.MaxRegs, _ = strconv.Atoi(v)
		}
	}
	data, err := readCubin(cubinPath)
	if err != nil {
		reportCubin(pass, c.Pos(), fmt.Sprintf("read %s: %v", cubinPath, err))
		return
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		reportCubin(pass, c.Pos(), fmt.Sprintf("open %s: %v", cubinPath, err))
		return
	}
	defer ef.Close()
	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		reportCubin(pass, c.Pos(), fmt.Sprintf("decode %s: %v", cubinPath, err))
		return
	}
	var matched *elfinspect.Kernel
	for i := range kernels {
		if spec.KernelName == "" || kernels[i].Name == spec.KernelName {
			matched = &kernels[i]
			break
		}
	}
	if matched == nil {
		reportCubin(pass, c.Pos(), fmt.Sprintf("kernel %q not found in %s", spec.KernelName, cubinPath))
		return
	}
	for _, msg := range CheckLaunchABI(spec, *matched) {
		reportCubin(pass, c.Pos(), msg)
	}
}

func reportCubin(pass *analysis.Pass, pos token.Pos, msg string) {
	pass.Reportf(pos, "cubinabi: %s", msg)
}
