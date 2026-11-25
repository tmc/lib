package hostemu

import (
	"context"
	_ "embed"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// CLCHeaderFile is the filename of the Blackwell clusterlaunchcontrol host
// emulation C++ header.
const CLCHeaderFile = "clc.h"

//go:embed clc.h
var clcHeader string

// CLCHeader returns the C++ header implementing Blackwell sm_100a
// clusterlaunchcontrol (try_cancel / query_cancel) host emulation and async
// mbarrier hazard detection.
func CLCHeader() string {
	return clcHeader
}

var reCLCGlobalKernel = regexp.MustCompile(`__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)`)

// CLCLaunch describes the physical 1D grid and the logical tiles it must cover.
// ActiveCTAs reserves the first resident CTAs; remaining physical CTAs may be
// canceled. ClusterSize defaults to one. CheckCoverage requires the kernel to
// call eg_emu_clc_record_tile once at each logical tile's output.
type CLCLaunch struct {
	GridCTAs, ActiveCTAs, TotalTiles int
	ClusterSize                      int
	CheckCoverage                    bool
}

// RunWithCLC emulates a full-grid, single-CTA CLC launch and checks coverage.
func RunWithCLC(ctx context.Context, src string, activeCTAs, totalTiles int, block Dim3, sharedBytes int, args ...Arg) error {
	return RunWithCLCGrid(ctx, src, CLCLaunch{
		GridCTAs: totalTiles, ActiveCTAs: min(activeCTAs, totalTiles), TotalTiles: totalTiles, CheckCoverage: true,
	}, block, sharedBytes, args...)
}

// RunWithCLCGrid runs the supplied kernel with explicit physical launch geometry.
func RunWithCLCGrid(ctx context.Context, src string, launch CLCLaunch, block Dim3, sharedBytes int, args ...Arg) error {
	if launch.ClusterSize == 0 {
		launch.ClusterSize = 1
	}
	if launch.ClusterSize < 1 || launch.ClusterSize > 16 || launch.GridCTAs < 1 || launch.GridCTAs > math.MaxInt32 || launch.TotalTiles < 1 || launch.TotalTiles > math.MaxInt32 ||
		launch.ActiveCTAs < 1 || launch.ActiveCTAs > launch.GridCTAs ||
		launch.GridCTAs%launch.ClusterSize != 0 || launch.ActiveCTAs%launch.ClusterSize != 0 {
		return fmt.Errorf("cudahostemu: invalid CLC geometry %+v", launch)
	}

	threads := 1
	for _, dim := range [...]int{block.X, block.Y, block.Z} {
		dim = max(1, dim)
		if dim > 1024/threads {
			return fmt.Errorf("cudahostemu: invalid CLC block %+v", block)
		}
		threads *= dim
	}

	dir, err := os.MkdirTemp("", "cudahostemu-clc-*")
	if err != nil {
		return fmt.Errorf("clc temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, CLCHeaderFile), []byte(clcHeader), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", CLCHeaderFile, err)
	}

	launchStmt, bufs, argToBuf, err := buildCLCLaunch(src, launch, block, sharedBytes, args)
	if err != nil {
		return err
	}

	var fullSrc strings.Builder
	fullSrc.WriteString("#include \"" + CLCHeaderFile + "\"\n")
	fullSrc.WriteString("#line 1 \"source\"\n")
	fullSrc.WriteString(src)

	res, err := Run(ctx, dir, Program{
		Source:  fullSrc.String(),
		Launch:  launchStmt,
		Buffers: bufs,
	})
	if err != nil {
		return err
	}

	for argIdx, bufName := range argToBuf {
		if out, ok := res[bufName]; ok && len(args[argIdx].Data) > 0 {
			copy(args[argIdx].Data, out)
		}
	}
	return nil
}

func buildCLCLaunch(src string, launch CLCLaunch, block Dim3, sharedBytes int, args []Arg) (string, []Buffer, map[int]string, error) {
	var bufs []Buffer
	var callArgs []string
	argToBuf := make(map[int]string)

	for i, a := range args {
		if a.Expr != "" && a.CType == "" && a.Data == nil && a.Size == 0 {
			callArgs = append(callArgs, a.Expr)
			continue
		}
		name := a.Name
		if name == "" {
			name = fmt.Sprintf("cudahostemu_clc_arg_%d", i)
		}
		ctype := a.CType
		if ctype == "" {
			ctype = "uint8_t"
		}
		data := a.Data
		if len(data) == 0 {
			sz := a.Size
			if sz <= 0 {
				sz = 4096
			}
			data = make([]byte, sz)
		}
		bufs = append(bufs, Buffer{Name: name, CType: ctype, Data: data})
		callArgs = append(callArgs, name)
		argToBuf[i] = name
	}

	kernelName, params := findCLCKernelSignature(src)
	if kernelName == "" {
		return "", nil, nil, fmt.Errorf("cudahostemu: no __global__ kernel found in source")
	}

	if len(args) == 0 && len(params) > 0 {
		for i, p := range params {
			if strings.Contains(p, "*") {
				name := fmt.Sprintf("cudahostemu_clc_auto_%d", i)
				ctype := extractBaseCType(p)
				bufs = append(bufs, Buffer{Name: name, CType: ctype, Data: make([]byte, 65536)})
				callArgs = append(callArgs, name)
			} else {
				callArgs = append(callArgs, "{}")
			}
		}
	}

	bx := block.X
	if bx <= 0 {
		bx = 1
	}
	by := block.Y
	if by <= 0 {
		by = 1
	}
	bz := block.Z
	if bz <= 0 {
		bz = 1
	}
	smem := sharedBytes
	if smem < 0 {
		smem = 0
	}

	argSuffix := ""
	if len(callArgs) > 0 {
		argSuffix = ", " + strings.Join(callArgs, ", ")
	}
	launchStmt := fmt.Sprintf(
		"eg_emu_clc_launch(dim3(%d, 1, 1), dim3(%d, %d, %d), %d, %d, %d, %d, %t, %s%s)",
		launch.GridCTAs, bx, by, bz, smem, launch.ActiveCTAs, launch.TotalTiles, launch.ClusterSize, launch.CheckCoverage, kernelName, argSuffix,
	)
	return launchStmt, bufs, argToBuf, nil
}

func findCLCKernelSignature(src string) (string, []string) {
	matches := reCLCGlobalKernel.FindAllStringSubmatch(src, -1)
	for _, m := range matches {
		name := m[1]
		rawParams := strings.TrimSpace(m[2])
		if rawParams == "" || rawParams == "void" {
			return name, nil
		}
		parts := strings.Split(rawParams, ",")
		params := make([]string, 0, len(parts))
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p != "" {
				params = append(params, p)
			}
		}
		return name, params
	}
	return "", nil
}
