package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

// CompileRequest describes one Tier 0 PTX-to-CUBIN compilation and
// disassembly request.
type CompileRequest struct {
	Entry        string
	PTX          string
	Arch         string
	MaxRegisters int
	OptLevel     int
}

// CompileArtifact holds the host-compiled CUBIN and in-memory ptxas/nvdisasm
// diagnostics produced by Tier 0.
type CompileArtifact struct {
	CUBIN       []byte
	PTXASLog    string
	SASSText    string
	Arch        string
	Tool        string
	CompileWall time.Duration
	DisasmWall  time.Duration
}

// Tier0Compiler compiles PTX to a CUBIN with verbose resource stats and
// disassembles SASS in memory.
type Tier0Compiler interface {
	CompileAndDisasm(ctx context.Context, req CompileRequest) (*CompileArtifact, error)
}

// Tier0Result summarizes the Tier 0 CPU gate verdict for one candidate.
type Tier0Result struct {
	Artifact     *CompileArtifact
	Report       sasslint.Report
	Status       string // "pass", "reject", or "compile_error"
	Findings     []string
	Registers    int
	Spills       int
	CallRelNoinc int
	SASSInsts    int
	Tier0MS      float64
	Err          error
}

// LocalToolchain invokes local ptxas and nvdisasm binaries in an ephemeral
// temporary directory that is deleted before returning.
type LocalToolchain struct {
	PTXAS    string
	NVDisasm string
}

// CompileAndDisasm runs ptxas -arch=<arch> -v (with optional --maxrregcount
// and --opt-level) and nvdisasm on the resulting CUBIN in memory.
func (t *LocalToolchain) CompileAndDisasm(ctx context.Context, req CompileRequest) (*CompileArtifact, error) {
	if ctx == nil {
		return nil, errors.New("tier0 compile: nil context")
	}
	if strings.TrimSpace(req.PTX) == "" {
		return nil, errors.New("tier0 compile: empty ptx")
	}
	arch := req.Arch
	if arch == "" {
		arch = "sm_121a"
	}
	ptxasBin := t.PTXAS
	if ptxasBin == "" {
		ptxasBin = findCUDABinary("ptxas")
	}
	nvdisasmBin := t.NVDisasm
	if nvdisasmBin == "" {
		nvdisasmBin = findCUDABinary("nvdisasm")
	}

	dir, err := os.MkdirTemp("", "optloop-t0-")
	if err != nil {
		return nil, fmt.Errorf("tier0 tempdir: %w", err)
	}
	defer os.RemoveAll(dir)

	ptxPath := filepath.Join(dir, "input.ptx")
	cubinPath := filepath.Join(dir, "out.cubin")
	if err := os.WriteFile(ptxPath, []byte(req.PTX), 0o600); err != nil {
		return nil, fmt.Errorf("tier0 write ptx: %w", err)
	}

	args := []string{"-arch=" + arch, "-v"}
	if req.MaxRegisters > 0 {
		args = append(args, "--maxrregcount="+strconv.Itoa(req.MaxRegisters))
	}
	if req.OptLevel > 0 {
		args = append(args, "--opt-level="+strconv.Itoa(req.OptLevel))
	}
	args = append(args, "-o", cubinPath, ptxPath)

	t0 := time.Now()
	cmd := exec.CommandContext(ctx, ptxasBin, args...)
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	if err := cmd.Run(); err != nil {
		logText := strings.TrimSpace(errBuf.String())
		if logText == "" {
			logText = strings.TrimSpace(outBuf.String())
		}
		return nil, fmt.Errorf("ptxas %s: %w (%s)", strings.Join(args, " "), err, logText)
	}
	compileWall := time.Since(t0)

	cubin, err := os.ReadFile(cubinPath)
	if err != nil {
		return nil, fmt.Errorf("tier0 read cubin: %w", err)
	}
	ptxasLog := errBuf.String()
	if strings.TrimSpace(ptxasLog) == "" {
		ptxasLog = outBuf.String()
	}

	t1 := time.Now()
	dcmd := exec.CommandContext(ctx, nvdisasmBin, cubinPath)
	var sassOut, sassErr bytes.Buffer
	dcmd.Stdout = &sassOut
	dcmd.Stderr = &sassErr
	if err := dcmd.Run(); err != nil {
		return nil, fmt.Errorf("nvdisasm: %w (%s)", err, strings.TrimSpace(sassErr.String()))
	}
	disasmWall := time.Since(t1)

	return &CompileArtifact{
		CUBIN:       cubin,
		PTXASLog:    ptxasLog,
		SASSText:    sassOut.String(),
		Arch:        arch,
		Tool:        ptxcubin.PTXAS,
		CompileWall: compileWall,
		DisasmWall:  disasmWall,
	}, nil
}

func findCUDABinary(name string) string {
	var dirs []string
	if home := os.Getenv("CUDA_HOME"); home != "" {
		dirs = append(dirs, filepath.Join(home, "bin"))
	}
	if path := os.Getenv("CUDA_PATH"); path != "" {
		dirs = append(dirs, filepath.Join(path, "bin"))
	}
	dirs = append(dirs, "/usr/local/cuda/bin", "/usr/local/cuda-13.4/bin", "/usr/local/cuda-13.0/bin", "/usr/local/cuda-12.8/bin")
	for _, dir := range dirs {
		cand := filepath.Join(dir, name)
		if _, err := os.Stat(cand); err == nil {
			return cand
		}
	}
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	return name
}

// RunTier0 compiles and disassembles req, then evaluates sasslint.LintText
// against the target kernel.
func RunTier0(ctx context.Context, compiler Tier0Compiler, req CompileRequest, blockThreads int) Tier0Result {
	start := time.Now()
	art, err := compiler.CompileAndDisasm(ctx, req)
	elapsedMS := float64(time.Since(start).Microseconds()) / 1000.0
	if err != nil {
		return Tier0Result{
			Status:  "compile_error",
			Tier0MS: elapsedMS,
			Err:     err,
		}
	}

	reports := sasslint.LintText(req.Arch, art.PTXASLog, art.SASSText, sasslint.WithBlockThreads(blockThreads))
	var matched *sasslint.Report
	for i := range reports {
		if req.Entry == "" || reports[i].Kernel == req.Entry {
			matched = &reports[i]
			break
		}
	}
	if matched == nil && len(reports) > 0 {
		matched = &reports[0]
	}

	res := Tier0Result{
		Artifact: art,
		Status:   "pass",
		Tier0MS:  elapsedMS,
	}
	if matched == nil {
		res.Status = "reject"
		res.Findings = []string{fmt.Sprintf("no sasslint report parsed for entry %q", req.Entry)}
		return res
	}
	res.Report = *matched
	if matched.PTXAS != nil {
		res.Registers = matched.PTXAS.Registers
		res.Spills = matched.PTXAS.TotalSpillBytes()
	}
	if matched.SASS != nil {
		res.CallRelNoinc = matched.SASS.CallRelNoinc
		res.SASSInsts = matched.SASS.Instructions
	}

	blocking := false
	if matched.PTXAS != nil && matched.PTXAS.HasSpills() {
		blocking = true
	}
	for _, f := range matched.Findings {
		res.Findings = append(res.Findings, fmt.Sprintf("%s(%s): %s", f.Rule, f.Severity, f.Message))
		if f.Severity == sasslint.SeverityError {
			blocking = true
		}
	}
	if blocking {
		res.Status = "reject"
	}
	return res
}

// artifactCache bridges Tier 0 compilation into hotswap.PTXCompiler and
// hotswap.SASSDisassembler so PushPTXWithAdmission reuses the exact CUBIN
// (including --opt-level and --maxrregcount) and ptxas/SASS logs without
// re-running ptxas or nvdisasm.
type artifactCache struct {
	mu      sync.Mutex
	byPTX   map[string]*CompileArtifact
	byCubin map[string]*CompileArtifact
}

func newArtifactCache() *artifactCache {
	return &artifactCache{
		byPTX:   make(map[string]*CompileArtifact),
		byCubin: make(map[string]*CompileArtifact),
	}
}

func (c *artifactCache) Put(ptx string, art *CompileArtifact) {
	if c == nil || art == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.byPTX[ptx] = art
	c.byCubin[string(art.CUBIN)] = art
}

// CompilePTX implements hotswap.PTXCompiler by returning the cached Tier 0
// CUBIN for ptx.
func (c *artifactCache) CompilePTX(_ context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error) {
	c.mu.Lock()
	art := c.byPTX[string(ptx)]
	c.mu.Unlock()
	if art == nil {
		return nil, fmt.Errorf("optloop cache miss for ptx (%d bytes, arch=%s)", len(ptx), opt.Arch)
	}
	return &ptxcubin.Result{
		CUBIN: art.CUBIN,
		Arch:  art.Arch,
		Tool:  art.Tool,
		Log:   art.PTXASLog,
	}, nil
}

// Disasm implements hotswap.SASSDisassembler by returning the cached ptxas
// and nvdisasm logs for cubin.
func (c *artifactCache) Disasm(_ context.Context, _ string, cubin []byte) (string, string, error) {
	c.mu.Lock()
	art := c.byCubin[string(cubin)]
	c.mu.Unlock()
	if art == nil {
		return "", "", errors.New("optloop cache miss for cubin disassembly")
	}
	return art.PTXASLog, art.SASSText, nil
}

var _ hotswap.PTXCompiler = (*artifactCache)(nil)
