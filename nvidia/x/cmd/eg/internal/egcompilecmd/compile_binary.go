package egcompilecmd

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

type aotCompiler struct {
	name, path, digest, version string
}

func compileBinaryPack(files map[string][]byte, plan *aotPlan, opts compileOptions) error {
	configured := map[string]string{"cuda": opts.nvcc, "tileir": opts.tileiras}
	names := map[string]string{"cuda": "nvcc", "tileir": "tileiras"}
	tools := make(map[string]aotCompiler)
	for _, src := range plan.Artifacts {
		name, ok := names[src.Kind]
		if !ok {
			continue
		}
		if _, ok := tools[src.Kind]; !ok {
			tool, err := resolveAOTCompiler(name, configured[src.Kind])
			if err != nil {
				return err
			}
			tools[src.Kind] = tool
		}
	}
	if len(tools) == 0 {
		return errors.New("-compile requires emitted CUDA or Tile IR sources")
	}
	scratch, err := os.MkdirTemp("", "eg-binary-pack-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(scratch)
	date := time.Now().UTC().Format(time.RFC3339Nano)
	for _, v := range plan.Variants {
		raw := files[v.ReceiptPath]
		var sources aotSourceReceipt
		if err := json.Unmarshal(raw, &sources); err != nil {
			return fmt.Errorf("read source receipt %s: %w", v.Name, err)
		}
		for _, src := range sources.Sources {
			tool, ok := tools[src.Kind]
			if !ok {
				return fmt.Errorf("unknown compiler for %s", src.Kind)
			}
			launch := sources.Launch
			if src.Kind == "cuda" && sources.CUDALaunch != nil {
				launch = *sources.CUDALaunch
			}
			stem := v.Name
			if len(sources.Sources) > 1 {
				stem += "." + src.Kind
			}
			payload := files[src.Path]
			if len(payload) != src.Bytes || sha256Hex(payload) != src.SHA256 {
				return fmt.Errorf("source bytes differ from receipt for %s", stem)
			}
			version := tileir.DefaultBytecodeVersion
			if v.Collective != nil && v.Collective.TileIRVersion != (tileir.BytecodeVersion{}) {
				version = v.Collective.TileIRVersion
			}
			image, err := tool.compile(scratch, sources.Target, filepath.Base(src.Path), payload, version)
			if err != nil {
				return fmt.Errorf("compile %s: %w", stem, err)
			}
			artifact, facts, detail, err := compiledAOTArtifact(image, sources.Target, src, launch)
			if err != nil {
				return fmt.Errorf("inspect compiled %s: %w", stem, err)
			}
			r := receipt.Receipt{
				Format: receipt.FormatVersion, CreatedAt: date, Scope: receipt.ScopeIsolatedKernel,
				Verdict: receipt.Fail, Baseline: artifact, Candidate: artifact,
				Checks: []receipt.Check{{Name: "aot-compile", DefinitionDigest: receipt.DigestBytes(raw),
					Tool: tool.name, ToolSHA256: tool.digest, Verdict: receipt.Pass, Detail: detail}},
				Extensions: receipt.Extensions{NVIDIA: &receipt.NVIDIAExtension{
					SMTarget: sources.Target, ToolkitVersion: tool.version, Baseline: facts, Candidate: facts,
				}},
			}
			data, err := r.MarshalIndent()
			if err != nil {
				return fmt.Errorf("emit runtime receipt %s: %w", stem, err)
			}
			files["cubin/"+stem+".cubin"] = image
			files["receipts/"+stem+".runtime.kernelreceipt.json"] = data
		}
	}
	return nil
}

func resolveAOTCompiler(name, configured string) (aotCompiler, error) {
	if configured == "" {
		configured = name
	}
	path, err := exec.LookPath(configured)
	if err != nil {
		return aotCompiler{}, fmt.Errorf("find %s for -compile: %w", name, err)
	}
	path, err = filepath.Abs(path)
	if err != nil {
		return aotCompiler{}, err
	}
	path, err = filepath.EvalSymlinks(path)
	if err != nil {
		return aotCompiler{}, err
	}
	b, err := readAOTCompilerFile(path, 256<<20)
	if err != nil {
		return aotCompiler{}, fmt.Errorf("read %s: %w", name, err)
	}
	out, err := runAOTCompiler(path, "--version")
	if err != nil {
		return aotCompiler{}, fmt.Errorf("read %s version: %w", name, err)
	}
	version := strings.Join(strings.Fields(out), " ")
	if version == "" || len(version) > 4096 {
		return aotCompiler{}, fmt.Errorf("invalid %s version output", name)
	}
	return aotCompiler{name, path, receipt.DigestBytes(b), version}, nil
}

func (t aotCompiler) compile(dir, target, name string, src []byte, version tileir.BytecodeVersion) ([]byte, error) {
	if len(src) == 0 {
		return nil, errors.New("source is empty")
	}
	if t.name == "tileiras" {
		mod, err := tileir.ParseBytes(src)
		if err != nil {
			return nil, fmt.Errorf("parse emitted Tile IR: %w", err)
		}
		src, err = mod.EncodeBytecodeVersion(version)
		if err != nil {
			return nil, fmt.Errorf("encode emitted Tile IR: %w", err)
		}
		name = strings.TrimSuffix(name, ".tileir") + ".tilebc"
	}
	input, output := filepath.Join(dir, name), filepath.Join(dir, "output.cubin")
	if err := os.WriteFile(input, src, 0600); err != nil {
		return nil, err
	}
	if err := os.Remove(output); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	args := []string{"-cubin", "-arch=" + target, "-o", output, input}
	if t.name == "tileiras" {
		arch, err := sass.ParseTarget(target)
		if err != nil {
			return nil, err
		}
		args = []string{fmt.Sprintf("--gpu-name=sm_%d", arch.SM), "--opt-level=3", "-o", output, input}
	}
	if _, err := runAOTCompiler(t.path, args...); err != nil {
		return nil, err
	}
	b, err := readAOTCompilerFile(t.path, 256<<20)
	if err != nil || receipt.DigestBytes(b) != t.digest {
		return nil, fmt.Errorf("%s changed during compilation", t.name)
	}
	return readAOTCompilerFile(output, 64<<20)
}

func runAOTCompiler(path string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, path, args...)
	cmd.WaitDelay = time.Second
	var output aotCompilerOutput
	cmd.Stdout, cmd.Stderr = &output, &output
	err := cmd.Run()
	if err != nil {
		return "", fmt.Errorf("%s: %w: %s", filepath.Base(path), err, strings.TrimSpace(output.String()))
	}
	if output.full {
		return "", errors.New("compiler output exceeds 64 KiB")
	}
	return output.String(), nil
}

type aotCompilerOutput struct {
	bytes.Buffer
	full bool
}

func (b *aotCompilerOutput) Write(p []byte) (int, error) {
	n := len(p)
	if remaining := 64<<10 - b.Len(); n > remaining {
		b.full = true
		p = p[:remaining]
	}
	b.Buffer.Write(p)
	return n, nil
}

func readAOTCompilerFile(path string, limit int64) ([]byte, error) {
	before, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !before.Mode().IsRegular() {
		return nil, errors.New("expected a regular compiler file")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, before) || !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > limit {
		return nil, errors.New("expected a bounded nonempty regular compiler file")
	}
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err == nil && (len(b) == 0 || int64(len(b)) > limit) {
		err = errors.New("invalid compiler file size")
	}
	return b, err
}

func compiledAOTArtifact(image []byte, target string, src artifactRecord, launch sourceLaunch) (receipt.KernelArtifact, receipt.NVIDIAKernelFacts, string, error) {
	var a receipt.KernelArtifact
	var facts receipt.NVIDIAKernelFacts
	f, err := cudaelf.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return a, facts, "", err
	}
	defer f.Close()
	section := f.Section(".text." + launch.Entry)
	if f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB || f.Machine != elf.EM_CUDA || f.Type != elf.ET_EXEC ||
		section == nil || section.Type != elf.SHT_PROGBITS || section.Size == 0 || section.Flags&elf.SHF_EXECINSTR == 0 {
		return a, facts, "", fmt.Errorf("expected an executable CUDA ELF with entry %q", launch.Entry)
	}
	if _, err := section.Data(); err != nil {
		return a, facts, "", err
	}
	want, err := sass.ParseTarget(target)
	if err != nil {
		return a, facts, "", err
	}
	sm, err := cudaelf.Arch(bytes.NewReader(image))
	if err != nil || sm != want.SM {
		return a, facts, "", fmt.Errorf("CUDA ELF target sm_%d differs from %s", sm, target)
	}
	observed, err := sass.ReadTarget(bytes.NewReader(image))
	allowed := err == nil && observed == want
	if src.Kind == "tileir" {
		allowed = allowed || errors.Is(err, sass.ErrNoTargetOption) || (err == nil && observed.SM == want.SM && observed.Suffix == "")
	}
	if !allowed {
		return a, facts, "", fmt.Errorf("CUDA ELF compiler target %v disagrees with %s: %v", observed, target, err)
	}
	kernels, err := cudaelf.Kernels(f)
	if err != nil {
		return a, facts, "", err
	}
	i := slices.IndexFunc(kernels, func(k cudaelf.Kernel) bool { return k.Name == launch.Entry })
	if i < 0 || slices.ContainsFunc(kernels[i+1:], func(k cudaelf.Kernel) bool { return k.Name == launch.Entry }) {
		return a, facts, "", fmt.Errorf("missing or ambiguous CUDA entry %q", launch.Entry)
	}
	k := kernels[i]
	lc, err := compiledAOTLaunch(launch, k)
	if err != nil {
		return a, facts, "", err
	}
	a = receipt.KernelArtifact{SHA256: receipt.DigestBytes(image), SourceHint: filepath.Base(src.Path), Kernel: k.Name, Launch: lc}
	facts = receipt.NVIDIAKernelFacts{Registers: k.Registers, ParamBytes: k.ParamBytes, ParamCount: len(k.Params),
		SharedBytes: k.SharedBytes, ReqNTID: k.ReqNTID}
	detail := "compiled CUDA ELF only; device correctness and timing unqualified; source SHA-256 " + src.SHA256
	if launch.Grid == nil {
		detail += "; grid records the first source launch bucket"
	}
	if src.Kind == "tileir" && observed != want {
		detail += "; assembler reports the physical SM only"
	}
	return a, facts, detail, nil
}

func compiledAOTLaunch(src sourceLaunch, k cudaelf.Kernel) (receipt.LaunchContract, error) {
	var lc receipt.LaunchContract
	if src.Grid == nil && len(src.Buckets) == 0 {
		return lc, errors.New("source has no launch grid")
	}
	grid := [3]int{}
	if src.Grid != nil {
		grid = *src.Grid
	} else {
		grid = src.Buckets[0].Grid
	}
	block := k.ReqNTID
	if src.Block != nil {
		if block != ([3]int{}) && block != *src.Block {
			return lc, errors.New("source block differs from CUDA ELF required block")
		}
		block = *src.Block
	}
	for i := range grid {
		if grid[i] <= 0 || uint64(grid[i]) > 1<<32-1 || block[i] <= 0 || block[i] > 1024 {
			return lc, errors.New("missing or invalid launch dimensions")
		}
	}
	lc.Grid = receipt.FixedGrid(uint32(grid[0]), uint32(grid[1]), uint32(grid[2]))
	lc.Block = [3]uint32{uint32(block[0]), uint32(block[1]), uint32(block[2])}
	if len(src.Args) != len(k.Params) {
		return lc, errors.New("source arguments differ from CUDA ELF parameter count")
	}
	for i, srcArg := range src.Args {
		ty := strings.TrimPrefix(srcArg.Type, "!cuda_tile.tile<")
		if ty != srcArg.Type {
			ty = strings.TrimSuffix(ty, ">")
		}
		p := k.Params[i]
		if p.Ordinal != i || p.Size <= 0 {
			return lc, errors.New("invalid CUDA ELF parameter metadata")
		}
		arg := receipt.ArgSpec{Name: strings.TrimPrefix(srcArg.Name, "%"), DType: ty, Kind: receipt.ArgScalar, SizeBytes: p.Size}
		if elem, ok := strings.CutSuffix(ty, "*"); ok {
			arg.Kind, arg.DType = receipt.ArgGlobalPtr, elem
		} else if strings.Contains(ty, "ptr<") {
			parsed, err := tileir.ParseType(srcArg.Type)
			if err != nil {
				return lc, err
			}
			if tile, ok := parsed.(*tileir.TileType); ok {
				parsed = tile.ElementType
			}
			ptr, ok := parsed.(*tileir.PointerType)
			if !ok {
				return lc, fmt.Errorf("unsupported pointer type %q", ty)
			}
			arg.Kind, arg.DType = receipt.ArgGlobalPtr, ptr.Pointee.String()
		}
		if arg.Kind == receipt.ArgGlobalPtr && arg.SizeBytes != 8 {
			return lc, fmt.Errorf("CUDA ELF pointer argument %s is not 64-bit", arg.Name)
		}
		lc.Args = append(lc.Args, arg)
	}
	return lc, lc.Validate()
}
