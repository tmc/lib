package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

const (
	deviceReceiptPath      = "receipt/kernelreceipt.json"
	deviceInputsPath       = "receipt/inputs/"
	maxDeviceArtifactBytes = 16 << 20
	maxDeviceInputBytes    = 16 << 20
)

type deviceReceiptConfig struct {
	nvcc, arch string
}

type deviceReceiptEvidence struct {
	Revision           uint64         `json:"revision"`
	Iteration          int            `json:"iteration"`
	State              string         `json:"state"`
	Reason             string         `json:"reason,omitempty"`
	Target             string         `json:"target,omitempty"`
	CompilerSHA256     string         `json:"compiler_driver_sha256,omitempty"`
	DisassemblerSHA256 string         `json:"nvdisasm_sha256,omitempty"`
	CompilerVersion    string         `json:"compiler_version,omitempty"`
	Baseline           []deviceSource `json:"baseline_sources,omitempty"`
	Candidate          []deviceSource `json:"candidate_sources,omitempty"`
	Unmeasured         []string       `json:"unmeasured"`
	files              []txtar.File
}

type deviceSource struct {
	Path   string `json:"path"`
	Digest string `json:"sha256"`
	Origin string `json:"origin,omitempty"`
}

func (h *harness) buildDeviceReceipt(ctx context.Context, kernelPath, entry string, iteration cudakorrect.Iteration, evalErr error) deviceReceiptEvidence {
	evidence := deviceReceiptEvidence{
		Revision: h.vfs.Rev(), Iteration: iteration.Record.Iteration,
		Unmeasured: []string{"device parity", "device timing"},
	}
	reject := func(state string, err error) deviceReceiptEvidence {
		evidence.State, evidence.Reason = state, err.Error()
		return evidence
	}
	if evalErr != nil || (iteration.Verdict.Stage == cudakorrect.StageStatic && !iteration.Verdict.Pass) {
		return reject("not_run", errors.New("correctness iteration stopped before a device receipt could be attempted"))
	}
	if h.deviceReceipt.nvcc == "" {
		return reject("unavailable", errors.New("offline CUDA compiler is not configured"))
	}
	if kernelPath != h.kernelPath {
		return reject("unavailable", errors.New("selected file does not have a fixed baseline"))
	}
	launch, err := fixtureDeviceLaunch(h.fixtureCfg, entry)
	if err != nil {
		return reject("unavailable", err)
	}
	target, err := sass.ParseTarget(h.deviceReceipt.arch)
	if err != nil || target.String() != h.deviceReceipt.arch {
		return reject("unavailable", errors.New("receipt architecture must be a canonical CUDA SM target"))
	}
	evidence.Target = target.String()
	for _, env := range []string{"NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"} {
		if os.Getenv(env) != "" {
			return reject("unavailable", fmt.Errorf("%s is set outside the isolated receipt build", env))
		}
	}
	compiler, err := exec.LookPath(h.deviceReceipt.nvcc)
	if err != nil {
		return reject("unavailable", fmt.Errorf("resolve offline CUDA compiler: %w", err))
	}
	compiler, err = filepath.Abs(compiler)
	if err != nil {
		return reject("unavailable", err)
	}
	tool, err := os.ReadFile(compiler)
	if err != nil {
		return reject("unavailable", fmt.Errorf("read offline CUDA compiler: %w", err))
	}
	evidence.CompilerSHA256 = receipt.DigestBytes(tool)
	version, err := cudatool.RunWithLimits(ctx, cudatool.Limits{MaxOutputBytes: 8 << 10}, compiler, "", nil, "--version")
	if err != nil {
		return reject("unavailable", errors.New("offline compiler version is unavailable"))
	}
	for line := range strings.SplitSeq(string(version.Stdout), "\n") {
		if strings.HasPrefix(line, "Cuda compilation tools, release ") {
			evidence.CompilerVersion = strings.TrimSpace(line)
			break
		}
	}
	if evidence.CompilerVersion == "" {
		return reject("unavailable", errors.New("offline compiler does not report an nvcc version"))
	}
	base, err := h.vfs.SnapshotAt(0, "")
	if err != nil {
		return reject("unavailable", err)
	}
	candidate := h.vfs.Snapshot("")
	baseCubin, inputs, err := compileDeviceCubin(ctx, compiler, evidence.Target, kernelPath, base)
	evidence.Baseline = inputs
	if err != nil {
		return reject("baseline_compile_failed", err)
	}
	candCubin, inputs, err := compileDeviceCubin(ctx, compiler, evidence.Target, kernelPath, candidate)
	evidence.Candidate = inputs
	if err != nil {
		return reject("candidate_compile_failed", err)
	}
	checker := kernelcheck.Checker{Disassembler: receiptDisassembler(compiler)}
	if checker.Disassembler.Path != "" {
		exe, err := os.ReadFile(checker.Disassembler.Path)
		if err != nil {
			return reject("static_check_unavailable", fmt.Errorf("read disassembler identity: %w", err))
		}
		evidence.DisassemblerSHA256 = receipt.DigestBytes(exe)
	}
	data, err := makeDeviceReceipt(checker, h.now(), kernelPath, entry, evidence.Target, launch, baseCubin, candCubin)
	if err != nil {
		return reject("static_check_unavailable", err)
	}
	evidence.State = "static_only"
	evidence.files = []txtar.File{
		{Name: deviceReceiptPath, Data: data},
		{Name: "receipt/baseline.cubin.hex", Data: []byte(hex.EncodeToString(baseCubin) + "\n")},
		{Name: "receipt/candidate.cubin.hex", Data: []byte(hex.EncodeToString(candCubin) + "\n")},
	}
	evidence.files = append(evidence.files, deviceSourceMembers(base, "baseline", evidence.Baseline)...)
	evidence.files = append(evidence.files, deviceSourceMembers(candidate, "candidate", evidence.Candidate)...)
	return evidence
}

func deviceSourceMembers(snapshot *txtar.Archive, role string, sources []deviceSource) []txtar.File {
	names := make(map[string]bool, len(sources))
	for _, s := range sources {
		if s.Origin == "" {
			names[s.Path] = true
		}
	}
	var files []txtar.File
	for _, f := range snapshot.Files {
		if names[f.Name] {
			files = append(files, txtar.File{
				Name: deviceInputsPath + role + "/" + f.Name + ".hex",
				Data: []byte(hex.EncodeToString(f.Data) + "\n"),
			})
		}
	}
	return files
}

func fixtureDeviceLaunch(fixture *FixtureConfig, entry string) (receipt.LaunchContract, error) {
	var launch receipt.LaunchContract
	if fixture == nil || strings.TrimSpace(fixture.Launch) != "" || entry == "" || entry != fixture.Entry {
		return launch, errors.New("device receipt requires the fixture's structured entry and launch")
	}
	if fixture.SharedMem < 0 || uint64(fixture.SharedMem) > uint64(^uint32(0)) {
		return launch, errors.New("fixture shared memory exceeds the launch ABI range")
	}
	gx, gy, gz := normDim(fixture.Grid, [3]int{1, 1, 1})
	bx, by, bz := normDim(fixture.Block, [3]int{32, 1, 1})
	if gx > 1<<31-1 || gy > 65535 || gz > 65535 {
		return launch, errors.New("fixture grid exceeds the CUDA launch bounds")
	}
	if bx > 1024 || by > 1024 || bz > 64 || bx*by*bz > 1024 {
		return launch, errors.New("fixture block exceeds the CUDA launch bounds")
	}
	launch.Grid = receipt.FixedGrid(uint32(gx), uint32(gy), uint32(gz))
	launch.Block = [3]uint32{uint32(bx), uint32(by), uint32(bz)}
	launch.SharedMemBytes = uint32(fixture.SharedMem)
	known := make(map[string]bool)
	var args []string
	for _, in := range fixture.Inputs {
		known[in.Name] = true
		args = append(args, in.Name)
	}
	for _, out := range fixture.Outputs {
		known[out.Name] = true
		args = append(args, out.Name)
	}
	if len(fixture.Args) != 0 {
		args = fixture.Args
	}
	for _, arg := range args {
		if !known[arg] {
			return launch, fmt.Errorf("fixture launch argument %q does not identify a whole fixture buffer", arg)
		}
		launch.Args = append(launch.Args, receipt.ArgSpec{Name: arg, Kind: receipt.ArgGlobalPtr, SizeBytes: 8})
	}
	return launch, launch.Validate()
}

func compileDeviceCubin(ctx context.Context, compiler, arch, kernelPath string, snapshot *txtar.Archive) ([]byte, []deviceSource, error) {
	dir, err := os.MkdirTemp("", "cudalspmcp-device-")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(dir)
	dir, err = filepath.EvalSymlinks(dir)
	if err != nil {
		return nil, nil, err
	}
	var inputs []deviceSource
	found := false
	var inputBytes int
	for _, f := range snapshot.Files {
		if f.Name != kernelPath {
			switch strings.ToLower(path.Ext(f.Name)) {
			case ".h", ".hh", ".hpp", ".hxx", ".cuh", ".inc":
			default:
				continue
			}
		}
		if !filepath.IsLocal(filepath.FromSlash(f.Name)) {
			return nil, inputs, fmt.Errorf("invalid compile input path %q", f.Name)
		}
		if len(f.Data) > maxDeviceInputBytes-inputBytes {
			return nil, inputs, errors.New("offline source exceeds the 16 MiB archive budget")
		}
		inputBytes += len(f.Data)
		dst := filepath.Join(dir, "src", filepath.FromSlash(f.Name))
		if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
			return nil, inputs, err
		}
		if err := os.WriteFile(dst, f.Data, 0o600); err != nil {
			return nil, inputs, err
		}
		inputs = append(inputs, deviceSource{Path: f.Name, Digest: receipt.DigestBytes(f.Data)})
		found = found || f.Name == kernelPath
	}
	if !found {
		return nil, inputs, fmt.Errorf("kernel %q is absent from snapshot", kernelPath)
	}
	output := filepath.Join(dir, "artifact.cubin")
	deps := filepath.Join(dir, "artifact.d")
	src := filepath.Join(dir, "src")
	args := []string{
		"--cubin", "-x", "cu", "--gpu-architecture=" + arch,
		"-MMD", "-MF", deps, "-MT", "cudalsp-artifact", "-I" + src,
	}
	if kd := path.Dir(kernelPath); kd != "." {
		args = append(args, "-I"+filepath.Join(src, filepath.FromSlash(kd)))
	}
	args = append(args, "-o", output, filepath.Join(src, filepath.FromSlash(kernelPath)))
	_, err = cudatool.RunWithLimits(ctx, cudatool.Limits{MaxOutputBytes: 64 << 10}, compiler, src, nil, args...)
	if err != nil {
		if ctx.Err() != nil {
			return nil, inputs, fmt.Errorf("offline CUDA compile: %w", ctx.Err())
		}
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return nil, inputs, fmt.Errorf("offline CUDA compile exited with code %d", exit.ExitCode())
		}
		return nil, inputs, errors.New("offline CUDA compile failed")
	}
	depInfo, err := os.Stat(deps)
	if err != nil || depInfo.Size() > 64<<10 {
		return nil, inputs, errors.New("offline CUDA compile did not report bounded input dependencies")
	}
	depData, err := os.ReadFile(deps)
	if err != nil {
		return nil, inputs, errors.New("offline CUDA compile did not report input dependencies")
	}
	inputs, err = selectCompileDependencies(depData, src, toolkitIncludeRoot(compiler), kernelPath, inputs)
	if err != nil {
		return nil, nil, err
	}
	info, err := os.Stat(output)
	if err != nil {
		return nil, inputs, err
	}
	if info.Size() == 0 || info.Size() > maxDeviceArtifactBytes {
		return nil, inputs, fmt.Errorf("offline cubin size %d is outside the 16 MiB archive budget", info.Size())
	}
	cubin, err := os.ReadFile(output)
	return cubin, inputs, err
}

// selectCompileDependencies associates the non-system make dependency rule
// emitted by nvcc with immutable snapshot files.
func selectCompileDependencies(data []byte, root, toolkitInclude, kernel string, inputs []deviceSource) ([]deviceSource, error) {
	target, body, ok := strings.Cut(string(data), ":")
	if !ok || strings.TrimSpace(target) != "cudalsp-artifact" {
		return nil, errors.New("offline CUDA dependency output has no expected target")
	}
	var deps []string
	var word strings.Builder
	flush := func() {
		if word.Len() > 0 {
			deps = append(deps, word.String())
			word.Reset()
		}
	}
	for i := 0; i < len(body); i++ {
		b := body[i]
		switch {
		case b == '\\':
			i++
			if i == len(body) {
				return nil, errors.New("invalid offline CUDA dependency escape")
			}
			if body[i] == '\n' {
				flush()
			} else {
				word.WriteByte(body[i])
			}
		case b == ' ' || b == '\t' || b == '\r' || b == '\n':
			flush()
		case b == '$' && i+1 < len(body) && body[i+1] == '$':
			word.WriteByte('$')
			i++
		case b == '$' || b == '#' || b == ':':
			return nil, errors.New("invalid offline CUDA dependency token")
		default:
			word.WriteByte(b)
		}
	}
	flush()
	known := make(map[string]deviceSource, len(inputs))
	for _, input := range inputs {
		known[input.Path] = input
	}
	selected := make(map[deviceSource]bool)
	depsBytes := 0
	var result []deviceSource
	for _, dep := range deps {
		if !filepath.IsAbs(dep) {
			dep = filepath.Join(root, dep)
		}
		rel, err := filepath.Rel(root, dep)
		if err != nil {
			return nil, errors.New("offline CUDA dependency is outside the snapshot")
		}
		input, knownFile := known[filepath.ToSlash(rel)]
		if !knownFile {
			var size int
			input, size, err = readToolkitDependency(toolkitInclude, dep, maxDeviceInputBytes-depsBytes)
			if err != nil {
				return nil, err
			}
			depsBytes += size
		}
		if !selected[input] {
			result = append(result, input)
			selected[input] = true
		}
	}
	if !selected[known[kernel]] {
		return nil, errors.New("offline CUDA dependency output does not identify the kernel source")
	}
	slices.SortFunc(result, func(a, b deviceSource) int {
		if a.Origin != b.Origin {
			return strings.Compare(a.Origin, b.Origin)
		}
		return strings.Compare(a.Path, b.Path)
	})
	return result, nil
}

func toolkitIncludeRoot(compiler string) string {
	compiler, err := filepath.EvalSymlinks(compiler)
	if err != nil {
		return ""
	}
	toolkit := filepath.Dir(filepath.Dir(compiler))
	include, err := filepath.EvalSymlinks(filepath.Join(toolkit, "include"))
	if err != nil {
		return ""
	}
	relative, err := filepath.Rel(toolkit, include)
	if err != nil || !filepath.IsLocal(relative) || relative == "." {
		return ""
	}
	return include
}

func readToolkitDependency(include, dependency string, remaining int) (deviceSource, int, error) {
	fail := errors.New("offline CUDA dependency is outside the snapshot and configured toolkit")
	if include == "" {
		return deviceSource{}, 0, fail
	}
	resolved, err := filepath.EvalSymlinks(filepath.Clean(dependency))
	if err != nil {
		return deviceSource{}, 0, fail
	}
	relative, err := filepath.Rel(include, resolved)
	if err != nil || !filepath.IsLocal(relative) {
		return deviceSource{}, 0, fail
	}
	fi, err := os.Stat(resolved)
	if err != nil || !fi.Mode().IsRegular() || fi.Size() > int64(remaining) {
		return deviceSource{}, 0, errors.New("offline CUDA toolkit dependency exceeds the input budget or is not a regular file")
	}
	data, err := os.ReadFile(resolved)
	if err != nil {
		return deviceSource{}, 0, errors.New("offline CUDA toolkit dependency cannot be read")
	}
	return deviceSource{
		Path: "include/" + filepath.ToSlash(relative), Digest: receipt.DigestBytes(data), Origin: "cuda_toolkit",
	}, len(data), nil
}

// receiptDisassembler prefers the disassembler in the configured toolkit.
func receiptDisassembler(compiler string) sass.Disassembler {
	out := sass.Disassembler{MaxOutputBytes: maxDeviceArtifactBytes}
	resolved, err := filepath.EvalSymlinks(compiler)
	if err == nil {
		out.Path, _ = exec.LookPath(filepath.Join(filepath.Dir(resolved), "nvdisasm"))
	}
	if out.Path == "" {
		out.Path, _ = exec.LookPath("nvdisasm")
	}
	return out
}

func makeDeviceReceipt(checker kernelcheck.Checker, now time.Time, sourcePath, entry, arch string, launch receipt.LaunchContract, base, cand []byte) ([]byte, error) {
	inspect := func(raw []byte) (*kernelcheck.StaticResult, error) {
		target, err := sass.ReadTarget(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		if target.String() != arch {
			return nil, fmt.Errorf("compiled target %s, want %s", target, arch)
		}
		f, err := elfinspect.OpenCubin(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		defer f.Close()
		kernels, err := elfinspect.Kernels(f)
		if err != nil {
			return nil, err
		}
		var names []string
		for _, kernel := range kernels {
			if sass.MatchKey(kernel.Name) == entry {
				names = append(names, kernel.Name)
			}
		}
		if len(names) != 1 {
			return nil, fmt.Errorf("entry %q resolves to %d compiled kernels", entry, len(names))
		}
		return checker.CheckStatic(raw, "", names[0], launch)
	}
	baseStatic, err := inspect(base)
	if err != nil {
		return nil, fmt.Errorf("baseline static check: %w", err)
	}
	candStatic, err := inspect(cand)
	if err != nil {
		return nil, fmt.Errorf("candidate static check: %w", err)
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	tool, err := os.ReadFile(exe)
	if err != nil {
		return nil, err
	}
	artifact := func(raw []byte, result *kernelcheck.StaticResult) receipt.KernelArtifact {
		return receipt.KernelArtifact{
			SHA256: receipt.DigestBytes(raw), SourceHint: receipt.SanitizeSourceHint(sourcePath),
			Kernel: result.Kernel, Launch: launch,
		}
	}
	staticVerdict := receipt.Pass
	if !baseStatic.Facts.LaunchOK || !candStatic.Facts.LaunchOK {
		staticVerdict = receipt.Fail
	}
	r := receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: now.UTC().Format(time.RFC3339),
		Verdict: receipt.Fail, Scope: receipt.ScopeIsolatedKernel,
		Baseline: artifact(base, baseStatic), Candidate: artifact(cand, candStatic),
		Checks: []receipt.Check{{
			Name: receipt.CheckStaticContract, DefinitionDigest: receipt.StaticContractGateDigest(),
			Tool: "cudalspmcp", ToolSHA256: receipt.DigestBytes(tool), Verdict: staticVerdict,
			Detail: "offline device artifacts; device parity and device timing unmeasured",
		}},
		Extensions: receipt.Extensions{NVIDIA: &receipt.NVIDIAExtension{
			SMTarget: arch, Baseline: baseStatic.Facts, Candidate: candStatic.Facts,
		}},
	}
	return r.MarshalIndent()
}

func (h *harness) snapshotWithDeviceReceipt(header string) (*txtar.Archive, error) {
	arc := h.vfs.Snapshot(header)
	changed := false
	arc.Files = slices.DeleteFunc(arc.Files, func(f txtar.File) bool {
		switch {
		case f.Name == deviceReceiptPath, f.Name == "receipt/device_status.json",
			f.Name == "receipt/baseline.cubin.hex", f.Name == "receipt/candidate.cubin.hex",
			strings.HasPrefix(f.Name, deviceInputsPath):
			changed = true
			return true
		}
		return false
	})
	if evidence := h.lastDeviceReceipt; evidence.Iteration != 0 && evidence.Revision == h.vfs.Rev() {
		status, err := json.MarshalIndent(evidence, "", "  ")
		if err != nil {
			return nil, err
		}
		arc.Files = append(arc.Files, txtar.File{Name: "receipt/device_status.json", Data: append(status, '\n')})
		arc.Files = append(arc.Files, evidence.files...)
		changed = true
	}
	// txtar.Format adds a trailing newline to nonempty members. Hash the
	// bytes the archive will carry, including derived JSON from external files.
	for i, f := range arc.Files {
		if len(f.Data) > 0 && f.Data[len(f.Data)-1] != '\n' {
			arc.Files[i].Data = append(f.Data, '\n')
			changed = true
		}
	}
	if !changed {
		return arc, nil
	}
	arc.Files = slices.DeleteFunc(arc.Files, func(f txtar.File) bool { return f.Name == "manifest.json" })
	arc.Sort()
	manifest, err := arc.BuildManifest()
	if err != nil {
		return nil, err
	}
	arc.Files = append(arc.Files, txtar.File{Name: "manifest.json", Data: manifest})
	return arc, nil
}
