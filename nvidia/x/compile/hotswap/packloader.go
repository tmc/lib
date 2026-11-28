//go:build darwin || linux

package hotswap

import (
	"bytes"
	"debug/elf"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"

	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/tile/layout"
	"golang.org/x/sys/unix"
)

// AOTPack retains the bytes checked during admission. Admission establishes
// internal consistency. It confers no authority to replace a running kernel.
type AOTPack struct {
	PlanSHA256 string
	Target     string
	Entries    []PackEntry
}

// PackEntry is one source/backend pairing. Its runtime receipt is deliberately
// unqualified. Consumers must not reopen paths in place of the retained bytes.
type PackEntry struct {
	Variant, Kind, Entry string
	// ExactTarget is false where Tile IR compiler metadata establishes only
	// the physical SM of the CUBIN, rather than the requested feature suffix.
	ExactTarget    bool
	Source         []byte
	CUBIN          []byte
	SourceReceipt  []byte
	RuntimeReceipt []byte
	Launch         receipt.LaunchContract
}

// AOTSyncInput identifies separately pinned PTX for one backend and variant.
// Path is relative to the pack directory, and SHA256 uses receipt digest syntax.
// Callers establish that the PTX is the compiler input for the selected CUBIN.
type AOTSyncInput struct {
	Variant, Kind, Path, SHA256 string
}

// AOTSyncCheck checks the uniquely selected entry with its compiled launch
// shape. A caller using layout.CheckSync should also examine its result status.
type AOTSyncCheck func(*ptx.Kernel, layout.SyncLaunch) error

// LoadAOTPack reads and verifies the indexed files under dir without loading a GPU module.
func LoadAOTPack(dir string) (*AOTPack, error) {
	return LoadAOTPackWithSync(dir, nil, nil)
}

// LoadAOTPackWithSync additionally checks each explicitly pinned PTX input.
func LoadAOTPackWithSync(dir string, inputs []AOTSyncInput, check AOTSyncCheck) (*AOTPack, error) {
	if (len(inputs) != 0) != (check != nil) {
		return nil, fmt.Errorf("AOT sync requires pinned PTX inputs and a checker")
	}
	const flags = unix.O_RDONLY | unix.O_CLOEXEC | unix.O_DIRECTORY | unix.O_NOFOLLOW | unix.O_NONBLOCK
	root, err := unix.Open(filepath.Clean(dir), flags, 0)
	if err != nil {
		return nil, fmt.Errorf("open AOT pack: %w", err)
	}
	defer unix.Close(root)
	r := packReader{fd: root, remaining: 512 << 20}
	return r.load(inputs, check)
}

type packReader struct {
	fd        int
	remaining int64
}

func (r *packReader) read(name string, limit int64) ([]byte, error) {
	if !fs.ValidPath(name) || name == "." || strings.ContainsAny(name, "\\:") {
		return nil, fmt.Errorf("invalid AOT path %q", name)
	}
	const flags = unix.O_RDONLY | unix.O_CLOEXEC | unix.O_NOFOLLOW | unix.O_NONBLOCK
	fd := r.fd
	parts := strings.Split(name, "/")
	for i, part := range parts {
		f := flags
		if i != len(parts)-1 {
			f |= unix.O_DIRECTORY
		}
		child, err := unix.Openat(fd, part, f, 0)
		if fd != r.fd {
			unix.Close(fd)
		}
		if err != nil {
			return nil, fmt.Errorf("open AOT file %s: %w", name, err)
		}
		fd = child
	}
	file := os.NewFile(uintptr(fd), name)
	defer file.Close()
	st, err := file.Stat()
	if err != nil {
		return nil, err
	}
	limit = min(limit, r.remaining)
	if !st.Mode().IsRegular() || st.Size() <= 0 || st.Size() > limit {
		return nil, fmt.Errorf("AOT file %s is not a nonempty regular file within the size limit", name)
	}
	data, err := io.ReadAll(io.LimitReader(file, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != st.Size() {
		return nil, fmt.Errorf("AOT file %s changed size during read", name)
	}
	r.remaining -= int64(len(data))
	return data, nil
}

type packLaunch struct {
	Entry string  `json:"entry"`
	Grid  *[3]int `json:"grid,omitempty"`
	Block *[3]int `json:"block,omitempty"`
	Args  []struct {
		Name string `json:"name"`
		Type string `json:"type"`
	} `json:"args,omitempty"`
	Buckets []struct {
		Rows int    `json:"rows"`
		Grid [3]int `json:"grid"`
	} `json:"buckets,omitempty"`
}

type packVariant struct {
	Name       string      `json:"name"`
	Receipt    string      `json:"receipt_path"`
	Launch     packLaunch  `json:"launch"`
	CUDALaunch *packLaunch `json:"cuda_launch"`
	CUDA       string      `json:"cuda_path"`
	CUDASHA    string      `json:"cuda_sha256"`
	TileIR     string      `json:"tileir_path"`
	TileIRSHA  string      `json:"tileir_sha256"`
}

type packArtifact struct {
	Path    string `json:"path"`
	Kind    string `json:"kind"`
	Variant string `json:"variant"`
	SHA256  string `json:"sha256"`
	Bytes   int    `json:"bytes"`
}

type packSourceReceipt struct {
	Format     string         `json:"format"`
	Target     string         `json:"target"`
	PlanSHA256 string         `json:"plan_sha256"`
	Variant    string         `json:"variant"`
	Sources    []packArtifact `json:"sources"`
	Launch     packLaunch     `json:"launch"`
	CUDALaunch *packLaunch    `json:"cuda_launch,omitempty"`
}

var packName = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_-]*$`)
var packTarget = regexp.MustCompile(`^sm_[0-9]+[af]?$`)

func (r *packReader) load(inputs []AOTSyncInput, check AOTSyncCheck) (*AOTPack, error) {
	const maxMetadata = 16 << 20
	data, err := r.read("plan.json", maxMetadata)
	if err != nil {
		return nil, err
	}
	var plan struct {
		Schema int `json:"schema_version"`
		Device struct {
			Target string `json:"target"`
		} `json:"device"`
		Variants  []packVariant  `json:"variants"`
		Artifacts []packArtifact `json:"artifacts"`
	}
	if err := json.Unmarshal(data, &plan); err != nil {
		return nil, fmt.Errorf("decode AOT plan: %w", err)
	}
	if plan.Schema != 2 || !packTarget.MatchString(plan.Device.Target) || len(plan.Variants) == 0 {
		return nil, fmt.Errorf("unsupported AOT plan schema, target, or empty variant list")
	}
	p := &AOTPack{PlanSHA256: receipt.DigestBytes(data), Target: plan.Device.Target}
	index := make(map[string]packArtifact, len(plan.Artifacts))
	for _, a := range plan.Artifacts {
		if _, ok := index[a.Path]; ok {
			return nil, fmt.Errorf("duplicate AOT artifact path %q", a.Path)
		}
		index[a.Path] = a
	}
	syncs := make(map[[2]string]AOTSyncInput, len(inputs))
	for _, in := range inputs {
		key := [2]string{in.Variant, in.Kind}
		if _, ok := syncs[key]; ok || path.Ext(in.Path) != ".ptx" || !receipt.ValidDigest(in.SHA256) {
			return nil, fmt.Errorf("invalid or duplicate AOT sync input for %v", key)
		}
		syncs[key] = in
	}
	seen := make(map[string]bool, len(plan.Variants))
	for _, v := range plan.Variants {
		if !packName.MatchString(v.Name) || seen[v.Name] || v.Receipt != "receipts/"+v.Name+".kernelreceipt.json" {
			return nil, fmt.Errorf("invalid AOT variant or receipt path for %q", v.Name)
		}
		seen[v.Name] = true
		raw, err := r.read(v.Receipt, maxMetadata)
		if err != nil {
			return nil, err
		}
		var sr packSourceReceipt
		if err := json.Unmarshal(raw, &sr, json.RejectUnknownMembers(true)); err != nil {
			return nil, fmt.Errorf("decode AOT source receipt %s: %w", v.Name, err)
		}
		if sr.Format != "kernelreceipt/aot-source/v1" || sr.Target != p.Target || "sha256:"+sr.PlanSHA256 != p.PlanSHA256 ||
			sr.Variant != v.Name || !reflect.DeepEqual(sr.Launch, v.Launch) || !reflect.DeepEqual(sr.CUDALaunch, v.CUDALaunch) {
			return nil, fmt.Errorf("AOT source receipt disagrees with plan for %s", v.Name)
		}
		dual := v.CUDA != "" && v.TileIR != ""
		count := 0
		cudaLaunch := v.Launch
		if v.CUDALaunch != nil {
			cudaLaunch = *v.CUDALaunch
		}
		for _, spec := range []struct {
			kind, file, sha, ext string
			launch               packLaunch
		}{{"cuda", v.CUDA, v.CUDASHA, ".cu", cudaLaunch}, {"tileir", v.TileIR, v.TileIRSHA, ".tileir", v.Launch}} {
			if spec.file == "" && spec.sha == "" {
				continue
			}
			count++
			a := index[spec.file]
			if spec.file != spec.kind+"/"+v.Name+spec.ext || a.Kind != spec.kind || a.Variant != v.Name ||
				a.SHA256 != spec.sha || !receipt.ValidDigest("sha256:"+spec.sha) || !slices.Contains(sr.Sources, a) {
				return nil, fmt.Errorf("AOT source artifact disagrees with plan for %s %s", v.Name, spec.kind)
			}
			delete(index, spec.file)
			entry, err := r.entry(p.Target, v.Name, spec.kind, dual, spec.launch, a, raw)
			if err != nil {
				return nil, err
			}
			key := [2]string{v.Name, spec.kind}
			if in, ok := syncs[key]; ok {
				if err := r.checkSync(entry, in, check); err != nil {
					return nil, err
				}
				delete(syncs, key)
			}
			p.Entries = append(p.Entries, entry)
		}
		if count == 0 || count != len(sr.Sources) {
			return nil, fmt.Errorf("AOT source receipt has missing or surplus sources for %s", v.Name)
		}
	}
	if len(index) != 0 || len(syncs) != 0 {
		return nil, fmt.Errorf("unreferenced AOT artifacts or sync inputs")
	}
	return p, nil
}

func (r *packReader) entry(target, variant, kind string, dual bool, launch packLaunch, a packArtifact, sr []byte) (PackEntry, error) {
	e := PackEntry{Variant: variant, Kind: kind, Entry: launch.Entry, SourceReceipt: slices.Clone(sr)}
	src, err := r.read(a.Path, 64<<20)
	if err != nil {
		return e, err
	}
	if len(src) != a.Bytes || receipt.DigestBytes(src) != "sha256:"+a.SHA256 {
		return e, fmt.Errorf("AOT source digest or size mismatch for %s", a.Path)
	}
	stem := variant
	if dual {
		stem += "." + kind
	}
	cubin, err := r.read("cubin/"+stem+".cubin", 64<<20)
	if err != nil {
		return e, err
	}
	runtime, err := r.read("receipts/"+stem+".runtime.kernelreceipt.json", 1<<20)
	if err != nil {
		return e, err
	}
	var rr receipt.Receipt
	if err := json.Unmarshal(runtime, &rr, json.RejectUnknownMembers(true)); err != nil {
		return e, fmt.Errorf("decode AOT runtime receipt %s: %w", stem, err)
	}
	if err := rr.Validate(); err != nil {
		return e, fmt.Errorf("validate AOT runtime receipt %s: %w", stem, err)
	}
	binary := receipt.DigestBytes(cubin)
	aot := rr.Extensions.NVIDIA
	if rr.Verdict != receipt.Fail || rr.Scope != receipt.ScopeIsolatedKernel || rr.Correctness != nil || rr.Timing != nil ||
		rr.Quality != nil || rr.EndToEnd != nil || !reflect.DeepEqual(rr.Baseline, rr.Candidate) ||
		rr.Candidate.SHA256 != binary || rr.Candidate.Kernel != launch.Entry || rr.Candidate.SourceHint != path.Base(a.Path) ||
		aot == nil || aot.SMTarget != target || strings.TrimSpace(aot.ToolkitVersion) == "" ||
		len(rr.Checks) != 1 || rr.Checks[0].Name != "aot-compile" || rr.Checks[0].Verdict != receipt.Pass ||
		rr.Checks[0].DefinitionDigest != receipt.DigestBytes(sr) {
		return e, fmt.Errorf("AOT runtime receipt disagrees with compiled %s or its source receipt", stem)
	}
	exact, err := checkPackLaunch(cubin, target, kind, launch, rr.Candidate.Launch, aot)
	if err != nil {
		return e, fmt.Errorf("AOT launch %s: %w", stem, err)
	}
	e.Source, e.CUBIN, e.RuntimeReceipt, e.Launch, e.ExactTarget = src, cubin, runtime, rr.Candidate.Launch, exact
	return e, nil
}

func checkPackLaunch(cubin []byte, target, kind string, src packLaunch, got receipt.LaunchContract, facts *receipt.NVIDIAExtension) (bool, error) {
	grid := src.Grid
	if grid == nil && len(src.Buckets) != 0 {
		grid = &src.Buckets[0].Grid
	}
	if grid == nil || got.Grid.Mode != receipt.GridFixed || [3]int{int(got.Grid.Dims[0]), int(got.Grid.Dims[1]), int(got.Grid.Dims[2])} != *grid ||
		len(src.Args) != len(got.Args) || got.Cluster != nil || got.SharedMemBytes != 0 || got.ParamOffset != 0 || len(got.Assumes) != 0 {
		return false, fmt.Errorf("compiled launch differs from source launch")
	}
	block := [3]int{int(got.Block[0]), int(got.Block[1]), int(got.Block[2])}
	if src.Block != nil && *src.Block != block {
		return false, fmt.Errorf("compiled block differs from source launch")
	}
	f, err := cudaelf.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return false, err
	}
	defer f.Close()
	section := f.Section(".text." + src.Entry)
	if f.Class != elf.ELFCLASS64 || f.Type != elf.ET_EXEC || section == nil ||
		section.Type != elf.SHT_PROGBITS || section.Size == 0 || section.Flags&elf.SHF_EXECINSTR == 0 {
		return false, fmt.Errorf("expected a CUDA ELF64 executable with entry %s", src.Entry)
	}
	if _, err := section.Data(); err != nil {
		return false, err
	}
	reader := bytes.NewReader(cubin)
	want, err := sass.ParseTarget(target)
	if err != nil {
		return false, err
	}
	arch, err := cudaelf.Arch(reader)
	if err != nil || arch != want.SM {
		return false, fmt.Errorf("compiled architecture differs from %s", target)
	}
	exact, err := sass.ReadTarget(reader)
	allowed := err == nil && exact == want
	if kind == "tileir" {
		allowed = allowed || errors.Is(err, sass.ErrNoTargetOption) ||
			(err == nil && exact.SM == want.SM && exact.Suffix == "")
	}
	if !allowed {
		return false, fmt.Errorf("compiled target metadata differs from %s: %v", target, err)
	}
	kernels, err := cudaelf.Kernels(f)
	if err != nil {
		return false, err
	}
	i := slices.IndexFunc(kernels, func(k cudaelf.Kernel) bool { return k.Name == src.Entry })
	if i < 0 || slices.ContainsFunc(kernels[i+1:], func(k cudaelf.Kernel) bool { return k.Name == src.Entry }) {
		return false, fmt.Errorf("missing or ambiguous compiled entry %s", src.Entry)
	}
	k := kernels[i]
	if ((src.Block == nil || k.ReqNTID != [3]int{}) && k.ReqNTID != block) || len(k.Params) != len(got.Args) {
		return false, fmt.Errorf("compiled entry ABI differs from runtime receipt")
	}
	wantFacts := receipt.NVIDIAKernelFacts{Registers: k.Registers, ParamBytes: k.ParamBytes,
		ParamCount: len(k.Params), SharedBytes: k.SharedBytes, ReqNTID: k.ReqNTID}
	if !reflect.DeepEqual(facts.Baseline, wantFacts) || !reflect.DeepEqual(facts.Candidate, wantFacts) ||
		facts.CUDADriverVersion != "" {
		return false, fmt.Errorf("static NVIDIA facts disagree with compiled entry")
	}
	for i, p := range k.Params {
		name, typ := strings.TrimPrefix(src.Args[i].Name, "%"), src.Args[i].Type
		arg, err := packLaunchArg(name, typ, p.Size)
		if err != nil {
			return false, err
		}
		if p.Ordinal != i || got.Args[i] != arg {
			return false, fmt.Errorf("compiled parameter %d differs from runtime receipt", i)
		}
	}
	return exact == want, nil
}

// packLaunchArg mirrors the compiled pack's source-to-runtime ABI mapping.
func packLaunchArg(name, typ string, size int) (receipt.ArgSpec, error) {
	scalar := strings.TrimPrefix(typ, "!cuda_tile.tile<")
	if scalar != typ {
		scalar = strings.TrimSuffix(scalar, ">")
	}
	a := receipt.ArgSpec{Name: name, DType: scalar, Kind: receipt.ArgScalar, SizeBytes: size}
	if elem, ok := strings.CutSuffix(scalar, "*"); ok {
		a.Kind, a.DType = receipt.ArgGlobalPtr, elem
	} else if strings.Contains(scalar, "ptr<") {
		parsed, err := tileir.ParseType(typ)
		if err != nil {
			return a, err
		}
		if tile, ok := parsed.(*tileir.TileType); ok {
			parsed = tile.ElementType
		}
		ptr, ok := parsed.(*tileir.PointerType)
		if !ok {
			return a, fmt.Errorf("unsupported AOT pointer type %q", typ)
		}
		a.Kind, a.DType = receipt.ArgGlobalPtr, ptr.Pointee.String()
	}
	if size < 1 || (a.Kind == receipt.ArgGlobalPtr && size != 8) {
		return a, fmt.Errorf("invalid AOT parameter width for %s", name)
	}
	return a, nil
}

func (r *packReader) checkSync(e PackEntry, in AOTSyncInput, check AOTSyncCheck) error {
	raw, err := r.read(in.Path, 64<<20)
	if err != nil {
		return err
	}
	if receipt.DigestBytes(raw) != in.SHA256 {
		return fmt.Errorf("AOT sync PTX digest mismatch for %s", in.Path)
	}
	m, err := ptx.ParseBytes(raw)
	if err != nil {
		return err
	}
	var entry *ptx.Kernel
	for _, k := range m.Kernels {
		if k.Name == e.Entry && k.Entry && k.Body {
			if entry != nil {
				return fmt.Errorf("ambiguous AOT sync entry %s", e.Entry)
			}
			entry = k
		}
	}
	if entry == nil {
		return fmt.Errorf("missing AOT sync entry %s", e.Entry)
	}
	l := layout.SyncLaunch{
		Grid:  [3]int{int(e.Launch.Grid.Dims[0]), int(e.Launch.Grid.Dims[1]), int(e.Launch.Grid.Dims[2])},
		Block: [3]int{int(e.Launch.Block[0]), int(e.Launch.Block[1]), int(e.Launch.Block[2])},
	}
	return check(entry, l)
}
