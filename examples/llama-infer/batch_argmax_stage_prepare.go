package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"

	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type batchArgmaxStageBuildReceipt struct {
	Format              string            `json:"format"`
	KernelReceiptSHA256 string            `json:"kernel_receipt_sha256"`
	BaselineSHA256      string            `json:"baseline_cubin_sha256"`
	CandidateSHA256     string            `json:"candidate_cubin_sha256"`
	VocabSize           int               `json:"vocab_size"`
	StageSHA256         string            `json:"stage_sha256"`
	Compiler            string            `json:"stage_compiler"`
	BuildDirectory      string            `json:"stage_build_directory"`
	Toolkit             string            `json:"cuda_toolkit"`
	SourceSHA256        string            `json:"stage_source_sha256"`
	Flags               []string          `json:"stage_flags"`
	Inputs              map[string]string `json:"direct_input_sha256"`
	Libraries           [2]string         `json:"stage_libraries"`
}

func runPrepareBatchArgmaxStage(ctx context.Context, args []string, out, stderr io.Writer) error {
	fs := flag.NewFlagSet("prepare-batch-argmax-stage", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Use the approved immutable serving toolchain. Direct input hashes cover the compiler, CUDA header and link stub.")
		fs.PrintDefaults()
	}
	kernelPath := fs.String("kernel-receipt", "", "reviewed BatchArgmax kernelreceipt/v0 path")
	kernelPin := fs.String("kernel-receipt-sha256", "", "independently reviewed canonical kernel receipt SHA-256")
	compiler := fs.String("compiler", "", "absolute reviewed stage C compiler path")
	compilerPin := fs.String("compiler-sha256", "", "independently reviewed stage compiler SHA-256")
	toolkit := fs.String("cuda-toolkit", "", "absolute CUDA toolkit path used by serving")
	dir := fs.String("build-dir", "", "new private serving stage build directory")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || *kernelPath == "" || !receipt.ValidDigest(*kernelPin) || !receipt.ValidDigest(*compilerPin) ||
		!filepath.IsAbs(*compiler) || !filepath.IsAbs(*toolkit) || !filepath.IsAbs(*dir) {
		return errors.New("BatchArgmax stage preparation requires receipt and compiler pins and absolute compiler, toolkit and build paths")
	}
	if runtime.GOOS != "linux" || (runtime.GOARCH != "arm64" && runtime.GOARCH != "amd64") {
		return errors.New("BatchArgmax stage preparation requires the serving Linux architecture")
	}
	data, err := readBatchArgmaxCampaignFile(*kernelPath, 2<<20)
	if err != nil {
		return err
	}
	r, err := receipt.Parse(data)
	if err != nil {
		return err
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		return err
	}
	if receipt.DigestBytes(canonical) != *kernelPin {
		return errors.New("BatchArgmax kernel receipt differs from the independent pin")
	}
	vocab, err := batchArgmaxStageReceiptVocab(r)
	if err != nil {
		return err
	}
	cc, err := filepath.EvalSymlinks(*compiler)
	if err != nil {
		return err
	}
	paths := map[string]string{
		"compiler": cc, "cuda_header": filepath.Join(*toolkit, "include", "cuda.h"),
		"cuda_stub": filepath.Join(*toolkit, "lib64", "stubs", "libcuda.so"),
	}
	inputs, err := batchArgmaxStageInputDigests(paths)
	if err != nil {
		return err
	}
	if inputs["compiler"] != *compilerPin {
		return errors.New("BatchArgmax stage compiler differs from the independent pin")
	}
	if err := os.Mkdir(*dir, 0700); err != nil {
		return err
	}
	builder, err := stage.NewBuilder(*dir, cc)
	if err != nil {
		return err
	}
	source := batchArgmaxStageSource(vocab, *toolkit)
	result := batchArgmaxStageBuildReceipt{
		Format: "llama-batch-argmax-stage-build/v1", KernelReceiptSHA256: *kernelPin,
		BaselineSHA256: r.Baseline.SHA256, CandidateSHA256: r.Candidate.SHA256,
		VocabSize: vocab, Compiler: cc, BuildDirectory: *dir, Toolkit: *toolkit,
		SourceSHA256: receipt.DigestBytes([]byte(source.Code)), Flags: source.Flags, Inputs: inputs,
	}
	for i := range result.Libraries {
		a, err := builder.Build(ctx, source)
		if err != nil {
			return err
		}
		id := "sha256:" + a.SHA256()
		if i == 0 {
			result.StageSHA256 = id
		} else if id != result.StageSHA256 {
			return errors.New("BatchArgmax stage builds did not reproduce the same library")
		}
		if err := checkBatchArgmaxStageLibrary(a.Path(), id); err != nil {
			return err
		}
		result.Libraries[i] = a.Path()
	}
	after, err := batchArgmaxStageInputDigests(paths)
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(after, inputs) {
		return errors.New("BatchArgmax stage input changed during compilation")
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(result)
}

func batchArgmaxStageReceiptVocab(r *receipt.Receipt) (int, error) {
	launch := batchArgmaxLaunchContract()
	if r == nil || r.Verdict != receipt.Pass || r.Correctness == nil || r.Correctness.Verdict != receipt.Pass ||
		r.Timing == nil || r.Timing.Verdict != receipt.Pass || r.Baseline.Kernel != argmaxEntry ||
		r.Candidate.Kernel != argmaxEntry || r.Baseline.SHA256 == r.Candidate.SHA256 ||
		!reflect.DeepEqual(r.Baseline.Launch, launch) || !reflect.DeepEqual(r.Candidate.Launch, launch) ||
		r.Correctness.Input.N < 2 || r.Correctness.Input.N > math.MaxInt32 || r.Correctness.Input.DType != "f32" ||
		r.Correctness.Tolerance.Mode != receipt.ToleranceBitExact || r.Correctness.Mismatches != 0 ||
		r.Timing.N != r.Correctness.Input.N {
		return 0, errors.New("kernel receipt differs from the width-one BatchArgmax stage contract")
	}
	return int(r.Correctness.Input.N), nil
}

func batchArgmaxStageInputDigests(paths map[string]string) (map[string]string, error) {
	out := make(map[string]string, len(paths))
	for name, path := range paths {
		digest, err := batchArgmaxStageFileDigest(path)
		if err != nil {
			return nil, fmt.Errorf("hash stage %s: %w", name, err)
		}
		out[name] = digest
	}
	return out, nil
}

func batchArgmaxStageFileDigest(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", err
	}
	const limit = 512 << 20
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > limit {
		return "", errors.New("stage input is not a bounded regular file")
	}
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, limit+1))
	if err != nil {
		return "", err
	}
	if n != info.Size() || n > limit {
		return "", errors.New("stage file size changed while hashing")
	}
	return fmt.Sprintf("sha256:%x", h.Sum(nil)), nil
}

func checkBatchArgmaxStageLibrary(path, digest string) error {
	image, err := readBatchArgmaxCampaignFile(path, 64<<20)
	if err != nil {
		return err
	}
	if receipt.DigestBytes(image) != digest {
		return errors.New("stage compiler output changed during qualification")
	}
	file, err := elf.NewFile(bytes.NewReader(image))
	if err != nil {
		return err
	}
	defer file.Close()
	want := elf.EM_AARCH64
	if runtime.GOARCH == "amd64" {
		want = elf.EM_X86_64
	}
	if file.Type != elf.ET_DYN || file.Class != elf.ELFCLASS64 || file.Data != elf.ELFDATA2LSB || file.Machine != want {
		return errors.New("stage compiler did not produce a shared library for the serving architecture")
	}
	syms, err := file.DynamicSymbols()
	if err != nil {
		return err
	}
	var stageEntry, abiEntry bool
	for _, sym := range syms {
		bind, visibility := elf.ST_BIND(sym.Info), elf.ST_VISIBILITY(sym.Other)
		if sym.Section != elf.SHN_UNDEF && elf.ST_TYPE(sym.Info) == elf.STT_FUNC &&
			(bind == elf.STB_GLOBAL || bind == elf.STB_WEAK) &&
			(visibility == elf.STV_DEFAULT || visibility == elf.STV_PROTECTED) {
			stageEntry = stageEntry || sym.Name == "stage"
			abiEntry = abiEntry || sym.Name == "stage_abi"
		}
	}
	if !stageEntry || !abiEntry {
		return errors.New("stage compiler output lacks the stage or ABI witness")
	}
	return nil
}
