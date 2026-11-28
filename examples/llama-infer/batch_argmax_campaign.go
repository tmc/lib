package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	_ "embed"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/batchargmax"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// ForwardKernelsCUDA is the embedded CUDA C++ source defining all transformer layer primitives.
//
//go:embed forward.cu
var ForwardKernelsCUDA string

type batchArgmaxCampaignOptions struct {
	vocab                  int
	cubin, digests, output string
	prepare, source        string
	baselineOnly           bool
	pilotSHA               string
}

var batchArgmaxCampaignNative func(batchArgmaxCampaignOptions, io.Writer) error

func runBatchArgmaxCampaign(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("batch-argmax-campaign", flag.ContinueOnError)
	var o batchArgmaxCampaignOptions
	fs.IntVar(&o.vocab, "vocab", 128256, "actual serving vocabulary")
	fs.StringVar(&o.cubin, "cubin", "", "exact full-module CUBIN for this arm")
	fs.StringVar(&o.digests, "artifact-sha256s", "", "both audited arm CUBIN SHA-256 digests, comma separated")
	fs.StringVar(&o.output, "output-digest-file", "", "write exact canonical stdout SHA-256")
	fs.StringVar(&o.prepare, "prepare-dir", "", "compile and retain full serving modules in a new directory")
	fs.BoolVar(&o.baselineOnly, "prepare-baseline-only", false, "retain the stock module for the baseline pilot")
	fs.StringVar(&o.pilotSHA, "pilot-baseline-sha256", "", "single audited baseline CUBIN SHA-256 for a diagnostic pilot")
	fs.StringVar(&o.source, "candidate-source", "", "reviewed full replacement CUDA source for preparation")
	candidateSource := fs.Bool("emit-candidate-source", false, "emit the production CUDA source with one reviewed recipe or register cap")
	sourceRecipe := fs.String("source-recipe", "", "source recipe for -emit-candidate-source")
	registers := fs.Int("max-registers", 0, "register cap for -emit-candidate-source")
	oracle := fs.Bool("oracle", false, "emit the exact expected tokens without CUDA")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || o.vocab < 2 || o.vocab > 4<<20 {
		return errors.New("BatchArgmax campaign requires vocabulary in [2,4194304]")
	}
	switch {
	case *candidateSource:
		if *oracle || o.cubin != "" || o.digests != "" || o.output != "" || o.prepare != "" || o.source != "" || o.baselineOnly || o.pilotSHA != "" {
			return errors.New("BatchArgmax source emission accepts only a source recipe or register budget")
		}
		if *sourceRecipe != "" {
			if *registers != 0 || *sourceRecipe != batchargmax.PairedLoad {
				return errors.New("unsupported or conflicting BatchArgmax source recipe")
			}
			source, err := batchargmax.RewritePairedLoad([]byte(ForwardKernelsCUDA))
			if err != nil {
				return err
			}
			_, err = out.Write(source)
			return err
		}
		source, err := batchArgmaxCandidateSource(ForwardKernelsCUDA, *registers)
		if err != nil {
			return err
		}
		_, err = io.WriteString(out, source)
		return err
	case *sourceRecipe != "":
		return errors.New("BatchArgmax source recipe requires -emit-candidate-source")
	case *registers != 0:
		return errors.New("BatchArgmax register budget requires -emit-candidate-source")
	case *oracle:
		if o.cubin != "" || o.digests != "" || o.output != "" || o.prepare != "" || o.source != "" || o.baselineOnly || o.pilotSHA != "" {
			return errors.New("BatchArgmax oracle accepts only vocabulary")
		}
		_, err := io.WriteString(out, batchArgmaxCampaignLine(o.vocab, batchArgmaxCampaignExpected(o.vocab)))
		return err
	case o.prepare != "":
		if o.baselineOnly == (o.source != "") || o.cubin != "" || o.digests != "" || o.pilotSHA != "" || o.output != "" {
			return errors.New("BatchArgmax preparation requires exactly one of baseline-only mode or candidate source")
		}
	case o.cubin == "" || (o.digests == "") == (o.pilotSHA == "") || o.output == "" || o.source != "" || o.baselineOnly:
		return errors.New("BatchArgmax execution requires CUBIN, exactly one artifact pin mode and output digest path")
	}
	if batchArgmaxCampaignNative == nil {
		return errors.New("BatchArgmax campaign CUDA execution requires Linux")
	}
	return batchArgmaxCampaignNative(o, out)
}

// This exact anchor limits the edit to the embedded production entry and
// refuses a changed declaration until its register-only edit is reviewed.
func batchArgmaxCandidateSource(source string, registers int) (string, error) {
	if registers < 1 || registers > 255 {
		return "", errors.New("BatchArgmax register budget must be in [1,255]")
	}
	const prefix = `extern "C" __global__ void `
	const entry = "BatchArgmax("
	if strings.Count(source, prefix+entry) != 1 || strings.Count(source, entry) != 1 {
		return "", errors.New("expected one unqualified production BatchArgmax declaration")
	}
	return strings.Replace(source, prefix+entry, fmt.Sprintf("%s__maxnreg__(%d) %s", prefix, registers, entry), 1), nil
}

func batchArgmaxCampaignExpected(vocab int) [2]int32 {
	return [2]int32{int32(vocab - 1), int32((vocab - 1) / 2)}
}

func batchArgmaxCampaignLogits(logits []float32, trial int) {
	for i := range logits {
		logits[i] = -1 - float32(i%97)
	}
	logits[len(logits)-1] = 1
	if trial == 1 {
		logits[(len(logits)-1)/2] = 1
	}
}

func batchArgmaxCampaignLine(vocab int, tokens [2]int32) string {
	var raw [8]byte
	binary.LittleEndian.PutUint32(raw[:4], uint32(tokens[0]))
	binary.LittleEndian.PutUint32(raw[4:], uint32(tokens[1]))
	return fmt.Sprintf("batch-argmax-ok vocab=%d iterations=2 output_sha256=%x\n", vocab, sha256.Sum256(raw[:]))
}

func readBatchArgmaxCampaignFile(path string, limit int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err == nil && (len(data) == 0 || int64(len(data)) > limit) {
		err = fmt.Errorf("%s is empty or exceeds %d bytes", path, limit)
	}
	return data, err
}

func readBatchArgmaxCampaignImage(path, pins, pilotSHA string) ([]byte, error) {
	var digests []string
	if pilotSHA != "" {
		if pins != "" || !receipt.ValidDigest("sha256:"+pilotSHA) {
			return nil, errors.New("BatchArgmax pilot requires one audited baseline CUBIN digest")
		}
		digests = []string{pilotSHA}
	} else {
		digests = strings.Split(pins, ",")
		if len(digests) != 2 || digests[0] == digests[1] ||
			!receipt.ValidDigest("sha256:"+digests[0]) || !receipt.ValidDigest("sha256:"+digests[1]) {
			return nil, errors.New("BatchArgmax campaign requires two distinct audited CUBIN digests")
		}
	}
	data, err := readBatchArgmaxCampaignFile(path, 64<<20)
	if err != nil {
		return nil, err
	}
	hash := fmt.Sprintf("%x", sha256.Sum256(data))
	if !slices.Contains(digests, hash) {
		return nil, errors.New("BatchArgmax CUBIN differs from the audited arms")
	}
	e, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	defer e.Close()
	if e.Machine != elf.EM_CUDA || e.Type != elf.ET_EXEC || e.Class != elf.ELFCLASS64 || e.Section(".text."+argmaxEntry) == nil {
		return nil, errors.New("BatchArgmax campaign requires a native CUDA executable with the BatchArgmax entry")
	}
	return data, nil
}

func writeBatchArgmaxCampaignDigest(path, line string) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".batch-argmax-digest-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = fmt.Fprintf(f, "%x\n", sha256.Sum256([]byte(line)))
	if err := errors.Join(err, f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
