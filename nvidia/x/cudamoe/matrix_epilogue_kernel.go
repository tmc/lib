// SPDX-License-Identifier: Apache-2.0

package cudamoe

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

func validMatrixEpilogueTarget(target string) bool {
	switch target {
	case "sm_90", "sm_90a", "sm_100a", "sm_121a":
		return true
	default:
		return false
	}
}

func compileMatrixEpilogue(target, source, entry string, schema cudakernel.Schema) (*cudakernel.Artifact, error) {
	if !validMatrixEpilogueTarget(target) {
		return nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	opts := []nvrtcx.Option{
		nvrtcx.WithPhysicalArchTarget(target),
		nvrtcx.WithStandard("c++17"),
		nvrtcx.WithOutput(nvrtcx.OutputCUBIN),
	}
	flags, err := nvrtcx.CompileFlags(opts...)
	if err != nil {
		return nil, fmt.Errorf("cudamoe: matrix epilogue compiler options: %w", err)
	}
	cm, err := nvrtcx.Compile(source, opts...)
	if err != nil {
		return nil, fmt.Errorf("cudamoe: compile %s: %w", entry, err)
	}
	a, err := cm.ToArtifact(entry, schema, target)
	if err != nil {
		return nil, fmt.Errorf("cudamoe: %s artifact: %w", entry, err)
	}
	spec := a.Spec()
	spec.CompilerOpts = flags
	return cudakernel.NewArtifactFromSpec(spec)
}

// SharedInputMultiProjBF16Source returns the CUDA C++ source and entry symbol
// for the shared-input BF16 multi-projection kernel corresponding to
// [SharedInputMultiProjBF16].
func SharedInputMultiProjBF16Source() (source string, entry string) {
	return sharedInputMultiProjBF16Source, "cudamoe_shared_input_multiproj_bf16"
}

// SmallMMatMulBF16Source returns the CUDA C++ source and entry symbol for the
// small-M BF16 matrix multiplication kernel corresponding to
// [SmallMMatMulBF16].
func SmallMMatMulBF16Source() (source string, entry string) {
	return smallMMatMulBF16Source, "cudamoe_small_m_matmul_bf16"
}

// ProjArgmaxEpilogueBF16Source returns the CUDA C++ source and entry symbol for
// the online vocabulary projection + argmax epilogue kernel corresponding to
// [ProjArgmaxEpilogueBF16].
func ProjArgmaxEpilogueBF16Source() (source string, entry string) {
	return projArgmaxEpilogueBF16Source, "cudamoe_proj_argmax_epilogue_bf16"
}

// ProjTopKEpilogueBF16Source returns the CUDA C++ source and entry symbol for
// the online vocabulary projection + top-K epilogue kernel corresponding to
// [ProjTopKEpilogueBF16].
func ProjTopKEpilogueBF16Source() (source string, entry string) {
	return projTopKEpilogueBF16Source, "cudamoe_proj_topk_epilogue_bf16"
}

// ProjSpecVerifyEpilogueBF16Source returns the CUDA C++ source and entry symbol
// for the online vocabulary projection + speculative draft verification epilogue
// kernel corresponding to [ProjSpecVerifyEpilogueBF16].
func ProjSpecVerifyEpilogueBF16Source() (source string, entry string) {
	return projSpecVerifyEpilogueBF16Source, "cudamoe_proj_spec_verify_epilogue_bf16"
}

// SharedInputMultiProjBF16Artifact compiles [SharedInputMultiProjBF16Source]
// for target ("sm_90", "sm_90a", "sm_100a", or "sm_121a").
func SharedInputMultiProjBF16Artifact(target string) (*cudakernel.Artifact, error) {
	schema, err := sharedInputMultiProjBF16Schema()
	if err != nil {
		return nil, err
	}
	src, entry := SharedInputMultiProjBF16Source()
	return compileMatrixEpilogue(target, src, entry, schema)
}

// SmallMMatMulBF16Artifact compiles [SmallMMatMulBF16Source] for target
// ("sm_90", "sm_90a", "sm_100a", or "sm_121a").
func SmallMMatMulBF16Artifact(target string) (*cudakernel.Artifact, error) {
	schema, err := smallMMatMulBF16Schema()
	if err != nil {
		return nil, err
	}
	src, entry := SmallMMatMulBF16Source()
	return compileMatrixEpilogue(target, src, entry, schema)
}

// ProjArgmaxEpilogueBF16Artifact compiles [ProjArgmaxEpilogueBF16Source] for
// target ("sm_90", "sm_90a", "sm_100a", or "sm_121a").
func ProjArgmaxEpilogueBF16Artifact(target string) (*cudakernel.Artifact, error) {
	schema, err := projArgmaxEpilogueBF16Schema()
	if err != nil {
		return nil, err
	}
	src, entry := ProjArgmaxEpilogueBF16Source()
	return compileMatrixEpilogue(target, src, entry, schema)
}

// ProjTopKEpilogueBF16Artifact compiles [ProjTopKEpilogueBF16Source] for
// target ("sm_90", "sm_90a", "sm_100a", or "sm_121a").
func ProjTopKEpilogueBF16Artifact(target string) (*cudakernel.Artifact, error) {
	schema, err := projTopKEpilogueBF16Schema()
	if err != nil {
		return nil, err
	}
	src, entry := ProjTopKEpilogueBF16Source()
	return compileMatrixEpilogue(target, src, entry, schema)
}

// ProjSpecVerifyEpilogueBF16Artifact compiles [ProjSpecVerifyEpilogueBF16Source]
// for target ("sm_90", "sm_90a", "sm_100a", or "sm_121a").
func ProjSpecVerifyEpilogueBF16Artifact(target string) (*cudakernel.Artifact, error) {
	schema, err := projSpecVerifyEpilogueBF16Schema()
	if err != nil {
		return nil, err
	}
	src, entry := ProjSpecVerifyEpilogueBF16Source()
	return compileMatrixEpilogue(target, src, entry, schema)
}

func f32ToBF16RNEArtifact(target string) (*cudakernel.Artifact, error) {
	schema, err := f32ToBF16RNESchema()
	if err != nil {
		return nil, err
	}
	return compileMatrixEpilogue(target, f32ToBF16RNESource, "cudamoe_f32_to_bf16_rne", schema)
}

func loadMatrixEpilogueModule(dev *cuda.Device, art *cudakernel.Artifact) (*cuda.Module, *cuda.Kernel, error) {
	raw, err := art.Load(dev)
	if err != nil {
		return nil, nil, err
	}
	mod, err := cuda.OwnModule(dev, raw)
	if err != nil {
		_ = dev.WithContext(func() error { return raw.Close() })
		return nil, nil, err
	}
	fn, err := mod.Function(art.EntryPoint())
	if err != nil {
		_ = mod.Close()
		return nil, nil, err
	}
	return mod, fn, nil
}

// LaunchSharedInputMultiProjBF16 compiles and launches
// [SharedInputMultiProjBF16Artifact] on dev and stream, returning the projected
// float32 outputs for each weight matrix in weightsBF16.
func LaunchSharedInputMultiProjBF16(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	xBF16 []uint16,
	weightsBF16 [][]uint16,
	mRows, kCols int,
	outDims []int,
) (_ [][]float32, retErr error) {
	if dev == nil || stream == nil {
		return nil, errors.New("cudamoe: dev and stream must not be nil")
	}
	if !validMatrixEpilogueTarget(target) {
		return nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	if _, err := decodeCheckedBF16Input(xBF16, mRows, kCols); err != nil {
		return nil, err
	}
	if len(weightsBF16) == 0 {
		return nil, errors.New("cudamoe: weightsBF16 must not be empty")
	}
	if len(weightsBF16) != len(outDims) {
		return nil, fmt.Errorf("cudamoe: len(weightsBF16) = %d, want len(outDims) = %d", len(weightsBF16), len(outDims))
	}
	for p, n := range outDims {
		if n <= 0 || n > math.MaxInt/kCols || mRows > math.MaxInt/n {
			return nil, fmt.Errorf("cudamoe: invalid outDims[%d] = %d", p, n)
		}
		if len(weightsBF16[p]) != n*kCols {
			return nil, fmt.Errorf("cudamoe: len(weightsBF16[%d]) = %d, want %d", p, len(weightsBF16[p]), n*kCols)
		}
	}

	art, err := SharedInputMultiProjBF16Artifact(target)
	if err != nil {
		return nil, err
	}
	mod, fn, err := loadMatrixEpilogueModule(dev, art)
	if err != nil {
		return nil, err
	}
	defer func() {
		if cerr := mod.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()

	xDev, err := cudamem.Alloc[uint16](dev, len(xBF16))
	if err != nil {
		return nil, err
	}
	defer func() {
		if ferr := xDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	if err := xDev.CopyFromHost(xBF16); err != nil {
		return nil, err
	}

	outputs := make([][]float32, len(outDims))
	for p := 0; p < len(outDims); p += 2 {
		n0 := outDims[p]
		w0Dev, err := cudamem.Alloc[uint16](dev, len(weightsBF16[p]))
		if err != nil {
			return nil, err
		}
		y0Dev, err := cudamem.Alloc[float32](dev, mRows*n0)
		if err != nil {
			_ = w0Dev.Free()
			return nil, err
		}
		if err := w0Dev.CopyFromHost(weightsBF16[p]); err != nil {
			_ = y0Dev.Free()
			_ = w0Dev.Free()
			return nil, err
		}

		n1 := 0
		w1Dev := w0Dev
		y1Dev := y0Dev
		var freePair func() error
		if p+1 < len(outDims) {
			n1 = outDims[p+1]
			var err1 error
			w1Dev, err1 = cudamem.Alloc[uint16](dev, len(weightsBF16[p+1]))
			if err1 != nil {
				_ = y0Dev.Free()
				_ = w0Dev.Free()
				return nil, err1
			}
			y1Dev, err1 = cudamem.Alloc[float32](dev, mRows*n1)
			if err1 != nil {
				_ = w1Dev.Free()
				_ = y0Dev.Free()
				_ = w0Dev.Free()
				return nil, err1
			}
			if err1 := w1Dev.CopyFromHost(weightsBF16[p+1]); err1 != nil {
				_ = y1Dev.Free()
				_ = w1Dev.Free()
				_ = y0Dev.Free()
				_ = w0Dev.Free()
				return nil, err1
			}
			freePair = func() error {
				return errors.Join(y1Dev.Free(), w1Dev.Free(), y0Dev.Free(), w0Dev.Free())
			}
		} else {
			freePair = func() error {
				return errors.Join(y0Dev.Free(), w0Dev.Free())
			}
		}

		args := []any{xDev, w0Dev, w1Dev, y0Dev, y1Dev, uint32(mRows), uint32(n0), uint32(n1), uint32(kCols)}
		if err := cudalaunch.OwnedKernel(fn).Grid(4, 1, 1).Block(128, 1, 1).On(stream).Launch(args...); err != nil {
			return nil, errors.Join(err, freePair())
		}
		if err := stream.Synchronize(ctx); err != nil {
			return nil, errors.Join(err, freePair())
		}
		out0 := make([]float32, mRows*n0)
		if err := y0Dev.CopyToHost(out0); err != nil {
			return nil, errors.Join(err, freePair())
		}
		outputs[p] = out0
		if n1 > 0 {
			out1 := make([]float32, mRows*n1)
			if err := y1Dev.CopyToHost(out1); err != nil {
				return nil, errors.Join(err, freePair())
			}
			outputs[p+1] = out1
		}
		if err := freePair(); err != nil {
			return nil, err
		}
	}
	return outputs, nil
}

// LaunchSmallMMatMulBF16 compiles and launches [SmallMMatMulBF16Artifact] on
// dev and stream for 1 <= mRows <= [MaxSmallM].
func LaunchSmallMMatMulBF16(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	aBF16, bBF16 []uint16,
	mRows, nCols, kCols int,
) (_ []float32, retErr error) {
	if dev == nil || stream == nil {
		return nil, errors.New("cudamoe: dev and stream must not be nil")
	}
	if !validMatrixEpilogueTarget(target) {
		return nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	if mRows < 1 || mRows > MaxSmallM {
		return nil, fmt.Errorf("cudamoe: m %d outside [1, %d]", mRows, MaxSmallM)
	}
	if nCols <= 0 || kCols <= 0 {
		return nil, fmt.Errorf("cudamoe: dimensions n=%d and k=%d must be positive", nCols, kCols)
	}
	if _, err := decodeCheckedBF16Input(aBF16, mRows, kCols); err != nil {
		return nil, err
	}
	if _, err := decodeCheckedBF16Input(bBF16, nCols, kCols); err != nil {
		return nil, err
	}

	art, err := SmallMMatMulBF16Artifact(target)
	if err != nil {
		return nil, err
	}
	mod, fn, err := loadMatrixEpilogueModule(dev, art)
	if err != nil {
		return nil, err
	}
	defer func() {
		if cerr := mod.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()

	aDev, err := cudamem.Alloc[uint16](dev, len(aBF16))
	if err != nil {
		return nil, err
	}
	defer func() {
		if ferr := aDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	bDev, err := cudamem.Alloc[uint16](dev, len(bBF16))
	if err != nil {
		return nil, err
	}
	defer func() {
		if ferr := bDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	yDev, err := cudamem.Alloc[float32](dev, mRows*nCols)
	if err != nil {
		return nil, err
	}
	defer func() {
		if ferr := yDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()

	if err := aDev.CopyFromHost(aBF16); err != nil {
		return nil, err
	}
	if err := bDev.CopyFromHost(bBF16); err != nil {
		return nil, err
	}
	args := []any{aDev, bDev, yDev, uint32(mRows), uint32(nCols), uint32(kCols)}
	if err := cudalaunch.OwnedKernel(fn).Grid(4, 1, 1).Block(128, 1, 1).On(stream).Launch(args...); err != nil {
		return nil, err
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, err
	}
	out := make([]float32, mRows*nCols)
	if err := yDev.CopyToHost(out); err != nil {
		return nil, err
	}
	return out, nil
}

// LaunchProjArgmaxEpilogueBF16 compiles and launches
// [ProjArgmaxEpilogueBF16Artifact] on dev and stream, returning per-row greedy
// token IDs and maximum logits without materializing a dense logit matrix.
func LaunchProjArgmaxEpilogueBF16(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	xBF16, wVocabBF16 []uint16,
	mRows, vocabSize, kCols int,
) (tokenIDs []int32, maxLogits []float32, retErr error) {
	if dev == nil || stream == nil {
		return nil, nil, errors.New("cudamoe: dev and stream must not be nil")
	}
	if !validMatrixEpilogueTarget(target) {
		return nil, nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	if vocabSize <= 0 {
		return nil, nil, fmt.Errorf("cudamoe: vocabSize %d must be positive", vocabSize)
	}
	if _, err := decodeCheckedBF16Input(xBF16, mRows, kCols); err != nil {
		return nil, nil, err
	}
	if _, err := decodeCheckedBF16Input(wVocabBF16, vocabSize, kCols); err != nil {
		return nil, nil, err
	}

	art, err := ProjArgmaxEpilogueBF16Artifact(target)
	if err != nil {
		return nil, nil, err
	}
	mod, fn, err := loadMatrixEpilogueModule(dev, art)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if cerr := mod.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()

	xDev, err := cudamem.Alloc[uint16](dev, len(xBF16))
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := xDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	wDev, err := cudamem.Alloc[uint16](dev, len(wVocabBF16))
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := wDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	idDev, err := cudamem.Alloc[int32](dev, mRows)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := idDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	valDev, err := cudamem.Alloc[float32](dev, mRows)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := valDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()

	if err := xDev.CopyFromHost(xBF16); err != nil {
		return nil, nil, err
	}
	if err := wDev.CopyFromHost(wVocabBF16); err != nil {
		return nil, nil, err
	}
	args := []any{xDev, wDev, idDev, valDev, uint32(mRows), uint32(vocabSize), uint32(kCols)}
	if err := cudalaunch.OwnedKernel(fn).Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(args...); err != nil {
		return nil, nil, err
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, nil, err
	}
	tokenIDs = make([]int32, mRows)
	maxLogits = make([]float32, mRows)
	if err := idDev.CopyToHost(tokenIDs); err != nil {
		return nil, nil, err
	}
	if err := valDev.CopyToHost(maxLogits); err != nil {
		return nil, nil, err
	}
	return tokenIDs, maxLogits, nil
}

// LaunchProjTopKEpilogueBF16 compiles and launches
// [ProjTopKEpilogueBF16Artifact] on dev and stream, returning per-row top-K
// token IDs and logits without materializing a dense logit matrix.
func LaunchProjTopKEpilogueBF16(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	xBF16, wVocabBF16 []uint16,
	mRows, vocabSize, kCols, topK int,
) (topKIDs [][]int32, topKLogits [][]float32, retErr error) {
	if dev == nil || stream == nil {
		return nil, nil, errors.New("cudamoe: dev and stream must not be nil")
	}
	if !validMatrixEpilogueTarget(target) {
		return nil, nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	if vocabSize <= 0 {
		return nil, nil, fmt.Errorf("cudamoe: vocabSize %d must be positive", vocabSize)
	}
	if topK < 1 || topK > vocabSize || topK > 64 {
		return nil, nil, fmt.Errorf("cudamoe: topK %d outside [1, min(%d, 64)]", topK, vocabSize)
	}
	if _, err := decodeCheckedBF16Input(xBF16, mRows, kCols); err != nil {
		return nil, nil, err
	}
	if _, err := decodeCheckedBF16Input(wVocabBF16, vocabSize, kCols); err != nil {
		return nil, nil, err
	}

	art, err := ProjTopKEpilogueBF16Artifact(target)
	if err != nil {
		return nil, nil, err
	}
	mod, fn, err := loadMatrixEpilogueModule(dev, art)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if cerr := mod.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()

	xDev, err := cudamem.Alloc[uint16](dev, len(xBF16))
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := xDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	wDev, err := cudamem.Alloc[uint16](dev, len(wVocabBF16))
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := wDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	idDev, err := cudamem.Alloc[int32](dev, mRows*topK)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := idDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	valDev, err := cudamem.Alloc[float32](dev, mRows*topK)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		if ferr := valDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()

	if err := xDev.CopyFromHost(xBF16); err != nil {
		return nil, nil, err
	}
	if err := wDev.CopyFromHost(wVocabBF16); err != nil {
		return nil, nil, err
	}
	args := []any{xDev, wDev, idDev, valDev, uint32(mRows), uint32(vocabSize), uint32(kCols), uint32(topK)}
	if err := cudalaunch.OwnedKernel(fn).Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(args...); err != nil {
		return nil, nil, err
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, nil, err
	}
	flatIDs := make([]int32, mRows*topK)
	flatVals := make([]float32, mRows*topK)
	if err := idDev.CopyToHost(flatIDs); err != nil {
		return nil, nil, err
	}
	if err := valDev.CopyToHost(flatVals); err != nil {
		return nil, nil, err
	}
	topKIDs = make([][]int32, mRows)
	topKLogits = make([][]float32, mRows)
	for r := 0; r < mRows; r++ {
		topKIDs[r] = flatIDs[r*topK : (r+1)*topK]
		topKLogits[r] = flatVals[r*topK : (r+1)*topK]
	}
	return topKIDs, topKLogits, nil
}

// LaunchProjSpecVerifyEpilogueBF16 compiles and launches
// [ProjSpecVerifyEpilogueBF16Artifact] on dev and stream, verifying proposed
// draftTokens against greedy target argmax token IDs without materializing a
// dense logit matrix.
func LaunchProjSpecVerifyEpilogueBF16(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	xBF16, wVocabBF16 []uint16,
	draftTokens []int32,
	vocabSize, kCols int,
) (acceptedCount int, bonusTokenID int32, targetTokens []int32, retErr error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return 0, 0, nil, err
	}
	if dev == nil || stream == nil {
		return 0, 0, nil, errors.New("cudamoe: dev and stream must not be nil")
	}
	if !validMatrixEpilogueTarget(target) {
		return 0, 0, nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	draftK := len(draftTokens)
	if draftK < 1 || draftK > MaxSmallM-1 {
		return 0, 0, nil, fmt.Errorf("cudamoe: len(draftTokens) = %d outside [1, %d]", draftK, MaxSmallM-1)
	}
	if vocabSize <= 0 || kCols <= 0 {
		return 0, 0, nil, fmt.Errorf("cudamoe: dimensions vocabSize=%d and kCols=%d must be positive", vocabSize, kCols)
	}
	mRows := draftK + 1
	if _, err := decodeCheckedBF16Input(xBF16, mRows, kCols); err != nil {
		return 0, 0, nil, err
	}
	if _, err := decodeCheckedBF16Input(wVocabBF16, vocabSize, kCols); err != nil {
		return 0, 0, nil, err
	}
	for i, tok := range draftTokens {
		if tok < 0 || int(tok) >= vocabSize {
			return 0, 0, nil, fmt.Errorf("cudamoe: draftTokens[%d] = %d outside [0, %d)", i, tok, vocabSize)
		}
	}

	art, err := ProjSpecVerifyEpilogueBF16Artifact(target)
	if err != nil {
		return 0, 0, nil, err
	}
	mod, fn, err := loadMatrixEpilogueModule(dev, art)
	if err != nil {
		return 0, 0, nil, err
	}
	defer func() {
		if cerr := mod.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()

	xDev, err := cudamem.Alloc[uint16](dev, len(xBF16))
	if err != nil {
		return 0, 0, nil, err
	}
	defer func() {
		if ferr := xDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	wDev, err := cudamem.Alloc[uint16](dev, len(wVocabBF16))
	if err != nil {
		return 0, 0, nil, err
	}
	defer func() {
		if ferr := wDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	draftDev, err := cudamem.Alloc[int32](dev, draftK)
	if err != nil {
		return 0, 0, nil, err
	}
	defer func() {
		if ferr := draftDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	targetDev, err := cudamem.Alloc[int32](dev, mRows)
	if err != nil {
		return 0, 0, nil, err
	}
	defer func() {
		if ferr := targetDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	summaryDev, err := cudamem.Alloc[int32](dev, 2)
	if err != nil {
		return 0, 0, nil, err
	}
	defer func() {
		if ferr := summaryDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()

	if err := xDev.CopyFromHost(xBF16); err != nil {
		return 0, 0, nil, err
	}
	if err := wDev.CopyFromHost(wVocabBF16); err != nil {
		return 0, 0, nil, err
	}
	if err := draftDev.CopyFromHost(draftTokens); err != nil {
		return 0, 0, nil, err
	}

	args := []any{xDev, wDev, draftDev, targetDev, summaryDev, uint32(draftK), uint32(vocabSize), uint32(kCols)}
	if err := cudalaunch.OwnedKernel(fn).Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(args...); err != nil {
		return 0, 0, nil, err
	}
	if err := stream.Synchronize(ctx); err != nil {
		return 0, 0, nil, err
	}

	targetTokens = make([]int32, mRows)
	summary := make([]int32, 2)
	if err := targetDev.CopyToHost(targetTokens); err != nil {
		return 0, 0, nil, err
	}
	if err := summaryDev.CopyToHost(summary); err != nil {
		return 0, 0, nil, err
	}
	return int(summary[0]), summary[1], targetTokens, nil
}

// LaunchChainedStepPipelineBF16 executes SmallMMatMulBF16(xNormBF16, wProjBF16) -> on-device BF16 RNE conversion ->
// ProjArgmaxEpilogueBF16(lastRow, wVocabBF16) chained in GPU memory on a single stream without intermediate
// host roundtrips before synchronizing once at the end.
func LaunchChainedStepPipelineBF16(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	xNormBF16, wProjBF16, wVocabBF16 []uint16,
	mRows, kCols, vocabSize int,
) (projBF16 []uint16, tokenIDs []int32, maxLogits []float32, retErr error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, nil, err
	}
	if dev == nil || stream == nil {
		return nil, nil, nil, errors.New("cudamoe: dev and stream must not be nil")
	}
	if !validMatrixEpilogueTarget(target) {
		return nil, nil, nil, fmt.Errorf("cudamoe: unsupported matrix epilogue target %q", target)
	}
	if mRows < 1 || mRows > MaxSmallM {
		return nil, nil, nil, fmt.Errorf("cudamoe: m %d outside [1, %d]", mRows, MaxSmallM)
	}
	if kCols <= 0 || vocabSize <= 0 {
		return nil, nil, nil, fmt.Errorf("cudamoe: dimensions kCols=%d and vocabSize=%d must be positive", kCols, vocabSize)
	}
	if _, err := decodeCheckedBF16Input(xNormBF16, mRows, kCols); err != nil {
		return nil, nil, nil, err
	}
	if _, err := decodeCheckedBF16Input(wProjBF16, kCols, kCols); err != nil {
		return nil, nil, nil, err
	}
	if _, err := decodeCheckedBF16Input(wVocabBF16, vocabSize, kCols); err != nil {
		return nil, nil, nil, err
	}

	matmulArt, err := SmallMMatMulBF16Artifact(target)
	if err != nil {
		return nil, nil, nil, err
	}
	convArt, err := f32ToBF16RNEArtifact(target)
	if err != nil {
		return nil, nil, nil, err
	}
	argmaxArt, err := ProjArgmaxEpilogueBF16Artifact(target)
	if err != nil {
		return nil, nil, nil, err
	}

	modMatMul, fnMatMul, err := loadMatrixEpilogueModule(dev, matmulArt)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if cerr := modMatMul.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()
	modConv, fnConv, err := loadMatrixEpilogueModule(dev, convArt)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if cerr := modConv.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()
	modArgmax, fnArgmax, err := loadMatrixEpilogueModule(dev, argmaxArt)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if cerr := modArgmax.Close(); cerr != nil {
			retErr = errors.Join(retErr, cerr)
		}
	}()

	xNormDev, err := cudamem.Alloc[uint16](dev, len(xNormBF16))
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := xNormDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	wProjDev, err := cudamem.Alloc[uint16](dev, len(wProjBF16))
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := wProjDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	wVocabDev, err := cudamem.Alloc[uint16](dev, len(wVocabBF16))
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := wVocabDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	yF32Dev, err := cudamem.Alloc[float32](dev, mRows*kCols)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := yF32Dev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	projBF16Dev, err := cudamem.Alloc[uint16](dev, mRows*kCols)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := projBF16Dev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	idDev, err := cudamem.Alloc[int32](dev, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := idDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()
	valDev, err := cudamem.Alloc[float32](dev, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if ferr := valDev.Free(); ferr != nil {
			retErr = errors.Join(retErr, ferr)
		}
	}()

	if err := xNormDev.CopyFromHost(xNormBF16); err != nil {
		return nil, nil, nil, err
	}
	if err := wProjDev.CopyFromHost(wProjBF16); err != nil {
		return nil, nil, nil, err
	}
	if err := wVocabDev.CopyFromHost(wVocabBF16); err != nil {
		return nil, nil, nil, err
	}

	var launched bool
	defer func() {
		if launched {
			if syncErr := stream.Synchronize(ctx); syncErr != nil {
				retErr = errors.Join(retErr, syncErr)
			}
		}
	}()

	launched = true
	matmulArgs := []any{xNormDev, wProjDev, yF32Dev, uint32(mRows), uint32(kCols), uint32(kCols)}
	if err := cudalaunch.OwnedKernel(fnMatMul).Grid(4, 1, 1).Block(128, 1, 1).On(stream).Launch(matmulArgs...); err != nil {
		return nil, nil, nil, err
	}

	convArgs := []any{yF32Dev, projBF16Dev, uint32(mRows * kCols)}
	if err := cudalaunch.OwnedKernel(fnConv).Grid(4, 1, 1).Block(128, 1, 1).On(stream).Launch(convArgs...); err != nil {
		return nil, nil, nil, err
	}

	lastRowDev := projBF16Dev.Slice((mRows-1)*kCols, mRows*kCols)
	argmaxArgs := []any{lastRowDev, wVocabDev, idDev, valDev, uint32(1), uint32(vocabSize), uint32(kCols)}
	if err := cudalaunch.OwnedKernel(fnArgmax).Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(argmaxArgs...); err != nil {
		return nil, nil, nil, err
	}

	if err := stream.Synchronize(ctx); err != nil {
		return nil, nil, nil, err
	}
	launched = false

	projBF16 = make([]uint16, mRows*kCols)
	tokenIDs = make([]int32, 1)
	maxLogits = make([]float32, 1)
	if err := projBF16Dev.CopyToHost(projBF16); err != nil {
		return nil, nil, nil, err
	}
	if err := idDev.CopyToHost(tokenIDs); err != nil {
		return nil, nil, nil, err
	}
	if err := valDev.CopyToHost(maxLogits); err != nil {
		return nil, nil, nil, err
	}
	return projBF16, tokenIDs, maxLogits, nil
}

func sharedInputMultiProjBF16Schema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "x", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "w0", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "w1", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "y0", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "y1", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "m", Type: "u32"},
		cudakernel.Param{Name: "n0", Type: "u32"},
		cudakernel.Param{Name: "n1", Type: "u32"},
		cudakernel.Param{Name: "k", Type: "u32"},
	)
}

func smallMMatMulBF16Schema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "x", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "w", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "y", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "m", Type: "u32"},
		cudakernel.Param{Name: "n", Type: "u32"},
		cudakernel.Param{Name: "k", Type: "u32"},
	)
}

func projArgmaxEpilogueBF16Schema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "x", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "w_vocab", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "best_ids", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "best_vals", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "m", Type: "u32"},
		cudakernel.Param{Name: "vocab_size", Type: "u32"},
		cudakernel.Param{Name: "k", Type: "u32"},
	)
}

func projTopKEpilogueBF16Schema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "x", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "w_vocab", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "topk_ids", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "topk_vals", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "m", Type: "u32"},
		cudakernel.Param{Name: "vocab_size", Type: "u32"},
		cudakernel.Param{Name: "k", Type: "u32"},
		cudakernel.Param{Name: "top_k", Type: "u32"},
	)
}

func projSpecVerifyEpilogueBF16Schema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "x", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "w_vocab", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "draft_ids", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "target_ids", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "out_summary", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "draft_k", Type: "u32"},
		cudakernel.Param{Name: "vocab_size", Type: "u32"},
		cudakernel.Param{Name: "k", Type: "u32"},
	)
}

func f32ToBF16RNESchema() (cudakernel.Schema, error) {
	return cudakernel.NewSchema(
		cudakernel.Param{Name: "in_f32", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "out_bf16", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "count", Type: "u32"},
	)
}

const bf16Dot8LaneDeviceHelper = `
__device__ __forceinline__ float cudamoe_decode_bf16(unsigned short bits) {
  return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short cudamoe_encode_bf16_rne(float f) {
  unsigned int bits = __float_as_uint(f);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return 0x7fc0U;
  }
  unsigned int round_bias = 0x7fffU + ((bits >> 16) & 1U);
  return (unsigned short)((bits + round_bias) >> 16);
}

__device__ __forceinline__ float cudamoe_dot_bf16_row_8lane(
    const unsigned short* x_row, const unsigned short* w_row, unsigned k) {
  float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  unsigned base = 0;
  for (; base + 8 <= k; base += 8) {
    #pragma unroll
    for (unsigned l = 0; l < 8; ++l) {
      float xv = cudamoe_decode_bf16(x_row[base + l]);
      float wv = cudamoe_decode_bf16(w_row[base + l]);
      lanes[l] = __fadd_rn(lanes[l], __fmul_rn(xv, wv));
    }
  }
  for (unsigned l = 0; base + l < k; ++l) {
    float xv = cudamoe_decode_bf16(x_row[base + l]);
    float wv = cudamoe_decode_bf16(w_row[base + l]);
    lanes[l] = __fadd_rn(lanes[l], __fmul_rn(xv, wv));
  }
  float s01 = __fadd_rn(lanes[0], lanes[1]);
  float s23 = __fadd_rn(lanes[2], lanes[3]);
  float s45 = __fadd_rn(lanes[4], lanes[5]);
  float s67 = __fadd_rn(lanes[6], lanes[7]);
  return __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67));
}
`

const sharedInputMultiProjBF16Source = bf16Dot8LaneDeviceHelper + `
extern "C" __global__ void cudamoe_shared_input_multiproj_bf16(
    const unsigned short* x,
    const unsigned short* w0,
    const unsigned short* w1,
    float* y0,
    float* y1,
    unsigned m,
    unsigned n0,
    unsigned n1,
    unsigned k) {
  if (!x || !w0 || !y0 || m == 0 || n0 == 0 || k == 0) return;
  unsigned total_cols = n0 + ((w1 && y1) ? n1 : 0U);
  unsigned long long total = (unsigned long long)m * (unsigned long long)total_cols;
  unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
  for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total;
       idx += stride) {
    unsigned r = (unsigned)(idx / total_cols);
    unsigned c = (unsigned)(idx % total_cols);
    const unsigned short* x_row = x + (unsigned long long)r * k;
    if (c < n0) {
      y0[(unsigned long long)r * n0 + c] =
          cudamoe_dot_bf16_row_8lane(x_row, w0 + (unsigned long long)c * k, k);
    } else if (w1 && y1) {
      unsigned c1 = c - n0;
      y1[(unsigned long long)r * n1 + c1] =
          cudamoe_dot_bf16_row_8lane(x_row, w1 + (unsigned long long)c1 * k, k);
    }
  }
}
`

const smallMMatMulBF16Source = bf16Dot8LaneDeviceHelper + `
extern "C" __global__ void cudamoe_small_m_matmul_bf16(
    const unsigned short* x,
    const unsigned short* w,
    float* y,
    unsigned m,
    unsigned n,
    unsigned k) {
  if (!x || !w || !y || m == 0 || m > 64 || n == 0 || k == 0) return;
  unsigned long long total = (unsigned long long)m * (unsigned long long)n;
  unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
  for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total;
       idx += stride) {
    unsigned r = (unsigned)(idx / n);
    unsigned c = (unsigned)(idx % n);
    y[idx] = cudamoe_dot_bf16_row_8lane(
        x + (unsigned long long)r * k,
        w + (unsigned long long)c * k,
        k);
  }
}
`

const projArgmaxEpilogueBF16Source = bf16Dot8LaneDeviceHelper + `
extern "C" __global__ void cudamoe_proj_argmax_epilogue_bf16(
    const unsigned short* x,
    const unsigned short* w_vocab,
    int* best_ids,
    float* best_vals,
    unsigned m,
    unsigned vocab_size,
    unsigned k) {
  if (!x || !w_vocab || !best_ids || !best_vals || m == 0 || vocab_size == 0 || k == 0) return;
  unsigned stride = gridDim.x * blockDim.x;
  for (unsigned r = blockIdx.x * blockDim.x + threadIdx.x; r < m; r += stride) {
    const unsigned short* x_row = x + (unsigned long long)r * k;
    int best_id = 0;
    float best_val = cudamoe_dot_bf16_row_8lane(x_row, w_vocab, k);
    for (unsigned v = 1; v < vocab_size; ++v) {
      float logit = cudamoe_dot_bf16_row_8lane(
          x_row, w_vocab + (unsigned long long)v * k, k);
      if (logit > best_val || (logit == best_val && (int)v < best_id)) {
        best_val = logit;
        best_id = (int)v;
      }
    }
    best_ids[r] = best_id;
    best_vals[r] = best_val;
  }
}
`

const projTopKEpilogueBF16Source = bf16Dot8LaneDeviceHelper + `
extern "C" __global__ void cudamoe_proj_topk_epilogue_bf16(
    const unsigned short* x,
    const unsigned short* w_vocab,
    int* topk_ids,
    float* topk_vals,
    unsigned m,
    unsigned vocab_size,
    unsigned k,
    unsigned top_k) {
  if (!x || !w_vocab || !topk_ids || !topk_vals ||
      m == 0 || vocab_size == 0 || k == 0 || top_k == 0 || top_k > vocab_size || top_k > 64) {
    return;
  }
  unsigned stride = gridDim.x * blockDim.x;
  for (unsigned r = blockIdx.x * blockDim.x + threadIdx.x; r < m; r += stride) {
    const unsigned short* x_row = x + (unsigned long long)r * k;
    int ids[64];
    float vals[64];
    unsigned count = 0;
    for (unsigned v = 0; v < vocab_size; ++v) {
      float logit = cudamoe_dot_bf16_row_8lane(
          x_row, w_vocab + (unsigned long long)v * k, k);
      int cand_id = (int)v;
      if (count < top_k) {
        ids[count] = cand_id;
        vals[count] = logit;
        for (unsigned i = count; i > 0; --i) {
          if (vals[i] > vals[i - 1] || (vals[i] == vals[i - 1] && ids[i] < ids[i - 1])) {
            float tv = vals[i]; vals[i] = vals[i - 1]; vals[i - 1] = tv;
            int ti = ids[i]; ids[i] = ids[i - 1]; ids[i - 1] = ti;
          } else {
            break;
          }
        }
        ++count;
        continue;
      }
      unsigned last = top_k - 1;
      if (logit < vals[last] || (logit == vals[last] && cand_id >= ids[last])) {
        continue;
      }
      ids[last] = cand_id;
      vals[last] = logit;
      for (unsigned i = last; i > 0; --i) {
        if (vals[i] > vals[i - 1] || (vals[i] == vals[i - 1] && ids[i] < ids[i - 1])) {
          float tv = vals[i]; vals[i] = vals[i - 1]; vals[i - 1] = tv;
          int ti = ids[i]; ids[i] = ids[i - 1]; ids[i - 1] = ti;
        } else {
          break;
        }
      }
    }
    int* row_ids = topk_ids + (unsigned long long)r * top_k;
    float* row_vals = topk_vals + (unsigned long long)r * top_k;
    for (unsigned i = 0; i < top_k; ++i) {
      row_ids[i] = ids[i];
      row_vals[i] = vals[i];
    }
  }
}
`

const projSpecVerifyEpilogueBF16Source = bf16Dot8LaneDeviceHelper + `
extern "C" __global__ void cudamoe_proj_spec_verify_epilogue_bf16(
    const unsigned short* x,
    const unsigned short* w_vocab,
    const int* draft_ids,
    int* target_ids,
    int* out_summary,
    unsigned draft_k,
    unsigned vocab_size,
    unsigned k) {
  if (!x || !w_vocab || !draft_ids || !target_ids || !out_summary ||
      draft_k == 0 || draft_k >= 64 || vocab_size == 0 || k == 0) {
    return;
  }
  if (blockIdx.x != 0) return;
  unsigned m = draft_k + 1U;
  for (unsigned r = threadIdx.x; r < m; r += blockDim.x) {
    const unsigned short* x_row = x + (unsigned long long)r * k;
    int best_id = 0;
    float best_val = cudamoe_dot_bf16_row_8lane(x_row, w_vocab, k);
    for (unsigned v = 1; v < vocab_size; ++v) {
      float logit = cudamoe_dot_bf16_row_8lane(
          x_row, w_vocab + (unsigned long long)v * k, k);
      if (logit > best_val || (logit == best_val && (int)v < best_id)) {
        best_val = logit;
        best_id = (int)v;
      }
    }
    target_ids[r] = best_id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned accepted = draft_k;
    for (unsigned r = 0; r < draft_k; ++r) {
      if (target_ids[r] != draft_ids[r]) {
        accepted = r;
        break;
      }
    }
    out_summary[0] = (int)accepted;
    out_summary[1] = target_ids[accepted];
  }
}
`

const f32ToBF16RNESource = bf16Dot8LaneDeviceHelper + `
extern "C" __global__ void cudamoe_f32_to_bf16_rne(
    const float* in_f32,
    unsigned short* out_bf16,
    unsigned count) {
  if (!in_f32 || !out_bf16 || count == 0) return;
  unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
  for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx < count;
       idx += stride) {
    out_bf16[idx] = cudamoe_encode_bf16_rne(in_f32[idx]);
  }
}
`
