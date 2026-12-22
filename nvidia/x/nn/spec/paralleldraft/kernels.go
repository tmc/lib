// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// KernelSource is the CUDA C++ source of the package's kernels. Each
// kernel's comment states its launch shape and whether it matches the Go
// reference bit for bit.
//
//go:embed kernels.cu
var KernelSource string

// Kernels lists the entry points in KernelSource.
var Kernels = []string{
	"pd_capture",
	"pd_mofa",
	"pd_conv2",
	"pd_attend",
	"pd_matvec",
	"pd_rmsnorm",
	"pd_markov_bias",
	"pd_markov_confidence",
	"pd_argmax",
	"pd_confidence_prefix",
	"pd_folded_latent",
	"pd_folded_logits",
	"pd_accept_greedy",
	"pd_gemm_bf16",
	"pd_rmsnorm_rows",
	"pd_head_norm_rope",
	"pd_swiglu",
	"pd_add",
	"pd_embed_bf16",
	"pd_mofa_bf16",
}

// Compile compiles KernelSource for compute capability major.minor.
func Compile(major, minor int) (*nvrtc.CompiledModule, error) {
	m, err := nvrtc.Compile(KernelSource, nvrtc.WithName("paralleldraft.cu"), nvrtc.WithPhysicalArch(major, minor))
	if err != nil {
		return nil, fmt.Errorf("paralleldraft: compile: %w", err)
	}
	return m, nil
}

// A Module holds the package's kernels loaded on one device. Its methods
// enqueue work on a stream and do not synchronize. Buffers are float32
// unless stated, laid out as the matching CPU reference documents.
type Module struct {
	mod *cuda.Module
	fn  map[string]*cuda.Kernel
}

// Load compiles the kernels for dev and loads them.
func Load(dev *cuda.Device) (*Module, error) {
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("paralleldraft: load: %w", err)
	}
	c, err := Compile(major, minor)
	if err != nil {
		return nil, err
	}
	mod, err := c.LoadModule(dev)
	if err != nil {
		return nil, fmt.Errorf("paralleldraft: load: %w", err)
	}
	m := &Module{mod: mod, fn: make(map[string]*cuda.Kernel)}
	for _, name := range Kernels {
		k, err := mod.Function(name)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("paralleldraft: load %s: %w", name, err), mod.Close())
		}
		m.fn[name] = k
	}
	return m, nil
}

// Close unloads the kernels.
func (m *Module) Close() error { return m.mod.Close() }

func (m *Module) launch(s *cuda.Stream, name string, grid, block [2]int, shared int, args ...any) error {
	l := cuda.OwnedKernel(m.fn[name]).On(s).Grid(uint32(grid[0]), uint32(grid[1]), 1).Block(uint32(block[0]), uint32(block[1]), 1)
	if shared > 0 {
		l = l.SharedMem(uint32(shared))
	}
	if err := l.Launch(args...); err != nil {
		return fmt.Errorf("paralleldraft: %s: %w", name, err)
	}
	return nil
}

func ceilDiv(a, b int) int { return (a + b - 1) / b }

// Capture copies rows of width features of one target layer into journal,
// laid out [row][layers][width], at layer index slot from row start on.
func (m *Module) Capture(s *cuda.Stream, src, journal cuda.Slice[float32], width, layers, slot, start int) error {
	if width < 1 || layers < 1 || slot < 0 || slot >= layers || !u32(width, layers, start) || src.Len()%width != 0 {
		return fmt.Errorf("paralleldraft: capture: %w", errShape)
	}
	rows := src.Len() / width
	end, ok := sum(start, rows)
	if rows < 1 || rows > maxGridY || !ok || !u32(end) || !within(journal.Len(), end, layers, width) {
		return fmt.Errorf("paralleldraft: capture: %w", errShape)
	}
	return m.launch(s, "pd_capture", [2]int{ceilDiv(width, 256), rows}, [2]int{256, 1}, 0,
		src, journal, uint32(rows), uint32(width), uint32(layers), uint32(slot), uint32(start))
}

// MoFA is the device [MoFA]: features [rows][len(weights)][width] to out
// [rows][width]. It matches the reference bit for bit.
func (m *Module) MoFA(s *cuda.Stream, features, weights, out cuda.Slice[float32], width int) error {
	layers := weights.Len()
	per, ok := product(layers, width)
	if layers < 1 || width < 1 || !u32(layers, width) || !ok || features.Len()%per != 0 {
		return fmt.Errorf("paralleldraft: mofa: %w", errShape)
	}
	rows := features.Len() / per
	if rows < 1 || rows > maxGridY || !within(out.Len(), rows, width) {
		return fmt.Errorf("paralleldraft: mofa: %w", errShape)
	}
	return m.launch(s, "pd_mofa", [2]int{ceilDiv(width, 256), rows}, [2]int{256, 1}, 0,
		features, weights, out, uint32(rows), uint32(layers), uint32(width))
}

// Conv2 is the device [Conv2]. An empty dyn selects the static convolution.
// It matches the reference bit for bit.
func (m *Module) Conv2(s *cuda.Stream, x, base, dyn, out cuda.Slice[float32], width, block, group int) error {
	per, ok := product(width, block)
	if width < 1 || block < 1 || !u32(width, block) || !ok || x.Len()%per != 0 || !is(base.Len(), 2, width) || out.Len() < x.Len() {
		return fmt.Errorf("paralleldraft: conv2: %w", errShape)
	}
	rows := x.Len() / width
	if rows < 1 || rows > maxGridY {
		return fmt.Errorf("paralleldraft: conv2: %w", errShape)
	}
	if dyn.Len() != 0 && (group < 1 || width%group != 0 || !is(dyn.Len(), rows, 2, width/group)) {
		return fmt.Errorf("paralleldraft: conv2: %w", errShape)
	}
	if group < 1 {
		group = 1
	}
	return m.conv2(s, x, base, dyn, out, width, block, group, 2*(width/group))
}

func (m *Module) conv2(s *cuda.Stream, x, base, dyn, out cuda.Slice[float32], width, block, group, dynStride int) error {
	rows := x.Len() / width
	return m.launch(s, "pd_conv2", [2]int{ceilDiv(width, 256), rows}, [2]int{256, 1}, 0,
		x, base, dyn, out, uint32(rows), uint32(width), uint32(block), uint32(group), uint32(dynStride))
}

// Attend is the device [Attend] for one block under [Mask](ctx, 0, block,
// mode) with the context keys (prefix then memory) in ck, cv and the block's
// own keys in bk, bv. h.Dim must be a multiple of 32, at most 1024.
func (m *Module) Attend(s *cuda.Stream, q, ck, cv, bk, bv, out cuda.Slice[float32], h Heads, mode Mode) error {
	if !h.valid() || h.Dim%32 != 0 || h.Dim > 1024 || !u32(h.Query, h.KV) || mode < PrefixOnly || mode > Bidirectional {
		return fmt.Errorf("paralleldraft: attend: %w", errShape)
	}
	qw, okq := product(h.Query, h.Dim)
	kw, okk := product(h.KV, h.Dim)
	if !okq || !okk {
		return fmt.Errorf("paralleldraft: attend: %w", errShape)
	}
	block, ctx := q.Len()/qw, ck.Len()/kw
	// shared is 4·(ctx+block+32) bytes, a uint32 launch operand.
	words, ok := sum(ctx, block, 32)
	if block < 1 || block > maxGridY || !ok || !within(math.MaxUint32, 4, words) ||
		q.Len() != block*qw || ck.Len() != ctx*kw || cv.Len() != ck.Len() || bk.Len() != block*kw || bv.Len() != bk.Len() || out.Len() < q.Len() {
		return fmt.Errorf("paralleldraft: attend: %w", errShape)
	}
	shared := 4 * words
	return m.launch(s, "pd_attend", [2]int{h.Query, block}, [2]int{h.Dim, 1}, shared,
		q, ck, cv, bk, bv, out, uint32(ctx), uint32(block), uint32(h.Query), uint32(h.KV), uint32(h.Dim), uint32(mode))
}

// MoFABF16 is MoFA over bfloat16 features stored layer-major, as a target
// tap keeps them: features[(l·stride + r)·width + c] is row r of layer l.
// It mixes rows rows into out.
func (m *Module) MoFABF16(s *cuda.Stream, features cuda.Slice[uint16], weights, out cuda.Slice[float32], rows, stride, width int) error {
	if !mofaBF16Fits(features.Len(), weights.Len(), rows, 0, stride, width) || !within(out.Len(), rows, width) {
		return fmt.Errorf("paralleldraft: mofa bf16: %w", errShape)
	}
	layers := weights.Len()
	return m.launch(s, "pd_mofa_bf16", [2]int{ceilDiv(width, 256), rows}, [2]int{256, 1}, 0,
		features, weights, out, uint32(layers), uint32(stride), uint32(width))
}

// mofaBF16Fits reports whether a layer-major tap of n values holds rows
// rows from row first of each of layers layers of stride rows of width
// values, within the kernel's operands, without overflow.
func mofaBF16Fits(n, layers, rows, first, stride, width int) bool {
	if layers < 1 || width < 1 || rows < 1 || rows > maxGridY || first < 0 || stride < 1 || !u32(layers, stride, width) ||
		first > stride || rows > stride-first {
		return false
	}
	// The last row read is row first+rows-1 of layer layers-1; compare
	// whole rows of width values, not products that could overflow.
	have := n / width
	if first+rows > have {
		return false
	}
	return layers-1 <= (have-first-rows)/stride
}

// DenseEncode is the device [DenseEncode] for one row: out = RMSNorm(
// projection·features). tmp holds len(norm) values of scratch.
func (m *Module) DenseEncode(s *cuda.Stream, features, projection, norm, tmp, out cuda.Slice[float32], eps float32) error {
	width := norm.Len()
	if width < 1 || features.Len() < 1 || !u32(width, features.Len()) || !is(projection.Len(), width, features.Len()) || tmp.Len() < width || out.Len() < width {
		return fmt.Errorf("paralleldraft: dense encode: %w", errShape)
	}
	if err := m.launch(s, "pd_matvec", [2]int{width, 1}, [2]int{256, 1}, 0, projection, features, tmp, uint32(features.Len())); err != nil {
		return err
	}
	return m.launch(s, "pd_rmsnorm", [2]int{1, 1}, [2]int{1024, 1}, 0, tmp, norm, out, uint32(width), eps)
}

// A DeviceMarkovHead is a [MarkovHead] whose weights are on the device.
type DeviceMarkovHead struct {
	Vocab, Rank, Width int
	W1, W2, Confidence cuda.Slice[float32]
}

// MarkovRollout is the device [MarkovHead.Rollout]. It writes rows tokens
// to proposal (int32), every row's confidence to probability, and to
// length[0] (uint32) the number of leading rows whose confidence reaches
// threshold. Tokens past length are not meaningful. values is Vocab
// values of scratch.
func (m *Module) MarkovRollout(s *cuda.Stream, h DeviceMarkovHead, logits, hidden cuda.Slice[float32], rows, anchor int, threshold float32,
	values cuda.Slice[float32], proposal cuda.Slice[int32], probability cuda.Slice[float32], length cuda.Slice[uint32]) error {
	if rows < 1 || anchor < 0 || anchor >= h.Vocab || !u32(rows, h.Vocab, h.Rank, h.Width) || !is(logits.Len(), rows, h.Vocab) || !is(hidden.Len(), rows, h.Width) ||
		!is(h.W1.Len(), h.Vocab, h.Rank) || h.W2.Len() != h.W1.Len() || h.Confidence.Len() != h.Width+h.Rank ||
		values.Len() < h.Vocab || proposal.Len() < rows || probability.Len() < rows || length.Len() < 1 {
		return fmt.Errorf("paralleldraft: markov rollout: %w", errShape)
	}
	for r := range rows {
		row := logits.Slice(r*h.Vocab, (r+1)*h.Vocab)
		if err := m.launch(s, "pd_markov_bias", [2]int{ceilDiv(h.Vocab, 8), 1}, [2]int{256, 1}, 0,
			h.W1, h.W2, row, proposal, values, uint32(h.Vocab), uint32(h.Rank), uint32(r), uint32(anchor)); err != nil {
			return err
		}
		if err := m.launch(s, "pd_argmax", [2]int{1, 1}, [2]int{1024, 1}, 0, values, proposal, uint32(h.Vocab), uint32(r)); err != nil {
			return err
		}
		if err := m.launch(s, "pd_markov_confidence", [2]int{1, 1}, [2]int{256, 1}, 0,
			h.W1, h.Confidence, hidden.Slice(r*h.Width, (r+1)*h.Width), proposal, probability, uint32(h.Width), uint32(h.Rank), uint32(r), uint32(anchor)); err != nil {
			return err
		}
	}
	return m.launch(s, "pd_confidence_prefix", [2]int{1, 1}, [2]int{1, 1}, 0, probability, length, uint32(rows), threshold)
}

// A DeviceFoldedHead is a [FoldedHead] whose weights are on the device.
type DeviceFoldedHead struct {
	Vocab, Width, Rank, Folded int

	HiddenProjection, Codebook, FoldedEmbed, LatentProjection, OutProjection cuda.Slice[float32]
	DSparkScale, DF2Scale                                                    cuda.Slice[float32]
}

// FoldedRollout is the device [FoldedHead.Rollout]: it writes rows greedy
// tokens to proposal (int32). proj, latent and logits are scratch of Rank,
// Folded and Vocab values.
func (m *Module) FoldedRollout(s *cuda.Stream, h DeviceFoldedHead, base, hidden cuda.Slice[float32], rows, anchor int,
	proj, latent, logits cuda.Slice[float32], proposal cuda.Slice[int32]) error {
	if rows < 1 || rows > h.DSparkScale.Len() || anchor < 0 || anchor >= h.Vocab || !u32(rows, h.Vocab, h.Width, h.Folded) || !within(math.MaxUint32, 4, h.Rank) ||
		!is(base.Len(), rows, h.Vocab) || !is(hidden.Len(), rows, h.Width) ||
		!is(h.HiddenProjection.Len(), h.Rank, h.Width) || !is(h.Codebook.Len(), h.Vocab, h.Rank) || !is(h.FoldedEmbed.Len(), h.Vocab, h.Folded) ||
		!is(h.LatentProjection.Len(), h.Folded, h.Rank) || !is(h.OutProjection.Len(), h.Vocab, h.Folded) || h.DF2Scale.Len() != h.DSparkScale.Len() ||
		proj.Len() < h.Rank || latent.Len() < h.Folded || logits.Len() < h.Vocab || proposal.Len() < rows {
		return fmt.Errorf("paralleldraft: folded rollout: %w", errShape)
	}
	for r := range rows {
		if err := m.launch(s, "pd_matvec", [2]int{h.Rank, 1}, [2]int{256, 1}, 0,
			h.HiddenProjection, hidden.Slice(r*h.Width, (r+1)*h.Width), proj, uint32(h.Width)); err != nil {
			return err
		}
		// Round dynamic shared memory up to 16 bytes because nvcc vectorizes
		// inter[k] loads in pd_folded_latent into 16-byte LDS.128 instructions,
		// which otherwise read up to 12 bytes past 4*h.Rank on non-multiple-of-4 ranks.
		smemBytes := ((4*h.Rank + 15) / 16) * 16
		if err := m.launch(s, "pd_folded_latent", [2]int{1, 1}, [2]int{256, 1}, smemBytes,
			proj, h.Codebook, h.FoldedEmbed, h.LatentProjection, h.DSparkScale, h.DF2Scale, proposal, latent,
			uint32(h.Rank), uint32(h.Folded), uint32(r), uint32(anchor)); err != nil {
			return err
		}
		if err := m.launch(s, "pd_folded_logits", [2]int{ceilDiv(h.Vocab, 8), 1}, [2]int{256, 1}, 0,
			base.Slice(r*h.Vocab, (r+1)*h.Vocab), latent, h.OutProjection, h.DSparkScale, h.DF2Scale, logits,
			uint32(h.Vocab), uint32(h.Folded), uint32(r)); err != nil {
			return err
		}
		if err := m.launch(s, "pd_argmax", [2]int{1, 1}, [2]int{1024, 1}, 0, logits, proposal, uint32(h.Vocab), uint32(r)); err != nil {
			return err
		}
	}
	return nil
}

// AcceptGreedy compares gamma = draft.Len() draft tokens with the target's
// gamma+1 greedy predictions and writes the accepted count to result[0] and
// the bonus token to result[1], as [github.com/tmc/lib/nvidia/x/nn/spec.VerifyGreedy]
// does, without a host round trip.
func (m *Module) AcceptGreedy(s *cuda.Stream, target, draft, result cuda.Slice[int32]) error {
	gamma := draft.Len()
	if !u32(gamma) || target.Len() != gamma+1 || result.Len() < 2 {
		return fmt.Errorf("paralleldraft: accept greedy: %w", errShape)
	}
	return m.launch(s, "pd_accept_greedy", [2]int{1, 1}, [2]int{1, 1}, 0, target, draft, uint32(gamma), result)
}
