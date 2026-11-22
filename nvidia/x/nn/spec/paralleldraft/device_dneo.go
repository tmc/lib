// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A DeviceDNeo drafts one sequence with a [DNeo] on the device. It keeps the
// sequence's context: the MoFA features of its committed positions, then
// the rejection memory of its last verification.
//
// Embed and LMHead are the target's token embedding and output head,
// [Vocab][Hidden] bfloat16 (one slice when the target ties them).
type DeviceDNeo struct {
	Config DNeoConfig

	m        *Module
	s        *cuda.Stream
	bb       *DeviceBackbone
	head     DeviceFoldedHead
	owned    []interface{ Close() error }
	weights  cuda.Slice[float32]
	embed    cuda.Slice[uint16]
	lmHead   cuda.Slice[uint16]
	ctx      *DeviceContext
	scratch  *BackboneScratch
	feats    cuda.Slice[float32] // staged MoFA features, BlockSize·maxRows rows
	featPos  cuda.Slice[int32]
	x, base  cuda.Slice[float32]
	tokens   cuda.Slice[int32]
	pos      cuda.Slice[int32]
	proj     cuda.Slice[float32]
	latent   cuda.Slice[float32]
	logits   cuda.Slice[float32]
	proposal cuda.Slice[int32]
	maxRows  int
}

// NewDeviceDNeo uploads d for sequences of up to capacity positions whose
// target steps run up to maxRows rows. The caller holds dev's context.
func NewDeviceDNeo(dev *cuda.Device, m *Module, s *cuda.Stream, d *DNeo, embed, lmHead cuda.Slice[uint16], capacity, maxRows int) (_ *DeviceDNeo, err error) {
	c := d.Config
	if embed.Len() != c.Vocab*c.Hidden || lmHead.Len() != c.Vocab*c.Hidden {
		return nil, fmt.Errorf("new device dneo: target embedding or head is not %d×%d", c.Vocab, c.Hidden)
	}
	dd := &DeviceDNeo{Config: c, m: m, s: s, embed: embed, lmHead: lmHead, maxRows: maxRows}
	defer func() {
		if err != nil {
			err = errors.Join(err, dd.Close())
		}
	}()
	if dd.bb, err = UploadBackbone(dev, d.Backbone); err != nil {
		return nil, fmt.Errorf("new device dneo: %w", err)
	}
	if dd.ctx, err = NewDeviceContext(dev, dd.bb, capacity); err != nil {
		return nil, fmt.Errorf("new device dneo: %w", err)
	}
	if dd.scratch, err = NewBackboneScratch(dev, dd.bb, c.BlockSize); err != nil {
		return nil, fmt.Errorf("new device dneo: %w", err)
	}
	f32 := func(x []float32, n int) cuda.Slice[float32] {
		if err != nil {
			return cuda.Slice[float32]{}
		}
		var sl cuda.Slice[float32]
		if sl, err = cuda.Alloc[float32](dev, max(n, len(x))); err != nil {
			return sl
		}
		dd.owned = append(dd.owned, sl)
		if len(x) > 0 {
			err = sl.CopyFromHost(x)
		}
		return sl
	}
	i32 := func(n int) cuda.Slice[int32] {
		if err != nil {
			return cuda.Slice[int32]{}
		}
		var sl cuda.Slice[int32]
		if sl, err = cuda.Alloc[int32](dev, n); err == nil {
			dd.owned = append(dd.owned, sl)
		}
		return sl
	}
	h, w, n := d.Head, c.Hidden, c.BlockSize
	dd.head = DeviceFoldedHead{
		Vocab: h.Vocab, Width: h.Width, Rank: h.Rank, Folded: h.Folded,
		HiddenProjection: f32(h.HiddenProjection, 0), Codebook: f32(h.Codebook, 0), FoldedEmbed: f32(h.FoldedEmbed, 0),
		LatentProjection: f32(h.LatentProjection, 0), OutProjection: f32(h.OutProjection, 0),
		DSparkScale: f32(h.DSparkScale, 0), DF2Scale: f32(h.DF2Scale, 0),
	}
	dd.weights = f32(d.Weights, 0)
	dd.feats, dd.featPos = f32(nil, maxRows*w), i32(maxRows)
	dd.x, dd.base = f32(nil, n*w), f32(nil, (n-1)*c.Vocab)
	dd.tokens, dd.pos = i32(n), i32(n)
	dd.proj, dd.latent, dd.logits, dd.proposal = f32(nil, h.Rank), f32(nil, h.Folded), f32(nil, c.Vocab), i32(n)
	if err != nil {
		return nil, fmt.Errorf("new device dneo: %w", err)
	}
	return dd, nil
}

// Close frees the drafter's device memory.
func (d *DeviceDNeo) Close() error {
	var err error
	for _, o := range d.owned {
		err = errors.Join(err, o.Close())
	}
	d.owned = nil
	if d.scratch != nil {
		err = errors.Join(err, d.scratch.Close())
	}
	if d.ctx != nil {
		err = errors.Join(err, d.ctx.Close())
	}
	if d.bb != nil {
		err = errors.Join(err, d.bb.Close())
	}
	return err
}

// Prefix returns the number of committed context positions.
func (d *DeviceDNeo) Prefix() int { return d.ctx.Prefix }

// Reset forgets the sequence.
func (d *DeviceDNeo) Reset() { d.ctx.Prefix, d.ctx.Memory = 0, 0 }

func int32s(lo, n int) []int32 {
	p := make([]int32, n)
	for i := range p {
		p[i] = int32(lo + i)
	}
	return p
}

// Stage mixes rows target rows of the tap, at consecutive positions from
// pos, into staged context features. tap holds the target's normalized
// inputs of Config.TargetLayers layer-major, stride rows per layer, with
// the rows starting at row first.
func (d *DeviceDNeo) Stage(tap cuda.Slice[uint16], first, rows, stride, pos int) error {
	w := d.Config.Hidden
	if rows < 1 || rows > d.maxRows || first < 0 || first+rows > stride {
		return fmt.Errorf("paralleldraft: dneo stage: %w", errShape)
	}
	if err := d.m.MoFABF16(d.s, tap.Slice(first*w, tap.Len()), d.weights, d.feats, rows, stride, w); err != nil {
		return err
	}
	return d.featPos.Slice(0, rows).CopyFromHostAsync(int32s(pos, rows), d.s)
}

// Commit makes staged rows [0, committed) context positions and staged
// rows [committed, rows) the rejection memory. Their positions must follow
// the committed ones.
func (d *DeviceDNeo) Commit(committed, rows int) error {
	w := d.Config.Hidden
	if committed < 0 || committed > rows || rows > d.maxRows || d.ctx.Prefix+rows > d.ctx.Capacity {
		return fmt.Errorf("paralleldraft: dneo commit: %w", errShape)
	}
	if committed > 0 {
		if err := d.m.SetContext(d.s, d.bb, d.ctx, d.feats.Slice(0, committed*w), d.featPos.Slice(0, committed), d.ctx.Prefix); err != nil {
			return err
		}
		d.ctx.Prefix += committed
	}
	d.ctx.Memory = 0
	if rows > committed {
		if err := d.m.SetContext(d.s, d.bb, d.ctx, d.feats.Slice(committed*w, rows*w), d.featPos.Slice(committed, rows), d.ctx.Prefix); err != nil {
			return err
		}
		d.ctx.Memory = rows - committed
	}
	return nil
}

// Draft returns BlockSize-1 tokens to follow anchor, the token at position
// pos, which must be the next uncommitted position.
func (d *DeviceDNeo) Draft(anchor int32, pos int) ([]int32, error) {
	c := d.Config
	n, w := c.BlockSize, c.Hidden
	if pos != d.ctx.Prefix || pos+n > d.ctx.Capacity || anchor < 0 || int(anchor) >= c.Vocab {
		return nil, fmt.Errorf("paralleldraft: dneo draft at %d with %d committed: %w", pos, d.ctx.Prefix, errShape)
	}
	tokens := make([]int32, n)
	tokens[0] = anchor
	for i := 1; i < n; i++ {
		tokens[i] = int32(c.MaskToken)
	}
	if err := d.tokens.CopyFromHostAsync(tokens, d.s); err != nil {
		return nil, err
	}
	if err := d.pos.CopyFromHostAsync(int32s(pos, n), d.s); err != nil {
		return nil, err
	}
	if err := d.m.launch(d.s, "pd_embed_bf16", [2]int{ceilDiv(w, 256), n}, [2]int{256, 1}, 0, d.embed, d.tokens, d.x, uint32(w)); err != nil {
		return nil, err
	}
	if err := d.m.BackboneForward(d.s, d.bb, d.ctx, d.x, d.pos, d.scratch); err != nil {
		return nil, err
	}
	hidden := d.x.Slice(w, n*w)
	if err := d.m.gemm(d.s, d.lmHead, hidden, d.base, n-1, w, c.Vocab); err != nil {
		return nil, err
	}
	if err := d.m.FoldedRollout(d.s, d.head, d.base, hidden, n-1, int(anchor), d.proj, d.latent, d.logits, d.proposal); err != nil {
		return nil, err
	}
	out := make([]int32, n-1)
	if err := d.proposal.Slice(0, n-1).CopyToHostAsync(out, d.s); err != nil {
		return nil, err
	}
	if err := d.s.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	return out, nil
}
