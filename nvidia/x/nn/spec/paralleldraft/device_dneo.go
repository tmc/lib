// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"context"
	"errors"
	"fmt"
	"math"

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

	// staged is the number of rows Stage staged since the last Commit or
	// Reset, at positions from stagedPos.
	staged, stagedPos int
}

// NewDeviceDNeo uploads d for sequences of up to capacity positions whose
// target steps run up to maxRows rows. The caller holds dev's context.
func NewDeviceDNeo(dev *cuda.Device, m *Module, s *cuda.Stream, d *DNeo, embed, lmHead cuda.Slice[uint16], capacity, maxRows int) (_ *DeviceDNeo, err error) {
	c := d.Config
	if embed.Len() != c.Vocab*c.Hidden || lmHead.Len() != c.Vocab*c.Hidden {
		return nil, fmt.Errorf("new device dneo: target embedding or head is not %d×%d", c.Vocab, c.Hidden)
	}
	if maxRows < 1 || maxRows > maxGridY || capacity < c.BlockSize || capacity > math.MaxInt32 || len(d.Weights) != len(c.TargetLayers) || !within(math.MaxInt, maxRows, c.Hidden) {
		return nil, fmt.Errorf("new device dneo: %d rows, capacity %d, %d mixing weights for %d layers: %w",
			maxRows, capacity, len(d.Weights), len(c.TargetLayers), errShape)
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

// Reset forgets the sequence and any staged rows.
func (d *DeviceDNeo) Reset() { d.ctx.Prefix, d.ctx.Memory, d.staged = 0, 0, 0 }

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
// the rows starting at row first. Staging replaces any rows staged
// before.
func (d *DeviceDNeo) Stage(tap cuda.Slice[uint16], first, rows, stride, pos int) error {
	if err := d.checkStage(tap.Len(), first, rows, stride, pos); err != nil {
		return err
	}
	d.staged = 0
	w := d.Config.Hidden
	if err := d.m.MoFABF16(d.s, tap.Slice(first*w, tap.Len()), d.weights, d.feats, rows, stride, w); err != nil {
		return err
	}
	if err := d.featPos.Slice(0, rows).CopyFromHostAsync(int32s(pos, rows), d.s); err != nil {
		return err
	}
	d.staged, d.stagedPos = rows, pos
	return nil
}

// checkStage reports whether Stage may read rows rows from row first of a
// tap of n values holding the drafter's layers, stride rows each.
func (d *DeviceDNeo) checkStage(n, first, rows, stride, pos int) error {
	w, layers := d.Config.Hidden, len(d.Config.TargetLayers)
	// Positions are int32 on the device.
	if rows > d.maxRows || pos < 0 || pos > math.MaxInt32 || rows > math.MaxInt32-pos || !mofaBF16Fits(n, layers, rows, first, stride, w) {
		return fmt.Errorf("paralleldraft: dneo stage: %d rows from row %d of a %d-value tap, %d layers of %d rows: %w",
			rows, first, n, layers, stride, errShape)
	}
	return nil
}

// Commit makes staged rows [0, committed) context positions and staged
// rows [committed, rows) the rejection memory. The rows must have been
// staged since the last Commit or Reset, starting at the next context
// position; Commit consumes them.
func (d *DeviceDNeo) Commit(committed, rows int) error {
	if err := d.checkCommit(committed, rows); err != nil {
		return err
	}
	d.staged = 0
	w := d.Config.Hidden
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

func (d *DeviceDNeo) checkCommit(committed, rows int) error {
	switch {
	case committed < 0 || committed > rows || rows < 1 || rows > d.maxRows || rows > d.ctx.Capacity-d.ctx.Prefix:
		return fmt.Errorf("paralleldraft: dneo commit %d of %d rows: %w", committed, rows, errShape)
	case rows > d.staged:
		return fmt.Errorf("paralleldraft: dneo commit: %d rows, %d staged since the last commit or reset", rows, d.staged)
	case d.stagedPos != d.ctx.Prefix:
		return fmt.Errorf("paralleldraft: dneo commit: rows staged at position %d, context ends at %d", d.stagedPos, d.ctx.Prefix)
	}
	return nil
}

// Draft returns BlockSize-1 tokens to follow anchor, the token at position
// pos, which must be the next uncommitted position.
func (d *DeviceDNeo) Draft(anchor int32, pos int) ([]int32, error) {
	c := d.Config
	n, w := c.BlockSize, c.Hidden
	if pos != d.ctx.Prefix || n > d.ctx.Capacity-pos || anchor < 0 || int(anchor) >= c.Vocab {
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
