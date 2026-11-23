// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A DeviceLayer is a [Layer] on the device: matrices in bfloat16, norms and
// convolution bases in float32. GateUp stacks Gate above Up.
type DeviceLayer struct {
	Heads      Heads
	Width, FFN int
	Eps        float32
	Mode       Mode
	Group      int

	Q, K, V, O, GateUp, Down              cuda.Slice[uint16]
	AttnConvProjection, MLPConvProjection cuda.Slice[uint16]
	QNorm, KNorm, InputNorm, MLPNorm      cuda.Slice[float32]
	AttnConvBase, MLPConvBase             cuda.Slice[float32]
}

// A DeviceBackbone is a [Backbone] on the device. InvFreq holds the RoPE
// inverse frequencies, Dim/2 values, as [RoPE] computes them.
type DeviceBackbone struct {
	Layers  []DeviceLayer
	Norm    cuda.Slice[float32]
	Eps     float32
	InvFreq cuda.Slice[float32]

	owned []interface{ Close() error }
}

// Close frees the device weights UploadBackbone allocated.
func (b *DeviceBackbone) Close() error {
	var err error
	for _, o := range b.owned {
		err = errors.Join(err, o.Close())
	}
	b.owned = nil
	return err
}

// InvFreq returns the inverse frequencies r applies to heads of dim values.
func (r RoPE) InvFreq(dim int) []float32 {
	f := make([]float32, dim/2)
	for i := range f {
		f[i] = float32(1 / math.Pow(r.Theta, float64(2*i)/float64(dim)))
		if r.BF16Frequencies {
			f[i] = RoundBF16(f[i])
		}
	}
	return f
}

// BF16Bits returns the bfloat16 encodings of x, rounded to nearest even.
func BF16Bits(x []float32) []uint16 {
	out := make([]uint16, len(x))
	for i, v := range x {
		out[i] = uint16(math.Float32bits(RoundBF16(v)) >> 16)
	}
	return out
}

// UploadBackbone copies b to dev. Matrices are rounded to bfloat16. The
// caller holds dev's context.
func UploadBackbone(dev *cuda.Device, b *Backbone) (_ *DeviceBackbone, err error) {
	if len(b.Layers) == 0 {
		return nil, fmt.Errorf("upload backbone: no layers")
	}
	d := &DeviceBackbone{Eps: b.Eps}
	defer func() {
		if err != nil {
			err = errors.Join(err, d.Close())
		}
	}()
	f32 := func(x []float32) (cuda.Slice[float32], error) {
		if len(x) == 0 {
			return cuda.Slice[float32]{}, nil
		}
		s, err := cuda.Alloc[float32](dev, len(x))
		if err != nil {
			return s, err
		}
		d.owned = append(d.owned, s)
		return s, s.CopyFromHost(x)
	}
	bf := func(x []float32) (cuda.Slice[uint16], error) {
		if len(x) == 0 {
			return cuda.Slice[uint16]{}, nil
		}
		s, err := cuda.Alloc[uint16](dev, len(x))
		if err != nil {
			return s, err
		}
		d.owned = append(d.owned, s)
		return s, s.CopyFromHost(BF16Bits(x))
	}
	first := func(errs ...error) error {
		for _, e := range errs {
			if e != nil {
				return e
			}
		}
		return nil
	}
	for i, l := range b.Layers {
		if !l.valid() {
			return nil, fmt.Errorf("upload backbone: layer %d: %w", i, errShape)
		}
		if l.Heads.Dim%32 != 0 || l.Width%8 != 0 || l.FFN%8 != 0 || l.Heads.Query*l.Heads.Dim%8 != 0 {
			return nil, fmt.Errorf("upload backbone: layer %d: widths must be multiples of 8 and head dim of 32", i)
		}
		dl := DeviceLayer{Heads: l.Heads, Width: l.Width, FFN: l.FFN, Eps: l.Eps, Mode: l.Mode, Group: l.Group}
		var e [16]error
		dl.Q, e[0] = bf(l.Q)
		dl.K, e[1] = bf(l.K)
		dl.V, e[2] = bf(l.V)
		dl.O, e[3] = bf(l.O)
		dl.GateUp, e[4] = bf(append(append([]float32(nil), l.Gate...), l.Up...))
		dl.Down, e[5] = bf(l.Down)
		dl.AttnConvProjection, e[6] = bf(l.AttnConvProjection)
		dl.MLPConvProjection, e[7] = bf(l.MLPConvProjection)
		dl.QNorm, e[8] = f32(l.QNorm)
		dl.KNorm, e[9] = f32(l.KNorm)
		dl.InputNorm, e[10] = f32(l.InputNorm)
		dl.MLPNorm, e[11] = f32(l.MLPNorm)
		dl.AttnConvBase, e[12] = f32(l.AttnConvBase)
		dl.MLPConvBase, e[13] = f32(l.MLPConvBase)
		if err := first(e[:]...); err != nil {
			return nil, fmt.Errorf("upload backbone: layer %d: %w", i, err)
		}
		d.Layers = append(d.Layers, dl)
	}
	var e1, e2 error
	d.Norm, e1 = f32(b.Norm)
	d.InvFreq, e2 = f32(b.RoPE.InvFreq(b.Layers[0].Heads.Dim))
	if err := first(e1, e2); err != nil {
		return nil, fmt.Errorf("upload backbone: %w", err)
	}
	return d, nil
}

// A DeviceContext holds one sequence's context keys and values for every
// layer of a DeviceBackbone: Prefix committed rows, then Memory rows of
// rejection memory, up to a fixed capacity.
type DeviceContext struct {
	K, V           []cuda.Slice[float32]
	Capacity       int
	Prefix, Memory int
}

// NewDeviceContext allocates context for capacity rows. The caller holds
// dev's context and must Close the result.
func NewDeviceContext(dev *cuda.Device, b *DeviceBackbone, capacity int) (_ *DeviceContext, err error) {
	if len(b.Layers) == 0 || capacity < 1 {
		return nil, fmt.Errorf("new device context: %d rows: %w", capacity, errShape)
	}
	c := &DeviceContext{Capacity: capacity}
	defer func() {
		if err != nil {
			err = errors.Join(err, c.Close())
		}
	}()
	for _, l := range b.Layers {
		n, ok := product(capacity, l.Heads.KV, l.Heads.Dim)
		if !ok {
			return nil, fmt.Errorf("new device context: %d rows: %w", capacity, errShape)
		}
		k, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, fmt.Errorf("new device context: %w", err)
		}
		c.K = append(c.K, k)
		v, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, fmt.Errorf("new device context: %w", err)
		}
		c.V = append(c.V, v)
	}
	return c, nil
}

// Close frees the context.
func (c *DeviceContext) Close() error {
	var err error
	for _, s := range append(c.K, c.V...) {
		err = errors.Join(err, s.Close())
	}
	c.K, c.V = nil, nil
	return err
}

// gemm computes y = x·wᵀ for rows of x, 16 rows per launch.
func (m *Module) gemm(s *cuda.Stream, w cuda.Slice[uint16], x, y cuda.Slice[float32], rows, in, out int) error {
	if rows < 0 || in < 1 || out < 1 || !u32(rows, in, out) || !is(w.Len(), out, in) || !within(x.Len(), rows, in) || !within(y.Len(), rows, out) {
		return fmt.Errorf("paralleldraft: gemm: %w", errShape)
	}
	for r := 0; r < rows; r += 16 {
		n := min(16, rows-r)
		if err := m.launch(s, "pd_gemm_bf16", [2]int{ceilDiv(out, 8), 1}, [2]int{256, 1}, 0,
			w, x.Slice(r*in, (r+n)*in), y.Slice(r*out, (r+n)*out), uint32(n), uint32(in), uint32(out)); err != nil {
			return err
		}
	}
	return nil
}

// SetContext computes the keys and values of rows encoded context features
// (rows×Width values) at positions (int32) and stores them at context row
// at. Use at = c.Prefix to append committed rows and then advance
// c.Prefix, or at = c.Prefix with c.Memory = rows to place rejection
// memory.
func (m *Module) SetContext(s *cuda.Stream, b *DeviceBackbone, c *DeviceContext, features cuda.Slice[float32], positions cuda.Slice[int32], at int) error {
	if len(b.Layers) == 0 || len(c.K) != len(b.Layers) {
		return fmt.Errorf("paralleldraft: set context: %w", errShape)
	}
	w := b.Layers[0].Width
	if w < 1 {
		return fmt.Errorf("paralleldraft: set context: %w", errShape)
	}
	rows := features.Len() / w
	if rows < 1 || rows > maxGridY || features.Len() != rows*w || positions.Len() != rows || at < 0 || c.Capacity < rows || at > c.Capacity-rows {
		return fmt.Errorf("paralleldraft: set context: %w", errShape)
	}
	for i, l := range b.Layers {
		kw, ok := product(l.Heads.KV, l.Heads.Dim)
		if l.Width != w || !ok || !u32(l.Heads.KV, l.Heads.Dim) || !within(c.K[i].Len(), c.Capacity, kw) || !within(c.V[i].Len(), c.Capacity, kw) {
			return fmt.Errorf("paralleldraft: set context: layer %d: %w", i, errShape)
		}
		k := c.K[i].Slice(at*kw, (at+rows)*kw)
		if err := m.gemm(s, l.K, features, k, rows, w, kw); err != nil {
			return err
		}
		if err := m.launch(s, "pd_head_norm_rope", [2]int{l.Heads.KV, rows}, [2]int{l.Heads.Dim, 1}, 0,
			k, l.KNorm, positions, b.InvFreq, uint32(l.Heads.KV), uint32(l.Heads.Dim), l.Eps); err != nil {
			return err
		}
		if err := m.gemm(s, l.V, features, c.V[i].Slice(at*kw, (at+rows)*kw), rows, w, kw); err != nil {
			return err
		}
	}
	return nil
}

// A BackboneScratch holds the activations of one block's forward.
type BackboneScratch struct {
	norm, in, q, k, v, att, o, proj, gu, act cuda.Slice[float32]
}

// NewBackboneScratch allocates scratch for blocks of up to block rows.
func NewBackboneScratch(dev *cuda.Device, b *DeviceBackbone, block int) (*BackboneScratch, error) {
	if len(b.Layers) == 0 || block < 1 {
		return nil, fmt.Errorf("new backbone scratch: %d rows: %w", block, errShape)
	}
	sizes, ok := scratchSizes(b.Layers[0])
	if !ok {
		return nil, fmt.Errorf("new backbone scratch: %w", errShape)
	}
	var bs BackboneScratch
	for i, n := range sizes {
		n, ok := product(block, max(1, n))
		if !ok {
			return nil, fmt.Errorf("new backbone scratch: %d rows: %w", block, errShape)
		}
		s, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("new backbone scratch: %w", err), bs.Close())
		}
		*bs.slices()[i] = s
	}
	return &bs, nil
}

func (bs *BackboneScratch) slices() []*cuda.Slice[float32] {
	return []*cuda.Slice[float32]{&bs.norm, &bs.in, &bs.q, &bs.k, &bs.v, &bs.att, &bs.o, &bs.proj, &bs.gu, &bs.act}
}

// scratchSizes returns the values per row of each of a BackboneScratch's
// slices, in the order of slices, for layer l, and whether they fit
// in an int.
func scratchSizes(l DeviceLayer) ([]int, bool) {
	w, h := l.Width, l.Heads
	if w < 1 || l.Group < 0 || l.FFN < 0 {
		return nil, false
	}
	groups := 0
	if l.Group > 0 {
		groups = w / l.Group
	}
	qw, okq := product(h.Query, h.Dim)
	kw, okk := product(h.KV, h.Dim)
	g4, okg := product(4, groups)
	gu, oku := product(2, l.FFN)
	if !okq || !okk || !okg || !oku {
		return nil, false
	}
	return []int{w, w, qw, kw, kw, qw, w, g4, gu, l.FFN}, true
}

// fits reports whether bs holds rows rows of layer l.
func (bs *BackboneScratch) fits(l DeviceLayer, rows int) bool {
	sizes, ok := scratchSizes(l)
	if !ok {
		return false
	}
	for i, s := range bs.slices() {
		if !within(s.Len(), rows, sizes[i]) {
			return false
		}
	}
	return true
}

// Close frees the scratch.
func (bs *BackboneScratch) Close() error {
	var err error
	for _, s := range []cuda.Slice[float32]{bs.norm, bs.in, bs.q, bs.k, bs.v, bs.att, bs.o, bs.proj, bs.gu, bs.act} {
		if s.Len() > 0 {
			err = errors.Join(err, s.Close())
		}
	}
	return err
}

// BackboneForward is the device [Backbone.Forward]: x holds the block's rows
// of Width values at positions (int32) and is replaced by the normalized
// final hidden rows. The block attends to c's Prefix+Memory context rows.
func (m *Module) BackboneForward(s *cuda.Stream, b *DeviceBackbone, c *DeviceContext, x cuda.Slice[float32], positions cuda.Slice[int32], bs *BackboneScratch) error {
	if len(b.Layers) == 0 || len(c.K) != len(b.Layers) {
		return fmt.Errorf("paralleldraft: backbone forward: %w", errShape)
	}
	w := b.Layers[0].Width
	if w < 1 {
		return fmt.Errorf("paralleldraft: backbone forward: %w", errShape)
	}
	rows := x.Len() / w
	if rows < 1 || rows > 16 || x.Len() != rows*w || positions.Len() != rows {
		return fmt.Errorf("paralleldraft: backbone forward: %w", errShape)
	}
	if c.Prefix < 0 || c.Memory < 0 || c.Prefix > c.Capacity || c.Memory > c.Capacity-c.Prefix {
		return fmt.Errorf("paralleldraft: backbone forward: %d+%d context rows past capacity %d: %w", c.Prefix, c.Memory, c.Capacity, errShape)
	}
	ctx := c.Prefix + c.Memory
	for li, l := range b.Layers {
		kw, ok := product(l.Heads.KV, l.Heads.Dim)
		convs := l.Group == 0 || is(l.AttnConvBase.Len(), 4, w) && is(l.MLPConvBase.Len(), 4, w)
		if l.Width != w || !ok || !convs || !within(c.K[li].Len(), ctx, kw) || !within(c.V[li].Len(), ctx, kw) || !bs.fits(l, rows) {
			return fmt.Errorf("paralleldraft: backbone forward: layer %d: %w", li, errShape)
		}
	}
	part := func(a cuda.Slice[float32], n int) cuda.Slice[float32] { return a.Slice(0, rows*n) }
	for li, l := range b.Layers {
		h := l.Heads
		qw, kw := h.Query*h.Dim, h.KV*h.Dim
		groups := 0
		if l.Group > 0 {
			groups = w / l.Group
		}
		norm, in := part(bs.norm, w), part(bs.in, w)
		// prepare applies stage 0 of a convolution to norm, writing in, and
		// returns the stage 1 correction.
		prepare := func(projW cuda.Slice[uint16], base cuda.Slice[float32]) (cuda.Slice[float32], error) {
			if l.Group == 0 {
				return cuda.Slice[float32]{}, in.CopyDeviceToDeviceAsync(norm, s)
			}
			proj := part(bs.proj, 4*groups)
			if err := m.gemm(s, projW, norm, proj, rows, w, 4*groups); err != nil {
				return proj, err
			}
			if err := m.conv2(s, norm, base.Slice(0, 2*w), proj, in, w, rows, l.Group, 4*groups); err != nil {
				return proj, err
			}
			return proj.Slice(2*groups, rows*4*groups), nil
		}
		finish := func(y cuda.Slice[float32], base, dyn cuda.Slice[float32]) error {
			if l.Group == 0 {
				return nil
			}
			// Conv2 cannot run in place: row t reads row t-1.
			if err := m.conv2(s, y, base.Slice(2*w, 4*w), dyn, norm, w, rows, l.Group, 4*groups); err != nil {
				return err
			}
			return y.CopyDeviceToDeviceAsync(norm, s)
		}
		if err := m.launch(s, "pd_rmsnorm_rows", [2]int{rows, 1}, [2]int{256, 1}, 0, x, l.InputNorm, norm, uint32(w), l.Eps); err != nil {
			return err
		}
		dyn, err := prepare(l.AttnConvProjection, l.AttnConvBase)
		if err != nil {
			return err
		}
		q, k, v, att, o := part(bs.q, qw), part(bs.k, kw), part(bs.v, kw), part(bs.att, qw), part(bs.o, w)
		for _, g := range []struct {
			w cuda.Slice[uint16]
			y cuda.Slice[float32]
			n int
		}{{l.Q, q, qw}, {l.K, k, kw}, {l.V, v, kw}} {
			if err := m.gemm(s, g.w, in, g.y, rows, w, g.n); err != nil {
				return err
			}
		}
		for _, r := range []struct {
			y     cuda.Slice[float32]
			norm  cuda.Slice[float32]
			heads int
		}{{q, l.QNorm, h.Query}, {k, l.KNorm, h.KV}} {
			if err := m.launch(s, "pd_head_norm_rope", [2]int{r.heads, rows}, [2]int{h.Dim, 1}, 0,
				r.y, r.norm, positions, b.InvFreq, uint32(r.heads), uint32(h.Dim), l.Eps); err != nil {
				return err
			}
		}
		ck, cv := c.K[li].Slice(0, ctx*kw), c.V[li].Slice(0, ctx*kw)
		if err := m.Attend(s, q, ck, cv, k, v, att, h, l.Mode); err != nil {
			return err
		}
		if err := m.gemm(s, l.O, att, o, rows, qw, w); err != nil {
			return err
		}
		if err := finish(o, l.AttnConvBase, dyn); err != nil {
			return err
		}
		if err := m.launch(s, "pd_add", [2]int{ceilDiv(rows*w, 256), 1}, [2]int{256, 1}, 0, x, o, x, uint32(rows*w)); err != nil {
			return err
		}
		if err := m.launch(s, "pd_rmsnorm_rows", [2]int{rows, 1}, [2]int{256, 1}, 0, x, l.MLPNorm, norm, uint32(w), l.Eps); err != nil {
			return err
		}
		if dyn, err = prepare(l.MLPConvProjection, l.MLPConvBase); err != nil {
			return err
		}
		gu, act := part(bs.gu, 2*l.FFN), part(bs.act, l.FFN)
		if err := m.gemm(s, l.GateUp, in, gu, rows, w, 2*l.FFN); err != nil {
			return err
		}
		if err := m.launch(s, "pd_swiglu", [2]int{ceilDiv(l.FFN, 256), rows}, [2]int{256, 1}, 0, gu, act, uint32(l.FFN)); err != nil {
			return err
		}
		if err := m.gemm(s, l.Down, act, o, rows, l.FFN, w); err != nil {
			return err
		}
		if err := finish(o, l.MLPConvBase, dyn); err != nil {
			return err
		}
		if err := m.launch(s, "pd_add", [2]int{ceilDiv(rows*w, 256), 1}, [2]int{256, 1}, 0, x, o, x, uint32(rows*w)); err != nil {
			return err
		}
	}
	return m.launch(s, "pd_rmsnorm_rows", [2]int{rows, 1}, [2]int{256, 1}, 0, x, b.Norm, x, uint32(w), b.Eps)
}
