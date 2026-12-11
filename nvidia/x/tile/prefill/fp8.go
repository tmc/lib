// Package prefill lowers block-FP8 prefill projections to Tile IR.
package prefill

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

const (
	tokenTile      = 64
	weightTile     = 16
	panelOutputs   = 32
	panelAlignment = 16
	dotTile        = 32
	scaleGroup     = 128
)

// BlockFP8 describes a static token-major prefill projection for Tile IR
// devices (sm_90+).
// Grid returns the required launch geometry. There are five device pointers,
// in this order:
//
//   - x: E4M3FN activations [Tokens, Depth]
//   - w: E4M3FN weights [Outputs, Depth]
//   - xs: float32 activation scales [Depth/128, Tokens]
//   - ws: float32 weight scales [ceil(Outputs/128), Depth/128]
//   - y: float32 results [Tokens, Outputs]
//
// All arrays are dense row-major and their storage must be disjoint.
// Tokens must be at least 64. Depth must be a positive multiple of 128.
// Partial token and output tiles are padded on load and clipped on store.
// Input producers and output consumers must be ordered on the launch stream
// or through explicit stream synchronization.
type BlockFP8 struct {
	Tokens, Outputs, Depth int
}

// Grid returns the tile launch grid after checking the projection dimensions.
func (p BlockFP8) Grid() ([3]int, error) {
	return p.grid(weightTile)
}

// PanelGrid returns the launch geometry of PanelModule at the actual shape.
func (p BlockFP8) PanelGrid() ([3]int, error) {
	return p.grid(panelOutputs)
}

func (p BlockFP8) grid(outputs int) ([3]int, error) {
	if p.Tokens < tokenTile || p.Outputs < 1 || p.Depth < scaleGroup || p.Depth%scaleGroup != 0 ||
		p.Tokens > math.MaxInt32 || p.Outputs > math.MaxInt32 || p.Depth > math.MaxInt32 {
		return [3]int{}, fmt.Errorf("prefill: unsupported block-FP8 shape %dx%dx%d", p.Tokens, p.Outputs, p.Depth)
	}
	g := [3]int{1 + (p.Tokens-1)/tokenTile, 1 + (p.Outputs-1)/outputs, 1}
	if g[0] > 1<<24-1 {
		return [3]int{}, fmt.Errorf("prefill: token tile count %d exceeds Tile IR grid X limit", g[0])
	}
	if g[1] > math.MaxUint16 {
		return [3]int{}, fmt.Errorf("prefill: output tile count %d exceeds grid Y limit", g[1])
	}
	return g, nil
}

// Module lowers the projection. It uses ordinary E4M3 mmaf and keeps the
// checkpoint's float32 scales. For each K128 group it accumulates four K32
// products, multiplies the scales, and performs one float32 FMA into the
// output accumulator. Hardware mmaf_scaled has different scale encodings.
func (p BlockFP8) Module() (*tileir.Module, error) {
	return p.module(false, false)
}

// DynamicModule lowers a projection with the same buffer layouts as Module
// and a final int32 token count argument. Tokens is its admitted upper bound.
// Activation scale rows are packed using the actual token count as the stride.
func (p BlockFP8) DynamicModule() (*tileir.Module, error) {
	return p.module(true, false)
}

// PanelModule lowers a runtime-token projection with 32 output columns per
// tile and whole K128 panel loads. The activation and weight base addresses
// must be aligned to 16 bytes. The four K32 products and FP32 scale application
// are the same as DynamicModule.
func (p BlockFP8) PanelModule() (*tileir.Module, error) {
	return p.module(true, true)
}

func (p BlockFP8) module(dynamic, panel bool) (*tileir.Module, error) {
	return p.moduleWithOverlap(dynamic, panel, false)
}

func (p BlockFP8) moduleWithOverlap(dynamic, panel, overlap bool) (*tileir.Module, error) {
	return p.moduleWithPanelWidth(dynamic, panel, overlap, panelOutputs)
}

func (p BlockFP8) moduleWithPanelWidth(dynamic, panel, overlap bool, width int) (*tileir.Module, error) {
	outputs, depthTile := weightTile, dotTile
	if panel {
		outputs, depthTile = width, scaleGroup
	}
	if _, err := p.grid(outputs); err != nil {
		return nil, err
	}
	m, n, k := int64(p.Tokens), int64(p.Outputs), int64(p.Depth)
	groups := k / scaleGroup
	weightGroups := 1 + (n-1)/scaleGroup
	f8, f32 := tileir.Float8E4M3, tileir.Float32
	i32 := tileir.NewTile(nil, tileir.Int32)
	acc := tileir.NewTile([]int64{int64(outputs), tokenTile}, f32)
	var b tilebuild.Builder

	view := func(ptr string, elem tileir.Type, rows, cols, stride, tr, tc int64, dyn ...string) (string, *tileir.PartitionViewType) {
		tv := &tileir.TensorViewType{Shape: []int64{rows, cols}, Strides: []int64{stride, 1}, ElementType: elem}
		pv := &tileir.PartitionViewType{View: tv, TileShape: []int64{tr, tc}, Padding: tileir.PadZero}
		return b.MakePartitionView(b.MakeTensorView(ptr, tv, dyn), pv), pv
	}

	var tokenDim, tokenStride []string
	if dynamic {
		m = tileir.DynamicDim
		tokenDim = []string{"%tokens"}
		tokenStride = []string{"%tokens", "%tokens"}
	}
	xPtr, wPtr := "%x", "%w"
	if panel {
		ptr := tileir.NewTile(nil, tileir.NewPointer(f8))
		xPtr = b.AssumeDivBy(xPtr, panelAlignment, ptr)
		wPtr = b.AssumeDivBy(wPtr, panelAlignment, ptr)
	}
	x, xv := view(xPtr, f8, m, k, k, tokenTile, int64(depthTile), tokenDim...)
	w, wv := view(wPtr, f8, n, k, k, int64(outputs), int64(depthTile))
	xs, xsv := view("%xs", f32, groups, m, m, 1, tokenTile, tokenStride...)
	ws, wsv := view("%ws", f32, weightGroups, groups, groups, 1, 1)
	y, yv := view("%y", f32, m, n, n, tokenTile, int64(outputs), tokenDim...)

	t, o, _ := b.BlockID()
	zero := b.ConstI32("zero", 0, nil)
	one := b.ConstI32("one", 1, nil)
	end := b.ConstI32("groups", int(groups), nil)
	var dots string
	if !panel {
		dots = b.ConstI32("dots", scaleGroup/dotTile, nil)
	}
	subtiles := b.ConstI32("weight_subtiles", scaleGroup/outputs, nil)
	wgroup := b.DivI(o, subtiles, false, i32)
	init := b.ConstF32("acc", 0, acc.Shape)
	tok := b.MakeToken()
	var loop []string
	if !overlap {
		loop = b.ForRange(zero, end, one, i32, false, []string{init, tok}, []tileir.Type{acc, tileir.Token}, func(g string, carried []string) {
			partial := init
			tok := carried[1]
			if panel {
				// Absorb four load rounds into one K128 panel per operand.
				// Make all four partial MMAs explicitly K32, as in DynamicModule.
				wPanel, tw := b.LoadView(w, wv, []string{o, g}, tok)
				xPanel, tx := b.LoadView(x, xv, []string{t, g}, tok)
				w32 := tileir.NewTile([]int64{int64(outputs), dotTile}, f8)
				x32 := tileir.NewTile([]int64{tokenTile, dotTile}, f8)
				transpose := tileir.NewTile([]int64{dotTile, tokenTile}, f8)
				for step := range scaleGroup / dotTile {
					index := []string{zero, b.ConstI32("subtile", step, nil)}
					wt := b.Extract(wPanel, index, w32)
					xt := b.Permute(b.Extract(xPanel, index, x32), []int{1, 0}, transpose)
					partial = b.MmaF(wt, xt, partial, acc)
				}
				tok = b.JoinTokens(tw, tx)
			} else {
				k0 := b.BinaryI("muli", g, dots, i32)
				for step := range scaleGroup / dotTile {
					kstep := k0
					if step != 0 {
						kstep = b.BinaryI("addi", k0, b.ConstI32("step", step, nil), i32)
					}
					wt, tw := b.LoadView(w, wv, []string{o, kstep}, tok)
					xt, tx := b.LoadView(x, xv, []string{t, kstep}, tok)
					xt = b.Permute(xt, []int{1, 0}, tileir.NewTile([]int64{dotTile, tokenTile}, f8))
					partial = b.MmaF(wt, xt, partial, acc)
					tok = b.JoinTokens(tw, tx)
				}
			}
			sx, tx := b.LoadView(xs, xsv, []string{g, t}, tok)
			sw, tw := b.LoadView(ws, wsv, []string{wgroup, g}, tok)
			scale := b.BinaryF("mulf", b.Broadcast(sw, acc), b.Broadcast(sx, acc), acc)
			b.Continue(b.FMA(partial, scale, carried[0], acc), b.JoinTokens(tx, tw))
		})
	} else {
		wPanelType, xPanelType := wv.TileType(), xv.TileType()
		w32 := tileir.NewTile([]int64{int64(outputs), dotTile}, f8)
		x32 := tileir.NewTile([]int64{tokenTile, dotTile}, f8)
		transpose := tileir.NewTile([]int64{dotTile, tokenTile}, f8)
		load := func(g, tok string) (string, string, string, string) {
			wt, tw := b.LoadView(w, wv, []string{o, g}, tok)
			xt, tx := b.LoadView(x, xv, []string{t, g}, tok)
			return wt, xt, tw, tx
		}
		dot := func(g, wt, xt, sum, tok string) (string, string, string) {
			sx, tx := b.LoadView(xs, xsv, []string{g, t}, tok)
			sw, tw := b.LoadView(ws, wsv, []string{wgroup, g}, tok)
			partial := init
			for step := range scaleGroup / dotTile {
				index := []string{zero, b.ConstI32("subtile", step, nil)}
				wsub := b.Extract(wt, index, w32)
				xsub := b.Permute(b.Extract(xt, index, x32), []int{1, 0}, transpose)
				partial = b.MmaF(wsub, xsub, partial, acc)
			}
			scale := b.BinaryF("mulf", b.Broadcast(sw, acc), b.Broadcast(sx, acc), acc)
			return b.FMA(partial, scale, sum, acc), tx, tw
		}
		last := b.ConstI32("last_group", int(groups)-1, nil)
		wt, xt, tw, tx := load(zero, tok)
		ready := b.JoinTokens(tw, tx)
		if groups > 1 {
			// Issue the successor load before computing the current group.
			// Peel the final group so every prefetched panel is consumed.
			next := b.ForRange(zero, last, one, i32, false, []string{init, wt, xt, ready},
				[]tileir.Type{acc, wPanelType, xPanelType, tileir.Token}, func(g string, carried []string) {
					nextGroup := b.BinaryI("addi", g, one, i32)
					wNext, xNext, tw, tx := load(nextGroup, carried[3])
					sum, tsx, tsw := dot(g, carried[1], carried[2], carried[0], carried[3])
					b.Continue(sum, wNext, xNext, b.JoinTokens(tw, tx, tsx, tsw))
				})
			sum, tsx, tsw := dot(last, next[1], next[2], next[0], next[3])
			loop = []string{sum, b.JoinTokens(tsx, tsw)}
		} else {
			sum, tsx, tsw := dot(last, wt, xt, init, ready)
			loop = []string{sum, b.JoinTokens(tsx, tsw)}
		}
	}
	out := b.Permute(loop[0], []int{1, 0}, yv.TileType())
	b.StoreView(y, out, []string{t, o}, loop[1])
	store := b.Ops()[b.Len()-1]
	b.Return()

	ptr8 := tileir.NewTile(nil, tileir.NewPointer(f8))
	ptr32 := tileir.NewTile(nil, tileir.NewPointer(f32))
	params := []*tileir.Param{
		tilebuild.Param("%x", ptr8), tilebuild.Param("%w", ptr8),
		tilebuild.Param("%xs", ptr32), tilebuild.Param("%ws", ptr32), tilebuild.Param("%y", ptr32),
	}
	if dynamic {
		params = append(params, tilebuild.Param("%tokens", i32))
	}
	mod := &tileir.Module{Name: blockFP8Entry, Functions: []*tileir.Function{{
		Name: blockFP8Entry, Entry: true, Params: params, Operations: b.Ops(),
	}}}

	hazards, shapes := mod.Verify()
	// The last store has no in-kernel consumers. CUDA entry returns do
	// not take a token, and the caller orders consumers after kernel
	// completion. Preserve all verifier checks except this one terminal
	// store's unused completion token. NVIDIA's tiled GEMM example uses
	// the same termination pattern:
	// https://docs.nvidia.com/cuda/tile-ir/latest/sections/appendix.html#gemm-tiled-with-tensor-view
	for _, h := range hazards {
		if h.Op == store && (h.Kind == tileir.HazardUnconsumedToken || h.Kind == tileir.HazardDanglingAsyncTransfer) {
			continue
		}
		return nil, fmt.Errorf("prefill: %v", h)
	}
	if len(shapes) != 0 {
		return nil, fmt.Errorf("prefill: invalid Tile IR shapes: %v", shapes)
	}
	return mod, nil
}
