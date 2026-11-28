package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// MultimemEpilogueMode selects the collective epilogue lowered to Tile IR 13.5
// multimem operations for sm_100 / sm_103 / sm_107 fabrics.
type MultimemEpilogueMode int

const (
	// MultimemEpilogueAllReduce performs a race-free NVSwitch AllReduce:
	// multimem_load_reduce_view_tko over the read-only multicast input %mc,
	// optional unicast %residual addition, and store_view_tko to a separate
	// per-rank unicast output %out (disjoint from %mc). Writing to a unicast
	// output avoids any cross-rank write-before-read race when ranks execute
	// with arbitrary skew. Callers must complete a cross-rank arrival barrier
	// before launch so every rank's partial is visible in %mc.
	MultimemEpilogueAllReduce MultimemEpilogueMode = iota + 1

	// MultimemEpiloguePartialReduce loads a rank-local partial tile from a
	// unicast %partial buffer, optionally adds a unicast %residual tile, and
	// atomically reduces it into a zero-initialized multicast destination %mc
	// via multimem_reduce_view_tko (relaxed, sys scope). Consumers must
	// complete a cross-rank barrier after launch before reading %mc.
	MultimemEpiloguePartialReduce
)

// MultimemEpilogueSpec configures [BuildMultimemEpilogue].
type MultimemEpilogueSpec struct {
	// Name is the kernel entry point name.
	Name string
	// Elements is the total 1D element count. Must be positive and a multiple
	// of TileSize.
	Elements int64
	// TileSize is the number of elements handled per CTA block. Must be
	// positive and form a multiple of 4 bytes with ElementType.
	TileSize int64
	// ElementType is the tile element type. Defaults to tileir.Float32.
	ElementType tileir.Type
	// Reduction is the multimem reduction operator ("add", "min", "max", ...).
	// Defaults to "add".
	Reduction string
	// Residual fuses an elementwise floating-point residual addition from an
	// extra unicast %residual parameter before the output write or reduction.
	Residual bool
	// Mode selects between one-shot AllReduce and partial-tile reduction.
	Mode MultimemEpilogueMode
}

// BuildMultimemEpilogue constructs a verified Tile IR 13.5 module implementing
// a multi-GPU TP AllReduce or EP partial-combine epilogue using multicast
// partition views. The resulting module targets sm_100, sm_103, and sm_107.
func BuildMultimemEpilogue(spec MultimemEpilogueSpec) (*tileir.Module, error) {
	if spec.Name == "" {
		return nil, fmt.Errorf("tilebuild: multimem epilogue name must be non-empty")
	}
	if spec.Elements <= 0 || spec.TileSize <= 0 || spec.Elements%spec.TileSize != 0 {
		return nil, fmt.Errorf("tilebuild: multimem epilogue invalid shape elements=%d tile=%d", spec.Elements, spec.TileSize)
	}
	elem := spec.ElementType
	if elem == nil {
		elem = tileir.Float32
	}
	red := spec.Reduction
	if red == "" {
		red = "add"
	}
	if spec.Residual {
		switch elem.Kind() {
		case tileir.KindFloat16, tileir.KindBFloat16, tileir.KindFloat32, tileir.KindFloat64:
		default:
			return nil, fmt.Errorf("tilebuild: multimem epilogue residual requires floating-point element type, got %s", elem)
		}
	}

	mcViewTy := &tileir.TensorViewType{
		Shape:       []int64{spec.Elements},
		Strides:     []int64{1},
		ElementType: elem,
		Attr:        "multicast",
	}
	mcPartTy := &tileir.PartitionViewType{TileShape: []int64{spec.TileSize}, View: mcViewTy}
	uniViewTy := &tileir.TensorViewType{
		Shape:       []int64{spec.Elements},
		Strides:     []int64{1},
		ElementType: elem,
	}
	uniPartTy := &tileir.PartitionViewType{TileShape: []int64{spec.TileSize}, View: uniViewTy}

	var b Builder
	tok := b.MakeToken()
	bx, _, _ := b.BlockID()
	mcView := b.MakePartitionView(b.MakeTensorView("%mc", mcViewTy, nil), mcPartTy)

	params := []*tileir.Param{
		Param("%mc", tileir.NewTile(nil, &tileir.PointerType{Pointee: elem, Attr: "multicast"})),
	}

	var val string
	switch spec.Mode {
	case MultimemEpilogueAllReduce:
		params = append(params, Param("%out", tileir.NewTile(nil, tileir.NewPointer(elem))))
		outView := b.MakePartitionView(b.MakeTensorView("%out", uniViewTy, nil), uniPartTy)
		val, tok = b.MultimemLoadReduce(Ordering{Semantics: "acquire", Scope: "sys"}, red, mcView, mcPartTy, []string{bx}, tok)
		if spec.Residual {
			params = append(params, Param("%residual", tileir.NewTile(nil, tileir.NewPointer(elem))))
			resView := b.MakePartitionView(b.MakeTensorView("%residual", uniViewTy, nil), uniPartTy)
			var resTile string
			resTile, tok = b.LoadView(resView, uniPartTy, []string{bx}, tok)
			val = b.BinaryF("addf", val, resTile, mcPartTy.TileType())
		}
		tok = b.StoreView(outView, val, []string{bx}, tok)

	case MultimemEpiloguePartialReduce:
		params = append(params, Param("%partial", tileir.NewTile(nil, tileir.NewPointer(elem))))
		partView := b.MakePartitionView(b.MakeTensorView("%partial", uniViewTy, nil), uniPartTy)
		val, tok = b.LoadView(partView, uniPartTy, []string{bx}, tok)
		if spec.Residual {
			params = append(params, Param("%residual", tileir.NewTile(nil, tileir.NewPointer(elem))))
			resView := b.MakePartitionView(b.MakeTensorView("%residual", uniViewTy, nil), uniPartTy)
			var resTile string
			resTile, tok = b.LoadView(resView, uniPartTy, []string{bx}, tok)
			val = b.BinaryF("addf", val, resTile, uniPartTy.TileType())
		}
		tok = b.MultimemReduce(Ordering{Semantics: "relaxed", Scope: "sys"}, red, mcView, val, []string{bx}, tok)

	default:
		return nil, fmt.Errorf("tilebuild: unknown multimem epilogue mode %d", spec.Mode)
	}
	_ = tok
	b.Return()

	m := &tileir.Module{
		Name: spec.Name + "_mod",
		Functions: []*tileir.Function{{
			Name:       spec.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := m.CheckTarget(tileir.Target{Version: tileir.BytecodeVersion{Major: 13, Minor: 5}, Arch: "sm_100"}); err != nil {
		return nil, fmt.Errorf("tilebuild: multimem epilogue target check: %w", err)
	}
	if _, err := m.EncodeBytecodeVersion(tileir.BytecodeVersion{Major: 13, Minor: 5}); err != nil {
		return nil, fmt.Errorf("tilebuild: multimem epilogue encode: %w", err)
	}
	return m, nil
}
