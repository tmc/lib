//go:build !darwin && !tpu

package qwen35

import (
	"context"
	"log"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/tile/prefill"
)

type tileProjection struct{ rows, cols int }

const panelPrefillTokens = 277

type tilePrefill struct {
	panel   bool
	kernels map[tileProjection]*prefill.Kernel
}

// selectTilePrefill isolates the packed route from exact modes, MoE and
// other checkpoint formats. A request that Tile IR cannot service leaves
// the user's original groupwise option intact.
func selectTilePrefill(opts EngineOptions, blockFP8, moe bool, sm int) EngineOptions {
	if opts.BatchInvariant || opts.ExactReplay {
		opts.PrefillFP8MMA = false
		opts.PrefillTileFP8 = false
		opts.PrefillTileFP8Panel = false
		opts.PrefillTileFP8Overlap = false
		opts.PrefillTileFP8Wide = false
		opts.PrefillFP8CooperativeCubin = ""
		opts.PrefillFP8CooperativeFencedGateCubin = ""
		opts.PrefillFP8CooperativeDownCubin = ""
		opts.PrefillFP8CooperativeFencedDownCubin = ""
		opts.PrefillFP8CooperativeQKVCubin = ""
		opts.PrefillFP8CooperativeFencedQKVCubin = ""
		opts.PrefillFP8CooperativeFencedOutputCubin = ""
		opts.PrefillFP8CooperativeFencedInputCubin = ""
		return opts
	}
	available := blockFP8 && !moe && sm == 121
	opts.PrefillTileFP8 = opts.PrefillTileFP8 && available
	opts.PrefillTileFP8Panel = opts.PrefillTileFP8Panel && available
	opts.PrefillTileFP8Overlap = opts.PrefillTileFP8Overlap && available
	if !available {
		opts.PrefillFP8CooperativeCubin = ""
		opts.PrefillFP8CooperativeFencedGateCubin = ""
		opts.PrefillFP8CooperativeDownCubin = ""
		opts.PrefillFP8CooperativeFencedDownCubin = ""
		opts.PrefillFP8CooperativeQKVCubin = ""
		opts.PrefillFP8CooperativeFencedQKVCubin = ""
		opts.PrefillFP8CooperativeFencedOutputCubin = ""
		opts.PrefillFP8CooperativeFencedInputCubin = ""
	}
	opts.PrefillTileFP8Wide = available && (opts.PrefillTileFP8Wide || opts.PrefillFP8CooperativeCubin != "")
	opts.PrefillFP8MMA = opts.PrefillFP8MMA || opts.PrefillFP8CooperativeFencedGateCubin != "" || opts.PrefillFP8CooperativeDownCubin != "" || opts.PrefillFP8CooperativeFencedDownCubin != "" || opts.PrefillFP8CooperativeQKVCubin != "" || opts.PrefillFP8CooperativeFencedQKVCubin != "" || opts.PrefillFP8CooperativeFencedOutputCubin != "" || opts.PrefillFP8CooperativeFencedInputCubin != "" || opts.PrefillTileFP8 || opts.PrefillTileFP8Panel || opts.PrefillTileFP8Overlap || opts.PrefillTileFP8Wide
	return opts
}

func tileShape(w *GPUWeight) (tileProjection, bool) {
	key := tileProjection{w.Rows, w.Cols}
	return key, w.Format == QuantFP8Block && w.Cols >= 128 && w.Cols%128 == 0 && w.ScaleCols == w.Cols/128
}

func tilePrefillShapes(weights *GPUModelWeights) []tileProjection {
	seen := make(map[tileProjection]bool)
	var shapes []tileProjection
	for i := range weights.Layers {
		l := &weights.Layers[i]
		for _, w := range []*GPUWeight{
			&l.InProjQKV, &l.InProjZ, &l.InProjA, &l.InProjB, &l.OutProj,
			&l.QProj, &l.KProj, &l.VProj, &l.OProj, &l.GateProj, &l.UpProj, &l.DownProj,
		} {
			if key, ok := tileShape(w); ok && !seen[key] {
				seen[key] = true
				shapes = append(shapes, key)
			}
		}
	}
	return shapes
}

func tilePanelPrefillShapes(weights *GPUModelWeights) []tileProjection {
	return slices.DeleteFunc(tilePrefillShapes(weights), func(p tileProjection) bool {
		return p.cols != 5120 || p.rows != 1024 && p.rows != 5120 && p.rows != 17408
	})
}

func (p *tilePrefill) kernel(w *GPUWeight, tokens int) *prefill.Kernel {
	if tokens < 64 || tokens > maxPrefillChunk || p.panel && tokens != panelPrefillTokens {
		return nil
	}
	key, ok := tileShape(w)
	if !ok {
		return nil
	}
	return p.kernels[key]
}

func (p *tilePrefill) useLegacy(w *GPUWeight, tokens int) bool {
	return tokens <= 64 && w.Cols%64 == 0 && p.kernel(w, tokens) == nil
}

func (e *Engine) prepareTilePrefill() {
	shapes := tilePrefillShapes(e.weights)
	tokens := maxPrefillChunk
	e.tilePrefill.panel = e.opts.PrefillTileFP8Panel || e.opts.PrefillTileFP8Overlap || e.opts.PrefillTileFP8Wide
	mode := "baseline"
	if e.tilePrefill.panel {
		shapes = tilePanelPrefillShapes(e.weights)
		tokens = panelPrefillTokens
		mode = "TMA panel"
		if e.opts.PrefillTileFP8Overlap {
			mode = "TMA overlap"
		}
		if e.opts.PrefillTileFP8Wide {
			mode = "TMA wide overlap"
		}
	}
	e.tilePrefill.kernels = make(map[tileProjection]*prefill.Kernel, len(shapes))
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	for _, key := range shapes {
		p := prefill.BlockFP8{Tokens: tokens, Outputs: key.rows, Depth: key.cols}
		compile := p.CompileDynamic
		if e.tilePrefill.panel {
			compile = p.CompilePanel
		}
		if e.opts.PrefillTileFP8Overlap || e.opts.PrefillTileFP8Wide {
			compile = p.CompileOverlap
		}
		if e.opts.PrefillTileFP8Wide && key.rows == 17408 && key.cols == 5120 {
			compile = p.CompileWideOverlap
		}
		program, err := compile(ctx)
		if err == nil {
			var kernel *prefill.Kernel
			kernel, err = program.Load(e.dev)
			if err == nil {
				e.tilePrefill.kernels[key] = kernel
			}
		}
		if err != nil {
			log.Printf("qwen35: Tile IR prefill %dx%d uses groupwise CUDA fallback: %v", key.rows, key.cols, err)
		}
		if ctx.Err() != nil {
			break
		}
	}
	log.Printf("qwen35: Tile IR prefill ready for %d/%d projection shapes (%s)", len(e.tilePrefill.kernels), len(shapes), mode)
}

func (p *tilePrefill) close() {
	for _, kernel := range p.kernels {
		_ = kernel.Close()
	}
	clear(p.kernels)
}
