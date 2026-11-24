package main

import (
	"context"
	_ "embed"
	"fmt"
	"slices"
	"strings"

	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

//go:embed launch.go
var launchSource string

var paneNames = []string{"C++", "Go", "Tile", "PTX", "SASS"}

// renderer turns compile outputs into panes.
type renderer struct {
	dev      *cuda.Device
	nvdisasm string
	prev     map[string]hotreload.Pane
}

// render returns the panes for this generation. c is nil after a compile
// error, in which case the PTX and SASS panes keep their previous text.
func (r *renderer) render(src, tileSrc string, c *compiled) []hotreload.Pane {
	cur := map[string]hotreload.Pane{
		"C++": {Text: src},
		"Go":  {Text: launchSource, Note: "launch.go, embedded"},
	}
	cur["Tile"] = r.tile(tileSrc)
	if c != nil {
		cur["PTX"] = hotreload.Pane{Text: c.cm.PTX()}
		cur["SASS"] = r.sass(c.cm.CUBIN())
	} else {
		cur["PTX"], cur["SASS"] = r.prev["PTX"], r.prev["SASS"]
		cur["PTX"] = withNote(cur["PTX"], "compile failed; showing previous")
		cur["SASS"] = withNote(cur["SASS"], "compile failed; showing previous")
	}
	out := make([]hotreload.Pane, 0, len(paneNames))
	for _, name := range paneNames {
		p := cur[name]
		p.Name = name
		p.Bytes = len(p.Text)
		cur[name] = p
		out = append(out, p)
	}
	r.prev = cur
	return out
}

// renderLazy prepares cheap panes synchronously and registers expensive Tile
// and SASS panes on cache for on-demand rendering via GET /api/pane.
func (r *renderer) renderLazy(genID int, src, tileSrc string, c *compiled, cache *hotreload.LazyPaneCache) []hotreload.Pane {
	if cache == nil {
		return r.render(src, tileSrc, c)
	}
	cur := map[string]hotreload.Pane{
		"C++": {Name: "C++", Text: src},
		"Go":  {Name: "Go", Text: launchSource, Note: "launch.go, embedded"},
	}
	cache.Put(genID, cur["C++"])
	cache.Put(genID, cur["Go"])

	if tileSrc == "" {
		cur["Tile"] = hotreload.Pane{Name: "Tile", Note: "no tile.cu"}
		cache.Put(genID, cur["Tile"])
	} else {
		cur["Tile"] = hotreload.Pane{Name: "Tile", Note: "lazy: fetch via /api/pane"}
		tileCopy := tileSrc
		cache.Register(genID, "Tile", func(context.Context) (hotreload.Pane, error) {
			return r.tile(tileCopy), nil
		})
	}

	if c != nil {
		ptxPane := hotreload.Pane{Name: "PTX", Text: c.cm.PTX()}
		cur["PTX"] = ptxPane
		cache.Put(genID, ptxPane)

		cur["SASS"] = hotreload.Pane{Name: "SASS", Note: "lazy: fetch via /api/pane"}
		cubin := slices.Clone(c.cm.CUBIN())
		cache.Register(genID, "SASS", func(context.Context) (hotreload.Pane, error) {
			return r.sass(cubin), nil
		})
	} else {
		ptxPrev := withNote(r.prev["PTX"], "compile failed; showing previous")
		ptxPrev.Name = "PTX"
		sassPrev := withNote(r.prev["SASS"], "compile failed; showing previous")
		sassPrev.Name = "SASS"
		cur["PTX"] = ptxPrev
		cur["SASS"] = sassPrev
		cache.Put(genID, ptxPrev)
		cache.Put(genID, sassPrev)
	}

	out := make([]hotreload.Pane, 0, len(paneNames))
	for _, name := range paneNames {
		p := cur[name]
		p.Name = name
		p.Bytes = len(p.Text)
		cur[name] = p
		out = append(out, p)
	}
	r.prev = cur
	return out
}

func withNote(p hotreload.Pane, note string) hotreload.Pane {
	p.Note = note
	return p
}

// sass disassembles cubin in pure Go (isa/sass), falling back to nvdisasm.
func (r *renderer) sass(cubin []byte) hotreload.Pane {
	dis, err := sass.DecodeCUBINFunction(cubin, kernelName)
	note := "decoded in Go (isa/sass)"
	if err != nil {
		var err2 error
		dis, err2 = sass.NvdisasmSource{Disassembler: sass.Disassembler{Path: r.nvdisasm}}.DisassembleFunction(cubin, kernelName)
		if err2 != nil {
			return hotreload.Pane{Text: fmt.Sprintf("native: %v\nnvdisasm: %v\n", err, err2), Note: "no disassembler"}
		}
		note = fmt.Sprintf("nvdisasm (native decoder: %v)", err)
	}
	var sb strings.Builder
	for _, fn := range dis.Functions {
		fmt.Fprintf(&sb, "// %s: %d instructions\n", fn.Name, len(fn.Instructions))
		for _, in := range fn.Instructions {
			fmt.Fprintf(&sb, "/*%04x*/ %s %s %s;\n", in.Address, in.Predicate, in.Opcode, in.Operands)
		}
	}
	return hotreload.Pane{Text: sb.String(), Note: note + fmt.Sprintf("; cubin %d bytes", len(cubin))}
}

// tile compiles the CUDA Tile kernel to Tile IR and formats it.
func (r *renderer) tile(src string) hotreload.Pane {
	if src == "" {
		return hotreload.Pane{Note: "no tile.cu"}
	}
	if _, err := hotreload.ValidateSource(src, hotreload.CompileOptions{
		AllowedIncludes: []string{"cuda_tile.h"},
		Flags:           []string{"--std=c++20"},
	}); err != nil {
		return hotreload.Pane{Text: err.Error() + "\n", Note: "tile.cu rejected by input validator"}
	}
	ver := "unknown"
	if maj, min, err := rawnvrtc.Version(); err == nil {
		ver = fmt.Sprintf("%d.%d", maj, min)
	}
	major, minor, err := r.dev.ComputeCapability()
	if err != nil {
		return hotreload.Pane{Text: err.Error(), Note: "compute capability"}
	}
	cm, err := nvrtc.Compile(src,
		nvrtc.WithName("tile.cu"),
		nvrtc.WithArch(major, minor),
		nvrtc.WithFlag("--std=c++20"),
		nvrtc.WithOutput(nvrtc.OutputTileIR),
		nvrtc.WithNoCache(),
	)
	if err != nil {
		return hotreload.Pane{
			Text: hotreload.SanitizeLog(err.Error(), hotreload.DefaultMaxLogBytes) + "\n",
			Note: "Tile compile failed with NVRTC " + ver + " (Tile needs NVRTC 13.3 or newer)",
		}
	}
	ir := cm.TileIR()
	text, err := printTileIR(ir)
	if err != nil {
		return hotreload.Pane{Text: err.Error() + "\n", Note: fmt.Sprintf("Tile IR %d bytes, not decodable", len(ir))}
	}
	return hotreload.Pane{Text: text, Note: fmt.Sprintf("NVRTC %s; Tile IR %d bytes", ver, len(ir))}
}

func printTileIR(ir []byte) (string, error) {
	if len(ir) == 0 {
		return "", fmt.Errorf("tile ir: empty payload")
	}
	if tileir.IsTileIRBytecode(ir) {
		bm, err := tileir.DecodeBytecodeBytes(ir)
		if err != nil {
			return "", fmt.Errorf("decode tile ir bytecode: %w", err)
		}
		if bm == nil {
			return "", fmt.Errorf("decode tile ir bytecode: nil bytecode module")
		}
		return formatTileIRModule(bm.ToModule())
	}
	m, err := tileir.ParseBytes(ir)
	if err != nil {
		return "", fmt.Errorf("parse tile ir: %w", err)
	}
	return formatTileIRModule(m)
}

func formatTileIRModule(m *tileir.Module) (string, error) {
	if m == nil {
		return "", fmt.Errorf("tile ir: decoded module is nil")
	}
	return m.String(), nil
}
