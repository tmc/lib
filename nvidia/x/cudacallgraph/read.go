package cudacallgraph

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/fatbin"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// ReadFile reads a standalone GPU artifact. It never invokes a compiler,
// disassembler process, driver, or device. See Read for supported formats.
func ReadFile(name string) (*Graph, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return Read(name, f)
}

// Read inspects CUDA C (.cu/.cuh), Tile IR (.mlir/.tileir/.tilebc), PTX,
// cubin (including .cubin.hex), uncompressed fatbinary entries, or a .sass listing. The name selects the
// parser and supplies source positions. Missing native SASS tables leave
// cubin metadata available with an explicit Unknown, rather than invoking
// nvdisasm. Unsupported formats are errors.
func Read(name string, r io.Reader) (*Graph, error) {
	if strings.HasSuffix(name, ".trace.json") || strings.HasSuffix(name, ".trace.json.gz") {
		return ReadChromeTrace(name, r)
	}

	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", name, err)
	}
	ext := strings.ToLower(filepath.Ext(name))
	if strings.HasSuffix(strings.ToLower(name), ".cubin.hex") {
		data, err = hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", name, err)
		}
		ext = ".cubin"
	}
	in := Input{File: name, Format: strings.TrimPrefix(ext, "."), SHA256: digest(data)}
	g := &Graph{Inputs: []Input{in}}
	switch ext {
	case ".cu", ".cuh":
		err = readCUDA(g, in, data)
	case ".mlir", ".tileir", ".tilebc":
		err = readTileIR(g, in, data)
	case ".ptx":
		err = readPTX(g, in, data)
	case ".cubin":
		err = readCubin(g, in, data)
	case ".fatbin":
		err = readFatbin(g, in, data)
	case ".sass":
		err = readSASS(g, in, data)
	default:
		err = fmt.Errorf("unsupported artifact format %q", ext)
	}
	if err != nil {
		return nil, fmt.Errorf("inspect %s: %w", name, err)
	}
	return g, nil
}

func readTileIR(g *Graph, in Input, data []byte) error {
	var m *tileir.Module
	var err error
	if tileir.IsTileIRBytecode(data) {
		var b *tileir.BytecodeModule
		b, err = tileir.DecodeBytecodeBytes(data)
		if err == nil {
			m = b.ToModule()
		}
	} else {
		// Generic MLIR function headers describe device functions, not entries.
		text := strings.ReplaceAll(string(data), "func.func ", "func ")
		m, err = tileir.ParseString(text)
	}
	if err != nil {
		return err
	}
	if len(m.Functions) == 0 {
		return fmt.Errorf("no recognized Tile IR functions")
	}
	for _, fn := range m.Functions {
		g.Kernels = append(g.Kernels, &Kernel{ID: kernelID(in, fn.Name), Name: fn.Name, Entry: fn.Entry, Pos: Position{File: in.File, Line: fn.StartLine}, TileIR: &TileIRFact{Function: fn}})
	}
	return nil
}

func readPTX(g *Graph, in Input, data []byte) error {
	m, err := ptx.ParseBytes(data)
	if err != nil {
		return err
	}
	for _, fn := range m.Kernels {
		g.Kernels = append(g.Kernels, &Kernel{ID: kernelID(in, fn.Name), Name: fn.Name, Entry: fn.Entry, Pos: Position{File: in.File, Line: fn.StartLine}, PTX: fn})
	}
	// A call edge is resolved only for a direct, locally defined symbol.
	for _, k := range g.Kernels {
		for _, ins := range k.PTX.Instructions {
			if ins.Mnemonic != "call" {
				continue
			}
			for _, target := range g.Kernels {
				if directPTXCall(ins.Operands, target.Name) {
					g.Edges = append(g.Edges, Edge{From: k.ID, To: target.ID, Kind: "device-call", Pos: Position{File: in.File, Line: ins.Line}, Evidence: "direct PTX call operand"})
				}
			}
		}
	}
	return nil
}

func directPTXCall(operands, name string) bool {
	fields := strings.Split(operands, ",")
	if len(fields) == 0 {
		return false
	}
	if strings.HasPrefix(strings.TrimSpace(fields[0]), "(") {
		end := strings.Index(operands, ")")
		if end < 0 {
			return false
		}
		operands = strings.TrimLeft(operands[end+1:], " ,\t")
	} else {
		operands = strings.TrimSpace(operands)
	}
	end := strings.IndexAny(operands, ", \t")
	if end >= 0 {
		operands = operands[:end]
	}
	return operands == name
}

func readCubin(g *Graph, in Input, data []byte) error {
	f, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return err
	}
	defer f.Close()
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		return err
	}
	target, err := sass.ReadTarget(bytes.NewReader(data))
	if err != nil {
		return err
	}
	for _, meta := range ks {
		k := &Kernel{ID: kernelID(in, meta.Name), Name: meta.Name, Entry: true, Pos: Position{File: in.File}, Cubin: &CubinFact{Arch: target.String(), Metadata: meta}}
		if text := f.Section(".text." + meta.Name); text != nil {
			k.Cubin.TextBytes = text.Size
		}
		dis, err := sass.DecodeCUBINFunction(data, meta.Name)
		if err != nil {
			g.Unknowns = append(g.Unknowns, Unknown{Pos: k.Pos, Subject: k.Name, Reason: "SASS unavailable: " + err.Error()})
		} else if fn := dis.Function(meta.Name); fn != nil {
			attachSASS(g, k, dis.Target, fn)
		}
		g.Kernels = append(g.Kernels, k)
	}
	return nil
}

func readSASS(g *Graph, in Input, data []byte) error {
	dis, err := sass.Parse(bytes.NewReader(data))
	if err != nil {
		return err
	}
	for _, fn := range dis.Functions {
		k := &Kernel{ID: kernelID(in, fn.Name), Name: fn.Name, Pos: Position{File: in.File}}
		attachSASS(g, k, dis.Target, fn)
		g.Kernels = append(g.Kernels, k)
	}
	return nil
}

func attachSASS(g *Graph, k *Kernel, arch string, fn *sass.Function) {
	cfg, err := sass.NewCFG(fn)
	k.SASS = &SASSFact{Arch: arch, Function: fn, CFG: cfg}
	if err != nil {
		g.Unknowns = append(g.Unknowns, Unknown{Pos: k.Pos, Subject: k.Name, Reason: "SASS control flow unavailable: " + err.Error()})
	}
}

func readFatbin(g *Graph, in Input, data []byte) error {
	entries, err := fatbin.Inspect(data)
	if err != nil {
		return err
	}
	for i, e := range entries {
		name := fmt.Sprintf("%s#%d", in.File, i)
		if e.Compressed {
			g.Unknowns = append(g.Unknowns, Unknown{Pos: Position{File: in.File}, Subject: name, Reason: "compressed fatbinary entry; no decompression performed"})
			continue
		}
		switch e.Kind {
		case fatbin.PTX:
			name += ".ptx"
		case fatbin.CUBIN:
			name += ".cubin"
		default:
			return fmt.Errorf("unsupported fatbinary entry kind %v", e.Kind)
		}
		child, err := Read(name, bytes.NewReader(e.Data))
		if err != nil {
			return err
		}
		if err := g.Merge(child); err != nil {
			return err
		}
	}
	return nil
}
