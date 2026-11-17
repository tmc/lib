package nvrtc

import (
	"fmt"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"strings"
)

// OutputKind selects an NVRTC artifact format.
type OutputKind uint8

const (
	// OutputAuto preserves the default PTX and optional CUBIN output.
	OutputAuto OutputKind = iota
	OutputPTX
	OutputCUBIN
	OutputLTOIR
	OutputTileIR
	// OutputPTXTileIR preserves both outputs from a mixed SIMT/Tile compilation.
	OutputPTXTileIR
	OutputOptiXIR
)

func outputKindName(k OutputKind) string {
	switch k {
	case OutputAuto:
		return "OutputAuto"
	case OutputPTX:
		return "OutputPTX"
	case OutputCUBIN:
		return "OutputCUBIN"
	case OutputLTOIR:
		return "OutputLTOIR"
	case OutputTileIR:
		return "OutputTileIR"
	case OutputPTXTileIR:
		return "OutputPTXTileIR"
	case OutputOptiXIR:
		return "OutputOptiXIR"
	default:
		return fmt.Sprintf("OutputKind(%d)", uint8(k))
	}
}

// WithOutput selects the requested output format or formats. LTOIR enables link-time optimization;
// TileIR enables tile-only compilation. Other language and target options remain
// caller-owned. Mixed PTX/TileIR enables Tile constructs without suppressing
// SIMT output. Unsupported formats return compiler capability errors.
func WithOutput(kind OutputKind) Option {
	return func(o *options) {
		if kind > OutputOptiXIR {
			o.err = fmt.Errorf("nvrtcx: invalid output kind %d", kind)
			return
		}
		if o.physicalArch && (kind == OutputLTOIR || kind == OutputTileIR || kind == OutputPTXTileIR || kind == OutputOptiXIR) {
			o.err = fmt.Errorf("nvrtcx: physical architecture cannot combine with WithOutput(%s)", outputKindName(kind))
			return
		}
		o.output = kind
		o.outputSet = true
	}
}

// Output returns the selected output format, or OutputAuto for a nil module.
func (cm *CompiledModule) Output() OutputKind {
	if cm == nil {
		return OutputAuto
	}
	return cm.output
}

// LTOIR returns an owned copy of link-time optimization IR, if selected.
// LTOIR must be linked before it can be loaded as a CUDA module.
func (cm *CompiledModule) LTOIR() []byte {
	if cm == nil {
		return nil
	}
	return append([]byte(nil), cm.ltoir...)
}

// TileIR returns an owned copy of CUDA Tile IR, if selected.
// Loading requires a driver supporting the emitted format.
func (cm *CompiledModule) TileIR() []byte {
	if cm == nil {
		return nil
	}
	return append([]byte(nil), cm.tileir...)
}

// OptiXIR returns an owned copy of OptiX IR, if selected.
// OptiX IR must be loaded via optixModuleCreate rather than the CUDA driver loader.
func (cm *CompiledModule) OptiXIR() []byte {
	if cm == nil {
		return nil
	}
	return append([]byte(nil), cm.optixir...)
}

// targetArch returns the architecture the last --gpu-architecture or -arch
// flag names, or "" if none does.
func targetArch(flags []string) string {
	var arch string
	for i, flag := range flags {
		name, value, hasValue := strings.Cut(flag, "=")
		if name != "--gpu-architecture" && name != "-arch" {
			continue
		}
		if !hasValue && i+1 < len(flags) {
			value = flags[i+1]
		}
		arch = value
	}
	return arch
}

func outputFlags(kind OutputKind, flags []string) ([]string, error) {
	flags = append([]string(nil), flags...)
	if kind == OutputCUBIN {
		if arch := targetArch(flags); !strings.HasPrefix(arch, "sm_") {
			return nil, fmt.Errorf("nvrtcx: OutputCUBIN requires a physical architecture (sm_*), got %q; use WithPhysicalArch or WithDeviceArch", arch)
		}
	}
	for _, flag := range flags {
		name, _, _ := strings.Cut(flag, "=")
		switch name {
		case "-dlto", "--dlink-time-opt":
			if kind != OutputLTOIR {
				return nil, fmt.Errorf("nvrtcx: LTO flag requires OutputLTOIR")
			}
		case "-tile-only", "--tile-only":
			if kind != OutputTileIR {
				return nil, fmt.Errorf("nvrtcx: tile-only flag requires OutputTileIR")
			}
		case "-simt-only", "--simt-only":
			if kind == OutputTileIR || kind == OutputPTXTileIR {
				return nil, fmt.Errorf("nvrtcx: simt-only flag conflicts with TileIR output")
			}
		case "-optix-ir", "--optix-ir":
			if kind != OutputOptiXIR {
				return nil, fmt.Errorf("nvrtcx: OptiX IR flag requires OutputOptiXIR")
			}
		}
	}
	switch kind {
	case OutputPTXTileIR:
		flags = append(flags, rawnvrtc.FlagEnableTile)
	case OutputLTOIR:
		flags = append(flags, rawnvrtc.FlagDLTO)
	case OutputTileIR:
		flags = append(flags, rawnvrtc.FlagTileOnly)
	case OutputOptiXIR:
		flags = append(flags, rawnvrtc.FlagOptiXIR)
	}
	return flags, nil
}

func getArtifact(prog rawnvrtc.Program, kind OutputKind) (*CompiledModule, error) {
	cm := &CompiledModule{output: kind}
	var data []byte
	var err error
	switch kind {
	case OutputAuto, OutputPTX:
		data, err = prog.PTX()
		cm.ptx = string(data)
		if kind == OutputAuto && err == nil {
			cm.cubin, _ = prog.CUBIN()
		}
	case OutputCUBIN:
		data, err = prog.CUBIN()
		cm.cubin = data
		if err == nil {
			if ptxData, ptxErr := prog.PTX(); ptxErr == nil {
				cm.ptx = string(ptxData)
			}
		}
	case OutputLTOIR:
		data, err = prog.LTOIR()
		cm.ltoir = data
	case OutputPTXTileIR:
		data, err = prog.PTX()
		if err != nil {
			return nil, fmt.Errorf("nvrtcx: get PTX: %w", err)
		}
		if len(data) == 0 {
			return nil, fmt.Errorf("nvrtcx: compiler returned empty PTX")
		}
		cm.ptx = string(data)
		fallthrough
	case OutputTileIR:
		data, err = prog.TileIR()
		cm.tileir = data
	case OutputOptiXIR:
		data, err = prog.OptiXIR()
		cm.optixir = data
	default:
		return nil, fmt.Errorf("nvrtcx: invalid output kind %d", kind)
	}
	if err != nil {
		return nil, fmt.Errorf("nvrtcx: get output %d: %w", kind, err)
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("nvrtcx: compiler returned empty output %d", kind)
	}
	return cm, nil
}

func (cm *CompiledModule) validArtifact() bool {
	if cm == nil {
		return false
	}
	switch cm.output {
	case OutputAuto:
		return (cm.ptx != "" || len(cm.cubin) > 0) && len(cm.ltoir) == 0 && len(cm.tileir) == 0 && len(cm.optixir) == 0
	case OutputPTX:
		return cm.ptx != "" && len(cm.cubin) == 0 && len(cm.ltoir) == 0 && len(cm.tileir) == 0 && len(cm.optixir) == 0
	case OutputCUBIN:
		return len(cm.cubin) > 0 && len(cm.ltoir) == 0 && len(cm.tileir) == 0 && len(cm.optixir) == 0
	case OutputLTOIR:
		return cm.ptx == "" && len(cm.cubin) == 0 && len(cm.ltoir) > 0 && len(cm.tileir) == 0 && len(cm.optixir) == 0
	case OutputPTXTileIR:
		return cm.ptx != "" && len(cm.cubin) == 0 && len(cm.ltoir) == 0 && len(cm.tileir) > 0 && len(cm.optixir) == 0
	case OutputTileIR:
		return cm.ptx == "" && len(cm.cubin) == 0 && len(cm.ltoir) == 0 && len(cm.tileir) > 0 && len(cm.optixir) == 0
	case OutputOptiXIR:
		return cm.ptx == "" && len(cm.cubin) == 0 && len(cm.ltoir) == 0 && len(cm.tileir) == 0 && len(cm.optixir) > 0
	}
	return false
}
