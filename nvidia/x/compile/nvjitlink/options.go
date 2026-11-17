package nvjitlink

import (
	"fmt"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"strconv"
	"strings"
)

// Option configures a link. The zero value is invalid.
type Option func(*linkOptions) error

type linkOptions struct{ flags []string }

// LinkWithOptions links inputs using validated nvJitLink options.
// Link remains available for callers that pass native option strings.
func LinkWithOptions(inputs []Input, opts ...Option) (*Result, error) {
	var o linkOptions
	for _, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("nvjitlinkx: nil option")
		}
		if err := opt(&o); err != nil {
			return nil, err
		}
	}
	return Link(inputs, o.flags...)
}

// WithFlag adds a documented nvJitLink option.
func WithFlag(flag string) Option {
	return func(o *linkOptions) error {
		if err := rawnvjitlink.ValidateOption(flag); err != nil {
			return err
		}
		o.flags = append(o.flags, flag)
		return nil
	}
}

// WithArch selects an SM target such as sm_90.
func WithArch(arch string) Option { return WithFlag(rawnvjitlink.FlagArch + "=" + arch) }

// WithLTO enables link-time optimization.
func WithLTO() Option { return WithFlag(rawnvjitlink.FlagLTO) }

// WithPTX requests PTX output. It requires WithLTO.
func WithPTX() Option { return WithFlag(rawnvjitlink.FlagPTX) }

// WithMaxRegisters sets the maximum register count.
func WithMaxRegisters(count int) Option {
	return WithFlag(rawnvjitlink.FlagMaxrregcount + "=" + strconv.Itoa(count))
}

// WithVerbose enables linker diagnostic messages.
func WithVerbose() Option { return WithFlag(rawnvjitlink.FlagVerbose) }

// InputFromArtifact selects the linkable output of an NVRTC compilation.
// It prefers CUBIN for OutputAuto and requires explicit LTO for LTOIR inputs.
func InputFromArtifact(name string, cm *nvrtc.CompiledModule) (Input, error) {
	if name == "" || strings.ContainsRune(name, 0) || cm == nil {
		return Input{}, fmt.Errorf("nvjitlinkx: invalid compiled artifact")
	}
	var in Input
	in.Name = name
	switch cm.Output() {
	case nvrtc.OutputLTOIR:
		in.Kind, in.Data = rawnvjitlink.InputLtoir, cm.LTOIR()
	case nvrtc.OutputCUBIN:
		in.Kind, in.Data = rawnvjitlink.InputCubin, cm.CUBIN()
	case nvrtc.OutputPTX:
		in.Kind, in.Data = rawnvjitlink.InputPtx, []byte(cm.PTX())
	case nvrtc.OutputAuto:
		if data := cm.CUBIN(); len(data) > 0 {
			in.Kind, in.Data = rawnvjitlink.InputCubin, data
		} else {
			in.Kind, in.Data = rawnvjitlink.InputPtx, []byte(cm.PTX())
		}
	default:
		return Input{}, fmt.Errorf("nvjitlinkx: output %d cannot be linked", cm.Output())
	}
	if len(in.Data) == 0 {
		return Input{}, fmt.Errorf("nvjitlinkx: artifact has no linkable output")
	}
	return in, nil
}

// InputFromKernelArtifact selects the linkable input from a cudakernel.Artifact.
func InputFromKernelArtifact(name string, a *kernel.Artifact) (Input, error) {
	if name == "" || strings.ContainsRune(name, 0) || a == nil {
		return Input{}, fmt.Errorf("nvjitlinkx: invalid kernel artifact")
	}
	var in Input
	in.Name = name
	owned := *a
	switch owned.Kind() {
	case kernel.KindLTOIR:
		in.Kind, in.Data = rawnvjitlink.InputLtoir, owned.Bytes()
	case kernel.KindCUBIN:
		in.Kind, in.Data = rawnvjitlink.InputCubin, owned.Bytes()
	case kernel.KindPTX:
		in.Kind, in.Data = rawnvjitlink.InputPtx, owned.Bytes()
	default:
		return Input{}, fmt.Errorf("nvjitlinkx: artifact kind %s cannot be linked", owned.Kind())
	}
	if len(in.Data) == 0 {
		return Input{}, fmt.Errorf("nvjitlinkx: artifact has no data")
	}
	return in, nil
}
