package nvrtcoutput

import "github.com/tmc/lib/nvidia/nvrtc"

func virtual(p nvrtc.Program) ([]byte, error) {
	if err := p.Compile("--gpu-architecture=compute_90"); err != nil {
		return nil, err
	}
	return p.CUBIN() // want "NVRTC virtual architecture compute_90 has no cubin output; read PTX or compile for an sm_ target"
}

func real(p nvrtc.Program) ([]byte, error) {
	if err := p.Compile("--gpu-architecture=sm_90"); err != nil {
		return nil, err
	}
	return p.CUBIN()
}

func ptx(p nvrtc.Program) ([]byte, error) {
	if err := p.Compile("-arch", "compute_90"); err != nil {
		return nil, err
	}
	return p.PTX()
}
