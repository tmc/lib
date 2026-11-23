package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func checkSharedHazards(ctx context.Context, spec cudakorrect.HostEmuSpec, source string) error {
	args := make([]hostemu.Arg, 0, len(spec.Inputs)+len(spec.Outputs))
	for _, in := range spec.Inputs {
		args = append(args, hostemu.BufferArg(in.Name, in.CType, in.Data))
	}
	for _, out := range spec.Outputs {
		var ctype string
		var size int
		switch {
		case len(out.WantF32) != 0:
			ctype, size = "float", 4*len(out.WantF32)
		case len(out.WantBF16) != 0:
			ctype, size = "uint16_t", 2*len(out.WantBF16)
		case len(out.WantI32) != 0:
			ctype, size = "int32_t", 4*len(out.WantI32)
		case len(out.WantRoute) != 0:
			ctype, size = "int32_t", 4*len(out.WantRoute)
		default:
			return fmt.Errorf("hazard check has no output shape for %q", out.Name)
		}
		if out.CType != "" {
			ctype = out.CType
		}
		args = append(args, hostemu.ZeroBufferArg(out.Name, ctype, size))
	}
	report, err := hostemu.CheckHazards(ctx, source, hostemu.Launch{
		Kernel: spec.Launch, Flags: spec.Flags, Mock: spec.Mock,
	}, args...)
	if report != nil && len(report.Hazards) != 0 {
		return fmt.Errorf("shared-memory check observed %d hazards", len(report.Hazards))
	}
	if err != nil {
		return fmt.Errorf("shared-memory check: %w", err)
	}
	if report == nil || report.Coverage.SharedReadBytes == 0 || report.Coverage.SharedWriteBytes == 0 {
		return errors.New("shared-memory check did not observe both shared reads and writes")
	}
	return nil
}
