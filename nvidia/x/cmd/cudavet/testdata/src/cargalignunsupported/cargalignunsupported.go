package cargalignunsupported

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

func build(names []string) (kernel.Schema, error) {
	params := make([]kernel.Param, 0, len(names))
	for _, n := range names {
		params = append(params, kernel.Param{Name: n, Type: "u32"})
	}
	return kernel.NewSchema(params...) // want `kernel parameter layout not checked: parameters are not written as literals`
}
