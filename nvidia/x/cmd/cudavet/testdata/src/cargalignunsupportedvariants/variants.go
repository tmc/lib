package cargalignunsupportedvariants

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

func layouts(params []kernel.Param, total int) {
	_ = kernel.Schema{Params: []kernel.Param{}, TotalParamBytes: total}             // want `kernel parameter layout not checked: total parameter bytes are not constant`
	_ = kernel.Schema{[]kernel.Param{}, 0}                                          // want `kernel parameter layout not checked: schema fields are not keyed literals`
	_ = kernel.Schema{Params: params}                                               // want `kernel parameter layout not checked: parameters are not written as constant literals`
	_, _ = kernel.NewSchema(params...)                                              // want `kernel parameter layout not checked: parameters are not written as literals`
	_, _ = kernel.NewSchema(kernel.Param{Name: "n", Type: "u32", ByteWidth: total}) // want `kernel parameter layout not checked: parameters are not written as constant literals`
}
