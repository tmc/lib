package cargalignsupportedempty

import "github.com/tmc/lib/nvidia/x/cuda/kernel"

var a, _ = kernel.NewSchema()
var b, _ = kernel.NewSchema([]kernel.Param{}...)
var c, _ = kernel.NewSchema(nil...)
var d, _ = kernel.NewSchema(([]kernel.Param{})...)
var e = kernel.Schema{}
var f = kernel.Schema{Params: []kernel.Param{}, TotalParamBytes: 0}
var g = kernel.Schema{Params: nil}
