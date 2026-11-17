// Package kernel is a declaration-only stand-in for the real x/cuda/kernel
// package, so that analysistest fixtures type-check in GOPATH mode.
package kernel

type Param struct {
	Name      string
	Type      string
	ByteWidth int
	Alignment int
	IsPointer bool
	Offset    int
}

type Schema struct {
	Params          []Param
	TotalParamBytes int
}

func NewSchema(params ...Param) (Schema, error) { return Schema{Params: params}, nil }
