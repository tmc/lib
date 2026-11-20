package golaunch

import (
	_ "embed"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const first = `extern "C" __global__ void same() {}`
const second = `extern "C" __global__ void same() { int x = 1; }`

func example(dev *cuda.Device, unknown driver.Module, dynamic string) {
	a, _ := nvrtc.Compile(first)
	b, _ := nvrtc.Compile(second)
	ma, _ := a.Load(dev)
	mb, _ := b.Load(dev)
	fa, _ := ma.Function("same")
	fb, _ := mb.Function("same")
	fu, _ := unknown.Function("same")
	fd, _ := ma.Function(dynamic)
	_ = cuda.RawKernel(fa).Launch()
	_ = cuda.RawKernel(fb).Launch()
	_ = cuda.RawKernel(fu).Launch()
	_ = cuda.RawKernel(fd).Launch()
}

//go:embed source.cu
var embedded string

func embedLaunch(dev *cuda.Device) {
	c, _ := nvrtc.Compile(embedded)
	m, _ := c.Load(dev)
	f, _ := m.Function("embedded")
	_ = cuda.RawKernel(f).Launch()
}
