package graphctx

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func primary(d *cuda.Device, gctx driver.GreenCtx, desc cuda.Description) {
	s, _ := d.NewGreenStream(gctx)
	g, _ := graph.New(d)
	_, _ = g.AddLaunch(desc, nil)
	e, _ := g.Instantiate()
	e.Launch(s) // want "graph launched on a green stream contains a kernel node added in the primary context; capture it on the green stream"
}

func captured(d *cuda.Device, gctx driver.GreenCtx, fn func()) {
	s, _ := d.NewGreenStream(gctx)
	g, _ := graph.Capture(s, fn)
	e, _ := g.Instantiate()
	e.Launch(s)
}

func checked(d *cuda.Device, gctx driver.GreenCtx, desc cuda.Description) error {
	s, err := d.NewGreenStream(gctx)
	if err != nil {
		return err
	}
	g, err := graph.New(d)
	if err != nil {
		return err
	}
	_, err = g.AddLaunch(desc, nil)
	if err != nil {
		return err
	}
	e, err := g.Instantiate()
	if err != nil {
		return err
	}
	err = e.Launch(s) // want "graph launched on a green stream contains a kernel node added in the primary context; capture it on the green stream"
	return err
}
