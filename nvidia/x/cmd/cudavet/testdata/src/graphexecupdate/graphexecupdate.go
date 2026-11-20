package graphexecupdate

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func raw(exec driver.GraphExec, g driver.Graph, info *driver.GraphExecUpdateResultInfo) {
	exec.Update(g, info)     // want "error from graph executable update is discarded; a rejected update leaves the previous graph in place"
	_ = exec.Update(g, info) // want "error from graph executable update is discarded; a rejected update leaves the previous graph in place"
}

func wrapped(exec *graph.Exec, g *graph.Graph) error {
	exec.Update(g) // want "error from graph executable update is discarded; a rejected update leaves the previous graph in place"
	return exec.Update(g)
}
