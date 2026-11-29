package graph

import "github.com/tmc/lib/nvidia/driver"

// ExecHandle returns e's native handle, which a device-side
// cudaGraphLaunch takes as its first argument.
func ExecHandle(e *Exec) driver.GraphExec { return e.raw }
