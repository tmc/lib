package cuda

import "github.com/tmc/lib/nvidia/driver"

func (l *Launcher) WithClusterDim(dim driver.Dim3) *Launcher { return l }
