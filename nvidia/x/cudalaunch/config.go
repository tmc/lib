package cudalaunch

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudashape"
)

// Config defines execution configuration for a kernel launch, including
// grid and block dimensions, dynamic shared memory, and stream.
type Config struct {
	Grid      cudashape.Grid3D
	Block     driver.Dim3
	SharedMem uint32
	Stream    *cuda.Stream
}

// Config updates non-zero launch dimensions and shared memory from cfg. Zero
// SharedMem leaves the launcher's current dynamic shared-memory value unchanged.
func (l *Launcher) Config(cfg Config) *Launcher {
	if !cfg.Grid.IsZero() {
		l.grid = driver.Dims(cfg.Grid.X, cfg.Grid.Y, cfg.Grid.Z)
	}
	if cfg.Block.X != 0 || cfg.Block.Y != 0 || cfg.Block.Z != 0 {
		l.block = cfg.Block
	}
	if cfg.SharedMem != 0 {
		l.shmem = cfg.SharedMem
	}
	if cfg.Stream != nil {
		l.stream = cfg.Stream
	}
	return l
}
