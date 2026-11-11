package cudalaunch

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudashape"
	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// ConfigFor returns the launch configuration of a kernel whose cubin fixes
// its CTA shape: the block is k.ReqNTID, as read by [elfinspect.Kernels],
// and the grid is grid. A cubin from tileiras, or a kernel declared with
// .reqntid, fails to launch with any other block shape, so ConfigFor
// returns an error rather than a guessed block when the cubin records no
// REQNTID, and when grid has a zero extent.
func ConfigFor(k elfinspect.Kernel, grid cudashape.Grid3D) (Config, error) {
	b := k.ReqNTID
	if b[0] <= 0 || b[1] <= 0 || b[2] <= 0 {
		return Config{}, fmt.Errorf("cudalaunch: kernel %s: cubin records no REQNTID", k.Name)
	}
	if grid.X == 0 || grid.Y == 0 || grid.Z == 0 {
		return Config{}, fmt.Errorf("cudalaunch: kernel %s: grid %v has a zero extent", k.Name, grid)
	}
	return Config{Grid: grid, Block: driver.Dims(uint32(b[0]), uint32(b[1]), uint32(b[2]))}, nil
}
