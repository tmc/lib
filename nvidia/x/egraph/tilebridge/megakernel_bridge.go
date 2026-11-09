package tilebridge

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph/hopper"
	"github.com/tmc/lib/nvidia/x/tileir"
)

// TileModule is a Tile IR module ([tileir.Module]).
type TileModule = tileir.Module

// LowerCrossLayerMegakernelToTileIR lowers a one-stage [*hopper.Megakernel]
// to a [*TileModule]. It refuses a megakernel of more than one stage with an
// [*UnsupportedError]: the ready-slot waits and signals between stages have
// no Tile IR operations here, and a module that kept them only in comments
// would claim a schedule nothing checks.
func LowerCrossLayerMegakernelToTileIR(m *hopper.Megakernel) (*TileModule, error) {
	if m == nil {
		return nil, fmt.Errorf("tilebridge: nil megakernel")
	}
	if strings.TrimSpace(m.Name) == "" {
		return nil, fmt.Errorf("tilebridge: megakernel Name must not be empty")
	}
	switch len(m.Stages) {
	case 0:
		return nil, fmt.Errorf("tilebridge: megakernel %s has no stages", m.Name)
	case 1:
	default:
		return nil, unsupported(m.Name, "Megakernel.Stages", "%d stages; inter-stage barriers have no Tile IR operations", len(m.Stages))
	}
	st := m.Stages[0]
	mod, err := StepHopperToTileIR(st.Kernel)
	if err != nil {
		return nil, fmt.Errorf("tilebridge: megakernel %s stage %s: %w", m.Name, st.Name, err)
	}
	mod.Name = m.Name + "_module"
	return mod, nil
}
