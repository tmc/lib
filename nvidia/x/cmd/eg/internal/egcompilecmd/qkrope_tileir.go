package egcompilecmd

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

type qkTileLaunch struct {
	File     string          `json:"file"`
	Entry    string          `json:"entry"`
	Grid     [3]int          `json:"grid"`
	Bindings []qkTileBinding `json:"bindings"`
}

type qkTileBinding struct {
	Parameter string `json:"parameter"`
	Tensor    string `json:"tensor"`
}

func qkTileArtifacts(stage string, p *lower.Plan) ([]aotArtifact, []qkTileLaunch, error) {
	mods, err := lower.LowerPlan(p)
	if err != nil {
		return nil, nil, err
	}
	files := make([]aotArtifact, 0, len(mods))
	launches := make([]qkTileLaunch, 0, len(mods))
	for i, mod := range mods {
		k := p.Kernels[i]
		grid, err := k.TileIRGrid()
		if err != nil {
			return nil, nil, fmt.Errorf("kernel %d: %w", i, err)
		}
		fn := mod.Functions[0]
		bindings, err := bindQKTileKernel(k, fn)
		if err != nil {
			return nil, nil, fmt.Errorf("kernel %d: %w", i, err)
		}
		name := fmt.Sprintf("%s-kernel%03d.tileir", stage, i)
		files = append(files, aotArtifact{name, []byte(mod.String())})
		launches = append(launches, qkTileLaunch{name, fn.Name, grid, bindings})
	}
	return files, launches, nil
}

func bindQKTileKernel(k lower.PlanKernel, fn *tileir.Function) ([]qkTileBinding, error) {
	if len(fn.Params) != len(k.Args) {
		return nil, fmt.Errorf("Tile IR has %d parameters for %d plan arguments", len(fn.Params), len(k.Args))
	}
	bindings := make([]qkTileBinding, 0, len(fn.Params))
	if k.Row == nil {
		// The projection adapter orders parameters as x, w, out.
		for i, param := range fn.Params {
			bindings = append(bindings, qkTileBinding{param.Name, k.Args[i]})
		}
		return bindings, nil
	}
	// The row lowerer lists outputs before inputs, while the CUDA plan
	// puts its row count first and outputs after inputs.
	decls := k.Row.Params()[1:]
	if len(decls) != len(k.Args) {
		return nil, fmt.Errorf("row kernel has %d tensor parameters for %d plan arguments", len(decls), len(k.Args))
	}
	args := make(map[string]string, len(decls))
	for i, decl := range decls {
		fields := strings.Fields(decl)
		args["%"+fields[len(fields)-1]] = k.Args[i]
	}
	for _, param := range fn.Params {
		arg, ok := args[param.Name]
		if !ok {
			return nil, fmt.Errorf("Tile IR parameter %s has no row plan argument", param.Name)
		}
		bindings = append(bindings, qkTileBinding{param.Name, arg})
	}
	return bindings, nil
}
