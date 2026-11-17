package egraph

import "fmt"

// Every saturation in this package's tests, internal and external, checks
// the graph after each committed run.
func init() {
	afterRun = func(g *EGraph) {
		if err := CheckClosed(g); err != nil {
			panic(fmt.Sprintf("saturation committed a graph that is not closed: %v", err))
		}
	}
}
