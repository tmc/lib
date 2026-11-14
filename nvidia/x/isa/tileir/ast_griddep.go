package tileir

// gridDependencyOps returns the operations of programmatic dependent
// launch: gdc_wait_tko, which waits in a dependent kernel for the
// kernels it depends on to complete, and gdc_launch_dependents_tko,
// which lets the kernels that depend on this one start. Each takes an
// optional token and returns one. The vendor marks both as writes of
// memory (cuda-tile Ops.td:5773-5870), so a kernel orders them with its
// loads and stores through the token chain like an atomic operation.
func gridDependencyOps() []astOp {
	return []astOp{
		{name: "gdc_wait_tko", check: checkGridDependency, region: outsideReduce},
		{name: "gdc_launch_dependents_tko", check: checkGridDependency, region: outsideReduce},
	}
}

// gridDependencyOp reports whether name is gdc_wait_tko or
// gdc_launch_dependents_tko: one of the operations of the memory token
// chain, and a store.
func gridDependencyOp(name string) bool {
	return name == "cuda_tile.gdc_wait_tko" || name == "cuda_tile.gdc_launch_dependents_tko"
}

// checkGridDependency checks that the operation returns a token and that
// its operand, if any, is one. The operation table limits the counts.
func checkGridDependency(name string, result Type, operands, returns []Type) error {
	if !astTokenType(result) {
		return astUnsupported("%s returns a token, not %s", name, result)
	}
	for _, t := range operands {
		if !astTokenType(t) {
			return astUnsupported("%s takes a token, not %s", name, t)
		}
	}
	return nil
}
