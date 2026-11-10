// Package memplan bounds a serving plan's peak device memory before anything
// is allocated, and refuses a plan that does not fit.
//
// A [Plan] is a list of [Component] values, each a list of the device
// allocations one part of the serving start makes, with the formulas of the
// allocation sites that make them. [Plan.Bound] rounds every allocation up
// to the device's allocation granularity and sums them, with the context's
// own overhead. [Plan.Check] refuses a plan whose bound exceeds the device's
// capacity less its margin, and [Plan.Allocate] checks the plan before it
// asks its [Allocator] for anything, so a refused plan allocates nothing.
//
// Every component states its [Source]: [Exact] when its bytes follow from
// the allocation code, [Derived] when they are an estimate no measurement
// has checked, and [Measured] when they are a calibrated constant, with the
// device, driver and date in the component's note.
//
// [Llama] builds the components of a Llama serving start in
// examples/llama-infer: the engine's weights, scratchpad and, when one is
// allocated, single-stream KV cache, then the serving step's KV slots,
// activations, weight copies, workspace, sampler, prefix pool, captured
// graphs and trace buffers, for one device or one tensor-parallel rank.
//
//	cs, err := memplan.Llama(model, settings)
//	if err != nil {
//		return err
//	}
//	if err := memplan.New(dev, cs...).Check(); err != nil {
//		return err // the error lists every component
//	}
package memplan
