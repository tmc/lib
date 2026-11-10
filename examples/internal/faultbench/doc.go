// Package faultbench scores attribution tools against faults they cannot
// see.
//
// A seeded planter chooses which fault each serving run carries, its size
// and the run order, and seals the answer in a key that the analysis never
// receives. The runs' artifacts (traces, step records, servebench output)
// are analysed by the tools under test, cudaprof advise and the lane 58 ITL
// tail classifier (itltail), and each tool's output is reduced to a ranked list of
// causes in its own vocabulary. A frozen cause map, whose digest is sealed
// with the key, translates those causes to fault classes.
//
// Score grades the top-ranked cause of every run against the key, and the
// tool's predicted ITL p99 change against the change measured on held-out
// runs that were never analysed. Before scoring, CheckRuns searches every
// analysed artifact for the labels, the hook names and the seed; a run
// that contains one is void.
//
// A typical use:
//
//	key, err := faultbench.Plant(seed, faultbench.DefaultSpec(), faultbench.DefaultCauseMap())
//	err = key.Seal(dir)
//	// ... the runs fill dir/blinded and dir/heldout; the tools write dir/analysis ...
//	leaks, err := faultbench.CheckRuns(key, filepath.Join(dir, "blinded"))
//	sc, err := faultbench.Score(key, cmap, attrs, measured, faultbench.Voided(leaks))
package faultbench
