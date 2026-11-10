// Package runid identifies the inputs of one run with a single digest.
//
// An ID names the source (commit and tree), the model (weights and
// config), the run's settings and plan, the loaded device modules, and the
// target (arch, driver and host class). Digest hashes every field, so two
// runs share a digest only when every recorded input matches; Diff names
// the fields that differ. Empty fields mean unknown, not absent: Missing
// lists them, and a consumer that needs a field must refuse an ID that
// lacks it rather than compare digests.
//
// Host identifies the machine class, not its load. Load and other
// measurement state belong in the measurement record, not in identity.
//
// Usage:
//
//	weights, err := runid.Sum(f)
//	settings, err := runid.SumJSON(cfg)
//	id := runid.ID{Commit: commit, Weights: weights, Settings: settings, Arch: "sm_89", Host: runid.CurrentHost()}
//	fmt.Println(id.Digest(), runid.Diff(id, other))
package runid
