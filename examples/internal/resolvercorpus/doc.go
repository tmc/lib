// Package resolvercorpus checks config.json readers, such as modelir's
// resolver and the hand-written readers it is meant to replace, against
// a corpus of pinned Hugging Face configs and the facts derived for each
// by hand from the model's source.
//
// An [Entry] is one pinned config.json, identified by repository,
// revision and sha256, with a value for every fact in [Facts], each
// citing the source line it was derived from. A fact the model does not
// have, such as the routed experts of a dense model, is null. Every key
// of the config is accounted for, either by the facts derived from it or
// as inert with a reason, so a config key that changes the computation
// cannot go unnoticed. [Load] refuses an entry that breaks any of this.
//
// A [Reader] reads facts from a config. [Entry.Compare] reports each fact
// as [Equal], [Differs] or [Missing], and [Changes] lists the rows whose
// state, or differing value, is not the one a pinned states file records,
// so a table test fails when a reader gains, loses or changes a fact.
// [Modelir] reads facts through modelir's resolver.
//
// Usage:
//
//	entries, err := resolvercorpus.Load("testdata")
//	for _, e := range entries {
//		rows, err := e.Compare(resolvercorpus.Modelir)
//		...
//	}
//	changes, err := resolvercorpus.Changes(pinned, rows)
package resolvercorpus
