// SPDX-License-Identifier: Apache-2.0

//go:build !prefixmutant_hashonly

package kv

// prefixHashOnlyMutant is a planted mutant: a build with tag
// prefixmutant_hashonly (prefix_mutant_hashonly.go) sets it, and then
// MatchPrompt trusts a block whose hash is resident without comparing its
// tokens or its parent, as a cache keyed by hash alone does. That build
// also cuts block hashes to 8 bits, so the hashes of a real trace
// collide; a build with tag prefixhash_narrow cuts them the same way
// with every check in place, as the honest control. No flag, setting or
// non-test code reaches either.
var prefixHashOnlyMutant bool
