// Package txtar implements a pure-stdlib reader, formatter, manifest builder,
// and versioned in-memory virtual workspace ([VFS]) for txtar archives.
//
// The archive format matches golang.org/x/tools/txtar: an optional header
// comment followed by one or more files delimited by "-- name --\n" markers,
// with trailing-newline normalization on non-empty comments and file bodies.
//
// # Archives and Manifests
//
// Use [Parse] and [Format] to decode and encode archives, [Archive.Sort] for
// deterministic entry ordering, [Archive.Digest] for a canonical SHA-256 hex
// digest, and [Archive.BuildManifest] for a JSON manifest listing per-file
// SHA-256 digests and byte lengths:
//
//	a := txtar.Parse(raw)
//	a.Sort()
//	manifestJSON, err := a.BuildManifest()
//
// # Versioned Virtual Workspace
//
// [VFS] provides an in-memory, revisioned workspace seeded from an [*Archive]
// (revision 0) with per-path access policies ([ModeWritable], [ModeReadOnly],
// [ModeDerived]) and syntax gates ([GateStrict], [GateWarn], [GateOff]).
//
// Every accepted edit via [VFS.EditLines] or [VFS.ApplyBytes] checks the
// caller's compare-and-swap expected revision, runs any configured syntax
// checker and policy guard hooks, and appends an immutable revision N+1.
// Server-side derived artifacts (such as compiled PTX, SASS, or diagnostic
// reports) are updated via [VFS.SetDerived] without relaxing [ModeReadOnly]
// files or invalidating compare-and-swap revisions. Use [VFS.Diff],
// [VFS.Revert], and [VFS.Snapshot] to inspect history, roll back state, and
// export a complete deterministic archive with manifest.json.
//
// All [VFS] methods are safe for concurrent use by multiple goroutines.
// The zero value of [VFS] is not usable; construct one with [NewVFS].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package txtar
