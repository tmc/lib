// Package handoff implements graceful binary upgrades for CUDA processes,
// combining listener file-descriptor inheritance with CUDA Virtual Memory
// Management (VMM) POSIX file-descriptor slab handoff.
//
// An [Upgrader] coordinates a parent process and its replacement child over an
// anonymous AF_UNIX control socketpair inherited across exec (or an optional
// 0600-permissioned Unix domain socket). On [Upgrader.Upgrade], the parent
// transfers a JSON [Manifest] together with duplicated listener FDs and VMM
// POSIX_FD handles via SCM_RIGHTS.
//
// The child adopts every listener and slab before signaling [Upgrader.Ready].
// Adoption is fail-closed: a virtual-address collision under [RequireSameVA],
// a device UUID or granularity mismatch, an FD count mismatch, or a corrupt
// manifest causes the child to unmap and release all partial state, report the
// error to the parent, and exit non-zero while the parent continues serving
// without interruption.
//
// Basic usage:
//
//	u, err := handoff.New(handoff.Options{})
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer u.Close()
//
//	ln, err := u.Listen("tcp", "127.0.0.1:8080")
//	if err != nil {
//		log.Fatal(err)
//	}
//	if err := u.Ready(); err != nil {
//		log.Fatal(err)
//	}
//	// Serve on ln until <-u.Exit().
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package handoff
