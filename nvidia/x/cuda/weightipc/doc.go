// Package weightipc shares resident GPU model weights across processes using
// CUDA Virtual Memory Management (VMM) POSIX file descriptors over AF_UNIX
// sockets (SCM_RIGHTS) or legacy cudaIpcMemHandle handles.
//
// A [Server] loads a safetensors checkpoint once into a single 256-byte-aligned
// GPU slab per device, computes SHA-256 digests, and serves the language-neutral
// fetch_state_json protocol over a 0600 AF_UNIX socket. A [Client] attaches to
// a socket or manifest file, deduplicates handle opens per (device, handle) with
// reference counting, enforces PROT_READ mappings by default, and exposes
// byte-offset tensor views.
//
// Basic usage:
//
//	c, err := weightipc.Open()
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer c.Close()
//
//	att, err := c.Attach("/tmp/weightd-gpu0.sock")
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer att.Close()
//
//	t, err := c.Tensor("model.embed_tokens.weight")
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package weightipc
