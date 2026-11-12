// Package filemap maps a whole file into memory read-only.
//
// [Open] maps the file with mmap(PROT_READ, MAP_SHARED) on Linux and Darwin,
// so the bytes are the page cache's and nothing is copied into the Go heap.
// On other systems it reads the file into memory instead; [File.Mapped]
// reports which happened. A mapping keeps file offsets modulo the page size,
// which is what lets a caller register it for device access, as
// [github.com/tmc/lib/nvidia/x/cudammap] does.
//
//	f, err := filemap.Open("model.safetensors")
//	if err != nil {
//		return err
//	}
//	defer f.Close()
//	data := f.Bytes() // valid until Close
//
// The package does not parse the file and does not touch the GPU.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package filemap
