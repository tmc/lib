package main

import (
	"os"

	"golang.org/x/sys/unix"
)

// dropPageCache tells the kernel that the bytes [off, off+n) of f are no
// longer needed, so reading a checkpoint does not push other files out of the
// page cache.
func dropPageCache(f *os.File, off, n int64) error {
	return unix.Fadvise(int(f.Fd()), off, n, unix.FADV_DONTNEED)
}
