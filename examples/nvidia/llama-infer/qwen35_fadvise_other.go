//go:build !linux

package main

import "os"

// dropPageCache is a no-op where posix_fadvise is unavailable.
func dropPageCache(f *os.File, off, n int64) error { return nil }
