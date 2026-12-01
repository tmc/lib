//go:build !linux

package cudadoctorcmd

// fsType returns "": only Linux is examined.
func fsType(path string) string { return "" }
