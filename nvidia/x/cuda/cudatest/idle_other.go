//go:build !darwin && !linux

package cudatest

func pidExistsInNamespace(uint32) bool {
	return true
}
