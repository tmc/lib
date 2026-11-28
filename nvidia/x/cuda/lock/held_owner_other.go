//go:build !darwin && !linux

package lock

import "os"

func readHeldOwner(path string) ([]byte, error) {
	return os.ReadFile(path)
}
