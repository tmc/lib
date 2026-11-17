//go:build !linux

package bpf

import (
	"os"
)

func sameMappedFile(os.FileInfo, uint64, string) bool {
	return false
}
