//go:build !linux

package cuptix

func currentThreadID() uint64 {
	return 1
}
