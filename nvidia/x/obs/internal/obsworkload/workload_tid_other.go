//go:build !linux

package obsworkload

func currentTID() uint64 {
	return 0
}
