//go:build !linux || (!amd64 && !arm64)

package nvrtcx

func repairSignalActions() {}
