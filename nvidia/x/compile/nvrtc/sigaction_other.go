//go:build !linux || (!amd64 && !arm64)

package nvrtc

func repairSignalActions() {}
