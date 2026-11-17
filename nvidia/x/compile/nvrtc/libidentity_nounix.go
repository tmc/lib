//go:build !linux && !darwin

package nvrtc

import "os"

func fileSerial(fi os.FileInfo) string { return "" }
