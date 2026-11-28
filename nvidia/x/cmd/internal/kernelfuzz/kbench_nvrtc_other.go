//go:build !unix

package kernelfuzz

import "os"

func openNVRTCFile(path string) (*os.File, error) { return os.Open(path) }
