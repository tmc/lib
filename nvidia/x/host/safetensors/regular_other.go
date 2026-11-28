//go:build !unix

package safetensors

import "os"

func openCheckpointFile(path string) (*os.File, error) { return os.Open(path) }
