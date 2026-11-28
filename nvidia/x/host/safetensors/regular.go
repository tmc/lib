package safetensors

import (
	"fmt"
	"os"
)

// OpenRegular opens a regular checkpoint file. It follows symlinks, as
// used in Hugging Face snapshots, and checks that the opened file is the
// same regular inode seen before opening. The caller must close the file.
func OpenRegular(path string) (*os.File, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", path)
	}
	return openRegular(path, info)
}

func openRegular(path string, expected os.FileInfo) (*os.File, error) {
	f, err := openCheckpointFile(path)
	if err != nil {
		return nil, err
	}
	opened, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	if !opened.Mode().IsRegular() || !os.SameFile(expected, opened) {
		f.Close()
		return nil, fmt.Errorf("%s changed before opening as a regular file", path)
	}
	return f, nil
}
