//go:build !linux

package cudabulkload

// cuFile is a Linux library, so a Memory is not a FileDevice here and the
// CuFile backend reports errors.ErrUnsupported.
type cuFileState struct{}

func (*cuFileState) close() error { return nil }
