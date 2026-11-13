//go:build !linux || (!amd64 && !arm64)

package bpfload

func CreateTaskStorage() (*Object, error)                          { return nil, ErrUnsupported }
func (o *Object) InsertTaskStorage(pidfd int, cookie uint64) error { return ErrUnsupported }
func (o *Object) DeleteTaskStorage(pidfd int) error                { return ErrUnsupported }

func (o *Object) LookupTaskStorage(int) (uint64, error) { return 0, ErrUnsupported }
