package lower

import (
	"errors"
	"fmt"
)

// ErrTileIRUnsupported matches every [*UnsupportedError] under [errors.Is].
var ErrTileIRUnsupported = errors.New("tileirlower: unsupported kernel")

// An UnsupportedError reports a kernel, or a feature of one, that this
// package refuses to lower rather than lower incorrectly.
type UnsupportedError struct {
	Kernel string // kernel name
	Field  string // the field responsible, such as "RowTensor.DType"
	Reason string
}

func (e *UnsupportedError) Error() string {
	return fmt.Sprintf("tileirlower: kernel %s: %s unsupported: %s", e.Kernel, e.Field, e.Reason)
}

// Is reports whether target is [ErrTileIRUnsupported].
func (e *UnsupportedError) Is(target error) bool { return target == ErrTileIRUnsupported }

func unsupported(kernel, field, format string, args ...any) error {
	return &UnsupportedError{Kernel: kernel, Field: field, Reason: fmt.Sprintf(format, args...)}
}
