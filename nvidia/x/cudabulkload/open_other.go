//go:build !linux

package cudabulkload

import (
	"errors"
	"os"
)

// openDirect reports that there is no O_DIRECT here; the Direct backend
// then reads through the page cache and its result says so.
func openDirect(name string) (*os.File, error) {
	return nil, errors.ErrUnsupported
}
