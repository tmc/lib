// Package cudaerr holds sentinel capability errors shared between nvidia/x/cuda
// and lower-level ISA packages that nvidia/x/cuda itself imports.
package cudaerr

import "errors"

// ErrUnsupported reports that an instrument examined the target and refused.
var ErrUnsupported = errors.New("target does not support the requested capability")

// ErrHardwarePending reports that no instrument has examined the target, so
// support is unknown.
var ErrHardwarePending = errors.New("capability not established for target")
