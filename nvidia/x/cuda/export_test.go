package cuda

import "github.com/tmc/lib/nvidia/driver"

// SliceWithSourceForTest exposes Slice.withSource to external package cuda_test.
func SliceWithSourceForTest[T any](dst, src Slice[T], fn func(dst, src driver.DevicePtr) error) error {
	return dst.withSource(src, fn)
}
