package afmoe

import (
	"math"
	"reflect"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func roundBF16(host []float32) []uint16 {
	b := make([]uint16, len(host))
	for i, f := range host {
		b[i] = safetensors.Float32ToBFloat16(f)
	}
	return b
}

func fakeDeviceSliceLen[T any](p driver.DevicePtr, n int) (cuda.Slice[T], bool) {
	s, ok := fakeDeviceSlice[T](p)
	if !ok {
		return s, false
	}
	for _, field := range []string{"len", "cap"} {
		f := reflect.ValueOf(&s).Elem().FieldByName(field)
		if !f.IsValid() || f.Kind() != reflect.Int {
			return s, false
		}
		reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem().SetInt(int64(n))
	}
	return s, s.Ptr() == p && s.Len() == n
}

func maxAbsDiff(got, want []float32) (d, scale float64) {
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(g) {
			return math.Inf(1), 1
		}
		d = max(d, math.Abs(g-w))
		scale = max(scale, math.Abs(w))
	}
	return d, scale
}

// fakeDeviceSlice returns a cuda.Slice[T] with device pointer p and
// nothing allocated behind it, for fakes that never hand it to cudamem.
// cudamem makes a nonzero Slice only by allocating on a device, so this
// sets the unexported pointer field; it reports false if there is no such
// field or Ptr does not then return p.
func fakeDeviceSlice[T any](p driver.DevicePtr) (cuda.Slice[T], bool) {
	var s cuda.Slice[T]
	f := reflect.ValueOf(&s).Elem().FieldByName("ptr")
	if !f.IsValid() || f.Type() != reflect.TypeFor[driver.DevicePtr]() {
		return s, false
	}
	reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem().SetUint(uint64(p))
	return s, s.Ptr() == p
}
