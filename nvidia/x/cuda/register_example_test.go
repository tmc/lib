package cuda_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func ExampleRegisterHost() {
	// A real caller passes a live device and a file mapping from
	// syscall.Mmap; without a device the registration is refused.
	_, err := cuda.RegisterHost(nil, make([]byte, 4096), cuda.HostRegisterDeviceMap)
	fmt.Println(err)
	// Output: cudamem: nil registration device
}
