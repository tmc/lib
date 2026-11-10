package cudamem_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

func ExampleRegisterHost() {
	// A real caller passes a live device and a file mapping from
	// syscall.Mmap; without a device the registration is refused.
	_, err := cudamem.RegisterHost(nil, make([]byte, 4096), cudamem.HostRegisterDeviceMap)
	fmt.Println(err)
	// Output: cudamem: nil registration device
}
