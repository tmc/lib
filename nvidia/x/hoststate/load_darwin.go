package hoststate

import (
	"encoding/binary"
	"fmt"

	"golang.org/x/sys/unix"
)

// readLoad reads vm.loadavg, a struct loadavg { fixpt_t ldavg[3]; long
// fscale; }.
func readLoad(s *State) error {
	b, err := unix.SysctlRaw("vm.loadavg")
	if err != nil {
		return err
	}
	if len(b) < 24 {
		return fmt.Errorf("vm.loadavg is %d bytes", len(b))
	}
	scale := float64(binary.NativeEndian.Uint64(b[16:24]))
	if scale <= 0 {
		return fmt.Errorf("vm.loadavg fscale %v", scale)
	}
	s.Load1 = float64(binary.NativeEndian.Uint32(b[0:4])) / scale
	s.Load5 = float64(binary.NativeEndian.Uint32(b[4:8])) / scale
	s.Load15 = float64(binary.NativeEndian.Uint32(b[8:12])) / scale
	return nil
}

func cpuModel() string {
	m, _ := unix.Sysctl("machdep.cpu.brand_string")
	return m
}
