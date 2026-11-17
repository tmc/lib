//go:build !windows

package tcpboot_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvlshm/tcpboot"
	"net"
)

// Example runs a two-rank bootstrap in one process: rank 0 hosts the hub and
// rank 1 dials it. In a real job each rank is a separate process given the
// same address.
func Example() {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Println("listen:", err)
		return
	}
	addr := ln.Addr().String()
	ln.Close()

	hub := make(chan error, 1)
	go func() {
		hub <- func() error {
			b, err := tcpboot.New(0, 2, addr)
			if err != nil {
				return err
			}
			defer b.Close()
			return b.Barrier()
		}()
	}()

	b, err := tcpboot.New(1, 2, addr)
	if err != nil {
		fmt.Println("rank 1:", err)
		return
	}
	defer b.Close()
	if err := b.Barrier(); err != nil {
		fmt.Println("barrier:", err)
		return
	}
	if err := <-hub; err != nil {
		fmt.Println("rank 0:", err)
		return
	}
	fmt.Println(b.Rank(), b.WorldSize())
	// Output: 1 2
}
