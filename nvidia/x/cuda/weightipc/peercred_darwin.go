//go:build darwin

package weightipc

import (
	"fmt"
	"net"

	"golang.org/x/sys/unix"
)

func peerUID(conn *net.UnixConn) (uint32, error) {
	rc, err := conn.SyscallConn()
	if err != nil {
		return 0, fmt.Errorf("weightipc: syscall conn: %w", err)
	}
	var uid uint32
	var sockErr error
	if err := rc.Control(func(fd uintptr) {
		cred, err := unix.GetsockoptXucred(int(fd), unix.SOL_LOCAL, unix.LOCAL_PEERCRED)
		if err != nil {
			sockErr = err
			return
		}
		uid = cred.Uid
	}); err != nil {
		return 0, fmt.Errorf("weightipc: peercred control: %w", err)
	}
	if sockErr != nil {
		return 0, fmt.Errorf("weightipc: LOCAL_PEERCRED: %w", sockErr)
	}
	return uid, nil
}
