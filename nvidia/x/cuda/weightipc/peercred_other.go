//go:build !linux && !darwin

package weightipc

import "net"

func peerUID(*net.UnixConn) (uint32, error) {
	return 0, ErrUnsupported
}
