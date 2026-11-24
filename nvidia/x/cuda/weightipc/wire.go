//go:build !windows

package weightipc

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"

	"golang.org/x/sys/unix"
)

const (
	maxRequestBytes  = 256
	maxManifestBytes = 64 << 20
	maxAncillaryFDs  = 16
)

func sendFetchRequest(conn *net.UnixConn) error {
	_, err := io.WriteString(conn, FetchStateOp+"\n")
	return err
}

func readFetchRequest(conn *net.UnixConn) error {
	br := bufio.NewReaderSize(io.LimitReader(conn, maxRequestBytes), maxRequestBytes)
	line, err := br.ReadString('\n')
	if err != nil {
		return fmt.Errorf("weightipc: read request: %w", err)
	}
	op := strings.TrimSpace(line)
	if op != FetchStateOp {
		return fmt.Errorf("weightipc: unsupported request %q", op)
	}
	return nil
}

// sendStateResponse sends a 4-byte little-endian length prefix with optional
// SCM_RIGHTS file descriptors, followed by the raw JSON payload.
func sendStateResponse(conn *net.UnixConn, payload []byte, fds []int) error {
	if len(payload) == 0 || len(payload) > maxManifestBytes {
		return fmt.Errorf("weightipc: invalid manifest payload size %d", len(payload))
	}
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(payload)))
	var oob []byte
	if len(fds) > 0 {
		oob = unix.UnixRights(fds...)
	}
	n, oobn, err := conn.WriteMsgUnix(hdr[:], oob, nil)
	if err != nil {
		return err
	}
	if n != len(hdr) || oobn != len(oob) {
		return io.ErrShortWrite
	}
	_, err = conn.Write(payload)
	return err
}

// recvStateResponse receives a length-prefixed JSON payload and any attached
// SCM_RIGHTS file descriptors. On error, all received file descriptors are closed.
func recvStateResponse(conn *net.UnixConn) ([]byte, []int, error) {
	var hdr [4]byte
	oob := make([]byte, unix.CmsgSpace(4*maxAncillaryFDs))
	n, oobn, _, _, err := conn.ReadMsgUnix(hdr[:], oob)
	if err != nil {
		return nil, nil, err
	}
	var fds []int
	closeFDs := func() {
		for _, fd := range fds {
			_ = unix.Close(fd)
		}
	}
	if oobn > 0 {
		cmsgs, err := unix.ParseSocketControlMessage(oob[:oobn])
		if err != nil {
			return nil, nil, fmt.Errorf("weightipc: parse SCM_RIGHTS: %w", err)
		}
		for _, m := range cmsgs {
			got, err := unix.ParseUnixRights(&m)
			if err != nil {
				closeFDs()
				return nil, nil, fmt.Errorf("weightipc: parse unix rights: %w", err)
			}
			fds = append(fds, got...)
		}
	}
	if n != len(hdr) {
		closeFDs()
		return nil, nil, fmt.Errorf("weightipc: short header read %d", n)
	}
	size := binary.LittleEndian.Uint32(hdr[:])
	if size == 0 || size > maxManifestBytes {
		closeFDs()
		return nil, nil, fmt.Errorf("weightipc: invalid manifest frame size %d", size)
	}
	payload := make([]byte, size)
	if _, err := io.ReadFull(conn, payload); err != nil {
		closeFDs()
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, nil, fmt.Errorf("weightipc: truncated manifest payload: %w", err)
		}
		return nil, nil, err
	}
	return payload, fds, nil
}
