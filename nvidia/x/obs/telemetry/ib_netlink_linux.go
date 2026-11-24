//go:build linux

package telemetry

import (
	"encoding/binary"
	"strings"

	"golang.org/x/sys/unix"
)

func readRDMAHardwareCounters(device string, port int) (map[string]uint64, error) {
	idx, ok, err := nlResolveRDMADeviceIndex(device)
	if err != nil || !ok {
		return nil, err
	}

	fd, err := unix.Socket(unix.AF_NETLINK, unix.SOCK_RAW, netlinkRDMA)
	if err != nil {
		return nil, err
	}
	defer unix.Close(fd)

	tv := unix.Timeval{Sec: 2}
	_ = unix.SetsockoptTimeval(fd, unix.SOL_SOCKET, unix.SO_RCVTIMEO, &tv)
	_ = unix.SetsockoptTimeval(fd, unix.SOL_SOCKET, unix.SO_SNDTIMEO, &tv)

	var devBuf, portBuf [4]byte
	binary.LittleEndian.PutUint32(devBuf[:], idx)
	binary.LittleEndian.PutUint32(portBuf[:], uint32(port))

	var body []byte
	body = appendNLAttr(body, rdmaNLADevIndex, devBuf[:])
	body = appendNLAttr(body, rdmaNLAPortIndex, portBuf[:])

	msg := make([]byte, 16+len(body))
	binary.LittleEndian.PutUint32(msg[0:4], uint32(len(msg)))
	binary.LittleEndian.PutUint16(msg[4:6], rdmaNLMsgStatGet)
	binary.LittleEndian.PutUint16(msg[6:8], rdmaNLMFRequest|rdmaNLMFAck)
	binary.LittleEndian.PutUint32(msg[8:12], 1)
	binary.LittleEndian.PutUint32(msg[12:16], 0)
	copy(msg[16:], body)

	if err := unix.Sendto(fd, msg, 0, &unix.SockaddrNetlink{Family: unix.AF_NETLINK}); err != nil {
		return nil, err
	}

	counters := make(map[string]uint64)
	recvBuf := make([]byte, 65536)
	for {
		n, _, err := unix.Recvfrom(fd, recvBuf, 0)
		if err != nil || n == 0 {
			break
		}
		done := false
		off := 0
		for off+16 <= n {
			mlen := int(binary.LittleEndian.Uint32(recvBuf[off : off+4]))
			mtype := binary.LittleEndian.Uint16(recvBuf[off+4 : off+6])
			if mlen < 16 || off+mlen > n {
				done = true
				break
			}
			if mtype == rdmaNLMsgDone || mtype == rdmaNLMsgError {
				done = true
				break
			}
			parseNetlinkStatPayload(recvBuf[off+16:off+mlen], counters)
			off += nlAlign(mlen)
		}
		if done {
			break
		}
	}
	return counters, nil
}

func nlResolveRDMADeviceIndex(device string) (uint32, bool, error) {
	fd, err := unix.Socket(unix.AF_NETLINK, unix.SOCK_RAW, netlinkRDMA)
	if err != nil {
		return 0, false, err
	}
	defer unix.Close(fd)

	tv := unix.Timeval{Sec: 2}
	_ = unix.SetsockoptTimeval(fd, unix.SOL_SOCKET, unix.SO_RCVTIMEO, &tv)
	_ = unix.SetsockoptTimeval(fd, unix.SOL_SOCKET, unix.SO_SNDTIMEO, &tv)

	msg := make([]byte, 16)
	binary.LittleEndian.PutUint32(msg[0:4], 16)
	binary.LittleEndian.PutUint16(msg[4:6], rdmaNLMsgDevGet)
	binary.LittleEndian.PutUint16(msg[6:8], rdmaNLMFRequest|rdmaNLMFDump)
	binary.LittleEndian.PutUint32(msg[8:12], 1)
	binary.LittleEndian.PutUint32(msg[12:16], 0)

	if err := unix.Sendto(fd, msg, 0, &unix.SockaddrNetlink{Family: unix.AF_NETLINK}); err != nil {
		return 0, false, err
	}

	recvBuf := make([]byte, 65536)
	for {
		n, _, err := unix.Recvfrom(fd, recvBuf, 0)
		if err != nil || n == 0 {
			break
		}
		done := false
		off := 0
		for off+16 <= n {
			mlen := int(binary.LittleEndian.Uint32(recvBuf[off : off+4]))
			mtype := binary.LittleEndian.Uint16(recvBuf[off+4 : off+6])
			if mlen < 16 || off+mlen > n {
				done = true
				break
			}
			if mtype == rdmaNLMsgDone || mtype == rdmaNLMsgError {
				done = true
				break
			}
			attrs := parseNetlinkAttrs(recvBuf[off+16 : off+mlen])
			names := attrs[rdmaNLADevName]
			indices := attrs[rdmaNLADevIndex]
			if len(names) > 0 && len(indices) > 0 && len(indices[0]) >= 4 {
				name := strings.TrimRight(string(names[0]), "\x00")
				if name == device {
					return binary.LittleEndian.Uint32(indices[0][:4]), true, nil
				}
			}
			off += nlAlign(mlen)
		}
		if done {
			break
		}
	}
	return 0, false, nil
}
