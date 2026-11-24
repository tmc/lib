package handoff

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"time"

	"golang.org/x/sys/unix"
)

const (
	maxManifestBytes = 16 << 20 // 16 MiB
	maxStatusBytes   = 64 << 10 // 64 KiB
	maxFDsPerMsg     = 16
	maxTotalFDs      = 4096
)

type handoffStatus struct {
	OK    bool   `json:"ok"`
	Error string `json:"error,omitempty"`
}

// dupCloexec duplicates fd with FD_CLOEXEC set atomically.
func dupCloexec(fd int) (int, error) {
	if fd < 0 {
		return -1, fmt.Errorf("handoff: invalid fd %d", fd)
	}
	dup, err := unix.FcntlInt(uintptr(fd), unix.F_DUPFD_CLOEXEC, 0)
	if err != nil {
		return -1, fmt.Errorf("handoff: dup fd %d: %w", fd, err)
	}
	return dup, nil
}

// socketPair creates an anonymous AF_UNIX SOCK_STREAM socketpair with
// FD_CLOEXEC set on both ends.
func socketPair() (parentFD, childFD int, err error) {
	fds, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM, 0)
	if err != nil {
		return -1, -1, fmt.Errorf("handoff: socketpair: %w", err)
	}
	unix.CloseOnExec(fds[0])
	unix.CloseOnExec(fds[1])
	return fds[0], fds[1], nil
}

// listenUnixSecure binds an AF_UNIX stream listener at path with 0600 permissions.
func listenUnixSecure(path string) (*net.UnixListener, error) {
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("handoff: remove existing socket %s: %w", path, err)
	}
	ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: path, Net: "unix"})
	if err != nil {
		return nil, fmt.Errorf("handoff: listen unix %s: %w", path, err)
	}
	if err := os.Chmod(path, 0o600); err != nil {
		ln.Close()
		os.Remove(path)
		return nil, fmt.Errorf("handoff: chmod 0600 %s: %w", path, err)
	}
	return ln, nil
}

// unixConnFromFD wraps an AF_UNIX socket FD as a *net.UnixConn and closes fd
// (net.FileConn duplicates the descriptor).
func unixConnFromFD(fd int) (*net.UnixConn, error) {
	f := os.NewFile(uintptr(fd), "cuda-handoff-ctrl")
	if f == nil {
		return nil, fmt.Errorf("handoff: invalid control fd %d", fd)
	}
	conn, err := net.FileConn(f)
	closeErr := f.Close()
	if err != nil {
		return nil, fmt.Errorf("handoff: wrap control fd %d: %w", fd, err)
	}
	if closeErr != nil {
		conn.Close()
		return nil, fmt.Errorf("handoff: close original control fd %d: %w", fd, closeErr)
	}
	uc, ok := conn.(*net.UnixConn)
	if !ok {
		conn.Close()
		return nil, fmt.Errorf("handoff: control fd %d is %T, want *net.UnixConn", fd, conn)
	}
	return uc, nil
}

// sendManifestAndFDs writes the framed JSON manifest followed by SCM_RIGHTS
// batches and an end-of-FDs sentinel byte.
func sendManifestAndFDs(uc *net.UnixConn, m Manifest, fds []int) error {
	payload, err := json.Marshal(m)
	if err != nil {
		return fmt.Errorf("handoff: marshal manifest: %w", err)
	}
	if len(payload) > maxManifestBytes {
		return fmt.Errorf("handoff: manifest too large (%d bytes)", len(payload))
	}
	if len(fds) > maxTotalFDs {
		return fmt.Errorf("handoff: too many fds (%d)", len(fds))
	}

	var hdr [8]byte
	binary.BigEndian.PutUint32(hdr[0:4], uint32(len(payload)))
	binary.BigEndian.PutUint32(hdr[4:8], uint32(len(fds)))
	if err := writeFull(uc, hdr[:]); err != nil {
		return fmt.Errorf("handoff: write manifest header: %w", err)
	}
	if err := writeFull(uc, payload); err != nil {
		return fmt.Errorf("handoff: write manifest payload: %w", err)
	}

	for i := 0; i < len(fds); i += maxFDsPerMsg {
		end := i + maxFDsPerMsg
		if end > len(fds) {
			end = len(fds)
		}
		batch := fds[i:end]
		rights := unix.UnixRights(batch...)
		tag := [1]byte{byte(len(batch))}
		n, oobn, err := uc.WriteMsgUnix(tag[:], rights, nil)
		if err != nil {
			return fmt.Errorf("handoff: send fd batch [%d:%d]: %w", i, end, err)
		}
		if n != 1 || oobn != len(rights) {
			return fmt.Errorf("handoff: short sendmsg (%d/%d bytes, %d/%d oob)", n, 1, oobn, len(rights))
		}
	}

	// End-of-FD-stream sentinel so receiver can detect FD count mismatches
	// without blocking.
	if err := writeFull(uc, []byte{0}); err != nil {
		return fmt.Errorf("handoff: write fd sentinel: %w", err)
	}
	return nil
}

// recvManifestAndFDs reads the framed JSON manifest and all attached SCM_RIGHTS
// file descriptors. On error, any received FDs are closed before returning.
func recvManifestAndFDs(uc *net.UnixConn) (Manifest, []int, error) {
	var hdr [8]byte
	if _, err := io.ReadFull(uc, hdr[:]); err != nil {
		return Manifest{}, nil, fmt.Errorf("handoff: read manifest header: %w", err)
	}
	payloadLen := binary.BigEndian.Uint32(hdr[0:4])
	declaredFDs := binary.BigEndian.Uint32(hdr[4:8])
	if payloadLen == 0 || payloadLen > maxManifestBytes {
		return Manifest{}, nil, fmt.Errorf("%w: invalid manifest length %d", ErrInvalidManifest, payloadLen)
	}
	if declaredFDs > maxTotalFDs {
		return Manifest{}, nil, fmt.Errorf("%w: declared fd count %d exceeds limit %d", ErrFDCountMismatch, declaredFDs, maxTotalFDs)
	}

	payload := make([]byte, payloadLen)
	if _, err := io.ReadFull(uc, payload); err != nil {
		return Manifest{}, nil, fmt.Errorf("handoff: read manifest payload: %w", err)
	}

	var gotFDs []int
	closeGot := func() {
		for _, fd := range gotFDs {
			unix.Close(fd)
		}
	}

	var tag [1]byte
	oob := make([]byte, unix.CmsgSpace(64*4))
	for {
		n, oobn, flags, _, err := uc.ReadMsgUnix(tag[:], oob)
		if err != nil {
			closeGot()
			return Manifest{}, nil, fmt.Errorf("handoff: read fd batch: %w", err)
		}
		if flags&unix.MSG_CTRUNC != 0 {
			closeGot()
			return Manifest{}, nil, fmt.Errorf("handoff: control message truncated")
		}
		if oobn > 0 {
			msgs, err := unix.ParseSocketControlMessage(oob[:oobn])
			if err != nil {
				closeGot()
				return Manifest{}, nil, fmt.Errorf("handoff: parse control message: %w", err)
			}
			for _, msg := range msgs {
				parsed, err := unix.ParseUnixRights(&msg)
				if err != nil {
					closeGot()
					return Manifest{}, nil, fmt.Errorf("handoff: parse unix rights: %w", err)
				}
				for _, fd := range parsed {
					unix.CloseOnExec(fd)
					gotFDs = append(gotFDs, fd)
				}
			}
		}
		if n == 0 {
			closeGot()
			return Manifest{}, nil, fmt.Errorf("handoff: unexpected EOF reading fd stream")
		}
		if tag[0] == 0 {
			break
		}
		if len(gotFDs) > maxTotalFDs {
			closeGot()
			return Manifest{}, nil, fmt.Errorf("%w: received fd count exceeds limit %d", ErrFDCountMismatch, maxTotalFDs)
		}
	}

	var m Manifest
	if err := json.Unmarshal(payload, &m); err != nil {
		closeGot()
		return Manifest{}, nil, fmt.Errorf("%w: %v", ErrInvalidManifest, err)
	}
	if m.Version != ManifestVersion {
		closeGot()
		return Manifest{}, nil, fmt.Errorf("%w: unsupported version %d", ErrInvalidManifest, m.Version)
	}
	wantFDs := len(m.Listeners) + len(m.Slabs)
	if len(gotFDs) != int(declaredFDs) || len(gotFDs) != wantFDs {
		closeGot()
		return Manifest{}, nil, fmt.Errorf("%w: got %d fds, header declared %d, manifest expects %d",
			ErrFDCountMismatch, len(gotFDs), declaredFDs, wantFDs)
	}
	return m, gotFDs, nil
}

func sendStatus(uc *net.UnixConn, st handoffStatus) error {
	data, err := json.Marshal(st)
	if err != nil {
		return fmt.Errorf("handoff: marshal status: %w", err)
	}
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], uint32(len(data)))
	if err := writeFull(uc, hdr[:]); err != nil {
		return fmt.Errorf("handoff: write status header: %w", err)
	}
	if err := writeFull(uc, data); err != nil {
		return fmt.Errorf("handoff: write status payload: %w", err)
	}
	return nil
}

func recvStatus(uc *net.UnixConn, deadline time.Time) (handoffStatus, error) {
	if !deadline.IsZero() {
		if err := uc.SetReadDeadline(deadline); err != nil {
			return handoffStatus{}, fmt.Errorf("handoff: set read deadline: %w", err)
		}
	}
	var hdr [4]byte
	if _, err := io.ReadFull(uc, hdr[:]); err != nil {
		return handoffStatus{}, err
	}
	n := binary.BigEndian.Uint32(hdr[:])
	if n == 0 || n > maxStatusBytes {
		return handoffStatus{}, fmt.Errorf("handoff: invalid status length %d", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(uc, buf); err != nil {
		return handoffStatus{}, err
	}
	var st handoffStatus
	if err := json.Unmarshal(buf, &st); err != nil {
		return handoffStatus{}, fmt.Errorf("handoff: decode status: %w", err)
	}
	return st, nil
}

func writeFull(w io.Writer, b []byte) error {
	for len(b) > 0 {
		n, err := w.Write(b)
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrShortWrite
		}
		b = b[n:]
	}
	return nil
}
