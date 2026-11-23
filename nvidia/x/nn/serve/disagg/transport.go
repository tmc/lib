package disagg

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"time"
)

const (
	defaultMaxInFlight     = 16
	defaultTransferTimeout = 10 * time.Second
	maxAckMessageBytes     = 1024
)

// KVTransport transfers framed [KVBundle] payloads directly between a
// [PrefillWorker] and a [DecodeWorker].
type KVTransport interface {
	Send(ctx context.Context, addr string, bundle KVBundle) error
	Serve(ctx context.Context, onBundle func(context.Context, KVBundle) error) error
	Addr() string
	Close() error
}

// LoopbackTransportConfig configures a [LoopbackTransport].
type LoopbackTransportConfig struct {
	// Network is "tcp" (default) or "unix".
	Network string
	// Addr is the listen address ("127.0.0.1:0" by default for tcp, or a
	// socket path for unix). Ignored when DialOnly is true.
	Addr string
	// DialOnly skips binding a listener for send-only callers such as a
	// PrefillWorker.
	DialOnly bool
	// MaxInFlight bounds concurrent inbound or outbound transfers. Zero
	// uses 16.
	MaxInFlight int
	// MaxFrameBytes bounds the KV payload size accepted or sent per frame.
	// Zero uses [DefaultMaxKVBytes].
	MaxFrameBytes int64
	// TransferTimeout bounds each single transfer when ctx has no earlier
	// deadline. Zero uses 10s.
	TransferTimeout time.Duration
}

// LoopbackTransport implements [KVTransport] over single-host loopback TCP
// (127.0.0.1 / ::1) or Unix-domain sockets with binary framing, per-transfer
// deadlines, bounded concurrency, and receiver acknowledgements.
type LoopbackTransport struct {
	network         string
	listenPath      string
	maxFrameBytes   int64
	transferTimeout time.Duration

	ln      net.Listener
	sendSem chan struct{}
	recvSem chan struct{}

	closeOnce sync.Once
	closed    chan struct{}
	wg        sync.WaitGroup
}

// NewLoopbackTransport constructs a [LoopbackTransport]. Unless cfg.DialOnly is
// set, it binds the listener immediately so [LoopbackTransport.Addr] is valid
// before [LoopbackTransport.Serve] starts.
func NewLoopbackTransport(cfg LoopbackTransportConfig) (*LoopbackTransport, error) {
	network := cfg.Network
	if network == "" {
		network = "tcp"
	}
	if network != "tcp" && network != "unix" {
		return nil, fmt.Errorf("disagg: unsupported loopback transport network %q", network)
	}
	maxInFlight := cfg.MaxInFlight
	if maxInFlight == 0 {
		maxInFlight = defaultMaxInFlight
	}
	if maxInFlight < 0 {
		return nil, fmt.Errorf("disagg: MaxInFlight %d must be >= 0", maxInFlight)
	}
	maxFrame := cfg.MaxFrameBytes
	if maxFrame == 0 {
		maxFrame = DefaultMaxKVBytes
	}
	if maxFrame < 0 {
		return nil, fmt.Errorf("disagg: MaxFrameBytes %d must be >= 0", maxFrame)
	}
	timeout := cfg.TransferTimeout
	if timeout == 0 {
		timeout = defaultTransferTimeout
	}
	if timeout < 0 {
		return nil, fmt.Errorf("disagg: TransferTimeout %v must be >= 0", timeout)
	}

	t := &LoopbackTransport{
		network:         network,
		maxFrameBytes:   maxFrame,
		transferTimeout: timeout,
		sendSem:         make(chan struct{}, maxInFlight),
		recvSem:         make(chan struct{}, maxInFlight),
		closed:          make(chan struct{}),
	}

	if !cfg.DialOnly {
		addr := cfg.Addr
		if network == "tcp" {
			if addr == "" {
				addr = "127.0.0.1:0"
			}
			if err := checkLoopbackTCPAddr(addr); err != nil {
				return nil, err
			}
		} else if addr == "" {
			return nil, errors.New("disagg: unix loopback transport requires socket path")
		}
		ln, err := net.Listen(network, addr)
		if err != nil {
			return nil, fmt.Errorf("disagg: listen %s %s: %w", network, addr, err)
		}
		t.ln = ln
		if network == "unix" {
			t.listenPath = addr
		}
	}
	return t, nil
}

// Addr returns the bound listener address, or "" for a dial-only transport.
func (t *LoopbackTransport) Addr() string {
	if t.ln == nil {
		return ""
	}
	return t.ln.Addr().String()
}

// Close stops accepting new connections, closes the listener, and removes any
// Unix socket path created by this transport.
func (t *LoopbackTransport) Close() error {
	var closeErr error
	t.closeOnce.Do(func() {
		close(t.closed)
		if t.ln != nil {
			closeErr = t.ln.Close()
		}
		if t.listenPath != "" {
			_ = os.Remove(t.listenPath)
		}
	})
	return closeErr
}

// Send dials addr over the loopback transport, writes a framed [KVBundle], and
// waits for the receiver's verification acknowledgement.
func (t *LoopbackTransport) Send(ctx context.Context, addr string, bundle KVBundle) error {
	if t.network == "tcp" {
		if err := checkLoopbackTCPAddr(addr); err != nil {
			return err
		}
	} else if addr == "" {
		return errors.New("disagg: empty unix socket address")
	}

	select {
	case <-t.closed:
		return errors.New("disagg: transport closed")
	case <-ctx.Done():
		return ctx.Err()
	case t.sendSem <- struct{}{}:
		defer func() { <-t.sendSem }()
	}

	sendCtx, cancel := withBoundedTimeout(ctx, t.transferTimeout)
	defer cancel()

	var d net.Dialer
	conn, err := d.DialContext(sendCtx, t.network, addr)
	if err != nil {
		return fmt.Errorf("disagg: dial kv peer %s: %w", addr, err)
	}
	defer conn.Close()

	stop := context.AfterFunc(sendCtx, func() {
		_ = conn.SetDeadline(time.Now())
	})
	defer stop()

	if dl, ok := sendCtx.Deadline(); ok {
		_ = conn.SetDeadline(dl)
	}

	bw := bufio.NewWriterSize(conn, 64<<10)
	if err := WriteKVFrame(bw, bundle, t.maxFrameBytes); err != nil {
		return err
	}
	if err := bw.Flush(); err != nil {
		if sendCtx.Err() != nil {
			return sendCtx.Err()
		}
		return fmt.Errorf("disagg: flush kv frame: %w", err)
	}
	if err := readTransportAck(conn); err != nil {
		if sendCtx.Err() != nil && !isProtocolAckError(err) {
			return sendCtx.Err()
		}
		return err
	}
	return nil
}

// Serve accepts incoming KV transfers until ctx is canceled or [Close] is
// called, invoking onBundle only after framing, geometry, and CRC32C checks
// succeed.
func (t *LoopbackTransport) Serve(ctx context.Context, onBundle func(context.Context, KVBundle) error) error {
	if t.ln == nil {
		return errors.New("disagg: cannot serve on dial-only transport")
	}
	if onBundle == nil {
		return errors.New("disagg: nil bundle handler")
	}

	stop := context.AfterFunc(ctx, func() {
		_ = t.Close()
	})
	defer stop()
	defer t.wg.Wait()

	for {
		conn, err := t.ln.Accept()
		if err != nil {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-t.closed:
				return nil
			default:
				if errors.Is(err, net.ErrClosed) {
					return nil
				}
				return fmt.Errorf("disagg: accept kv conn: %w", err)
			}
		}

		select {
		case <-ctx.Done():
			_ = conn.Close()
			return ctx.Err()
		case <-t.closed:
			_ = conn.Close()
			return nil
		case t.recvSem <- struct{}{}:
		}

		t.wg.Add(1)
		go func(c net.Conn) {
			defer t.wg.Done()
			defer func() { <-t.recvSem }()
			defer c.Close()
			t.handleConn(ctx, c, onBundle)
		}(conn)
	}
}

func (t *LoopbackTransport) handleConn(ctx context.Context, conn net.Conn, onBundle func(context.Context, KVBundle) error) {
	reqCtx, cancel := withBoundedTimeout(ctx, t.transferTimeout)
	defer cancel()

	stop := context.AfterFunc(reqCtx, func() {
		_ = conn.SetDeadline(time.Now())
	})
	defer stop()

	if dl, ok := reqCtx.Deadline(); ok {
		_ = conn.SetDeadline(dl)
	}

	br := bufio.NewReaderSize(conn, 64<<10)
	bundle, err := ReadKVFrame(br, t.maxFrameBytes)
	if err == nil {
		err = onBundle(reqCtx, bundle)
	}
	_ = writeTransportAck(conn, err)
}

const (
	ackOK            byte = 0
	ackCorrupt       byte = 1
	ackTooLarge      byte = 2
	ackGeometry      byte = 3
	ackInvalidFrame  byte = 4
	ackBadVersion    byte = 5
	ackCapacity      byte = 6
	ackNoReservation byte = 7
	ackDraining      byte = 8
	ackOther         byte = 255
)

func classifyAckError(err error) byte {
	switch {
	case err == nil:
		return ackOK
	case errors.Is(err, ErrCorruptKV):
		return ackCorrupt
	case errors.Is(err, ErrFrameTooLarge):
		return ackTooLarge
	case errors.Is(err, ErrGeometryMismatch), errors.Is(err, ErrInvalidGeometry):
		return ackGeometry
	case errors.Is(err, ErrUnsupportedVersion):
		return ackBadVersion
	case errors.Is(err, ErrInvalidFrame):
		return ackInvalidFrame
	case errors.Is(err, ErrDecodeCapacity):
		return ackCapacity
	case errors.Is(err, ErrReservationNotFound):
		return ackNoReservation
	case errors.Is(err, ErrWorkerDraining):
		return ackDraining
	default:
		return ackOther
	}
}

func writeTransportAck(w io.Writer, err error) error {
	code := classifyAckError(err)
	var msg string
	if err != nil {
		msg = err.Error()
		if len(msg) > maxAckMessageBytes {
			msg = msg[:maxAckMessageBytes]
		}
	}
	buf := make([]byte, 3+len(msg))
	buf[0] = code
	binary.BigEndian.PutUint16(buf[1:3], uint16(len(msg)))
	copy(buf[3:], msg)
	return writeAll(w, buf)
}

func readTransportAck(r io.Reader) error {
	var hdr [3]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return fmt.Errorf("disagg: read kv ack: %w", err)
	}
	code := hdr[0]
	msgLen := int(binary.BigEndian.Uint16(hdr[1:3]))
	if msgLen > maxAckMessageBytes {
		return fmt.Errorf("%w: ack message length %d exceeds %d", ErrInvalidFrame, msgLen, maxAckMessageBytes)
	}
	var msg string
	if msgLen > 0 {
		buf := make([]byte, msgLen)
		if _, err := io.ReadFull(r, buf); err != nil {
			return fmt.Errorf("disagg: read kv ack message: %w", err)
		}
		msg = string(buf)
	}
	switch code {
	case ackOK:
		return nil
	case ackCorrupt:
		return fmt.Errorf("%w: %s", ErrCorruptKV, msg)
	case ackTooLarge:
		return fmt.Errorf("%w: %s", ErrFrameTooLarge, msg)
	case ackGeometry:
		return fmt.Errorf("%w: %s", ErrGeometryMismatch, msg)
	case ackInvalidFrame:
		return fmt.Errorf("%w: %s", ErrInvalidFrame, msg)
	case ackBadVersion:
		return fmt.Errorf("%w: %s", ErrUnsupportedVersion, msg)
	case ackCapacity:
		return fmt.Errorf("%w: %s", ErrDecodeCapacity, msg)
	case ackNoReservation:
		return fmt.Errorf("%w: %s", ErrReservationNotFound, msg)
	case ackDraining:
		return fmt.Errorf("%w: %s", ErrWorkerDraining, msg)
	default:
		return fmt.Errorf("disagg: kv peer rejected transfer: %s", msg)
	}
}

func isProtocolAckError(err error) bool {
	return errors.Is(err, ErrCorruptKV) ||
		errors.Is(err, ErrFrameTooLarge) ||
		errors.Is(err, ErrGeometryMismatch) ||
		errors.Is(err, ErrInvalidFrame) ||
		errors.Is(err, ErrUnsupportedVersion) ||
		errors.Is(err, ErrDecodeCapacity) ||
		errors.Is(err, ErrReservationNotFound) ||
		errors.Is(err, ErrWorkerDraining)
}

func checkLoopbackTCPAddr(addr string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return fmt.Errorf("disagg: invalid tcp address %q: %w", addr, err)
	}
	if strings.EqualFold(host, "localhost") {
		return nil
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
		return fmt.Errorf("disagg: loopback transport refuses non-loopback address %q", addr)
	}
	return nil
}

func withBoundedTimeout(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	if d <= 0 {
		return ctx, func() {}
	}
	if dl, ok := ctx.Deadline(); ok && time.Until(dl) <= d {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, d)
}
