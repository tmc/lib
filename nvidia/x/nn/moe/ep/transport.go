// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"net"
	"sync"
	"time"
)

// Transport sentinel errors.
var (
	ErrExchangeClosed   = errors.New("ep: exchange closed")
	ErrChecksumMismatch = errors.New("ep: wire frame checksum mismatch")
	ErrFrameTooLarge    = errors.New("ep: wire frame exceeds max size")
	ErrPeerRejected     = errors.New("ep: peer rejected wire frame")
)

// DefaultMaxFrameBytes bounds the payload size of a single [TCPExchange] wire
// frame (64 MiB).
const DefaultMaxFrameBytes = 64 << 20

const (
	wireMagic0 = 'M'
	wireMagic1 = 'O'
	wireMagic2 = 'E'
	wireMagic3 = 'P'
	wireVer    = 1

	wireHeaderSize = 32

	opAllToAll uint8 = 1
	opP2P      uint8 = 2

	ackOK       uint8 = 0
	ackBadFrame uint8 = 1
	ackBadCRC   uint8 = 2
	ackTooLarge uint8 = 3
)

var crc32cTable = crc32.MakeTable(crc32.Castagnoli)

// Exchange moves opaque payloads between expert-parallel ranks on a single
// host (in-process via [LoopbackExchange] or across localhost OS processes via
// [TCPExchange]).
type Exchange interface {
	// WorldSize returns the fixed number of ranks participating in the exchange.
	WorldSize() int

	// AllToAll sends outbound[dst] from rank to every destination rank dst in
	// [0, WorldSize()) and returns inbound[src] received from every source rank.
	AllToAll(ctx context.Context, rank int, outbound [][]byte) ([][]byte, error)

	// P2PExchange performs a symmetric point-to-point exchange between rank and
	// peer (rank != peer), sending send and returning the payload sent by peer.
	// Either side may pass a nil or empty send slice for unidirectional moves.
	P2PExchange(ctx context.Context, rank, peer int, send []byte) ([]byte, error)

	// Close shuts down the exchange and unblocks any waiting ranks.
	Close() error
}

// LoopbackExchange is a deterministic, in-process [Exchange] backed by
// synchronized round tables. Canceling any rank's context or closing the
// exchange aborts waiting peers promptly without deadlocking.
type LoopbackExchange struct {
	worldSize int

	mu        sync.Mutex
	closed    bool
	closedCh  chan struct{}
	a2aRound  []uint64
	a2aRounds map[uint64]*loopbackA2ARound
	p2pRound  map[p2pPair][2]uint64
	p2pSlots  map[p2pSlotKey]*loopbackP2PSlot
}

type loopbackA2ARound struct {
	boxes       [][]byte // [src*worldSize + dst]
	arrivedRank []bool
	arrived     int
	remaining   int
	ready       chan struct{}
	readyClosed bool
	abortCh     chan struct{}
	aborted     bool
	abortErr    error
}

type p2pPair struct {
	lo int
	hi int
}

type p2pSlotKey struct {
	pair  p2pPair
	round uint64
}

type loopbackP2PSlot struct {
	msg         [2][]byte
	arrivedSide [2]bool
	arrived     int
	remaining   int
	ready       chan struct{}
	readyClosed bool
	abortCh     chan struct{}
	aborted     bool
	abortErr    error
}

// NewLoopbackExchange creates an in-process exchange for worldSize ranks.
func NewLoopbackExchange(worldSize int) (*LoopbackExchange, error) {
	if worldSize < 1 {
		return nil, fmt.Errorf("ep: worldSize %d must be >= 1", worldSize)
	}
	return &LoopbackExchange{
		worldSize: worldSize,
		closedCh:  make(chan struct{}),
		a2aRound:  make([]uint64, worldSize),
		a2aRounds: make(map[uint64]*loopbackA2ARound),
		p2pRound:  make(map[p2pPair][2]uint64),
		p2pSlots:  make(map[p2pSlotKey]*loopbackP2PSlot),
	}, nil
}

// WorldSize returns the number of ranks in e.
func (e *LoopbackExchange) WorldSize() int {
	return e.worldSize
}

func (e *LoopbackExchange) getOrCreateA2ARound(round uint64) *loopbackA2ARound {
	st, ok := e.a2aRounds[round]
	if !ok {
		st = &loopbackA2ARound{
			boxes:       make([][]byte, e.worldSize*e.worldSize),
			arrivedRank: make([]bool, e.worldSize),
			remaining:   e.worldSize,
			ready:       make(chan struct{}),
			abortCh:     make(chan struct{}),
		}
		e.a2aRounds[round] = st
	}
	return st
}

func (st *loopbackA2ARound) abort(err error) {
	if st.readyClosed || st.aborted {
		return
	}
	st.aborted = true
	st.abortErr = err
	close(st.abortCh)
}

// AllToAll exchanges outbound slices across all ranks in lockstep rounds.
func (e *LoopbackExchange) AllToAll(ctx context.Context, rank int, outbound [][]byte) ([][]byte, error) {
	if rank < 0 || rank >= e.worldSize {
		return nil, fmt.Errorf("ep: rank %d out of range [0, %d)", rank, e.worldSize)
	}
	if len(outbound) != e.worldSize {
		return nil, fmt.Errorf("ep: outbound len %d != worldSize %d", len(outbound), e.worldSize)
	}
	if e.worldSize == 1 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		e.mu.Lock()
		closed := e.closed
		e.mu.Unlock()
		if closed {
			return nil, ErrExchangeClosed
		}
		return [][]byte{cloneBytes(outbound[0])}, nil
	}

	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrExchangeClosed
	}
	round := e.a2aRound[rank]
	e.a2aRound[rank] = round + 1
	st := e.getOrCreateA2ARound(round)
	if err := ctx.Err(); err != nil {
		st.abort(fmt.Errorf("ep: rank %d all-to-all canceled: %w", rank, err))
		e.mu.Unlock()
		return nil, err
	}
	if st.aborted {
		err := st.abortErr
		e.mu.Unlock()
		return nil, err
	}
	if st.arrivedRank[rank] {
		e.mu.Unlock()
		return nil, fmt.Errorf("ep: duplicate all-to-all entry for rank %d round %d", rank, round)
	}
	st.arrivedRank[rank] = true
	for dst := 0; dst < e.worldSize; dst++ {
		st.boxes[rank*e.worldSize+dst] = cloneBytes(outbound[dst])
	}
	st.arrived++
	if st.arrived == e.worldSize {
		st.readyClosed = true
		close(st.ready)
	}
	e.mu.Unlock()

	select {
	case <-st.ready:
		inbound := make([][]byte, e.worldSize)
		for src := 0; src < e.worldSize; src++ {
			inbound[src] = st.boxes[src*e.worldSize+rank]
		}
		e.mu.Lock()
		st.remaining--
		if st.remaining == 0 {
			delete(e.a2aRounds, round)
		}
		e.mu.Unlock()
		return inbound, nil
	case <-st.abortCh:
		return nil, st.abortErr
	case <-e.closedCh:
		return nil, ErrExchangeClosed
	case <-ctx.Done():
		err := ctx.Err()
		e.mu.Lock()
		st.abort(fmt.Errorf("ep: rank %d all-to-all aborted: %w", rank, err))
		e.mu.Unlock()
		return nil, err
	}
}

func (e *LoopbackExchange) getOrCreateP2PSlot(key p2pSlotKey) *loopbackP2PSlot {
	slot, ok := e.p2pSlots[key]
	if !ok {
		slot = &loopbackP2PSlot{
			remaining: 2,
			ready:     make(chan struct{}),
			abortCh:   make(chan struct{}),
		}
		e.p2pSlots[key] = slot
	}
	return slot
}

func (s *loopbackP2PSlot) abort(err error) {
	if s.readyClosed || s.aborted {
		return
	}
	s.aborted = true
	s.abortErr = err
	close(s.abortCh)
}

// P2PExchange exchanges payloads between rank and peer in per-pair lockstep rounds.
func (e *LoopbackExchange) P2PExchange(ctx context.Context, rank, peer int, send []byte) ([]byte, error) {
	if rank < 0 || rank >= e.worldSize {
		return nil, fmt.Errorf("ep: rank %d out of range [0, %d)", rank, e.worldSize)
	}
	if peer < 0 || peer >= e.worldSize {
		return nil, fmt.Errorf("ep: peer %d out of range [0, %d)", peer, e.worldSize)
	}
	if rank == peer {
		return nil, fmt.Errorf("ep: p2p peer %d must differ from rank %d", peer, rank)
	}

	pair := p2pPair{lo: rank, hi: peer}
	side := 0
	if rank > peer {
		pair = p2pPair{lo: peer, hi: rank}
		side = 1
	}

	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, ErrExchangeClosed
	}
	rounds := e.p2pRound[pair]
	round := rounds[side]
	rounds[side] = round + 1
	e.p2pRound[pair] = rounds
	key := p2pSlotKey{pair: pair, round: round}
	slot := e.getOrCreateP2PSlot(key)
	if err := ctx.Err(); err != nil {
		slot.abort(fmt.Errorf("ep: rank %d p2p with %d canceled: %w", rank, peer, err))
		e.mu.Unlock()
		return nil, err
	}
	if slot.aborted {
		err := slot.abortErr
		e.mu.Unlock()
		return nil, err
	}
	if slot.arrivedSide[side] {
		e.mu.Unlock()
		return nil, fmt.Errorf("ep: duplicate p2p entry for rank %d peer %d round %d", rank, peer, round)
	}
	slot.arrivedSide[side] = true
	slot.msg[side] = cloneBytes(send)
	slot.arrived++
	if slot.arrived == 2 {
		slot.readyClosed = true
		close(slot.ready)
	}
	e.mu.Unlock()

	select {
	case <-slot.ready:
		recv := slot.msg[1-side]
		e.mu.Lock()
		slot.remaining--
		if slot.remaining == 0 {
			delete(e.p2pSlots, key)
		}
		e.mu.Unlock()
		return recv, nil
	case <-slot.abortCh:
		return nil, slot.abortErr
	case <-e.closedCh:
		return nil, ErrExchangeClosed
	case <-ctx.Done():
		err := ctx.Err()
		e.mu.Lock()
		slot.abort(fmt.Errorf("ep: rank %d p2p with %d aborted: %w", rank, peer, err))
		e.mu.Unlock()
		return nil, err
	}
}

// Close closes the loopback exchange and wakes all blocked callers.
func (e *LoopbackExchange) Close() error {
	e.mu.Lock()
	if !e.closed {
		e.closed = true
		close(e.closedCh)
	}
	e.mu.Unlock()
	return nil
}

type tcpFrameKey struct {
	op    uint8
	round uint64
	src   int
}

// TCPExchange is a localhost multi-process [Exchange] using length-prefixed
// binary frames protected by Castagnoli CRC32C checksums, rank/round headers,
// bounded frame sizes, and per-call context deadlines.
type TCPExchange struct {
	rank      int
	peerAddrs []string
	ln        net.Listener

	mu            sync.Mutex
	closed        bool
	maxFrameBytes int
	a2aRound      uint64
	p2pRound      map[int]uint64
	inbox         map[tcpFrameKey][]byte
	recvErr       error
	notify        chan struct{}
	conns         map[net.Conn]struct{}

	wg sync.WaitGroup
}

// NewTCPExchange listens on peerAddrs[rank] and connects to peerAddrs for
// cross-process localhost exchanges.
func NewTCPExchange(rank int, peerAddrs []string) (*TCPExchange, error) {
	if len(peerAddrs) < 1 {
		return nil, fmt.Errorf("ep: peerAddrs must not be empty")
	}
	if rank < 0 || rank >= len(peerAddrs) {
		return nil, fmt.Errorf("ep: rank %d out of range [0, %d)", rank, len(peerAddrs))
	}
	if peerAddrs[rank] == "" {
		return nil, fmt.Errorf("ep: peerAddrs[%d] is empty", rank)
	}
	ln, err := net.Listen("tcp", peerAddrs[rank])
	if err != nil {
		return nil, fmt.Errorf("ep: listen %q: %w", peerAddrs[rank], err)
	}
	return NewTCPExchangeFromListener(rank, ln, peerAddrs)
}

// NewTCPExchangeFromListener creates a [TCPExchange] that takes ownership of an
// already-bound listener ln (for zero-race ephemeral 127.0.0.1:0 rendezvous).
func NewTCPExchangeFromListener(rank int, ln net.Listener, peerAddrs []string) (*TCPExchange, error) {
	if ln == nil {
		return nil, fmt.Errorf("ep: nil listener")
	}
	if len(peerAddrs) < 1 {
		return nil, fmt.Errorf("ep: peerAddrs must not be empty")
	}
	if rank < 0 || rank >= len(peerAddrs) {
		return nil, fmt.Errorf("ep: rank %d out of range [0, %d)", rank, len(peerAddrs))
	}
	addrs := make([]string, len(peerAddrs))
	for i, a := range peerAddrs {
		if a == "" && i != rank {
			return nil, fmt.Errorf("ep: peerAddrs[%d] is empty", i)
		}
		addrs[i] = a
	}
	addrs[rank] = ln.Addr().String()

	t := &TCPExchange{
		rank:          rank,
		peerAddrs:     addrs,
		ln:            ln,
		maxFrameBytes: DefaultMaxFrameBytes,
		p2pRound:      make(map[int]uint64),
		inbox:         make(map[tcpFrameKey][]byte),
		notify:        make(chan struct{}),
		conns:         make(map[net.Conn]struct{}),
	}
	t.wg.Add(1)
	go t.acceptLoop()
	return t, nil
}

// Addr returns the listening TCP address of this rank.
func (t *TCPExchange) Addr() string {
	return t.ln.Addr().String()
}

// WorldSize returns the number of peers in t.
func (t *TCPExchange) WorldSize() int {
	return len(t.peerAddrs)
}

// SetMaxFrameBytes overrides the maximum wire payload bytes per frame.
func (t *TCPExchange) SetMaxFrameBytes(n int) error {
	if n < 1 {
		return fmt.Errorf("ep: maxFrameBytes %d must be >= 1", n)
	}
	t.mu.Lock()
	t.maxFrameBytes = n
	t.mu.Unlock()
	return nil
}

func (t *TCPExchange) broadcastLocked() {
	close(t.notify)
	t.notify = make(chan struct{})
}

func (t *TCPExchange) setRecvErr(err error) {
	t.mu.Lock()
	if t.recvErr == nil {
		t.recvErr = err
		t.broadcastLocked()
	}
	t.mu.Unlock()
}

func (t *TCPExchange) isClosed() bool {
	t.mu.Lock()
	c := t.closed
	t.mu.Unlock()
	return c
}

func (t *TCPExchange) acceptLoop() {
	defer t.wg.Done()
	for {
		conn, err := t.ln.Accept()
		if err != nil {
			if t.isClosed() {
				return
			}
			t.setRecvErr(fmt.Errorf("ep: accept on rank %d: %w", t.rank, err))
			return
		}
		if !t.trackConn(conn) {
			return
		}
		go t.handleConn(conn)
	}
}

// Track both accepted connections and outstanding sends so Close can
// interrupt an ACK read even after the receive side has failed.
func (t *TCPExchange) trackConn(conn net.Conn) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		_ = conn.Close()
		return false
	}
	t.conns[conn] = struct{}{}
	t.wg.Add(1)
	return true
}

func (t *TCPExchange) closeConn(conn net.Conn) {
	t.mu.Lock()
	delete(t.conns, conn)
	t.mu.Unlock()
	_ = conn.Close()
	t.wg.Done()
}

func (t *TCPExchange) handleConn(conn net.Conn) {
	defer t.closeConn(conn)

	_ = conn.SetDeadline(time.Now().Add(30 * time.Second))

	t.mu.Lock()
	maxFrame := t.maxFrameBytes
	t.mu.Unlock()

	op, src, dst, round, payload, err := readWireFrame(conn, maxFrame)
	if err != nil {
		if t.isClosed() {
			return
		}
		ack := ackBadFrame
		if errors.Is(err, ErrChecksumMismatch) {
			ack = ackBadCRC
		} else if errors.Is(err, ErrFrameTooLarge) {
			ack = ackTooLarge
		}
		_, _ = conn.Write([]byte{ack})
		t.setRecvErr(err)
		return
	}
	if dst != t.rank || src < 0 || src >= len(t.peerAddrs) || src == t.rank {
		_, _ = conn.Write([]byte{ackBadFrame})
		t.setRecvErr(fmt.Errorf("ep: wire frame rank mismatch (src=%d dst=%d self=%d)", src, dst, t.rank))
		return
	}

	key := tcpFrameKey{op: op, round: round, src: src}
	maxPending := len(t.peerAddrs) * 16
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return
	}
	if _, exists := t.inbox[key]; exists {
		t.mu.Unlock()
		_, _ = conn.Write([]byte{ackBadFrame})
		t.setRecvErr(fmt.Errorf("ep: duplicate wire frame op=%d round=%d src=%d", op, round, src))
		return
	}
	if len(t.inbox) >= maxPending {
		t.mu.Unlock()
		_, _ = conn.Write([]byte{ackBadFrame})
		t.setRecvErr(fmt.Errorf("ep: inbox full (%d pending frames)", len(t.inbox)))
		return
	}
	t.inbox[key] = payload
	t.broadcastLocked()
	t.mu.Unlock()

	_, _ = conn.Write([]byte{ackOK})
}

func encodeWireFrame(op uint8, src, dst int, round uint64, payload []byte) []byte {
	var hdr [wireHeaderSize]byte
	hdr[0] = wireMagic0
	hdr[1] = wireMagic1
	hdr[2] = wireMagic2
	hdr[3] = wireMagic3
	hdr[4] = wireVer
	hdr[5] = op
	binary.BigEndian.PutUint32(hdr[8:12], uint32(src))
	binary.BigEndian.PutUint32(hdr[12:16], uint32(dst))
	binary.BigEndian.PutUint64(hdr[16:24], round)
	binary.BigEndian.PutUint32(hdr[24:28], uint32(len(payload)))

	crc := crc32.Update(0, crc32cTable, hdr[0:28])
	crc = crc32.Update(crc, crc32cTable, payload)
	binary.BigEndian.PutUint32(hdr[28:32], crc)

	buf := make([]byte, wireHeaderSize+len(payload))
	copy(buf[:wireHeaderSize], hdr[:])
	copy(buf[wireHeaderSize:], payload)
	return buf
}

func readWireFrame(r io.Reader, maxFrameBytes int) (op uint8, src, dst int, round uint64, payload []byte, err error) {
	var hdr [wireHeaderSize]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return 0, 0, 0, 0, nil, fmt.Errorf("ep: read wire header: %w", err)
	}
	if hdr[0] != wireMagic0 || hdr[1] != wireMagic1 || hdr[2] != wireMagic2 || hdr[3] != wireMagic3 {
		return 0, 0, 0, 0, nil, fmt.Errorf("ep: bad wire magic %q", hdr[0:4])
	}
	if hdr[4] != wireVer {
		return 0, 0, 0, 0, nil, fmt.Errorf("ep: unsupported wire version %d", hdr[4])
	}
	op = hdr[5]
	if op != opAllToAll && op != opP2P {
		return 0, 0, 0, 0, nil, fmt.Errorf("ep: unknown wire op %d", op)
	}
	srcU := binary.BigEndian.Uint32(hdr[8:12])
	dstU := binary.BigEndian.Uint32(hdr[12:16])
	round = binary.BigEndian.Uint64(hdr[16:24])
	n := binary.BigEndian.Uint32(hdr[24:28])
	wantCRC := binary.BigEndian.Uint32(hdr[28:32])

	if uint64(n) > uint64(maxFrameBytes) {
		return 0, 0, 0, 0, nil, fmt.Errorf("ep: frame payload %d > max %d: %w", n, maxFrameBytes, ErrFrameTooLarge)
	}
	payload = make([]byte, n)
	if n > 0 {
		if _, err := io.ReadFull(r, payload); err != nil {
			if err == io.EOF {
				err = io.ErrUnexpectedEOF // the frame header was already read
			}
			return 0, 0, 0, 0, nil, fmt.Errorf("ep: read wire payload: %w", err)
		}
	}
	gotCRC := crc32.Update(0, crc32cTable, hdr[0:28])
	gotCRC = crc32.Update(gotCRC, crc32cTable, payload)
	if gotCRC != wantCRC {
		return 0, 0, 0, 0, nil, fmt.Errorf("ep: crc32c got 0x%08x want 0x%08x: %w", gotCRC, wantCRC, ErrChecksumMismatch)
	}
	return op, int(srcU), int(dstU), round, payload, nil
}

func (t *TCPExchange) dialPeer(ctx context.Context, addr string) (net.Conn, error) {
	backoff := 5 * time.Millisecond
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if t.isClosed() {
			return nil, ErrExchangeClosed
		}
		var d net.Dialer
		conn, err := d.DialContext(ctx, "tcp", addr)
		if err == nil {
			return conn, nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		timer := time.NewTimer(backoff)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
		if backoff < 50*time.Millisecond {
			backoff *= 2
		}
	}
}

func (t *TCPExchange) sendFrame(ctx, dialCtx context.Context, op uint8, dst int, round uint64, payload []byte) error {
	t.mu.Lock()
	maxFrame := t.maxFrameBytes
	t.mu.Unlock()
	if len(payload) > maxFrame {
		return fmt.Errorf("ep: outbound frame %d > max %d: %w", len(payload), maxFrame, ErrFrameTooLarge)
	}

	frame := encodeWireFrame(op, t.rank, dst, round, payload)
	conn, err := t.dialPeer(dialCtx, t.peerAddrs[dst])
	if err != nil {
		return fmt.Errorf("ep: dial rank %d (%s): %w", dst, t.peerAddrs[dst], err)
	}
	if !t.trackConn(conn) {
		return ErrExchangeClosed
	}
	defer t.closeConn(conn)

	stopCancel := context.AfterFunc(ctx, func() {
		_ = conn.Close()
	})
	defer stopCancel()

	if deadline, ok := ctx.Deadline(); ok {
		_ = conn.SetDeadline(deadline)
	} else {
		_ = conn.SetDeadline(time.Now().Add(30 * time.Second))
	}

	if err := writeAll(conn, frame); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		if t.isClosed() {
			return ErrExchangeClosed
		}
		return fmt.Errorf("ep: write frame to rank %d: %w", dst, err)
	}

	var ack [1]byte
	if _, err := io.ReadFull(conn, ack[:]); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		if t.isClosed() {
			return ErrExchangeClosed
		}
		return fmt.Errorf("ep: read ack from rank %d: %w", dst, err)
	}
	switch ack[0] {
	case ackOK:
		return nil
	case ackBadCRC:
		return fmt.Errorf("ep: rank %d rejected frame: %w", dst, ErrChecksumMismatch)
	case ackTooLarge:
		return fmt.Errorf("ep: rank %d rejected frame: %w", dst, ErrFrameTooLarge)
	default:
		return fmt.Errorf("ep: rank %d rejected frame (code %d): %w", dst, ack[0], ErrPeerRejected)
	}
}

func writeAll(w io.Writer, buf []byte) error {
	for len(buf) > 0 {
		n, err := w.Write(buf)
		if err != nil {
			return err
		}
		buf = buf[n:]
	}
	return nil
}

func (t *TCPExchange) waitFrames(ctx context.Context, op uint8, round uint64, srcs []int) (map[int][]byte, error) {
	for {
		t.mu.Lock()
		if t.recvErr != nil {
			err := t.recvErr
			t.mu.Unlock()
			return nil, err
		}
		if t.closed {
			t.mu.Unlock()
			return nil, ErrExchangeClosed
		}
		if err := ctx.Err(); err != nil {
			t.mu.Unlock()
			return nil, err
		}
		allReady := true
		for _, src := range srcs {
			if _, ok := t.inbox[tcpFrameKey{op: op, round: round, src: src}]; !ok {
				allReady = false
				break
			}
		}
		if allReady {
			got := make(map[int][]byte, len(srcs))
			for _, src := range srcs {
				k := tcpFrameKey{op: op, round: round, src: src}
				got[src] = t.inbox[k]
				delete(t.inbox, k)
			}
			t.mu.Unlock()
			return got, nil
		}
		ch := t.notify
		t.mu.Unlock()

		select {
		case <-ch:
		case <-ctx.Done():
		}
	}
}

func (t *TCPExchange) exchange(ctx context.Context, op uint8, round uint64, peers []int, outbound func(int) []byte) (map[int][]byte, error) {
	sendCtx, cancelSends := context.WithCancel(ctx)
	defer cancelSends()
	waitCtx, cancelWait := context.WithCancel(ctx)
	defer cancelWait()

	var wg sync.WaitGroup
	var once sync.Once
	var sendErr error
	for _, dst := range peers {
		wg.Go(func() {
			err := t.sendFrame(sendCtx, waitCtx, op, dst, round, outbound(dst))
			if err == nil || errors.Is(err, context.Canceled) && ctx.Err() == nil {
				// A canceled dial must not cancel another peer's ACK read.
				return
			}
			once.Do(func() {
				sendErr = err
				cancelSends()
				cancelWait()
			})
		})
	}

	frames, waitErr := t.waitFrames(waitCtx, op, round, peers)
	if waitErr != nil {
		// Stop retrying dials. A peer rejecting our frame may close
		// its reverse connection before we read the rejection ACK.
		// On EOF leave connected sends under the caller's deadline.
		cancelWait()
		if !errors.Is(waitErr, io.EOF) {
			cancelSends()
		}
	}
	wg.Wait()
	if sendErr == nil {
		return frames, waitErr
	}
	if waitErr == nil || errors.Is(waitErr, context.Canceled) || errors.Is(sendErr, waitErr) {
		return nil, sendErr
	}
	return nil, errors.Join(sendErr, waitErr)
}

// AllToAll exchanges framed payloads with every peer over localhost TCP.
func (t *TCPExchange) AllToAll(ctx context.Context, rank int, outbound [][]byte) ([][]byte, error) {
	w := len(t.peerAddrs)
	if rank != t.rank {
		return nil, fmt.Errorf("ep: tcp exchange rank %d called with rank %d", t.rank, rank)
	}
	if len(outbound) != w {
		return nil, fmt.Errorf("ep: outbound len %d != worldSize %d", len(outbound), w)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil, ErrExchangeClosed
	}
	if t.recvErr != nil {
		err := t.recvErr
		t.mu.Unlock()
		return nil, err
	}
	round := t.a2aRound
	t.a2aRound++
	t.mu.Unlock()

	inbound := make([][]byte, w)
	inbound[rank] = cloneBytes(outbound[rank])
	if w == 1 {
		return inbound, nil
	}

	remotePeers := make([]int, 0, w-1)
	for p := 0; p < w; p++ {
		if p != rank {
			remotePeers = append(remotePeers, p)
		}
	}

	frames, err := t.exchange(ctx, opAllToAll, round, remotePeers, func(dst int) []byte {
		return outbound[dst]
	})
	if err != nil {
		return nil, err
	}
	for _, src := range remotePeers {
		inbound[src] = frames[src]
	}
	return inbound, nil
}

// P2PExchange performs a framed point-to-point exchange with peer over localhost TCP.
func (t *TCPExchange) P2PExchange(ctx context.Context, rank, peer int, send []byte) ([]byte, error) {
	w := len(t.peerAddrs)
	if rank != t.rank {
		return nil, fmt.Errorf("ep: tcp exchange rank %d called with rank %d", t.rank, rank)
	}
	if peer < 0 || peer >= w || peer == rank {
		return nil, fmt.Errorf("ep: invalid p2p peer %d for rank %d (worldSize=%d)", peer, rank, w)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil, ErrExchangeClosed
	}
	if t.recvErr != nil {
		err := t.recvErr
		t.mu.Unlock()
		return nil, err
	}
	round := t.p2pRound[peer]
	t.p2pRound[peer] = round + 1
	t.mu.Unlock()

	frames, err := t.exchange(ctx, opP2P, round, []int{peer}, func(int) []byte {
		return send
	})
	if err != nil {
		return nil, err
	}
	return frames[peer], nil
}

// Close closes the TCP listener and all active connections and waits for all
// background goroutines to exit.
func (t *TCPExchange) Close() error {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		t.wg.Wait()
		return nil
	}
	t.closed = true
	for c := range t.conns {
		_ = c.Close()
	}
	t.broadcastLocked()
	t.mu.Unlock()

	err := t.ln.Close()
	t.wg.Wait()
	return err
}

func cloneBytes(b []byte) []byte {
	if len(b) == 0 {
		return nil
	}
	out := make([]byte, len(b))
	copy(out, b)
	return out
}
