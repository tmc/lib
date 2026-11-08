package ncclboot

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/nccl"
)

// handshakeTimeout bounds one connection's hello and reply.
const handshakeTimeout = 10 * time.Second

// maxBackoff caps the wait between dials or id-file polls.
const maxBackoff = time.Second

// ShareID returns the unique id of the launch cfg describes. Rank 0 calls
// newID, or nccl.GetUniqueId if newID is nil, and gives the result to the
// other ranks; they receive it. Over TCP, rank 0 returns once every other
// rank has received the id. ShareID gives up after cfg.Timeout or when ctx
// is done.
func ShareID(ctx context.Context, cfg Config, newID func() (nccl.UniqueId, error)) (nccl.UniqueId, error) {
	return shareID(ctx, cfg, newID, nil)
}

// shareID is ShareID, with rank 0 serving on ln if it is not nil.
func shareID(ctx context.Context, cfg Config, newID func() (nccl.UniqueId, error), ln net.Listener) (nccl.UniqueId, error) {
	var zero nccl.UniqueId
	if err := cfg.Validate(); err != nil {
		if ln != nil {
			ln.Close()
		}
		return zero, err
	}
	d := cfg.timeout()
	ctx, cancel := context.WithTimeoutCause(ctx, d, fmt.Errorf("ncclboot: bootstrap timeout %v", d))
	defer cancel()
	if cfg.Rank != 0 {
		if cfg.IDFile != "" {
			return readIDFile(ctx, cfg)
		}
		return fetchID(ctx, cfg)
	}
	if newID == nil {
		newID = nccl.GetUniqueId
	}
	id, err := newID()
	if err != nil {
		if ln != nil {
			ln.Close()
		}
		return zero, fmt.Errorf("ncclboot: get unique id: %w", err)
	}
	switch {
	case cfg.NRanks == 1:
		if ln != nil {
			ln.Close()
		}
		return id, nil
	case cfg.IDFile != "":
		return id, writeIDFile(cfg, id)
	}
	if ln == nil {
		var lc net.ListenConfig
		if ln, err = lc.Listen(ctx, "tcp", cfg.listenAddr()); err != nil {
			return zero, fmt.Errorf("ncclboot: root: %w", err)
		}
	}
	if err := serveID(ctx, ln, cfg, id); err != nil {
		return zero, err
	}
	return id, nil
}

type hello struct {
	conn net.Conn
	f    frame
	err  error
}

// serveID answers hellos on ln until each of ranks 1..nranks-1 has
// received id. It closes ln. A malformed or mismatched hello is refused,
// and the refusal ends the launch.
func serveID(ctx context.Context, ln net.Listener, cfg Config, id nccl.UniqueId) error {
	hellos := make(chan hello)
	acceptErr := make(chan error, 1)
	done := make(chan struct{})
	var wg sync.WaitGroup
	defer func() {
		close(done)
		ln.Close()
		wg.Wait()
	}()
	stop := context.AfterFunc(ctx, func() { ln.Close() })
	defer stop()

	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			c, err := ln.Accept()
			if err != nil {
				acceptErr <- err
				return
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				c.SetDeadline(deadline(ctx, handshakeTimeout))
				f, err := readFrame(c)
				select {
				case hellos <- hello{c, f, err}:
				case <-done:
					c.Close()
				}
			}()
		}
	}()

	served := make(map[uint32]bool)
	for len(served) < cfg.NRanks-1 {
		select {
		case <-ctx.Done():
			return fmt.Errorf("ncclboot: root %s: %d of %d ranks joined, missing %v: %w",
				ln.Addr(), len(served)+1, cfg.NRanks, missing(served, cfg.NRanks), context.Cause(ctx))
		case err := <-acceptErr:
			if ctx.Err() != nil {
				continue // the AfterFunc closed ln; report the cause above
			}
			return fmt.Errorf("ncclboot: root %s: accept: %w", ln.Addr(), err)
		case h := <-hellos:
			if err := answer(h, cfg, id, served); err != nil {
				return err
			}
		}
	}
	return nil
}

// answer replies to one hello with id or a refusal.
func answer(h hello, cfg Config, id nccl.UniqueId, served map[uint32]bool) error {
	defer h.conn.Close()
	remote := h.conn.RemoteAddr()
	f := h.f
	var reason string
	switch {
	case h.err != nil:
		reason = h.err.Error()
	case f.kind != kindHello:
		reason = fmt.Sprintf("frame kind %d, want hello", f.kind)
	case f.check(cfg) != nil:
		reason = fmt.Sprintf("rank %d: %v", f.rank, f.check(cfg))
	case f.rank == 0 || int(f.rank) >= cfg.NRanks:
		reason = fmt.Sprintf("rank %d out of range [1, %d)", f.rank, cfg.NRanks)
	case served[f.rank]:
		reason = fmt.Sprintf("rank %d joined twice", f.rank)
	}
	reply := frame{nranks: uint32(cfg.NRanks), rank: f.rank, launch: cfg.LaunchID}
	if reason != "" {
		reply.kind, reply.payload = kindRefuse, []byte(reason)
		h.conn.Write(reply.encode()) // best effort; the launch fails either way
		return fmt.Errorf("ncclboot: root refused %s: %s", remote, reason)
	}
	reply.kind, reply.payload = kindID, id.Internal[:]
	if _, err := h.conn.Write(reply.encode()); err != nil {
		return fmt.Errorf("ncclboot: root: send id to rank %d at %s: %w", f.rank, remote, err)
	}
	served[f.rank] = true
	return nil
}

func missing(served map[uint32]bool, nranks int) []int {
	var m []int
	for r := 1; r < nranks; r++ {
		if !served[uint32(r)] {
			m = append(m, r)
		}
	}
	return m
}

// deadline returns now+d, or ctx's deadline if that is sooner.
func deadline(ctx context.Context, d time.Duration) time.Time {
	t := time.Now().Add(d)
	if dl, ok := ctx.Deadline(); ok && dl.Before(t) {
		return dl
	}
	return t
}

// fetchID dials the root until it answers or ctx is done.
func fetchID(ctx context.Context, cfg Config) (nccl.UniqueId, error) {
	var zero nccl.UniqueId
	var d net.Dialer
	var lastErr error
	dials := 0
	for wait := 10 * time.Millisecond; ; wait = min(2*wait, maxBackoff) {
		dials++
		c, err := d.DialContext(ctx, "tcp", cfg.RootAddr)
		if err == nil {
			id, err := exchange(ctx, c, cfg)
			if err != nil {
				return zero, fmt.Errorf("ncclboot: rank %d: root %s: %w", cfg.Rank, cfg.RootAddr, err)
			}
			return id, nil
		}
		if ctx.Err() == nil {
			lastErr = err
		}
		select {
		case <-ctx.Done():
			return zero, fmt.Errorf("ncclboot: rank %d: root %s never answered (%d dials, last error: %v): %w",
				cfg.Rank, cfg.RootAddr, dials, lastErr, context.Cause(ctx))
		case <-time.After(wait):
		}
	}
}

// exchange sends a hello on c and reads the root's reply.
func exchange(ctx context.Context, c net.Conn, cfg Config) (nccl.UniqueId, error) {
	var zero nccl.UniqueId
	defer c.Close()
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	c.SetDeadline(deadline(ctx, handshakeTimeout))
	h := frame{kind: kindHello, nranks: uint32(cfg.NRanks), rank: uint32(cfg.Rank), launch: cfg.LaunchID}
	if _, err := c.Write(h.encode()); err != nil {
		return zero, fmt.Errorf("send hello: %w", err)
	}
	f, err := readFrame(c)
	if err != nil {
		if cause := context.Cause(ctx); cause != nil {
			return zero, fmt.Errorf("%w: %w", err, cause)
		}
		return zero, err
	}
	return idFrom(f, cfg)
}

// idFrom returns the id f carries for the rank cfg describes.
func idFrom(f frame, cfg Config) (nccl.UniqueId, error) {
	var id nccl.UniqueId
	if f.kind == kindRefuse {
		return id, fmt.Errorf("%w: %s", errRefused, f.payload)
	}
	if f.kind != kindID {
		return id, fmt.Errorf("frame kind %d, want id", f.kind)
	}
	if err := f.check(cfg); err != nil {
		return id, err
	}
	if len(f.payload) != len(id.Internal) {
		return id, fmt.Errorf("id is %d bytes, want %d", len(f.payload), len(id.Internal))
	}
	copy(id.Internal[:], f.payload)
	return id, nil
}

// writeIDFile publishes id at cfg.IDFile by renaming a complete file into
// place, so readers never see a partial frame.
func writeIDFile(cfg Config, id nccl.UniqueId) error {
	f := frame{kind: kindID, nranks: uint32(cfg.NRanks), launch: cfg.LaunchID, payload: id.Internal[:]}
	tmp, err := os.CreateTemp(filepath.Dir(cfg.IDFile), ".ncclboot-*")
	if err != nil {
		return fmt.Errorf("ncclboot: write id file: %w", err)
	}
	_, err = tmp.Write(f.encode())
	if err == nil {
		err = tmp.Sync()
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), cfg.IDFile)
	}
	if err != nil {
		os.Remove(tmp.Name())
		return fmt.Errorf("ncclboot: write id file: %w", err)
	}
	return nil
}

// readIDFile polls cfg.IDFile until it holds this launch's id. A file from
// another launch id is ignored until rank 0 replaces it.
func readIDFile(ctx context.Context, cfg Config) (nccl.UniqueId, error) {
	var zero nccl.UniqueId
	var lastErr error
	for wait := 10 * time.Millisecond; ; wait = min(2*wait, maxBackoff) {
		data, err := os.ReadFile(cfg.IDFile)
		switch {
		case err == nil:
			f, err := readFrame(bytes.NewReader(data))
			if err != nil {
				return zero, fmt.Errorf("ncclboot: rank %d: id file %s: %w", cfg.Rank, cfg.IDFile, err)
			}
			if f.launch != cfg.LaunchID {
				lastErr = fmt.Errorf("stale launch id %q, want %q", f.launch, cfg.LaunchID)
				break
			}
			id, err := idFrom(f, cfg)
			if err != nil {
				return zero, fmt.Errorf("ncclboot: rank %d: id file %s: %w", cfg.Rank, cfg.IDFile, err)
			}
			return id, nil
		case errors.Is(err, fs.ErrNotExist):
			lastErr = err
		default:
			return zero, fmt.Errorf("ncclboot: rank %d: %w", cfg.Rank, err)
		}
		select {
		case <-ctx.Done():
			return zero, fmt.Errorf("ncclboot: rank %d: id file %s never appeared (last error: %v): %w",
				cfg.Rank, cfg.IDFile, lastErr, context.Cause(ctx))
		case <-time.After(wait):
		}
	}
}
