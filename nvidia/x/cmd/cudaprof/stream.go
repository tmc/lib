package main

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"sync"
	"syscall"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

func runStreamCommand(args []string) error {
	return runRawCommand("stream", args)
}

func streamEnvironment(env []string, socket, agent, mode string) ([]string, string, error) {
	o := rawOptions{kind: "stream", injectMode: mode, modules: "off", windowMS: 1000}
	return o.environment(env, socket, agent)
}

func runSinkCommand(args []string) error {
	f := flag.NewFlagSet("sink", flag.ContinueOnError)
	f.SetOutput(os.Stdout)
	socket := f.String("socket", "", "Unix socket to create (must not already exist)")
	dir := f.String("journal-dir", "", "opt-in directory for full journals; no archive by default")
	maxBytes := f.Int64("journal-bytes", 1<<30, "maximum retained bytes per connection")
	maxRecords := f.Uint("max-records", 8<<20, "maximum records per connection")
	maxConns := f.Int("max-connections", 32, "maximum simultaneous process streams")
	idle := f.Duration("idle-timeout", 30*time.Second, "disconnect a stream with no input bytes for this duration")
	f.Usage = func() {
		fmt.Fprintln(f.Output(), "Usage: cudaprof sink --socket PATH [--journal-dir DIR]")
		fmt.Fprintln(f.Output(), "Run outside the target cgroup. Emits live WINDOW and terminal JSON receipts.")
		fmt.Fprintln(f.Output(), "delivery_complete reports framing/finalization, independently of producer loss.")
		f.PrintDefaults()
	}
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *socket == "" || f.NArg() != 0 || *maxBytes <= 0 || *maxRecords == 0 || uint64(*maxRecords) > 1<<32-1 || *maxConns < 1 || *maxConns > 1024 || *idle <= 0 {
		return errors.New("sink requires --socket and positive bounded limits")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return serveStreamSink(ctx, *socket, *maxConns, *idle, sinkOptions{*dir, *maxBytes, uint32(*maxRecords)}, os.Stdout)
}

type sinkOptions struct {
	journalDir string
	maxBytes   int64
	maxRecords uint32
}

type streamReceipt struct {
	Kind             string          `json:"kind"`
	RecordKind       uint16          `json:"record_kind,omitempty"`
	Session          string          `json:"session,omitempty"`
	Process          string          `json:"process,omitempty"`
	Generation       string          `json:"generation,omitempty"`
	Sequence         string          `json:"sequence,omitempty"`
	ReceivedUnixNano string          `json:"received_unix_nano,omitempty"`
	Records          uint64          `json:"records,omitempty"`
	Bytes            uint64          `json:"bytes,omitempty"`
	Gaps             uint64          `json:"gaps,omitempty"`
	DeliveryComplete bool            `json:"delivery_complete"`
	Payload          json.RawMessage `json:"payload,omitempty"`
	Error            string          `json:"error,omitempty"`
}

func serveStreamSink(ctx context.Context, path string, maxConns int, idle time.Duration, opts sinkOptions, output io.Writer) error {
	l, err := net.ListenUnix("unix", &net.UnixAddr{Name: path, Net: "unix"})
	if err != nil {
		return fmt.Errorf("listen for stream: %w", err)
	}
	defer l.Close()
	if err := os.Chmod(path, 0600); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() { <-ctx.Done(); l.Close() }()
	var mu sync.Mutex
	writeErrors := make(chan error, 1)
	enc := json.NewEncoder(output)
	emit := func(r streamReceipt) error {
		mu.Lock()
		defer mu.Unlock()
		err := enc.Encode(r)
		if err != nil {
			select {
			case writeErrors <- err:
			default:
			}
			cancel()
		}
		return err
	}
	if err := emit(streamReceipt{Kind: "listening"}); err != nil {
		return err
	}
	var wg sync.WaitGroup
	defer func() { cancel(); wg.Wait() }()
	active := make(chan struct{}, maxConns)
	for {
		c, err := l.AcceptUnix()
		if err != nil {
			if ctx.Err() != nil {
				select {
				case err := <-writeErrors:
					return err
				default:
				}
				return nil
			}
			return err
		}
		select {
		case active <- struct{}{}:
		default:
			c.Close()
			if err := emit(streamReceipt{Kind: "rejected", Error: "connection limit"}); err != nil {
				return err
			}
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() { <-active }()
			defer c.Close()
			done := make(chan struct{})
			defer close(done)
			go func() {
				select {
				case <-ctx.Done():
					c.Close()
				case <-done:
				}
			}()
			reader := &idleStreamReader{c, idle}
			r, err := receiveStream(reader, opts, emit)
			if err != nil {
				r.Error = err.Error()
			}
			if emit(r) != nil {
				cancel()
			}
		}()
	}
}

type idleStreamReader struct {
	net.Conn
	timeout time.Duration
}

func (r *idleStreamReader) Read(b []byte) (int, error) {
	if err := r.SetReadDeadline(time.Now().Add(r.timeout)); err != nil {
		return 0, err
	}
	return r.Conn.Read(b)
}

// receiveStream retains only bounded per-stream state. WINDOWs become visible
// as they arrive; all frames are validated, even when no journal is requested.
func receiveStream(input io.Reader, opts sinkOptions, emit func(streamReceipt) error) (receipt streamReceipt, err error) {
	receipt.Kind = "delivery"
	d := wire.NewDecoder(input, wire.Limits{MaxPayload: 4096, MaxRecords: opts.maxRecords})
	var identity wire.Identity
	var archive *os.File
	var frameBytes uint64
	var final, capability bool
	defer func() {
		if archive != nil {
			if e := archive.Sync(); err == nil {
				err = e
			}
			if e := archive.Close(); err == nil {
				err = e
			}
		}
		s := d.Stats()
		receipt.Records, receipt.Bytes, receipt.Gaps = s.Records, frameBytes, s.Gaps
		receipt.DeliveryComplete = err == nil && final && capability && s.Gaps == 0
	}()
	for {
		r, e := d.Next()
		if errors.Is(e, io.EOF) {
			if !final {
				return receipt, errors.New("stream ended without finalization")
			}
			if d.Stats().Gaps != 0 {
				return receipt, errors.New("stream has sequence gaps")
			}
			return receipt, nil
		}
		if e != nil {
			return receipt, e
		}
		frameBytes += wire.HeaderSize + uint64(len(r.Payload))
		if final {
			return receipt, errors.New("frame after finalization")
		}
		if d.Stats().Records == 1 {
			identity = r.Identity
			receipt.Session = hex.EncodeToString(identity.Session[:])
			receipt.Process = fmt.Sprint(identity.Process)
			receipt.Generation = fmt.Sprint(identity.Generation)
			if r.Kind != wire.KindBootstrap || r.Sequence != 1 {
				return receipt, errors.New("stream does not start with bootstrap sequence 1")
			}
			if opts.journalDir != "" {
				if err := os.MkdirAll(opts.journalDir, 0700); err != nil {
					return receipt, err
				}
				name := fmt.Sprintf("%s-%s-%s.journal", receipt.Session, receipt.Process, receipt.Generation)
				archive, err = os.OpenFile(filepath.Join(opts.journalDir, name), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
				if err != nil {
					return receipt, err
				}
			}
		}
		if r.Identity != identity || r.Kind < wire.KindBootstrap || r.Kind > wire.KindAPICallback || !json.Valid(r.Payload) {
			return receipt, errors.New("invalid stream identity, kind, or JSON payload")
		}
		if archive != nil {
			if frameBytes > uint64(opts.maxBytes) {
				return receipt, errors.New("journal byte limit exceeded")
			}
			if err := wire.Write(archive, r, wire.Limits{MaxPayload: 4096}); err != nil {
				return receipt, err
			}
		}
		switch r.Kind {
		case wire.KindCapability:
			capability = true
		case wire.KindFinalized:
			if !capability {
				return receipt, errors.New("finalization without capability")
			}
			var payload struct {
				State string `json:"state"`
			}
			if err := json.Unmarshal(r.Payload, &payload); err != nil || (payload.State != "collected" && payload.State != "initialized_no_activity" && payload.State != "producer_failure") {
				return receipt, errors.New("invalid finalized state")
			}
			final = true
		}
		if r.Kind == wire.KindBootstrap || r.Kind == wire.KindCapability || r.Kind == wire.KindWindow || r.Kind == wire.KindAPICalls || r.Kind == wire.KindFinalized || r.Kind == wire.KindFailure {
			event := receipt
			event.Kind = "record"
			event.RecordKind = r.Kind
			event.Sequence = fmt.Sprint(r.Sequence)
			event.ReceivedUnixNano = fmt.Sprint(time.Now().UnixNano())
			event.Payload = r.Payload
			if err := emit(event); err != nil {
				return receipt, err
			}
		}
	}
}
