package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"io"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

func streamFixture(t *testing.T) []wire.Record {
	t.Helper()
	id := wire.Identity{Session: [16]byte{1, 2, 3}, Process: 1<<53 + 1, Generation: 1<<63 + 7}
	var out []wire.Record
	for i, p := range []struct {
		kind uint16
		body string
	}{
		{wire.KindBootstrap, `{"state":"bootstrap"}`},
		{wire.KindCapability, `{"kind":"capability","activity":true}`},
		{wire.KindActivity, `{"kind":"activity","subtype":"kernel"}`},
		{wire.KindWindow, `{"kind":"window","window":1,"final":false,"activity_offered":1}`},
		{wire.KindFinalized, `{"state":"collected","dropped":0}`},
	} {
		out = append(out, wire.Record{Kind: p.kind, Identity: id, Sequence: uint64(i + 1), Payload: []byte(p.body)})
	}
	return out
}

func streamBytes(t *testing.T, records []wire.Record) []byte {
	t.Helper()
	var b bytes.Buffer
	for _, r := range records {
		if err := wire.Write(&b, r, wire.Limits{MaxPayload: 8192}); err != nil {
			t.Fatal(err)
		}
	}
	return b.Bytes()
}

func TestStreamSinkLiveAndArchive(t *testing.T) {
	for _, archive := range []bool{false, true} {
		t.Run(map[bool]string{false: "no-journal", true: "journal"}[archive], func(t *testing.T) {
			records := streamFixture(t)
			dir := filepath.Join(t.TempDir(), "archive")
			opts := sinkOptions{maxBytes: 1 << 20, maxRecords: 100}
			if archive {
				opts.journalDir = dir
			}
			input, writer := io.Pipe()
			defer input.Close()
			defer writer.Close()
			live := make(chan struct{})
			release := make(chan struct{})
			defer close(release)
			go func() {
				writer.Write(streamBytes(t, records[:4]))
				<-release
			}()
			var events []streamReceipt
			done := make(chan struct{})
			var result streamReceipt
			var receiveErr error
			go func() {
				defer close(done)
				result, receiveErr = receiveStream(input, opts, func(r streamReceipt) error {
					events = append(events, r)
					if r.RecordKind == wire.KindWindow {
						close(live)
					}
					return nil
				})
			}()
			select {
			case <-live:
			case <-time.After(3 * time.Second):
				t.Fatal("window was not emitted while producer was blocked")
			}
			if _, err := writer.Write(streamBytes(t, records[4:])); err != nil {
				t.Fatal(err)
			}
			writer.Close()
			select {
			case <-done:
			case <-time.After(3 * time.Second):
				t.Fatal("sink did not finish")
			}
			if receiveErr != nil || !result.DeliveryComplete || result.Records != 5 || result.Bytes != uint64(len(streamBytes(t, records))) {
				t.Fatalf("receipt=%+v error=%v", result, receiveErr)
			}
			if result.Process != "9007199254740993" || result.Generation != "9223372036854775815" || len(events) != 4 {
				t.Fatalf("identity/events changed: %+v, %d events", result, len(events))
			}
			if !archive {
				if _, err := os.Stat(dir); !os.IsNotExist(err) {
					t.Fatalf("default sink created an archive: %v", err)
				}
				return
			}
			paths, err := filepath.Glob(filepath.Join(dir, "*.journal"))
			if err != nil || len(paths) != 1 {
				t.Fatalf("archive paths=%v error=%v", paths, err)
			}
			got, err := os.ReadFile(paths[0])
			if err != nil || !bytes.Equal(got, streamBytes(t, records)) {
				t.Fatalf("archive differs from stream: %v", err)
			}
			if _, err := receiveStream(bytes.NewReader(streamBytes(t, records)), opts, func(streamReceipt) error { return nil }); err == nil {
				t.Fatal("second stream overwrote an existing archive")
			}
		})
	}
}

func TestStreamSinkRefusesIncomplete(t *testing.T) {
	for _, name := range []string{"missing-final", "gap", "identity", "after-final", "no-capability", "state", "record-limit", "journal-limit", "truncated", "kind"} {
		t.Run(name, func(t *testing.T) {
			r := streamFixture(t)
			opts := sinkOptions{maxBytes: 1 << 20, maxRecords: 100}
			switch name {
			case "missing-final":
				r = r[:4]
			case "gap":
				r[4].Sequence++
			case "identity":
				r[3].Generation++
			case "after-final":
				extra := r[3]
				extra.Sequence = 6
				r = append(r, extra)
			case "no-capability":
				r[1].Kind = wire.KindFailure
			case "state":
				r[4].Payload = []byte(`{}`)
			case "record-limit":
				opts.maxRecords = 4
			case "journal-limit":
				opts.journalDir = t.TempDir()
				opts.maxBytes = 80
			case "kind":
				r[2].Kind = 65535
			}
			b := streamBytes(t, r)
			if name == "truncated" {
				b = b[:len(b)-1]
			}
			got, err := receiveStream(bytes.NewReader(b), opts, func(streamReceipt) error { return nil })
			if err == nil || got.DeliveryComplete {
				t.Fatalf("incomplete stream accepted: receipt=%+v error=%v", got, err)
			}
		})
	}
}

// startStreamSinkTest owns both pipe ends and joins the sink. A startup error
// must reach the greeting reader rather than remain hidden in a buffered done.
func startStreamSinkTest(t *testing.T, socket string) (*io.PipeReader, <-chan error, context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	out, writer := io.Pipe()
	done := make(chan error, 1)
	go func() {
		err := serveStreamSink(ctx, socket, 1, time.Second, sinkOptions{maxRecords: 100}, writer)
		writer.CloseWithError(err)
		done <- err
		close(done)
	}()
	watchdog := time.AfterFunc(5*time.Second, func() {
		cancel()
		out.CloseWithError(context.DeadlineExceeded)
		writer.CloseWithError(context.DeadlineExceeded)
	})
	t.Cleanup(func() {
		watchdog.Stop()
		cancel()
		out.Close()
		writer.Close()
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Error("sink goroutine did not finish after fixture cleanup")
		}
	})
	return out, done, cancel
}

func TestStreamSinkStartupError(t *testing.T) {
	socket := filepath.Join(t.TempDir(), "missing", "sink")
	out, done, _ := startStreamSinkTest(t, socket)
	var event streamReceipt
	err := json.NewDecoder(out).Decode(&event)
	if err == nil || !strings.Contains(err.Error(), "listen for stream") {
		t.Fatalf("greeting did not retain startup error: %v", err)
	}
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "listen for stream") {
			t.Fatalf("sink startup result: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("failed startup did not finish")
	}
}

func TestStreamSinkConnectionLimitAndCancel(t *testing.T) {
	dir, err := os.MkdirTemp("", "sink-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	socket := filepath.Join(dir, "s")
	out, done, cancel := startStreamSinkTest(t, socket)
	d := json.NewDecoder(out)
	var event streamReceipt
	if err := d.Decode(&event); err != nil || event.Kind != "listening" {
		t.Fatalf("sink did not start: %v, %+v", err, event)
	}
	c1, err := net.Dial("unix", socket)
	if err != nil {
		t.Fatal(err)
	}
	defer c1.Close()
	// Receiving bootstrap proves the first stream was admitted before the
	// second connects, so the limit assertion is independent of scheduling.
	if _, err := c1.Write(streamBytes(t, streamFixture(t)[:1])); err != nil {
		t.Fatal(err)
	}
	if err := d.Decode(&event); err != nil || event.RecordKind != wire.KindBootstrap {
		t.Fatalf("first connection: %v, %+v", err, event)
	}
	c2, err := net.Dial("unix", socket)
	if err != nil {
		t.Fatal(err)
	}
	defer c2.Close()
	if err := d.Decode(&event); err != nil || event.Kind != "rejected" {
		t.Fatalf("connection limit not enforced: %v, %+v", err, event)
	}
	cancel()
	if err := d.Decode(&event); err != nil || event.Kind != "delivery" || event.DeliveryComplete {
		t.Fatalf("cancelled stream: %v, %+v", err, event)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("sink shutdown did not close its active connection")
	}
}

func TestStreamEnvironment(t *testing.T) {
	original := []string{"LD_PRELOAD=/old.so", "CUDAPROF_TRANSPORT=/old", "OTHER=value"}
	for _, mode := range []string{injectModePreload, injectModeCUDA} {
		got, session, err := streamEnvironment(original, "/sink.sock", "/agent.so", mode)
		if err != nil {
			t.Fatal(err)
		}
		id, err := hex.DecodeString(session)
		if err != nil || len(id) != 16 || lookupEnv(got, "CUDAPROF_STREAM") != "/sink.sock" || lookupEnv(got, "CUDAPROF_SESSION") != session {
			t.Fatalf("stream environment=%v session=%q error=%v", got, session, err)
		}
		if mode == injectModePreload && lookupEnv(got, "LD_PRELOAD") != "/agent.so:/old.so" || mode == injectModeCUDA && lookupEnv(got, "CUDA_INJECTION64_PATH") != "/agent.so" {
			t.Fatalf("injection environment=%v", got)
		}
		if lookupEnv(got, "CUDAPROF_MODULES") != "0" || lookupEnv(got, "OTHER") != "value" {
			t.Fatalf("stream enabled code capture or lost environment: %v", got)
		}
		fileEnv := captureEnvironment(captureOptions{Env: got}, "new-session", "/new")
		if lookupEnv(fileEnv, "CUDAPROF_STREAM") != "" || lookupEnv(fileEnv, "CUDAPROF_TRANSPORT") != "/new" {
			t.Fatal("nested file capture inherited streaming")
		}
	}
	if !reflect.DeepEqual(original, []string{"LD_PRELOAD=/old.so", "CUDAPROF_TRANSPORT=/old", "OTHER=value"}) {
		t.Fatal("caller environment mutated")
	}
	if _, _, err := streamEnvironment([]string{"CUDAPROF_MODULES=1"}, "/s", "/a", injectModePreload); err == nil || !strings.Contains(err.Error(), "module") {
		t.Fatal("unsupported opt-in code capture was silently ignored")
	}
}
