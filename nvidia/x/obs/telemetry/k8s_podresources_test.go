package telemetry

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"
	"time"
)

func TestReadKubeletPodResources(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("requires Unix sockets")
	}
	fixture := func(field int, s string) []byte { return protoBytes(nil, field, []byte(s)) }
	d := append(fixture(1, "nvidia.com/gpu"), fixture(2, "GPU-a")...)
	c := protoBytes(fixture(1, "app"), 2, d)
	p := protoBytes(append(fixture(1, "pod"), fixture(2, "ns")...), 3, c)
	payload := protoBytes(nil, 1, p)
	for _, test := range []struct {
		name      string
		status    byte
		truncated bool
		wantErr   bool
	}{
		{"ok", 7, false, false}, {"grpc-error", 15, false, true}, {"truncated", 7, true, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			ln := c2UnixListener(t)
			socket := ln.Addr().String()
			server := make(chan error, 1)
			go func() {
				stream, err := ln.Accept()
				if err != nil {
					server <- err
					return
				}
				defer stream.Close()
				stream.SetDeadline(time.Now().Add(3 * time.Second))
				preface := make([]byte, 24)
				if _, err = io.ReadFull(stream, preface); err != nil {
					server <- err
					return
				}
				if string(preface) != "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" {
					t.Error("bad preface")
				}
				for _, kind := range []byte{4, 8, 1, 0} {
					var h [9]byte
					if _, err = io.ReadFull(stream, h[:]); err != nil {
						server <- err
						return
					}
					b := make([]byte, int(h[0])<<16|int(h[1])<<8|int(h[2]))
					if _, err = io.ReadFull(stream, b); err != nil {
						server <- err
						return
					}
					if h[3] != kind || kind == 1 && !bytes.Contains(b, []byte("/v1.PodResourcesLister/List")) || kind == 0 && !bytes.Equal(b, make([]byte, 5)) {
						t.Errorf("bad request frame %v %x", h, b)
					}
				}
				w := bufio.NewWriter(stream)
				writeH2(w, 4, 0, 0, nil)
				if err = w.Flush(); err != nil {
					server <- err
					return
				}
				var ack [9]byte
				if _, err = io.ReadFull(stream, ack[:]); err != nil {
					server <- err
					return
				}
				if ack[3] != 4 || ack[4] != 1 {
					t.Errorf("missing SETTINGS ack: %v", ack)
				}
				writeH2(w, 1, 4, 1, []byte{0x88})
				size := len(payload)
				if test.truncated {
					size++
				}
				frame := append(binary.BigEndian.AppendUint32([]byte{0}, uint32(size)), payload...)
				writeH2(w, 0, 0, 1, frame[:2])
				writeH2(w, 0, 0, 1, frame[2:])
				writeH2(w, 1, 1, 1, []byte{0, 0x88, 0x9a, 0xca, 0xc8})
				writeH2(w, 9, 4, 1, []byte{0xb2, 0x12, 0x34, 0xda, 0x8f, 0x81, test.status})
				server <- w.Flush()
			}()
			s := c2Snapshot()
			got, err := ReadKubeletPodResources(t.Context(), socket, s)
			if err2 := <-server; err2 != nil {
				t.Fatal(err2)
			}
			if (err != nil) != test.wantErr {
				t.Fatalf("got %v, %v", got, err)
			}
			want := []PodResourceAllocation{{"ns", "pod", "app", "nvidia.com/gpu", []string{"GPU-a"}, s}}
			if !test.wantErr && !reflect.DeepEqual(got, want) {
				t.Fatalf("got %+v want %+v", got, want)
			}
		})
	}
}

func c2UnixListener(t *testing.T) net.Listener {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("requires Unix sockets")
	}
	// Use a short name because macOS limits Unix socket paths to 104 bytes.
	dir, err := os.MkdirTemp("", "c2-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Remove(dir) })
	ln, err := net.Listen("unix", filepath.Join(dir, "s"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	return ln
}

func TestPodResourcesStandardHTTP2(t *testing.T) {
	ln := c2UnixListener(t)
	var protocols http.Protocols
	protocols.SetUnencryptedHTTP2(true)
	server := http.Server{Protocols: &protocols, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.ProtoMajor != 2 || r.Method != http.MethodPost || r.URL.Path != "/v1.PodResourcesLister/List" || r.Header.Get("Content-Type") != "application/grpc" || r.Header.Get("Te") != "trailers" {
			t.Errorf("unexpected PodResources request: %s %s %s %v", r.Proto, r.Method, r.URL, r.Header)
		}
		body, err := io.ReadAll(r.Body)
		if err != nil || !bytes.Equal(body, make([]byte, 5)) {
			t.Errorf("body=%x error=%v", body, err)
		}
		w.Header().Set("Content-Type", "application/grpc")
		w.Header().Set("Trailer", "Grpc-Status")
		w.Write(make([]byte, 5))
		w.Header().Set("Grpc-Status", "0")
	})}
	done := make(chan error, 1)
	go func() { done <- server.Serve(ln) }()
	defer func() { server.Close(); <-done }()
	got, err := ReadKubeletPodResources(t.Context(), ln.Addr().String(), c2Snapshot())
	if err != nil || len(got) != 0 {
		t.Fatalf("empty list: %v %v", got, err)
	}
}
