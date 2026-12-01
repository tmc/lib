package telemetry

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"time"
)

const podResourcesSocket = "/var/lib/kubelet/pod-resources/podresources.sock"

// ReadKubeletPodResources lists current allocations on a local kubelet socket.
// An empty socket uses the standard kubelet path.
func ReadKubeletPodResources(ctx context.Context, socket string, snapshot EntitySnapshot) ([]PodResourceAllocation, error) {
	if err := snapshot.assignment("kubelet_podresources_v1").Validate(); err != nil {
		return nil, err
	}
	if socket == "" {
		socket = podResourcesSocket
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var dial net.Dialer
	c, err := dial.DialContext(ctx, "unix", socket)
	if err != nil {
		return nil, fmt.Errorf("podresources: dial: %w", err)
	}
	defer c.Close()
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	b := bufio.NewWriter(c)
	b.WriteString("PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n")
	// Disable the peer's HPACK dynamic table and advertise a 4 MiB stream window.
	writeH2(b, 4, 0, 0, []byte{0, 1, 0, 0, 0, 0, 0, 4, 0, 64, 0, 0})
	writeH2(b, 8, 0, 0, []byte{0, 64, 0, 0})
	headers := []byte{0x83, 0x86, 0x04}
	headers = appendHpackString(headers, "/v1.PodResourcesLister/List")
	headers = appendHpackString(append(headers, 0x01), "localhost")
	headers = appendHpackString(append(headers, 0x0f, 0x10), "application/grpc")
	headers = appendHpackString(appendHpackString(append(headers, 0), "te"), "trailers")
	writeH2(b, 1, 4, 1, headers)
	writeH2(b, 0, 1, 1, make([]byte, 5))
	if err := b.Flush(); err != nil {
		return nil, err
	}
	payload, err := readPodResourcesStream(c, b)
	if err != nil {
		return nil, fmt.Errorf("podresources: list: %w", err)
	}
	return decodePodResources(payload, snapshot)
}

func appendHpackString(b []byte, s string) []byte { return append(append(b, byte(len(s))), s...) }

func writeH2(w *bufio.Writer, kind, flags byte, stream uint32, payload []byte) {
	n := len(payload)
	h := []byte{byte(n >> 16), byte(n >> 8), byte(n), kind, flags, 0, 0, 0, 0}
	binary.BigEndian.PutUint32(h[5:], stream)
	w.Write(h)
	w.Write(payload)
}

func readPodResourcesStream(r io.Reader, w *bufio.Writer) ([]byte, error) {
	var data, headers []byte
	var pending, receivedSettings, okHTTP, endStream bool
	for frames := 0; frames < 8192; frames++ {
		var h [9]byte
		if _, err := io.ReadFull(r, h[:]); err != nil {
			return nil, err
		}
		n := int(h[0])<<16 | int(h[1])<<8 | int(h[2])
		stream := binary.BigEndian.Uint32(h[5:]) & 0x7fffffff
		kind, flags := h[3], h[4]
		if n > 16384 || (pending && (kind != 9 || stream != 1)) || (!receivedSettings && (kind != 4 || flags&1 != 0)) {
			return nil, fmt.Errorf("invalid HTTP/2 frame")
		}
		p := make([]byte, n)
		if _, err := io.ReadFull(r, p); err != nil {
			return nil, err
		}
		switch kind {
		case 4:
			if stream != 0 || len(p)%6 != 0 || (flags&1 != 0 && len(p) != 0) {
				return nil, fmt.Errorf("invalid settings")
			}
			receivedSettings = true
			if flags&1 == 0 {
				writeH2(w, 4, 1, 0, nil)
			}
		case 6:
			if stream != 0 || len(p) != 8 {
				return nil, fmt.Errorf("invalid ping")
			}
			if flags&1 == 0 {
				writeH2(w, 6, 1, 0, p)
			}
		case 3, 7:
			return nil, fmt.Errorf("HTTP/2 stream closed")
		case 0, 1, 9:
			if stream != 1 {
				return nil, fmt.Errorf("unexpected HTTP/2 stream")
			}
			if kind != 9 && flags&8 != 0 {
				if len(p) == 0 || int(p[0]) >= len(p) {
					return nil, fmt.Errorf("invalid padding")
				}
				p = p[1 : len(p)-int(p[0])]
			}
			if kind == 1 && flags&32 != 0 {
				if len(p) < 5 {
					return nil, fmt.Errorf("invalid priority")
				}
				p = p[5:]
			}
			if kind == 0 {
				if !okHTTP || flags&1 != 0 || len(data)+len(p) > 4<<20 {
					return nil, fmt.Errorf("invalid gRPC data")
				}
				data = append(data, p...)
			} else {
				if kind == 1 {
					headers = headers[:0]
					endStream = flags&1 != 0
				}
				if kind == 9 && !pending {
					return nil, fmt.Errorf("unexpected continuation")
				}
				if len(headers)+len(p) > 64<<10 {
					return nil, fmt.Errorf("headers too large")
				}
				headers = append(headers, p...)
				if kind == 1 {
					pending = flags&4 == 0
				}
				if flags&4 == 0 {
					continue
				}
				pending = false
				httpOK, grpcOK, err := podResourcesHeaders(headers)
				if err != nil {
					return nil, err
				}
				okHTTP = okHTTP || httpOK
				// END_STREAM lives on HEADERS even if the block uses CONTINUATION.
				if endStream {
					if !okHTTP || !grpcOK || len(data) < 5 || data[0] != 0 || int(binary.BigEndian.Uint32(data[1:5])) != len(data)-5 {
						return nil, fmt.Errorf("invalid unary gRPC response")
					}
					return data[5:], nil
				}
				if !okHTTP {
					return nil, fmt.Errorf("missing successful HTTP status")
				}
			}
		}
		if err := w.Flush(); err != nil {
			return nil, err
		}
	}
	return nil, fmt.Errorf("too many HTTP/2 frames")
}

func hpackInt(p []byte, bits uint) (uint64, []byte, error) {
	if len(p) == 0 {
		return 0, nil, io.ErrUnexpectedEOF
	}
	mask := uint64(1<<bits) - 1
	n := uint64(p[0]) & mask
	p = p[1:]
	if n < mask {
		return n, p, nil
	}
	for shift := uint(0); len(p) > 0 && shift < 56; shift += 7 {
		b := p[0]
		p = p[1:]
		n += uint64(b&127) << shift
		if b&128 == 0 {
			return n, p, nil
		}
	}
	return 0, nil, fmt.Errorf("invalid HPACK integer")
}

func hpackString(p []byte) (string, bool, []byte, error) {
	n, rest, err := hpackInt(p, 7)
	if err != nil || n > uint64(len(rest)) {
		return "", false, nil, fmt.Errorf("invalid HPACK string")
	}
	return string(rest[:n]), p[0]&128 != 0, rest[n:], nil
}

func podResourcesHeaders(p []byte) (httpOK, grpcOK bool, err error) {
	// Only status fields need interpretation. This is the RFC 7541 Huffman
	// representation of grpc-status, including the terminal EOS padding bits.
	const grpcStatusHuffman = "\x9a\xca\xc8\xb2\x12\x34\xda\x8f"
	haveGRPC := false
	for len(p) > 0 {
		prefix := p[0]
		if prefix&128 != 0 || prefix&224 == 32 {
			bits := uint(7)
			if prefix&128 == 0 {
				bits = 5
			}
			var n uint64
			n, p, err = hpackInt(p, bits)
			if err != nil {
				return false, false, err
			}
			if bits == 5 && n != 0 || bits == 7 && (n == 0 || n > 61) {
				return false, false, fmt.Errorf("unexpected HPACK index")
			}
			if bits == 7 && n >= 8 && n <= 14 {
				if n != 8 {
					return false, false, fmt.Errorf("unsuccessful HTTP status")
				}
				httpOK = true
			}
			continue
		}
		bits := uint(4)
		if prefix&64 != 0 {
			bits = 6
		}
		var index uint64
		index, p, err = hpackInt(p, bits)
		if err != nil {
			return false, false, err
		}
		if index > 61 {
			return false, false, fmt.Errorf("unexpected HPACK name index")
		}
		var name string
		var encoded bool
		if index == 0 {
			name, encoded, p, err = hpackString(p)
			if err != nil {
				return false, false, err
			}
		}
		var value string
		var compressed bool
		value, compressed, p, err = hpackString(p)
		if err != nil {
			return false, false, err
		}
		switch {
		case (!encoded && name == "grpc-status") || (encoded && name == grpcStatusHuffman):
			if haveGRPC || (!compressed && value != "0") || (compressed && value != "\x07") {
				return false, false, fmt.Errorf("unsuccessful gRPC status")
			}
			haveGRPC, grpcOK = true, true
		case index >= 8 && index <= 14 || (!encoded && name == ":status"):
			if (!compressed && value != "200") || (compressed && value != "\x10\x01") {
				return false, false, fmt.Errorf("unsuccessful HTTP status")
			}
			httpOK = true
		}
	}
	return httpOK, grpcOK, nil
}

func decodePodResources(b []byte, snapshot EntitySnapshot) ([]PodResourceAllocation, error) {
	var out []PodResourceAllocation
	message := func(b []byte, field int, visit func([]byte) error) error {
		return walkProto(b, func(n, wire int, v []byte) error {
			if n != field {
				return nil
			}
			if wire != 2 {
				return fmt.Errorf("podresources: wrong wire type")
			}
			return visit(v)
		})
	}
	err := message(b, 1, func(pod []byte) error {
		strings, err := protoStrings(pod, 1, 2)
		if err != nil {
			return err
		}
		return message(pod, 3, func(container []byte) error {
			names, err := protoStrings(container, 1)
			if err != nil {
				return err
			}
			return message(container, 2, func(device []byte) error {
				resource, err := protoStrings(device, 1)
				if err != nil {
					return err
				}
				var ids []string
				seen := make(map[string]bool)
				err = message(device, 2, func(id []byte) error {
					if len(id) == 0 || len(ids) >= entityMaxRecords || seen[string(id)] {
						return fmt.Errorf("podresources: invalid device ID")
					}
					seen[string(id)] = true
					ids = append(ids, string(id))
					return nil
				})
				if err != nil {
					return err
				}
				if strings[0] == "" || strings[1] == "" || names[0] == "" || resource[0] == "" || len(ids) == 0 || len(out) >= entityMaxRecords {
					return fmt.Errorf("podresources: invalid allocation")
				}
				out = append(out, PodResourceAllocation{strings[1], strings[0], names[0], resource[0], ids, snapshot})
				return nil
			})
		})
	})
	return out, err
}

func protoStrings(b []byte, fields ...int) ([]string, error) {
	out := make([]string, len(fields))
	err := walkProto(b, func(n, wire int, v []byte) error {
		for i, f := range fields {
			if f == n {
				if wire != 2 || out[i] != "" {
					return fmt.Errorf("podresources: invalid string field")
				}
				out[i] = string(v)
			}
		}
		return nil
	})
	return out, err
}
