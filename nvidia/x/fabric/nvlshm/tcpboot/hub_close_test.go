package tcpboot

import (
	"bufio"
	"fmt"
	"net"
	"testing"
	"time"
)

func TestHubCloseIdempotentAndClosesConns(t *testing.T) {
	addr := freeAddr(t)
	h, err := newHub(addr, 2)
	if err != nil {
		t.Fatal(err)
	}
	conn, err := net.Dial("tcp", addr)
	if err != nil {
		h.close()
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := fmt.Fprintf(conn, "hello 0\n"); err != nil {
		h.close()
		t.Fatal(err)
	}
	// Wait for the hub to register the connection.
	deadline := time.Now().Add(5 * time.Second)
	for {
		h.mu.Lock()
		ok := h.conns[0] != nil
		h.mu.Unlock()
		if ok {
			break
		}
		if time.Now().After(deadline) {
			h.close()
			t.Fatal("hub did not register connection")
		}
		time.Sleep(time.Millisecond)
	}
	h.close()
	h.close() // must not panic

	conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := bufio.NewReader(conn).ReadByte(); err == nil {
		t.Fatal("read succeeded after hub close")
	} else if ne, ok := err.(net.Error); ok && ne.Timeout() {
		t.Fatalf("hub left connection open: %v", err)
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		t.Fatalf("listener not released: %v", err)
	}
	ln.Close()
}
