package ncclx_test

import (
	"bufio"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"io"
	"net"
	"os"
	"time"
)

func ExampleReadRAS() {
	f, err := os.Open("testdata/status.json")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	s, err := ncclx.ReadRAS(f, ncclx.RASLimits{})
	if err != nil {
		panic(err)
	}
	fmt.Println(s.Version, s.Communicators[0].MissingRanksCount)
	// Output: 2.29.1 1
}

func ExampleRASClient() {
	c := ncclx.RASClient{Address: "127.0.0.1:28028"}
	// Merely constructing a client opens no connection. Set a positive Timeout
	// before calling Status with the address explicitly chosen by the caller.
	fmt.Println(c.Address)
	// Output: 127.0.0.1:28028
}

func ExampleRASClient_Status() {
	// A loopback protocol fixture, not a running NCCL job.
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		panic(err)
	}
	defer listener.Close()
	body, err := os.ReadFile("testdata/status.json")
	if err != nil {
		panic(err)
	}
	done := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			done <- err
			return
		}
		defer conn.Close()
		conn.SetDeadline(time.Now().Add(time.Second))
		r := bufio.NewReader(conn)
		for _, reply := range []string{"SERVER PROTOCOL 2\n", "OK\n", "OK\n"} {
			if _, err := r.ReadString('\n'); err != nil {
				done <- err
				return
			}
			if _, err := io.WriteString(conn, reply); err != nil {
				done <- err
				return
			}
		}
		if _, err := r.ReadString('\n'); err != nil {
			done <- err
			return
		}
		_, err = conn.Write(body)
		done <- err
	}()
	c := ncclx.RASClient{Address: listener.Addr().String(), Timeout: time.Second}
	s, err := c.Status(context.Background())
	if err != nil {
		panic(err)
	}
	if err := <-done; err != nil {
		panic(err)
	}
	fmt.Println(s.Version)
	// Output: 2.29.1
}

func ExampleRASLimits() {
	l := ncclx.RASLimits{Bytes: 1 << 20, Line: 16 << 10, Records: 1024}
	fmt.Println(l.Records)
	// Output: 1024
}

func ExampleRASStatus() {
	s := ncclx.RASStatus{Version: "2.29.1"}
	fmt.Println(s.Version)
	// Output: 2.29.1
}

func ExampleRASCommunicator() {
	c := ncclx.RASCommunicator{Size: 2, RanksCount: 1, MissingRanksCount: 1}
	fmt.Println(c.Size, c.MissingRanksCount)
	// Output: 2 1
}

func ExampleRASRank() {
	r := ncclx.RASRank{Rank: 0, Counts: map[string]uint64{"AllReduce": 3}}
	fmt.Println(r.Rank, r.Counts["AllReduce"])
	// Output: 0 3
}

func ExampleRASRankStatus() {
	s := ncclx.RASRankStatus{AsyncError: 6}
	fmt.Println(s.AsyncError)
	// Output: 6
}

func ExampleRASMissingRank() {
	r := ncclx.RASMissingRank{Rank: 1, Status: ncclx.RASMissingStatus{Unresponsive: true}}
	fmt.Println(r.Rank, r.Status.Unresponsive)
	// Output: 1 true
}

func ExampleRASMissingStatus() {
	s := ncclx.RASMissingStatus{Unresponsive: true, ConsideredDead: false}
	fmt.Println(s.Unresponsive, s.ConsideredDead)
	// Output: true false
}

func ExampleRASCollection() {
	c := ncclx.RASCollection{Timeouts: 2}
	fmt.Println(c.Timeouts)
	// Output: 2
}
