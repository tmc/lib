package disagg

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"
)

type childStartupInfo struct {
	PID         int    `json:"pid"`
	Role        Role   `json:"role"`
	ID          string `json:"id"`
	ControlAddr string `json:"control_addr"`
	KVAddr      string `json:"kv_addr,omitempty"`
}

// TestMain dispatches re-exec'd child OS processes for single-host multi-process
// disaggregated prefill/decode integration tests without introducing skipped
// helper tests.
func TestMain(m *testing.M) {
	switch os.Getenv("DISAGG_HELPER_ROLE") {
	case "prefill":
		if err := runPrefillHelperProcess(); err != nil {
			fmt.Fprintf(os.Stderr, "prefill helper error: %v\n", err)
			os.Exit(2)
		}
		os.Exit(0)
	case "decode":
		if err := runDecodeHelperProcess(); err != nil {
			fmt.Fprintf(os.Stderr, "decode helper error: %v\n", err)
			os.Exit(2)
		}
		os.Exit(0)
	default:
		os.Exit(m.Run())
	}
}

func envIntOr(key string, def int) int {
	v := os.Getenv(key)
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}

func runPrefillHelperProcess() error {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		_, _ = io.Copy(io.Discard, os.Stdin)
		cancel()
	}()

	eng := newDeterministicEngine()
	eng.prefillDelay = time.Duration(envIntOr("DISAGG_PREFILL_DELAY_MS", 0)) * time.Millisecond
	fastPrefix := os.Getenv("DISAGG_FAST_REQ_PREFIX")
	if fastPrefix != "" {
		baseDelay := eng.prefillDelay
		eng.prefillDelay = 0
		eng.onPrefill = func(ctx context.Context, req Request) error {
			if len(req.ID) >= len(fastPrefix) && req.ID[:len(fastPrefix)] == fastPrefix {
				return nil
			}
			select {
			case <-time.After(baseDelay):
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
	}

	var tr KVTransport
	if os.Getenv("DISAGG_MUTANT_SKIP_KV") == "1" {
		tr = &noopSendTransport{}
	} else {
		var err error
		tr, err = NewLoopbackTransport(LoopbackTransportConfig{
			DialOnly:        true,
			TransferTimeout: 5 * time.Second,
		})
		if err != nil {
			return err
		}
	}

	id := os.Getenv("DISAGG_WORKER_ID")
	if id == "" {
		id = "prefill-proc"
	}
	pw, err := NewPrefillWorker(PrefillWorkerConfig{
		ID:          id,
		Engine:      eng,
		Transport:   tr,
		MaxInFlight: envIntOr("DISAGG_MAX_INFLIGHT", 0),
	})
	if err != nil {
		return err
	}
	defer pw.Close()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	srv := &http.Server{Handler: pw.Handler()}
	go func() {
		<-ctx.Done()
		shutCtx, shutCancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer shutCancel()
		_ = srv.Shutdown(shutCtx)
	}()

	info := childStartupInfo{
		PID:         os.Getpid(),
		Role:        RolePrefill,
		ID:          id,
		ControlAddr: "http://" + ln.Addr().String(),
	}
	if err := json.NewEncoder(os.Stdout).Encode(info); err != nil {
		return err
	}

	err = srv.Serve(ln)
	if err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func runDecodeHelperProcess() error {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		_, _ = io.Copy(io.Discard, os.Stdin)
		cancel()
	}()

	eng := newDeterministicEngine()
	eng.decodeDelay = time.Duration(envIntOr("DISAGG_DECODE_STEP_MS", 0)) * time.Millisecond

	id := os.Getenv("DISAGG_WORKER_ID")
	if id == "" {
		id = "decode-proc"
	}
	ttl := time.Duration(envIntOr("DISAGG_RESERVATION_TTL_MS", 15000)) * time.Millisecond
	dw, err := NewDecodeWorker(DecodeWorkerConfig{
		ID:             id,
		Engine:         eng,
		MaxActive:      envIntOr("DISAGG_MAX_ACTIVE", 8),
		ReservationTTL: ttl,
	})
	if err != nil {
		return err
	}
	dw.Start(ctx)
	defer dw.Close()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	srv := &http.Server{Handler: dw.Handler()}
	go func() {
		<-ctx.Done()
		shutCtx, shutCancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer shutCancel()
		_ = srv.Shutdown(shutCtx)
	}()

	info := childStartupInfo{
		PID:         os.Getpid(),
		Role:        RoleDecode,
		ID:          id,
		ControlAddr: "http://" + ln.Addr().String(),
		KVAddr:      dw.KVAddr(),
	}
	if err := json.NewEncoder(os.Stdout).Encode(info); err != nil {
		return err
	}

	err = srv.Serve(ln)
	if err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

type workerProcess struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	info   childStartupInfo
	exited chan error
}

func spawnWorkerProcess(t *testing.T, role Role, id string, extraEnv ...string) *workerProcess {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	cmd := exec.Command(exe)
	cmd.Env = append(os.Environ(),
		"DISAGG_HELPER_ROLE="+string(role),
		"DISAGG_WORKER_ID="+id,
	)
	cmd.Env = append(cmd.Env, extraEnv...)
	cmd.Stderr = os.Stderr

	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatalf("StdinPipe: %v", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("StdoutPipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start %s process: %v", role, err)
	}

	lineCh := make(chan string, 1)
	errCh := make(chan error, 1)
	go func() {
		sc := bufio.NewScanner(stdout)
		if sc.Scan() {
			lineCh <- sc.Text()
			return
		}
		if err := sc.Err(); err != nil {
			errCh <- err
			return
		}
		errCh <- io.EOF
	}()

	var line string
	select {
	case line = <-lineCh:
	case err := <-errCh:
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("%s worker exited before startup banner: %v", role, err)
	case <-time.After(10 * time.Second):
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("%s worker startup timed out", role)
	}

	var info childStartupInfo
	if err := json.Unmarshal([]byte(line), &info); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("parse %s startup banner %q: %v", role, line, err)
	}

	wp := &workerProcess{
		cmd:    cmd,
		stdin:  stdin,
		info:   info,
		exited: make(chan error, 1),
	}
	go func() {
		wp.exited <- cmd.Wait()
	}()

	t.Cleanup(func() {
		_ = wp.stdin.Close()
		select {
		case <-wp.exited:
		case <-time.After(3 * time.Second):
			_ = wp.cmd.Process.Kill()
			<-wp.exited
		}
	})
	return wp
}

func fetchWorkerStatus(t *testing.T, controlAddr string) WorkerStatus {
	t.Helper()
	resp, err := http.Get(controlAddr + pathStatus)
	if err != nil {
		t.Fatalf("GET %s/status: %v", controlAddr, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("GET %s/status status %d: %s", controlAddr, resp.StatusCode, body)
	}
	var st WorkerStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatalf("decode WorkerStatus: %v", err)
	}
	return st
}

// startOneByteCorruptingProxy accepts a framed KV transfer on 127.0.0.1:0,
// flips 1 byte inside the KV payload on the wire, forwards it to targetAddr,
// and relays the receiver's binary ack back to the sender.
func startOneByteCorruptingProxy(t *testing.T, targetAddr string) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("corrupting proxy listen: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })

	go func() {
		for {
			inConn, err := ln.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				defer c.Close()
				var hdr [frameHeaderSize]byte
				if _, err := io.ReadFull(c, hdr[:]); err != nil {
					return
				}
				metaLen := binary.BigEndian.Uint32(hdr[8:12])
				dataLen := binary.BigEndian.Uint64(hdr[12:20])
				meta := make([]byte, metaLen)
				if _, err := io.ReadFull(c, meta); err != nil {
					return
				}
				data := make([]byte, dataLen)
				if _, err := io.ReadFull(c, data); err != nil {
					return
				}
				// Planted 1-byte KV payload corruption on the wire.
				data[len(data)/2] ^= 0x01

				outConn, err := net.DialTimeout("tcp", targetAddr, 2*time.Second)
				if err != nil {
					return
				}
				defer outConn.Close()
				if err := writeAll(outConn, hdr[:]); err != nil {
					return
				}
				if err := writeAll(outConn, meta); err != nil {
					return
				}
				if err := writeAll(outConn, data); err != nil {
					return
				}
				_, _ = io.Copy(c, outConn)
			}(inConn)
		}
	}()
	return ln.Addr().String()
}

// TestTwoProcessLoopbackPD spawns separate Prefill and Decode OS processes
// communicating over real localhost TCP sockets orchestrated by Router, and
// verifies parity, decode-step isolation, corruption detection, SIGKILL slot
// recovery, decode backpressure, oversized frame refusal, and routing mutants.
func TestTwoProcessLoopbackPD(t *testing.T) {
	t.Run("BitExactParityAndConcurrency", func(t *testing.T) {
		prefillProc := spawnWorkerProcess(t, RolePrefill, "p-os-0", "DISAGG_MAX_INFLIGHT=8")
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-os-0", "DISAGG_MAX_ACTIVE=16")

		if prefillProc.info.PID == os.Getpid() || decodeProc.info.PID == os.Getpid() || prefillProc.info.PID == decodeProc.info.PID {
			t.Fatalf("expected 3 distinct OS PIDs: parent=%d prefill=%d decode=%d",
				os.Getpid(), prefillProc.info.PID, decodeProc.info.PID)
		}

		router := NewRouter(RouterConfig{})
		if err := router.RegisterWorker(WorkerInfo{
			ID: prefillProc.info.ID, ControlAddr: prefillProc.info.ControlAddr, Role: RolePrefill, MaxActive: 16,
		}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: decodeProc.info.KVAddr, Role: RoleDecode, MaxActive: 16,
		}); err != nil {
			t.Fatal(err)
		}

		const numReqs = 12
		var wg sync.WaitGroup
		for i := range numReqs {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				prompt := make([]int32, 4+idx%5)
				for j := range prompt {
					prompt[j] = int32(100 + idx*7 + j)
				}
				req := Request{
					ID:           fmt.Sprintf("p2-req-%d", idx),
					PromptTokens: prompt,
					MaxTokens:    6 + idx%3,
				}
				wantTokens, wantSum, wantBytes := colocatedReference(t, newDeterministicEngine(), req)

				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer cancel()

				var (
					res GenerateResult
					err error
				)
				if idx%2 == 0 {
					res, err = router.Generate(ctx, req)
				} else {
					var streamed []int32
					res, err = router.GenerateStream(ctx, req, func(tok int32) error {
						streamed = append(streamed, tok)
						return nil
					})
					if err == nil && !slices.Equal(streamed, wantTokens) {
						t.Errorf("req %s streamed tokens = %v, want %v", req.ID, streamed, wantTokens)
					}
				}
				if err != nil {
					t.Errorf("req %s failed: %v", req.ID, err)
					return
				}
				if !slices.Equal(res.Tokens, wantTokens) {
					t.Errorf("req %s tokens = %v, want %v", req.ID, res.Tokens, wantTokens)
				}
				if res.Checksum != wantSum || res.TransferBytes != wantBytes {
					t.Errorf("req %s KV metadata = (sum=%#x bytes=%d), want (sum=%#x bytes=%d)",
						req.ID, res.Checksum, res.TransferBytes, wantSum, wantBytes)
				}
			}(i)
		}
		wg.Wait()

		st := router.Stats()
		if st.PrefillRequests != numReqs || st.DecodeRequests != numReqs || st.HandoffBytes <= 0 ||
			st.FailedHandoffs != 0 || st.ActivePrefill != 0 || st.ActiveDecode != 0 {
			t.Fatalf("unexpected router stats: %+v", st)
		}
		dStatus := fetchWorkerStatus(t, decodeProc.info.ControlAddr)
		if dStatus.Active != 0 || dStatus.TotalRequests != numReqs || dStatus.TotalTransferBytes != st.HandoffBytes {
			t.Fatalf("unexpected decode OS worker status: %+v", dStatus)
		}
	})

	t.Run("DecodeStepIsolation", func(t *testing.T) {
		// Prefill process runs heavy 220ms prefills serialized (MaxInFlight=1),
		// except the initial "dec-" request enters decode immediately so we can
		// observe decode progress concurrently with a 3-request prefill burst (~660ms).
		prefillProc := spawnWorkerProcess(t, RolePrefill, "p-iso",
			"DISAGG_PREFILL_DELAY_MS=220",
			"DISAGG_FAST_REQ_PREFIX=dec-",
			"DISAGG_MAX_INFLIGHT=1",
		)
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-iso",
			"DISAGG_DECODE_STEP_MS=6",
			"DISAGG_MAX_ACTIVE=8",
		)

		router := NewRouter(RouterConfig{})
		if err := router.RegisterWorker(WorkerInfo{
			ID: prefillProc.info.ID, ControlAddr: prefillProc.info.ControlAddr, Role: RolePrefill, MaxActive: 16,
		}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: decodeProc.info.KVAddr, Role: RoleDecode, MaxActive: 8,
		}); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()

		firstTokenSeen := make(chan struct{})
		var firstOnce sync.Once
		decDoneTime := make(chan time.Time, 1)
		decErr := make(chan error, 1)

		decReq := Request{ID: "dec-active", PromptTokens: []int32{1, 2, 3, 4}, MaxTokens: 12}
		go func() {
			var got []int32
			_, err := router.GenerateStream(ctx, decReq, func(tok int32) error {
				firstOnce.Do(func() { close(firstTokenSeen) })
				got = append(got, tok)
				return nil
			})
			decDoneTime <- time.Now()
			if err != nil {
				decErr <- err
				return
			}
			want, _, _ := colocatedReference(t, newDeterministicEngine(), decReq)
			if !slices.Equal(got, want) {
				decErr <- fmt.Errorf("decode stream tokens %v != %v", got, want)
				return
			}
			decErr <- nil
		}()

		// Wait until dec-active has finished prefill and is actively stepping on
		// the Decode OS process, then saturate the Prefill OS process with a burst.
		<-firstTokenSeen

		burstDoneTime := make(chan time.Time, 1)
		burstErr := make(chan error, 3)
		var burstWG sync.WaitGroup
		for i := range 3 {
			burstWG.Add(1)
			go func(idx int) {
				defer burstWG.Done()
				req := Request{
					ID:           fmt.Sprintf("burst-%d", idx),
					PromptTokens: []int32{50, 60, 70, int32(idx)},
					MaxTokens:    3,
				}
				res, err := router.Generate(ctx, req)
				if err != nil {
					burstErr <- err
					return
				}
				want, _, _ := colocatedReference(t, newDeterministicEngine(), req)
				if !slices.Equal(res.Tokens, want) {
					burstErr <- fmt.Errorf("burst-%d tokens %v != %v", idx, res.Tokens, want)
					return
				}
				burstErr <- nil
			}(i)
		}
		go func() {
			burstWG.Wait()
			burstDoneTime <- time.Now()
		}()

		dFinished := <-decDoneTime
		if err := <-decErr; err != nil {
			t.Fatalf("active decode failed: %v", err)
		}
		bFinished := <-burstDoneTime
		for range 3 {
			if err := <-burstErr; err != nil {
				t.Fatalf("prefill burst failed: %v", err)
			}
		}
		if !dFinished.Before(bFinished) {
			t.Fatalf("active decode finished at %v, NOT before saturated prefill burst at %v", dFinished, bFinished)
		}
	})

	t.Run("OneByteWireCorruptionCaught", func(t *testing.T) {
		prefillProc := spawnWorkerProcess(t, RolePrefill, "p-corrupt")
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-corrupt", "DISAGG_MAX_ACTIVE=4")
		proxyAddr := startOneByteCorruptingProxy(t, decodeProc.info.KVAddr)

		router := NewRouter(RouterConfig{})
		if err := router.RegisterWorker(WorkerInfo{
			ID: prefillProc.info.ID, ControlAddr: prefillProc.info.ControlAddr, Role: RolePrefill,
		}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: proxyAddr, Role: RoleDecode, MaxActive: 4,
		}); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, err := router.Generate(ctx, Request{ID: "corrupt-1", PromptTokens: []int32{9, 8, 7, 6}, MaxTokens: 4})
		if !errors.Is(err, ErrCorruptKV) {
			t.Fatalf("1-byte wire corruption err = %v, want ErrCorruptKV", err)
		}

		dStatus := fetchWorkerStatus(t, decodeProc.info.ControlAddr)
		if dStatus.TotalRequests != 0 {
			t.Fatalf("decode executed %d times on corrupt KV, want 0", dStatus.TotalRequests)
		}
		if dStatus.Active != 0 {
			t.Fatalf("decode slot leaked after corrupt KV: Active = %d, want 0", dStatus.Active)
		}
		if st := router.Stats(); st.FailedHandoffs != 1 || st.ActiveDecode != 0 {
			t.Fatalf("router stats after corruption = %+v, want FailedHandoffs=1 ActiveDecode=0", st)
		}
	})

	t.Run("SIGKILLPrefillMidHandoffNoSlotLeak", func(t *testing.T) {
		// Prefill sleeps 5s before transferring KV so we can SIGKILL it while
		// the decode worker's 1 slot is reserved and waiting.
		prefillProc := spawnWorkerProcess(t, RolePrefill, "p-kill", "DISAGG_PREFILL_DELAY_MS=5000")
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-kill",
			"DISAGG_MAX_ACTIVE=1",
			"DISAGG_RESERVATION_TTL_MS=10000",
		)

		router := NewRouter(RouterConfig{})
		if err := router.RegisterWorker(WorkerInfo{
			ID: prefillProc.info.ID, ControlAddr: prefillProc.info.ControlAddr, Role: RolePrefill,
		}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: decodeProc.info.KVAddr, Role: RoleDecode, MaxActive: 1,
		}); err != nil {
			t.Fatal(err)
		}

		reqCtx, reqCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer reqCancel()

		genErr := make(chan error, 1)
		go func() {
			_, err := router.Generate(reqCtx, Request{ID: "kill-req", PromptTokens: []int32{1, 2, 3}, MaxTokens: 4})
			genErr <- err
		}()

		// Wait until the Decode OS process confirms the slot is actively reserved.
		deadline := time.Now().Add(3 * time.Second)
		for fetchWorkerStatus(t, decodeProc.info.ControlAddr).Active == 0 {
			if time.Now().After(deadline) {
				t.Fatal("timed out waiting for decode reservation before SIGKILL")
			}
			time.Sleep(10 * time.Millisecond)
		}

		// Hard SIGKILL the prefill OS process mid-handoff.
		if err := prefillProc.cmd.Process.Kill(); err != nil {
			t.Fatalf("SIGKILL prefill process: %v", err)
		}

		if err := <-genErr; err == nil {
			t.Fatal("Generate succeeded despite SIGKILL of prefill OS process")
		}

		// Decode worker must have zero leaked slots immediately after router cleanup.
		dStatus := fetchWorkerStatus(t, decodeProc.info.ControlAddr)
		if dStatus.Active != 0 {
			t.Fatalf("decode slot leaked after prefill SIGKILL: Active = %d, want 0", dStatus.Active)
		}
		if st := router.Stats(); st.ActiveDecode != 0 || st.ActivePrefill != 0 || st.FailedHandoffs != 1 {
			t.Fatalf("router stats after SIGKILL = %+v, want ActiveDecode=0 ActivePrefill=0 FailedHandoffs=1", st)
		}

		// Replace killed prefill worker and prove the recovered decode slot works.
		if err := router.RemoveWorker(prefillProc.info.ID); err != nil {
			t.Fatal(err)
		}
		freshPrefill := spawnWorkerProcess(t, RolePrefill, "p-fresh")
		if err := router.RegisterWorker(WorkerInfo{
			ID: freshPrefill.info.ID, ControlAddr: freshPrefill.info.ControlAddr, Role: RolePrefill,
		}); err != nil {
			t.Fatal(err)
		}
		okReq := Request{ID: "after-kill", PromptTokens: []int32{7, 8, 9}, MaxTokens: 4}
		res, err := router.Generate(context.Background(), okReq)
		if err != nil {
			t.Fatalf("recovery Generate after SIGKILL failed: %v", err)
		}
		want, _, _ := colocatedReference(t, newDeterministicEngine(), okReq)
		if !slices.Equal(res.Tokens, want) {
			t.Fatalf("recovery tokens = %v, want %v", res.Tokens, want)
		}
	})

	t.Run("DecodePoolExhaustionBackpressureBeforePrefill", func(t *testing.T) {
		prefillProc := spawnWorkerProcess(t, RolePrefill, "p-bp")
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-bp",
			"DISAGG_MAX_ACTIVE=1",
			"DISAGG_DECODE_STEP_MS=60",
		)

		router := NewRouter(RouterConfig{})
		if err := router.RegisterWorker(WorkerInfo{
			ID: prefillProc.info.ID, ControlAddr: prefillProc.info.ControlAddr, Role: RolePrefill,
		}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: decodeProc.info.KVAddr, Role: RoleDecode, MaxActive: 1,
		}); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		// Occupy the single decode slot with a slow decode stream (~360ms).
		firstSeen := make(chan struct{})
		var once sync.Once
		req1Done := make(chan error, 1)
		go func() {
			_, err := router.GenerateStream(ctx, Request{ID: "hold-1", PromptTokens: []int32{1, 2, 3}, MaxTokens: 7}, func(int32) error {
				once.Do(func() { close(firstSeen) })
				return nil
			})
			req1Done <- err
		}()
		<-firstSeen

		beforePrefills := fetchWorkerStatus(t, prefillProc.info.ControlAddr).TotalRequests
		if beforePrefills != 1 {
			t.Fatalf("prefill TotalRequests before saturation = %d, want 1", beforePrefills)
		}

		// Second request must be rejected with ErrDecodeCapacity BEFORE calling prefill.
		_, err := router.Generate(ctx, Request{ID: "overflow-2", PromptTokens: []int32{4, 5, 6}, MaxTokens: 4})
		if !errors.Is(err, ErrDecodeCapacity) {
			t.Fatalf("overflow request err = %v, want ErrDecodeCapacity", err)
		}

		afterPrefills := fetchWorkerStatus(t, prefillProc.info.ControlAddr).TotalRequests
		if afterPrefills != beforePrefills {
			t.Fatalf("prefill ran despite decode pool exhaustion: TotalRequests %d -> %d", beforePrefills, afterPrefills)
		}

		if err := <-req1Done; err != nil {
			t.Fatalf("holding request failed: %v", err)
		}
		if st := router.Stats(); st.Rejections < 1 || st.ActiveDecode != 0 {
			t.Fatalf("router stats after backpressure = %+v, want Rejections>=1 ActiveDecode=0", st)
		}
	})

	t.Run("OversizedFrameAndGeometryMismatchRejectedBeforeAlloc", func(t *testing.T) {
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-bounds", "DISAGG_MAX_ACTIVE=2")

		// 1. Send a forged 24-byte header claiming 1 PiB payload directly over TCP.
		conn1, err := net.DialTimeout("tcp", decodeProc.info.KVAddr, 2*time.Second)
		if err != nil {
			t.Fatalf("dial decode KVAddr: %v", err)
		}
		var hugeHdr [frameHeaderSize]byte
		copy(hugeHdr[0:4], frameMagic[:])
		binary.BigEndian.PutUint16(hugeHdr[4:6], FrameVersion)
		binary.BigEndian.PutUint32(hugeHdr[8:12], 64)
		binary.BigEndian.PutUint64(hugeHdr[12:20], 1<<50)
		if err := writeAll(conn1, hugeHdr[:]); err != nil {
			conn1.Close()
			t.Fatalf("write huge header: %v", err)
		}
		_ = conn1.SetReadDeadline(time.Now().Add(2 * time.Second))
		ackErr := readTransportAck(conn1)
		conn1.Close()
		if !errors.Is(ackErr, ErrFrameTooLarge) {
			t.Fatalf("1 PiB frame ack = %v, want ErrFrameTooLarge", ackErr)
		}

		// 2. Send a frame whose header DataLen disagrees with its Geometry.ExpectedBytes().
		b := sampleBundle(t, "geo-bad", []int32{1, 2})
		var buf bytes.Buffer
		if err := WriteKVFrame(&buf, b, DefaultMaxKVBytes); err != nil {
			t.Fatal(err)
		}
		raw := buf.Bytes()
		metaLen := binary.BigEndian.Uint32(raw[8:12])
		binary.BigEndian.PutUint64(raw[12:20], uint64(len(b.Data)-8))

		conn2, err := net.DialTimeout("tcp", decodeProc.info.KVAddr, 2*time.Second)
		if err != nil {
			t.Fatalf("dial decode KVAddr (geo): %v", err)
		}
		if err := writeAll(conn2, raw[:frameHeaderSize+metaLen]); err != nil {
			conn2.Close()
			t.Fatalf("write mismatched frame header+meta: %v", err)
		}
		_ = conn2.SetReadDeadline(time.Now().Add(2 * time.Second))
		geoErr := readTransportAck(conn2)
		conn2.Close()
		if !errors.Is(geoErr, ErrGeometryMismatch) {
			t.Fatalf("geometry mismatch ack = %v, want ErrGeometryMismatch", geoErr)
		}

		// Decode process remains healthy after both malicious frames.
		if st := fetchWorkerStatus(t, decodeProc.info.ControlAddr); st.Active != 0 {
			t.Fatalf("decode status after malicious frames = %+v, want Active=0", st)
		}
	})

	t.Run("PlantedRoutingMutants", func(t *testing.T) {
		// Mutant A: Prefill OS process skips KV handoff completely.
		prefillSkip := spawnWorkerProcess(t, RolePrefill, "p-skipkv", "DISAGG_MUTANT_SKIP_KV=1")
		decodeProc := spawnWorkerProcess(t, RoleDecode, "d-mutant", "DISAGG_MAX_ACTIVE=2")

		router := NewRouter(RouterConfig{})
		if err := router.RegisterWorker(WorkerInfo{
			ID: prefillSkip.info.ID, ControlAddr: prefillSkip.info.ControlAddr, Role: RolePrefill,
		}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: decodeProc.info.KVAddr, Role: RoleDecode, MaxActive: 2,
		}); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		defer cancel()
		if _, err := router.Generate(ctx, Request{ID: "mutant-skip", PromptTokens: []int32{3, 4, 5}, MaxTokens: 4}); err == nil {
			t.Fatal("skipped-KV-handoff OS mutant unexpectedly succeeded")
		}
		if st := fetchWorkerStatus(t, decodeProc.info.ControlAddr); st.Active != 0 || st.TotalRequests != 0 {
			t.Fatalf("decode worker state after skipped KV mutant = %+v, want Active=0 TotalRequests=0", st)
		}

		// Mutant B: Router registers decode process's ControlAddr under RolePrefill.
		badRouter := NewRouter(RouterConfig{})
		if err := badRouter.RegisterWorker(WorkerInfo{
			ID: "misrouted-prefill", ControlAddr: decodeProc.info.ControlAddr, Role: RolePrefill,
		}); err != nil {
			t.Fatal(err)
		}
		if err := badRouter.RegisterWorker(WorkerInfo{
			ID: decodeProc.info.ID, ControlAddr: decodeProc.info.ControlAddr, KVAddr: decodeProc.info.KVAddr, Role: RoleDecode, MaxActive: 2,
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := badRouter.Generate(context.Background(), Request{ID: "mutant-role", PromptTokens: []int32{1, 2}, MaxTokens: 3}); !errors.Is(err, ErrRoleMismatch) {
			t.Fatalf("role-swap OS mutant err = %v, want ErrRoleMismatch", err)
		}
		if st := fetchWorkerStatus(t, decodeProc.info.ControlAddr); st.Active != 0 {
			t.Fatalf("decode slot leaked after role-swap OS mutant: Active = %d, want 0", st.Active)
		}
	})
}
