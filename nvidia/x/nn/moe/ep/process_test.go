// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

type helperWorkerTask struct {
	Mode         string          `json:"mode"` // "full" or "sleep_after_step1"
	Rank         int             `json:"rank"`
	PeerAddrs    []string        `json:"peer_addrs"`
	Config       Config          `json:"config"`
	Placement    []int32         `json:"placement"`
	LocalShards  []ExpertWeights `json:"local_shards"`
	LocalTokens  [][]float32     `json:"local_tokens"`
	LocalLogits  [][]float32     `json:"local_logits"`
	GlobalCounts []int64         `json:"global_counts"`
	EPLBCfg      moe.EPLBConfig  `json:"eplb_cfg"`
}

type helperWorkerResult struct {
	PID                int          `json:"pid"`
	Rank               int          `json:"rank"`
	LocalShardCount    int          `json:"local_shard_count"`
	LocalExpertsBefore []int32      `json:"local_experts_before"`
	LocalExpertsAfter  []int32      `json:"local_experts_after"`
	PreOut             [][]float32  `json:"pre_out"`
	PreStats           StepStats    `json:"pre_stats"`
	ShuffleStats       ShuffleStats `json:"shuffle_stats"`
	PostOut            [][]float32  `json:"post_out"`
	PostStats          StepStats    `json:"post_stats"`
}

// TestHelperEPWorkerProcess is the subprocess entry point launched by
// TestTwoProcessTCPExpertParallel and TestTwoProcessTCPPeerKillNoLeak.
// When invoked during normal `go test`, it returns immediately with 0 skips.
func TestHelperEPWorkerProcess(t *testing.T) {
	if os.Getenv("EP_HELPER_PROCESS") != "1" {
		return
	}
	if err := runHelperWorkerProcess(); err != nil {
		fmt.Fprintf(os.Stderr, "helper worker failed: %v\n", err)
		os.Exit(1)
	}
	os.Exit(0)
}

func runHelperWorkerProcess() error {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return fmt.Errorf("listen: %w", err)
	}
	// Announce our bound ephemeral localhost address to the parent process.
	fmt.Fprintf(os.Stdout, "ADDR %s\n", ln.Addr().String())

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 1<<20), 16<<20)
	if !scanner.Scan() {
		_ = ln.Close()
		if err := scanner.Err(); err != nil {
			return fmt.Errorf("read task: %w", err)
		}
		return fmt.Errorf("eof waiting for task")
	}

	var task helperWorkerTask
	if err := json.Unmarshal(scanner.Bytes(), &task); err != nil {
		_ = ln.Close()
		return fmt.Errorf("decode task: %w", err)
	}

	ex, err := NewTCPExchangeFromListener(task.Rank, ln, task.PeerAddrs)
	if err != nil {
		_ = ln.Close()
		return fmt.Errorf("NewTCPExchangeFromListener: %w", err)
	}
	defer ex.Close()

	worker, err := NewRankWorker(task.Config, task.Rank, ex, task.Placement, task.LocalShards)
	if err != nil {
		return fmt.Errorf("NewRankWorker: %w", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	beforeIDs := worker.LocalExpertIDs()
	preOut, preStats, err := worker.ForwardStep(ctx, task.LocalTokens, task.LocalLogits)
	if err != nil {
		return fmt.Errorf("pre ForwardStep: %w", err)
	}

	if task.Mode == "sleep_after_step1" {
		fmt.Fprintf(os.Stdout, "STEP1_DONE\n")
		time.Sleep(30 * time.Second)
		return nil
	}

	shuffleStats, err := Rebalance(ctx, worker, task.GlobalCounts, task.EPLBCfg)
	if err != nil {
		return fmt.Errorf("Rebalance: %w", err)
	}
	afterIDs := worker.LocalExpertIDs()

	postOut, postStats, err := worker.ForwardStep(ctx, task.LocalTokens, task.LocalLogits)
	if err != nil {
		return fmt.Errorf("post ForwardStep: %w", err)
	}

	res := helperWorkerResult{
		PID:                os.Getpid(),
		Rank:               task.Rank,
		LocalShardCount:    worker.LocalShardCount(),
		LocalExpertsBefore: beforeIDs,
		LocalExpertsAfter:  afterIDs,
		PreOut:             preOut,
		PreStats:           preStats,
		ShuffleStats:       shuffleStats,
		PostOut:            postOut,
		PostStats:          postStats,
	}
	b, err := json.Marshal(res)
	if err != nil {
		return fmt.Errorf("marshal result: %w", err)
	}
	fmt.Fprintf(os.Stdout, "RESULT %s\n", b)
	return nil
}

type spawnedWorker struct {
	cmd    *exec.Cmd
	stdin  *bufio.Writer
	stdout *bufio.Scanner
	stderr *bytes.Buffer
	addr   string
}

func spawnHelperWorker(t *testing.T) *spawnedWorker {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperEPWorkerProcess$")
	cmd.Env = append(os.Environ(), "EP_HELPER_PROCESS=1")

	inPipe, err := cmd.StdinPipe()
	if err != nil {
		t.Fatalf("StdinPipe: %v", err)
	}
	outPipe, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("StdoutPipe: %v", err)
	}
	var errBuf bytes.Buffer
	cmd.Stderr = &errBuf

	if err := cmd.Start(); err != nil {
		t.Fatalf("start worker process: %v", err)
	}

	sc := bufio.NewScanner(outPipe)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	if !sc.Scan() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("worker exited before announcing addr (scan err=%v, stderr=%s)", sc.Err(), errBuf.String())
	}
	line := sc.Text()
	addr, ok := strings.CutPrefix(line, "ADDR ")
	if !ok || addr == "" {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("unexpected worker handshake %q (stderr=%s)", line, errBuf.String())
	}

	return &spawnedWorker{
		cmd:    cmd,
		stdin:  bufio.NewWriter(inPipe),
		stdout: sc,
		stderr: &errBuf,
		addr:   addr,
	}
}

func TestTwoProcessTCPExpertParallel(t *testing.T) {
	const (
		worldSize   = 2
		numLogical  = 4
		numPhysical = 6 // 3 physical slots per process
		topK        = 2
		hiddenDim   = 16
		interDim    = 12
		tokPerRank  = 16
	)

	experts := makeTestExperts(numLogical, hiddenDim, interDim)
	// Initial placement:
	//   Process 0 holds slots [0, 1, 2] -> logical experts [0, 1, 2] (NEVER holds expert 3)
	//   Process 1 holds slots [3, 4, 5] -> logical experts [3, 3, 3] (NEVER holds experts 0, 1, 2)
	placement, err := InitialPlacement(numLogical, numPhysical)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}

	// Build Zipf-skewed routing where expert 0 is dominant (~50% of all routes),
	// expert 1 is secondary, and experts 2/3 are cold. Initially rank 0 handles
	// almost all routes (experts 0, 1, 2), leaving rank 1 under-utilized.
	tokens := make([][][]float32, worldSize)
	logits := make([][][]float32, worldSize)
	globalCounts := make([]int64, numLogical)
	for r := 0; r < worldSize; r++ {
		tokens[r] = makeTestTokens(tokPerRank, hiddenDim, 40+r)
		logits[r] = make([][]float32, tokPerRank)
		for i := 0; i < tokPerRank; i++ {
			row := []float32{6.0, -2.0, -2.0, -2.0}
			var second int
			switch {
			case i%8 < 5:
				second = 1
			case i%8 < 7:
				second = 2
			default:
				second = 3
			}
			row[second] = 3.0
			logits[r][i] = row
			globalCounts[0]++
			globalCounts[second]++
		}
	}

	oracle, err := MonolithicForward(flattenRows(tokens), flattenRows(logits), topK, experts, nil)
	if err != nil {
		t.Fatalf("MonolithicForward: %v", err)
	}

	p0 := spawnHelperWorker(t)
	p1 := spawnHelperWorker(t)
	peerAddrs := []string{p0.addr, p1.addr}

	cfg := DefaultConfig(worldSize, numLogical, topK, hiddenDim)
	eplbCfg := moe.EPLBConfig{
		NumRoutedExperts:   numLogical,
		NumPhysicalExperts: numPhysical,
		EPSize:             worldSize,
		Decay:              0.9,
	}

	procs := []*spawnedWorker{p0, p1}
	for r, p := range procs {
		// Give each process ONLY its own rank's physical shards!
		task := helperWorkerTask{
			Mode:         "full",
			Rank:         r,
			PeerAddrs:    peerAddrs,
			Config:       cfg,
			Placement:    placement,
			LocalShards:  shardsForRank(placement, experts, r, worldSize),
			LocalTokens:  tokens[r],
			LocalLogits:  logits[r],
			GlobalCounts: globalCounts,
			EPLBCfg:      eplbCfg,
		}
		b, err := json.Marshal(task)
		if err != nil {
			t.Fatalf("marshal task %d: %v", r, err)
		}
		if _, err := p.stdin.Write(append(b, '\n')); err != nil {
			t.Fatalf("write task %d: %v", r, err)
		}
		if err := p.stdin.Flush(); err != nil {
			t.Fatalf("flush task %d: %v", r, err)
		}
	}

	results := make([]helperWorkerResult, worldSize)
	for r, p := range procs {
		var resLine string
		for p.stdout.Scan() {
			line := p.stdout.Text()
			if rest, ok := strings.CutPrefix(line, "RESULT "); ok {
				resLine = rest
				break
			}
		}
		waitErr := p.cmd.Wait()
		if waitErr != nil {
			t.Fatalf("worker %d exited with %v (stderr=%s)", r, waitErr, p.stderr.String())
		}
		if resLine == "" {
			t.Fatalf("worker %d produced no RESULT line (stderr=%s)", r, p.stderr.String())
		}
		if err := json.Unmarshal([]byte(resLine), &results[r]); err != nil {
			t.Fatalf("unmarshal worker %d result: %v", r, err)
		}
	}

	// Verify two genuinely distinct OS worker processes executed.
	if results[0].PID == results[1].PID || results[0].PID == os.Getpid() || results[1].PID == os.Getpid() {
		t.Fatalf("expected distinct worker PIDs, got parent=%d p0=%d p1=%d", os.Getpid(), results[0].PID, results[1].PID)
	}
	for r := 0; r < worldSize; r++ {
		if results[r].LocalShardCount != numPhysical/worldSize {
			t.Fatalf("process %d LocalShardCount = %d, want %d", r, results[r].LocalShardCount, numPhysical/worldSize)
		}
	}

	// 1. Pre-rebalance parity against EP=1 oracle.
	preAll := append(append([][]float32(nil), results[0].PreOut...), results[1].PreOut...)
	assertParity(t, preAll, oracle, 1e-5)

	// 2. Verify live cross-process TCP P2P EPLB weight shuffle transferred real ExpertWeights bytes.
	totalSent := results[0].ShuffleStats.P2PBytesSent + results[1].ShuffleStats.P2PBytesSent
	totalRecv := results[0].ShuffleStats.P2PBytesReceived + results[1].ShuffleStats.P2PBytesReceived
	if totalSent == 0 || totalRecv == 0 || totalSent != totalRecv {
		t.Fatalf("unexpected TCP P2P shuffle byte totals: sent=%d recv=%d", totalSent, totalRecv)
	}

	// Verify Process 1 (which started with ONLY expert 3) now holds hot expert 0 via TCP P2P!
	hasE0OnP1 := false
	for _, id := range results[1].LocalExpertsAfter {
		if id == 0 {
			hasE0OnP1 = true
			break
		}
	}
	if !hasE0OnP1 {
		t.Fatalf("process 1 local experts after EPLB = %v, want replica of hot expert 0", results[1].LocalExpertsAfter)
	}

	// 3. Verify post-rebalance MaxLoadSkew strictly drops.
	preSkew := results[0].PreStats.MaxLoadSkew
	postSkew := results[0].PostStats.MaxLoadSkew
	if !(postSkew < preSkew) {
		t.Fatalf("post-rebalance MaxLoadSkew %.4f did not strictly drop below pre-rebalance %.4f (pre=%v post=%v)",
			postSkew, preSkew, results[0].PreStats.PerRankTokens, results[0].PostStats.PerRankTokens)
	}

	// 4. Verify post-rebalance forward step STILL matches EP=1 oracle within 1e-5!
	postAll := append(append([][]float32(nil), results[0].PostOut...), results[1].PostOut...)
	assertParity(t, postAll, oracle, 1e-5)

	t.Logf("2-process TCP EP verified (pids=%s,%s): preSkew=%.3f %v -> postSkew=%.3f %v, p2pBytes=%d",
		strconv.Itoa(results[0].PID), strconv.Itoa(results[1].PID),
		preSkew, results[0].PreStats.PerRankTokens,
		postSkew, results[0].PostStats.PerRankTokens,
		totalSent)
}

func TestTwoProcessTCPPeerKillNoLeak(t *testing.T) {
	baseline := runtime.NumGoroutine()

	const (
		worldSize  = 2
		numLogical = 4
		topK       = 2
		hiddenDim  = 8
		interDim   = 6
	)
	experts := makeTestExperts(numLogical, hiddenDim, interDim)
	placement, err := InitialPlacement(numLogical, numLogical)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}
	tokens := [][][]float32{
		makeTestTokens(2, hiddenDim, 70),
		makeTestTokens(2, hiddenDim, 71),
	}
	logits := [][][]float32{
		makeTestLogits(2, numLogical, 70),
		makeTestLogits(2, numLogical, 71),
	}

	// Rank 0 runs in-process over TCP; Rank 1 runs in a real child OS process.
	ln0, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen rank 0: %v", err)
	}
	child1 := spawnHelperWorker(t)
	peerAddrs := []string{ln0.Addr().String(), child1.addr}

	ex0, err := NewTCPExchangeFromListener(0, ln0, peerAddrs)
	if err != nil {
		_ = ln0.Close()
		_ = child1.cmd.Process.Kill()
		_ = child1.cmd.Wait()
		t.Fatalf("NewTCPExchangeFromListener(0): %v", err)
	}
	defer ex0.Close()

	cfg := DefaultConfig(worldSize, numLogical, topK, hiddenDim)
	w0, err := NewRankWorker(cfg, 0, ex0, placement, shardsForRank(placement, experts, 0, worldSize))
	if err != nil {
		_ = child1.cmd.Process.Kill()
		_ = child1.cmd.Wait()
		t.Fatalf("NewRankWorker(0): %v", err)
	}

	task1 := helperWorkerTask{
		Mode:        "sleep_after_step1",
		Rank:        1,
		PeerAddrs:   peerAddrs,
		Config:      cfg,
		Placement:   placement,
		LocalShards: shardsForRank(placement, experts, 1, worldSize),
		LocalTokens: tokens[1],
		LocalLogits: logits[1],
	}
	b, err := json.Marshal(task1)
	if err != nil {
		t.Fatalf("marshal task1: %v", err)
	}
	if _, err := child1.stdin.Write(append(b, '\n')); err != nil {
		t.Fatalf("write task1: %v", err)
	}
	if err := child1.stdin.Flush(); err != nil {
		t.Fatalf("flush task1: %v", err)
	}

	// Step 1 succeeds across both processes.
	step1Ctx, cancel1 := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel1()
	if _, _, err := w0.ForwardStep(step1Ctx, tokens[0], logits[0]); err != nil {
		_ = child1.cmd.Process.Kill()
		_ = child1.cmd.Wait()
		t.Fatalf("step 1 ForwardStep: %v", err)
	}
	if !child1.stdout.Scan() || child1.stdout.Text() != "STEP1_DONE" {
		_ = child1.cmd.Process.Kill()
		_ = child1.cmd.Wait()
		t.Fatalf("expected STEP1_DONE from child 1, got %q (stderr=%s)", child1.stdout.Text(), child1.stderr.String())
	}

	// Kill child process 1 mid-flight and run Step 2 on rank 0 with a short deadline.
	if err := child1.cmd.Process.Kill(); err != nil {
		t.Fatalf("kill child 1: %v", err)
	}
	_ = child1.cmd.Wait()

	step2Ctx, cancel2 := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel2()
	start := time.Now()
	_, _, err = w0.ForwardStep(step2Ctx, tokens[0], logits[0])
	elapsed := time.Since(start)
	if err == nil {
		t.Fatalf("step 2 after peer kill succeeded, want error")
	}
	if elapsed > 3*time.Second {
		t.Fatalf("step 2 after peer kill took %v, exceeded clean deadline", elapsed)
	}
	if err := ex0.Close(); err != nil {
		t.Fatalf("ex0.Close: %v", err)
	}
	waitForGoroutines(t, baseline)
}
