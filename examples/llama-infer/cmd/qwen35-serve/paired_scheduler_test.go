package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func pairedSchedulerFixture(t *testing.T) (*batchServer, []*activeSlot) {
	t.Helper()
	s := newBatchServer(&mockStepper{}, testTokenizer(t), "test", 8, 64)
	slots := make([]*activeSlot, 8)
	for i := range 7 {
		job := &pendingJob{promptTokens: []int32{1}, maxTokens: 8, events: make(chan tokenEvent, 8)}
		slots[i] = &activeSlot{slot: int32(i), job: job, pos: 12, generated: []int32{1}, emittedText: "a"}
	}
	return s, slots
}

func TestPairedSchedulerReleasesVerifiedTokensInOrder(t *testing.T) {
	s, slots := pairedSchedulerFixture(t)
	batch := slots[:7]
	s.pair = func(_, _, _ []int32, stopOnEOS []bool, permit func() bool) ([]pairedDecodeOutput, bool, error) {
		if !permit() {
			t.Fatal("expected a sealed cohort")
		}
		if !slices.Equal(stopOnEOS, []bool{true, true, true, true, true, true, true}) {
			t.Fatalf("unexpected EOS policy %v", stopOnEOS)
		}
		out := make([]pairedDecodeOutput, 7)
		for i := range out {
			out[i] = pairedDecodeOutput{first: 2, second: 1, hasSecond: i%2 == 0}
		}
		return out, true, nil
	}
	out, used, err := s.tryPairedDecode(batch, nil, nil, nil)
	if err != nil || !used {
		t.Fatalf("paired decode used=%v err=%v", used, err)
	}
	s.emitPaired(slots, batch, out)
	for i, as := range batch {
		if as.pos != 13 || as.lastTok != 2 || as.pending != (i%2 == 0) || len(as.job.events) != 1 {
			t.Fatalf("slot %d: first release pos=%d last=%d pending=%v events=%d", i, as.pos, as.lastTok, as.pending, len(as.job.events))
		}
		if ev := <-as.job.events; ev.delta != "i" || ev.done {
			t.Fatalf("slot %d: unexpected first event %+v", i, ev)
		}
	}
	s.drainPaired(slots)
	s.drainPaired(slots)
	for i, as := range batch {
		if as.pending {
			t.Fatalf("slot %d still pending", i)
		}
		if i%2 == 1 {
			if as.pos != 13 || as.lastTok != 2 || len(as.job.events) != 0 {
				t.Fatalf("rejected slot %d advanced: pos=%d tok=%d events=%d", i, as.pos, as.lastTok, len(as.job.events))
			}
			continue
		}
		if as.pos != 14 || as.lastTok != 1 || len(as.job.events) != 1 {
			t.Fatalf("accepted slot %d: pos=%d tok=%d events=%d", i, as.pos, as.lastTok, len(as.job.events))
		}
		if ev := <-as.job.events; ev.delta != "a" || ev.done {
			t.Fatalf("slot %d: unexpected second event %+v", i, ev)
		}
	}
}

func TestPairedSchedulerDeclinesUnsupportedCohorts(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func(*batchServer, []*activeSlot) []*activeSlot
	}{
		{"single", func(_ *batchServer, b []*activeSlot) []*activeSlot { return b[:1] }},
		{"width-six", func(_ *batchServer, b []*activeSlot) []*activeSlot { return b[:6] }},
		{"slot-capacity", func(s *batchServer, b []*activeSlot) []*activeSlot { s.maxBatch = 7; return b }},
		{"pending", func(_ *batchServer, b []*activeSlot) []*activeSlot { b[0].pending = true; return b }},
		{"sampling", func(_ *batchServer, b []*activeSlot) []*activeSlot { b[0].job.nonGreedy = true; return b }},
		{"stop-text", func(_ *batchServer, b []*activeSlot) []*activeSlot { b[0].job.stops = []string{"stop"}; return b }},
		{"budget", func(_ *batchServer, b []*activeSlot) []*activeSlot { b[0].job.maxTokens = 3; return b }},
		{"context", func(s *batchServer, b []*activeSlot) []*activeSlot { b[0].pos = int32(s.maxSeq - 3); return b }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, slots := pairedSchedulerFixture(t)
			s.pair = func(_, _, _ []int32, _ []bool, _ func() bool) ([]pairedDecodeOutput, bool, error) {
				t.Fatal("unsupported cohort reached paired backend")
				return nil, false, nil
			}
			b := tc.edit(s, slots[:7])
			if _, used, err := s.tryPairedDecode(b, nil, nil, nil); used || err != nil {
				t.Fatalf("used=%v err=%v", used, err)
			}
		})
	}
}

func TestPairedSchedulerRequiresSingleStepAtEOS(t *testing.T) {
	for _, second := range []bool{false, true} {
		s, slots := pairedSchedulerFixture(t)
		batch := slices.Clone(slots[:7])
		s.pair = func(_, _, _ []int32, _ []bool, _ func() bool) ([]pairedDecodeOutput, bool, error) {
			out := make([]pairedDecodeOutput, 7)
			out[0] = pairedDecodeOutput{first: 10}
			out[1] = pairedDecodeOutput{first: 1, second: 10, hasSecond: second}
			return out, true, nil
		}
		out, used, err := s.tryPairedDecode(batch, nil, nil, nil)
		if !used || (err != nil) != second {
			t.Fatalf("used=%v err=%v for second=%v", used, err, second)
		}
		if second {
			continue
		}
		s.emitPaired(slots, batch, out)
		s.drainPaired(slots)
		ev, ok := <-batch[0].job.events
		if !ok || ev.delta != "" || !ev.done || ev.finishReason != "stop" || slots[0] != nil {
			t.Fatalf("EOS leaked or did not finish: %+v", ev)
		}
		if _, ok := <-batch[0].job.events; ok {
			t.Fatal("EOS did not close stream")
		}
	}
}

func TestPairedSchedulerBackendCanDecline(t *testing.T) {
	s, slots := pairedSchedulerFixture(t)
	s.pair = func(_, _, _ []int32, _ []bool, _ func() bool) ([]pairedDecodeOutput, bool, error) {
		return nil, false, nil
	}
	if _, used, err := s.tryPairedDecode(slots[:7], nil, nil, nil); used || err != nil {
		t.Fatalf("declined backend used=%v err=%v", used, err)
	}
}

func TestBatchLoopDrainsPendingBeforeOrdinaryFallback(t *testing.T) {
	stepper := &mockStepper{}
	s := newBatchServer(stepper, testTokenizer(t), "test", 8, 64)
	s.coalesceWindow = 0
	var calls atomic.Int32
	s.pair = func(tokens, slots, positions []int32, _ []bool, permit func() bool) ([]pairedDecodeOutput, bool, error) {
		if !permit() {
			return nil, false, nil
		}
		calls.Add(1)
		out := make([]pairedDecodeOutput, len(tokens))
		for i := range out {
			out[i] = pairedDecodeOutput{first: 1, second: 1, hasSecond: i%2 == 0}
		}
		return out, true, nil
	}
	jobs := make([]*pendingJob, 7)
	for i := range jobs {
		jobs[i] = &pendingJob{promptTokens: []int32{1}, maxTokens: 5, events: make(chan tokenEvent, 8)}
		s.enqueue(jobs[i])
	}
	go s.loop()
	deadline := time.After(time.Second)
	for row, job := range jobs {
		var text string
		var done tokenEvent
		for {
			select {
			case ev, ok := <-job.events:
				if !ok {
					goto finished
				}
				text += ev.delta
				if ev.done {
					done = ev
				}
			case <-deadline:
				t.Fatal("batch loop stalled")
			}
		}
	finished:
		if text != "aaaaa" || !done.done || done.finishReason != "length" || done.completionTokens != 5 || done.err != nil {
			t.Fatalf("slot %d: text=%q final=%+v", row, text, done)
		}
	}
	if calls.Load() != 1 || stepper.maxObservedBatch.Load() != 7 {
		t.Fatalf("paired calls=%d ordinary max width=%d", calls.Load(), stepper.maxObservedBatch.Load())
	}
}

func TestPairedCancellationDiscardsPendingAndUnblocksSlot(t *testing.T) {
	s, slots := pairedSchedulerFixture(t)
	as := slots[5]
	cancelled := make(chan struct{})
	as.job.done = cancelled
	as.pending, as.pendingTok = true, 2
	as.job.events = make(chan tokenEvent, 1)
	as.job.events <- tokenEvent{delta: "earlier"}
	finished := make(chan struct{})
	go func() {
		s.drainPaired(slots)
		close(finished)
	}()
	close(cancelled)
	select {
	case <-finished:
	case <-time.After(time.Second):
		t.Fatal("cancelled reader left the coordinator blocked on a full channel")
	}
	if slots[5] != nil || as.pending {
		t.Fatal("cancelled slot was not retired")
	}
	if ev := <-as.job.events; ev.delta != "earlier" {
		t.Fatalf("got event %+v", ev)
	}
	if ev, ok := <-as.job.events; ok {
		t.Fatalf("cancelled pending token leaked: %+v", ev)
	}
}

func TestQueuedCancelledCompletionDoesNotWaitForAdmission(t *testing.T) {
	for _, body := range []string{
		`{"prompt":"Hi","stream":false}`,
		`{"prompt":"Hi","stream":true}`,
	} {
		s := newBatchServer(&mockStepper{}, testTokenizer(t), "test", 8, 64)
		ctx, cancel := context.WithCancel(context.Background())
		req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body)).WithContext(ctx)
		finished := make(chan struct{})
		go func() {
			s.handleCompletions(httptest.NewRecorder(), req)
			close(finished)
		}()
		cancel()
		select {
		case <-finished:
		case <-time.After(time.Second):
			t.Fatal("cancelled handler waited for a scheduler that had never started")
		}
	}
}

func TestLateAdmissionSuppressesSecondStep(t *testing.T) {
	s, slots := pairedSchedulerFixture(t)
	s.pair = func(_, _, _ []int32, _ []bool, permit func() bool) ([]pairedDecodeOutput, bool, error) {
		s.enqueue(&pendingJob{events: make(chan tokenEvent)})
		if permit() {
			t.Fatal("intervening admission allowed second commit")
		}
		return make([]pairedDecodeOutput, 7), true, nil
	}
	if _, used, err := s.tryPairedDecode(slots[:7], nil, nil, nil); !used || err != nil {
		t.Fatalf("expected first-state commit, used=%v err=%v", used, err)
	}
	if _, used, err := s.tryPairedDecode(slots[:7], nil, nil, nil); used || err != nil {
		t.Fatalf("queued request must decline pair: used=%v err=%v", used, err)
	}
}

type shutdownStepper struct {
	mockStepper
	entered chan struct{}
	release chan struct{}
}

func (m *shutdownStepper) PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error) {
	close(m.entered)
	<-m.release
	return m.mockStepper.PrefillBatch(slots, prompts)
}

func TestServerShutdownJoinsInflightModelStep(t *testing.T) {
	m := &shutdownStepper{entered: make(chan struct{}), release: make(chan struct{})}
	s := newBatchServer(m, testTokenizer(t), "test", 8, 64)
	s.coalesceWindow = 0
	job := &pendingJob{promptTokens: []int32{1}, maxTokens: 8, events: make(chan tokenEvent, 1)}
	if !s.enqueue(job) {
		t.Fatal("server refused before shutdown")
	}
	go s.loop()
	select {
	case <-m.entered:
	case <-time.After(time.Second):
		t.Fatal("prefill did not start")
	}
	s.stopLoop()
	if s.enqueue(job) {
		t.Fatal("server admitted requests after shutdown")
	}
	expired, cancel := context.WithCancel(context.Background())
	cancel()
	if err := s.waitStopped(expired); err == nil {
		t.Fatal("scheduler joined before the model step completed")
	}
	close(m.release)
	select {
	case <-s.stopped:
	case <-time.After(time.Second):
		t.Fatal("scheduler did not join")
	}
	if _, ok := <-job.events; ok {
		t.Fatal("scheduler did not close in-flight request")
	}
}

func TestPairedAdmissionFenceSerializesAfterDecision(t *testing.T) {
	s, slots := pairedSchedulerFixture(t)
	enqueued := make(chan bool, 1)
	s.pair = func(_, _, _ []int32, _ []bool, permit func() bool) ([]pairedDecodeOutput, bool, error) {
		if !permit() {
			t.Fatal("empty live cohort did not seal")
		}
		select {
		case <-s.admission:
			t.Fatal("HTTP admission remained open after seal")
		default:
		}
		go func() { enqueued <- s.enqueue(&pendingJob{events: make(chan tokenEvent)}) }()
		select {
		case <-enqueued:
			t.Fatal("request entered the queue during second-state commit")
		default:
		}
		if !permit() {
			t.Fatal("second decision was sampled more than once")
		}
		out := make([]pairedDecodeOutput, 7)
		out[0] = pairedDecodeOutput{first: 1, second: 2, hasSecond: true}
		return out, true, nil
	}
	batch := slices.Clone(slots[:7])
	out, used, err := s.tryPairedDecode(batch, nil, nil, nil)
	if !used || err != nil {
		t.Fatalf("sealed pair used=%v err=%v", used, err)
	}
	s.emitPaired(slots, batch, out)
	select {
	case ok := <-enqueued:
		if !ok {
			t.Fatal("post-commit request was lost")
		}
	case <-time.After(time.Second):
		t.Fatal("admission fence did not reopen")
	}
	s.drainPaired(slots)
	if slots[0].pending || slots[0].pos != 14 {
		t.Fatal("second output was not published before the next admission")
	}
}

func TestCancelAroundSecondCommitKeepsSlotOwnership(t *testing.T) {
	for _, before := range []bool{true, false} {
		s, slots := pairedSchedulerFixture(t)
		batch := slices.Clone(slots[:7])
		cancelled := make(chan struct{})
		batch[3].job.done = cancelled
		s.pair = func(_, _, _ []int32, _ []bool, permit func() bool) ([]pairedDecodeOutput, bool, error) {
			if before {
				close(cancelled)
			}
			if permit() == before {
				t.Fatalf("second decision ignored cancellation before=%v", before)
			}
			if !before {
				close(cancelled)
				if !permit() {
					t.Fatal("cancellation changed a sealed device commit")
				}
			}
			if slots[3] != batch[3] {
				t.Fatal("slot recycled while device work was in flight")
			}
			out := make([]pairedDecodeOutput, 7)
			for i := range out {
				out[i] = pairedDecodeOutput{first: 1, second: 2, hasSecond: !before}
			}
			return out, true, nil
		}
		out, used, err := s.tryPairedDecode(batch, nil, nil, nil)
		if !used || err != nil {
			t.Fatalf("cancelled cohort used=%v err=%v", used, err)
		}
		s.emitPaired(slots, batch, out)
		s.drainPaired(slots)
		if slots[3] != nil || batch[3].pending {
			t.Fatal("cancelled slot or pending token remains live")
		}
		if ev, ok := <-batch[3].job.events; ok {
			t.Fatalf("cancelled slot emitted %+v", ev)
		}
		wantPos := int32(14)
		if before {
			wantPos = 13
		}
		if slots[2].pos != wantPos {
			t.Fatalf("surviving slot pos=%d, want %d", slots[2].pos, wantPos)
		}
	}
}

func TestShutdownClosesIntakeWhilePairIsSealed(t *testing.T) {
	s, slots := pairedSchedulerFixture(t)
	s.pair = func(_, _, _ []int32, _ []bool, permit func() bool) ([]pairedDecodeOutput, bool, error) {
		if !permit() {
			t.Fatal("cohort did not seal")
		}
		s.stopLoop()
		if s.enqueue(&pendingJob{events: make(chan tokenEvent)}) {
			t.Fatal("shutdown admitted a request behind the fence")
		}
		if !permit() {
			t.Fatal("shutdown changed the already sealed decision")
		}
		return make([]pairedDecodeOutput, 7), true, nil
	}
	finished := make(chan error, 1)
	go func() {
		_, _, err := s.tryPairedDecode(slots[:7], nil, nil, nil)
		finished <- err
	}()
	select {
	case err := <-finished:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("shutdown blocked behind paired CUDA commit")
	}
}
