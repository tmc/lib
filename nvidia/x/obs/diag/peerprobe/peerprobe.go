package peerprobe

import (
	"errors"
	"fmt"
	"slices"
)

// Kernel names in [Source].
const (
	PingKernel = "peerprobe_ping"
	PongKernel = "peerprobe_pong"
)

// Words of the state buffer the kernels write: the round in which the
// ping or the pong side gave up polling (0 if it never did), and the
// span of all rounds on the ping side in %globaltimer nanoseconds.
const (
	StatePingTimeout = iota
	StatePongTimeout
	StateSpanNs
	StateWords
)

// Source is the CUDA C++ source of the two kernels. Each runs one thread;
// launch each with one block of one thread.
//
//	peerprobe_ping(remote, local, log, times, rounds, limit, state)
//	peerprobe_pong(remote, local, log, rounds, limit, state)
//
// remote is the other GPU's inbox and local this GPU's, each two
// unsigned long longs (value, flag), zeroed before launch. log holds
// rounds values, the value received in each round; times holds rounds
// round trips in nanoseconds. limit bounds each poll's tries. state holds
// [StateWords] words, zeroed before launch, shared by both kernels.
const Source = `
static __device__ __forceinline__ unsigned long long peerprobe_now() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
	return t;
}

// peerprobe_send stores v as box's value, then seq as its flag with
// release semantics at system scope, so a reader that acquires the flag
// sees the value.
static __device__ __forceinline__ void peerprobe_send(unsigned long long* box, unsigned long long v, unsigned long long seq) {
	asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(box), "l"(v) : "memory");
	asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(box + 1), "l"(seq) : "memory");
}

// peerprobe_wait polls box's flag, at most limit times, until it reads
// seq, then reads its value into *v. It reports whether the flag arrived.
static __device__ __forceinline__ bool peerprobe_wait(unsigned long long* box, unsigned long long seq, unsigned long long limit, unsigned long long* v) {
	for (unsigned long long i = 0; i < limit; i++) {
		unsigned long long f;
		asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(f) : "l"(box + 1) : "memory");
		if (f == seq) {
			asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(*v) : "l"(box) : "memory");
			return true;
		}
	}
	return false;
}

extern "C" __global__ void peerprobe_ping(unsigned long long* remote, unsigned long long* local,
		unsigned long long* log, unsigned long long* times, unsigned int rounds,
		unsigned long long limit, unsigned long long* state) {
	if (threadIdx.x != 0 || blockIdx.x != 0) {
		return;
	}
	unsigned long long start = peerprobe_now();
	for (unsigned int r = 1; r <= rounds; r++) {
		unsigned long long t0 = peerprobe_now();
		peerprobe_send(remote, r, r);
		unsigned long long v;
		if (!peerprobe_wait(local, r, limit, &v)) {
			state[0] = r;
			return;
		}
		unsigned long long t1 = peerprobe_now();
		log[r - 1] = v;
		times[r - 1] = t1 - t0;
	}
	state[2] = peerprobe_now() - start;
}

extern "C" __global__ void peerprobe_pong(unsigned long long* remote, unsigned long long* local,
		unsigned long long* log, unsigned int rounds, unsigned long long limit,
		unsigned long long* state) {
	if (threadIdx.x != 0 || blockIdx.x != 0) {
		return;
	}
	for (unsigned int r = 1; r <= rounds; r++) {
		unsigned long long v;
		if (!peerprobe_wait(local, r, limit, &v)) {
			state[1] = r;
			return;
		}
		log[r - 1] = v;
		peerprobe_send(remote, v, r);
	}
}
`

// Check returns an error if a run of rounds rounds failed: if either side
// gave up polling, according to state, or if either log holds a value
// other than its round's number. A run that fails yields no latency.
func Check(rounds int, state, pingLog, pongLog []uint64) error {
	if len(state) != StateWords {
		return fmt.Errorf("state holds %d words, want %d", len(state), StateWords)
	}
	if r := state[StatePongTimeout]; r != 0 {
		return fmt.Errorf("pong gave up waiting for round %d of %d; were both kernels resident at once?", r, rounds)
	}
	if r := state[StatePingTimeout]; r != 0 {
		return fmt.Errorf("ping gave up waiting for round %d of %d; were both kernels resident at once?", r, rounds)
	}
	for _, l := range []struct {
		side string
		log  []uint64
	}{{"ping", pingLog}, {"pong", pongLog}} {
		if len(l.log) != rounds {
			return fmt.Errorf("%s log holds %d values, want %d", l.side, len(l.log), rounds)
		}
		for i, v := range l.log {
			if v != uint64(i+1) {
				return fmt.Errorf("%s received %d in round %d", l.side, v, i+1)
			}
		}
	}
	return nil
}

// A Summary describes the round trips of one run.
type Summary struct {
	Rounds int // round trips summarized, after the warmups
	// MedianNs, MinNs and MaxNs summarize the round trips as timed one by
	// one. The median of an even count is the mean of the middle two.
	MedianNs, MinNs, MaxNs float64
	// MeanNs is the span of all rounds, warmups included, over their
	// number: a mean round trip that does not depend on the timer's
	// update interval.
	MeanNs float64
	// OneWayNs is half of MedianNs: an estimate of one hop, not a
	// measurement of one.
	OneWayNs float64
}

// Summarize summarizes the round trips times after the first warmup, and
// the span spanNs of all of them. It returns an error if no round trip
// is left after the warmups or the span is zero.
func Summarize(times []uint64, warmup int, spanNs uint64) (Summary, error) {
	if warmup < 0 {
		return Summary{}, fmt.Errorf("warmup %d < 0", warmup)
	}
	if len(times) <= warmup {
		return Summary{}, fmt.Errorf("%d round trips, none after %d warmups", len(times), warmup)
	}
	if spanNs == 0 {
		return Summary{}, errors.New("span is zero")
	}
	s := slices.Clone(times[warmup:])
	slices.Sort(s)
	n := len(s)
	med := float64(s[n/2])
	if n%2 == 0 {
		med = (float64(s[n/2-1]) + float64(s[n/2])) / 2
	}
	return Summary{
		Rounds:   n,
		MedianNs: med,
		MinNs:    float64(s[0]),
		MaxNs:    float64(s[n-1]),
		MeanNs:   float64(spanNs) / float64(len(times)),
		OneWayNs: med / 2,
	}, nil
}
