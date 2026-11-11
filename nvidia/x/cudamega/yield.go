package cudamega

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// A Yield is the host's side of a running launch's yield word. It moves
// the word with stream memory writes, which need no SM, and reads one ack
// word per CTA from mapped host memory, where the CTAs write them.
//
// Pause, Resume and Leave each publish a new word and then wait, until
// ctx is done, for every CTA to acknowledge it: a background CTA by
// writing the word it read at a block boundary to its ack, any CTA by
// setting its ack's leave bit when it leaves or if it never pauses. A
// Yield decides nothing about when to pause; that is the caller's. One
// goroutine at a time may call its methods.
//
// The launch must start with the yield word zero and every ack word as
// the Yield set it, so a Yield serves one launch.
type Yield struct {
	word   driver.DevicePtr
	stream *cuda.Stream
	acks   cudamem.MappedAllocation[uint32]
	w      uint32
}

// yieldAckUnset is an ack word's value before its CTA reaches a block
// boundary: not a word the CTA could acknowledge, and without the leave
// bit.
const yieldAckUnset = 0x80000000

// NewYield returns a Yield for a launch of ctas CTAs on dev whose yield
// word is at word.
func NewYield(dev *cuda.Device, word driver.DevicePtr, ctas int) (*Yield, error) {
	if word == 0 {
		return nil, errors.New("cudamega: nil yield word")
	}
	acks, err := cudamem.AllocMapped[uint32](dev, ctas)
	if err != nil {
		return nil, fmt.Errorf("cudamega: yield acks: %w", err)
	}
	for i := range acks.HostSlice() {
		atomic.StoreUint32(&acks.HostSlice()[i], yieldAckUnset)
	}
	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if err != nil {
		return nil, errors.Join(fmt.Errorf("cudamega: yield stream: %w", err), acks.Free())
	}
	return &Yield{word: word, stream: stream, acks: acks}, nil
}

// Acks returns the device address of the ack words, one per CTA, for the
// launch's kernel arguments.
func (y *Yield) Acks() driver.DevicePtr { return y.acks.DevicePtr() }

// Word returns the yield word as the Yield last published it.
func (y *Yield) Word() uint32 { return y.w }

// Pause asks the launch's background CTAs to pause at their next block
// boundary and waits until every CTA has paused or left.
func (y *Yield) Pause(ctx context.Context) error {
	if y.w&YieldLeave != 0 || YieldPaused(y.w) {
		return fmt.Errorf("cudamega: pause: yield word %#x is not running", y.w)
	}
	return y.publish(ctx, y.w+YieldEpoch)
}

// Resume lets paused CTAs continue and waits until every CTA has resumed
// or left.
func (y *Yield) Resume(ctx context.Context) error {
	if !YieldPaused(y.w) {
		return fmt.Errorf("cudamega: resume: yield word %#x is not paused", y.w)
	}
	return y.publish(ctx, y.w+YieldEpoch)
}

// Leave asks every CTA to leave at its next block boundary, paused or
// not, and waits until all have left.
func (y *Yield) Leave(ctx context.Context) error {
	return y.publish(ctx, y.w|YieldLeave)
}

func (y *Yield) publish(ctx context.Context, w uint32) error {
	err := y.stream.WithHandle(func(s driver.Stream) error {
		return s.WriteValue32(y.word, w, driver.StreamWriteValueDefault)
	})
	if err != nil {
		return fmt.Errorf("cudamega: write yield word %#x: %w", w, err)
	}
	y.w = w
	return y.wait(ctx, w)
}

// wait spins for 1 ms, the range a pause is expected in, and then polls
// every 50 µs until ctx is done.
func (y *Yield) wait(ctx context.Context, w uint32) error {
	acks := y.acks.HostSlice()
	start := time.Now()
	for i, n := 0, 0; i < len(acks); n++ {
		a := atomic.LoadUint32(&acks[i])
		if a&YieldLeave != 0 || (a == w && w&YieldLeave == 0) {
			i++
			continue
		}
		if n%1024 == 0 {
			if err := ctx.Err(); err != nil {
				return fmt.Errorf("cudamega: yield word %#x: CTA %d ack %#x: %w", w, i, a, err)
			}
		}
		if time.Since(start) > time.Millisecond {
			time.Sleep(50 * time.Microsecond)
		}
	}
	return nil
}

// Close frees the Yield's ack words and stream. The launch must have
// ended.
func (y *Yield) Close() error {
	return errors.Join(y.stream.Close(), y.acks.Free())
}
