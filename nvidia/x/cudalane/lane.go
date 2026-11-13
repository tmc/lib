package cudalane

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// A Lane owns a stream, an arena that allocates on the stream's device,
// and the releases registered with [Lane.Defer].
type Lane struct {
	stream      *cuda.Stream
	closeStream func() error
	arena       *cudamem.Arena
	releases    []func() error
}

// New returns a lane on stream whose arena's allocations are accounted by
// tracker, which may be nil. It takes ownership of stream, then calls init,
// which builds the lane's resources. If init returns an error or an
// allocation from the arena failed, New closes the lane, stream included,
// and returns the error.
func New(stream *cuda.Stream, tracker *cudamem.Tracker, init func(*Lane) error) (*Lane, error) {
	if stream == nil {
		return nil, errors.New("cudalane: nil stream")
	}
	return newLane(stream, stream.Device(), stream.Close, tracker, init)
}

// newLane is New with the stream's device and release given separately,
// so tests can build a lane without a device.
func newLane(stream *cuda.Stream, dev *cuda.Device, closeStream func() error, tracker *cudamem.Tracker, init func(*Lane) error) (*Lane, error) {
	l := &Lane{stream: stream, closeStream: closeStream, arena: cudamem.NewTrackedArena(dev, tracker)}
	err := init(l)
	if err == nil {
		if err = l.arena.Err(); err != nil {
			err = fmt.Errorf("cudalane: allocate: %w", err)
		}
	}
	if err != nil {
		return nil, errors.Join(err, l.Close())
	}
	return l, nil
}

// Stream returns the lane's stream.
func (l *Lane) Stream() *cuda.Stream { return l.stream }

// Arena returns the lane's arena. Close frees its allocations.
func (l *Lane) Arena() *cudamem.Arena { return l.arena }

// Defer registers release to run when the lane closes, after the stream
// has closed and before the arena is freed. Releases run in the reverse
// order of their registration, so a resource registered after the ones it
// uses is released before them. A release must not use the lane's stream.
func (l *Lane) Defer(release func() error) {
	l.releases = append(l.releases, release)
}

// Close closes the lane's stream, which waits for the work on it, runs the
// releases registered with Defer in reverse order, and frees the arena. It
// runs every step whatever errors earlier steps report, and returns them
// joined. Closing a closed lane does nothing.
func (l *Lane) Close() error {
	var errs []error
	if l.closeStream != nil {
		errs = append(errs, l.closeStream())
		l.closeStream = nil
	}
	for i := len(l.releases) - 1; i >= 0; i-- {
		errs = append(errs, l.releases[i]())
	}
	l.releases = nil
	errs = append(errs, l.arena.Free())
	return errors.Join(errs...)
}
