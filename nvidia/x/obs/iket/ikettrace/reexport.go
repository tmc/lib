package ikettrace

import "github.com/tmc/lib/nvidia/x/obs/iket/ring"

var RingHeader = ring.Header

const (
	EventSize            = ring.EventSize
	DefaultMaxStuckPolls = ring.DefaultMaxStuckPolls
)

var ErrNoEvents = ring.ErrNoEvents

type (
	RingConfig         = ring.Config
	Event              = ring.Event
	RingTrace          = ring.Trace
	DropError          = ring.DropError
	LiveStreamConsumer = ring.LiveStreamConsumer
)

func NewRingBuffer(c RingConfig) ([]byte, error) { return ring.NewBuffer(c) }
func DecodeRing(b []byte) (*RingTrace, error)    { return ring.Decode(b) }
func NewLiveStreamConsumer(c RingConfig) (*LiveStreamConsumer, error) {
	return ring.NewLiveStreamConsumer(c)
}
