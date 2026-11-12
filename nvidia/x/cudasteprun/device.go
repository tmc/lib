package cudasteprun

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
)

// A StreamDevice is the [Device] for one CUDA stream.
type StreamDevice struct {
	dev    *cuda.Device
	stream *cuda.Stream
	events []*cuda.Event
	start  time.Time
}

// NewDevice returns a Device that queues its work on stream, which belongs to
// dev. The caller keeps both open until after [StreamDevice.Close] and must
// not queue other work on the stream, or run other work on the device, while
// a measurement is in progress.
//
// Device timestamps are CUDA events, whose differences the driver reports as
// a float32 count of milliseconds, with a resolution near half a microsecond.
func NewDevice(dev *cuda.Device, stream *cuda.Stream) (*StreamDevice, error) {
	if dev == nil || stream == nil {
		return nil, errors.New("cudasteprun: nil device or stream")
	}
	return &StreamDevice{dev: dev, stream: stream, start: time.Now()}, nil
}

// Close waits for queued work and releases the device's events.
func (d *StreamDevice) Close() error {
	err := d.Wait()
	for _, e := range d.events {
		if e == nil {
			continue
		}
		if cerr := e.Close(); err == nil {
			err = cerr
		}
	}
	d.events = nil
	return err
}

// Launch implements [Device]. It sets the launcher's stream.
func (d *StreamDevice) Launch(l Launch) error {
	if l.Launcher == nil {
		return errors.New("cudasteprun: launch has no launcher")
	}
	return l.Launcher.On(d.stream).Launch(l.Args...)
}

// Stamp implements [Device] by recording a CUDA event on the stream.
func (d *StreamDevice) Stamp(slot int) error {
	if slot < 0 {
		return fmt.Errorf("cudasteprun: stamp slot %d", slot)
	}
	for len(d.events) <= slot {
		d.events = append(d.events, nil)
	}
	if d.events[slot] == nil {
		e, err := d.dev.NewEvent()
		if err != nil {
			return fmt.Errorf("cudasteprun: new event: %w", err)
		}
		d.events[slot] = e
	}
	return d.events[slot].Record(d.stream)
}

// Elapsed implements [Device].
func (d *StreamDevice) Elapsed(from, to int) (time.Duration, error) {
	for _, slot := range []int{from, to} {
		if slot < 0 || slot >= len(d.events) || d.events[slot] == nil {
			return 0, fmt.Errorf("cudasteprun: stamp slot %d not recorded", slot)
		}
	}
	return d.events[to].ElapsedSince(d.events[from])
}

// Wait implements [Device].
func (d *StreamDevice) Wait() error {
	return d.stream.Synchronize(context.Background())
}

func (d *StreamDevice) copy(b Buffer, host []byte, toHost bool) error {
	if b.Bytes != len(host) || b.Bytes <= 0 {
		return fmt.Errorf("cudasteprun: buffer %q is %d bytes, host slice is %d", b.Name, b.Bytes, len(host))
	}
	if err := d.Wait(); err != nil {
		return err
	}
	var pin runtime.Pinner
	pin.Pin(&host[0])
	defer pin.Unpin()
	p := unsafe.Pointer(&host[0])
	return d.dev.WithContext(func() error {
		if toHost {
			return b.Ptr.CopyToHostPtr(p, uint(b.Bytes))
		}
		return b.Ptr.CopyFromHostPtr(p, uint(b.Bytes))
	})
}

// Read implements [Device] with a synchronous copy after a stream wait.
func (d *StreamDevice) Read(b Buffer, dst []byte) error { return d.copy(b, dst, true) }

// Write implements [Device] with a synchronous copy after a stream wait.
func (d *StreamDevice) Write(b Buffer, src []byte) error { return d.copy(b, src, false) }

// Clock implements [Device].
func (d *StreamDevice) Clock() time.Duration { return time.Since(d.start) }

// Graph implements [Device]. It builds the graph node by node with
// [cudagraph.Graph.AddLauncher], each launch depending on the one before,
// which is the chain a capture of the same launches on one stream records.
// Building it this way leaves the graph owning each node's arguments, which
// is what lets [Replayer.SetArgs] replace them through
// [cudagraph.Exec.UpdateKernelNode]; a captured node's arguments cannot be
// updated one launch at a time.
//
// A launch with an attribute a graph node cannot carry, such as programmatic
// stream serialization, is refused.
func (d *StreamDevice) Graph(launches []Launch) (Replayer, error) {
	g, err := cudagraph.New(d.dev)
	if err != nil {
		if g != nil {
			g.Destroy()
		}
		return nil, err
	}
	sg := &streamGraph{dev: d, graph: g}
	var deps []*cudagraph.Node
	for i, l := range launches {
		if l.Launcher == nil {
			sg.Close()
			return nil, fmt.Errorf("launch %d has no launcher", i)
		}
		node, err := g.AddLauncher(l.Launcher, l.Args, deps...)
		if err != nil {
			sg.Close()
			return nil, fmt.Errorf("launch %d (%s): %w", i, l.Class, err)
		}
		sg.nodes = append(sg.nodes, node)
		deps = []*cudagraph.Node{node}
	}
	sg.exec, err = g.Instantiate()
	if err != nil {
		sg.Close()
		return nil, err
	}
	return sg, nil
}

type streamGraph struct {
	dev   *StreamDevice
	graph *cudagraph.Graph
	exec  *cudagraph.Exec
	nodes []*cudagraph.Node
}

func (g *streamGraph) Replay() error {
	if g.exec == nil {
		return errors.New("cudasteprun: graph is closed")
	}
	return g.exec.Launch(g.dev.stream)
}

func (g *streamGraph) SetArgs(i int, args ...any) error {
	if g.exec == nil {
		return errors.New("cudasteprun: graph is closed")
	}
	return g.exec.UpdateKernelNode(g.nodes[i], driver.Dim3{}, args...)
}

func (g *streamGraph) Close() error {
	var err error
	if g.exec != nil {
		err = g.exec.Destroy()
		g.exec = nil
	}
	if g.graph != nil {
		if gerr := g.graph.Destroy(); err == nil {
			err = gerr
		}
		g.graph = nil
	}
	return err
}
