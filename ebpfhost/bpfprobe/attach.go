package bpfprobe

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"sync"

	"github.com/tmc/lib/ebpfhost/bpfload"
)

// Config identifies one uprobe file offset on a single Linux task (thread).
// Callers must explicitly attach each thread they intend to observe. PID -1
// and system-wide capture are refused by Attach; use AttachSystemGroup for
// explicit system-wide attachment. Offset is an ELF file offset, not a
// runtime virtual address. Return requests a uretprobe.
type Config struct {
	// ArgumentsMask selects entry ABI slots. Zero preserves legacy capture of
	// all eleven slots. Unrequested slots are zero and absent from Event's mask.
	ArgumentsMask uint16
	// NoArguments explicitly requests no entry arguments or entry pt_regs
	// metadata. It conflicts with ArgumentsMask. Return metadata is unchanged.
	NoArguments bool
	// ProcessGeneration captures the TGID leader start_boottime directly from
	// the kernel. It appends an identity footer; ordinary attachment is opt-in.
	ProcessGeneration              bool
	processLeaderOffset            uint32
	lifecycle, lifecycleExit       bool
	signalOffset, signalLiveOffset uint32
	selectedProcesses              bool
	selectionFD                    int
	// cpuFilter makes the program return before any observation unless it
	// runs on cpu. Every per-CPU perf event on a uprobe or tracepoint runs its
	// program on each hit, whichever CPU the event was opened for.
	cpuFilter bool
	cpu       uint32
	// UserStack captures up to eight user instruction addresses in a bounded
	// 1024-entry stack map. Symbols and Go goroutine identities are not inferred.
	UserStack bool
	Path      string
	Offset    uint64
	PID       int
	Tag       uint64
	Return    bool
	Capacity  int
	// OutputPointer captures an eight-byte value through OutputArgument on
	// successful (low 32-bit status zero) return. Entry and return probes must
	// share a nonzero CorrelationTag. Per-task nesting is bounded to eight;
	// maps are bounded to 4096 bindings and state failures remain explicit.
	OutputPointer bool
	// OutputArgument selects the scalar argument containing OutputPointer.
	OutputArgument uint8
	// MemoryRead requests a bounded copy of user memory.
	MemoryRead     *MemoryRead
	CorrelationTag uint64
	// InheritThreads is unsupported and rejected before attachment. Linux perf
	// reinitializes inherited uprobes in the child, which can prevent thread
	// creation. Attach existing tasks explicitly; future tasks remain unknown.
	InheritThreads       bool
	TGID                 uint32
	generationOffset     uint32
	execOffset, execSize uint32
}

// MemoryRead selects user memory relative to a scalar argument. Size must be
// 1..128 and Offset at most 4096. AtReturn saves the pointer at entry and reads
// it on the paired return, requiring a nonzero CorrelationTag on both probes.
// SuccessOnly gates return reads on a zero low 32-bit status. Argument is an
// observed ABI slot, not a source-language parameter index.
type MemoryRead struct {
	Argument    uint8
	Offset      uint32
	Size        uint16
	AtReturn    bool
	SuccessOnly bool
}

// usesOutputMaps reports whether c saves entry state for its paired return.
func usesOutputMaps(c Config) bool {
	return c.OutputPointer || c.MemoryRead != nil && c.MemoryRead.AtReturn
}

// OutputFailures reports missing entry state, nesting overflow, user-memory
// read refusal, and map operation failures. Counts include failed observations
// even when the event ring was full; they are not deduplicated request counts.
type OutputFailures struct{ Missing, Overflow, Unreadable, MapFailure, GenerationUnknown, ExecUnknown, StackFailure uint64 }

func (p *Probe) OutputFailures() (OutputFailures, error) {
	if p == nil {
		return OutputFailures{}, errors.New("bpf probe: nil probe")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return OutputFailures{}, errors.New("bpf probe: closed")
	}
	var values [7]uint64
	key := make([]byte, 4)
	value := make([]byte, 8)
	for i := range values {
		binary.LittleEndian.PutUint32(key, uint32(i+2))
		if err := p.counts.Lookup(key, value); err != nil {
			return OutputFailures{}, err
		}
		values[i] = binary.LittleEndian.Uint64(value)
	}
	return OutputFailures{Missing: values[0], Overflow: values[1], Unreadable: values[2], MapFailure: values[3], GenerationUnknown: values[4], ExecUnknown: values[5], StackFailure: values[6]}, nil
}

// Event records host uprobe register observations, not device execution.
// Timestamp is kernel monotonic nanoseconds; PIDTGID contains tgid in the
// upper 32 bits and tid in the lower 32 bits. On amd64 Arguments are the first
// six SysV integer argument registers followed by five stack slots. On arm64
// they are x0..x7 followed by three stack slots under AAPCS64.
// ArgumentsMask marks successfully acquired slots. Return probes have no
// arguments; ReturnValue alone is the return register observation.
type Event struct {
	// ProcessGeneration is the group leader start_boottime in kernel boot
	// nanoseconds. It is acquired at the probe, never inferred during draining.
	ProcessGenerationRequested, ProcessGenerationKnown bool
	ProcessGeneration                                  uint64
	// ProcessGenerationError is one when a bounded kernel identity read failed
	// or produced zero. An omitted identity has Requested=false and Error=0.
	ProcessGenerationError uint32
	// MemoryRequested distinguishes a configured read from omitted collection.
	// MemoryKnown means the entire requested copy succeeded. MemoryError uses
	// the same bits as OutputError. Memory is owned by this event.
	MemoryRequested, MemoryKnown bool
	MemoryError                  uint32
	Memory                       []byte
	UserStackRequested           bool
	StackID                      int64
	Stack                        []uint64
	StackUnavailable             string
	ExecID                       uint64
	ExecIDKnown                  bool
	ThreadGeneration             uint64
	ThreadGenerationKnown        bool
	OutputKnown                  bool
	Output                       uint64
	// OutputError bits mark missing state (1), depth overflow (2), unreadable
	// user memory (4), and map operation failure (8).
	OutputError                                   uint32
	ReturnKnown                                   bool
	ArgumentsMask                                 uint16
	Timestamp, PIDTGID, Tag                       uint64
	Arguments                                     [11]uint64
	ReturnValue, StackPointer, InstructionPointer uint64
}

// DecodeEvent decodes a little-endian normalized uprobe record. Legacy
// records contain 168 bytes. Memory reads of up to 64 bytes append 72 bytes;
// reads of 65..128 bytes append 136 bytes. ProcessGeneration appends another
// 16 bytes after any of these layouts.
func DecodeEvent(data []byte) (Event, error) {
	if len(data) != 168 && len(data) != 240 && len(data) != 184 && len(data) != 256 && len(data) != 304 && len(data) != 320 {
		return Event{}, errors.New("bpf probe: invalid event size")
	}
	var words [21]uint64
	for i := range words {
		words[i] = binary.LittleEndian.Uint64(data[i*8:])
	}
	if words[17]&^uint64(0x3ff07ff) != 0 {
		return Event{}, errors.New("bpf probe: invalid argument flags")
	}
	e := Event{Timestamp: words[0], PIDTGID: words[1], Tag: words[2], ReturnValue: words[14], StackPointer: words[15], InstructionPointer: words[16], ArgumentsMask: uint16(words[17]), ReturnKnown: words[17]&(1<<16) != 0}
	if e.ReturnKnown && e.ArgumentsMask != 0 {
		return Event{}, errors.New("bpf probe: return record claims arguments")
	}
	e.UserStackRequested = words[17]&(1<<24) != 0
	e.StackID = int64(words[20])
	if words[17]&(1<<25) != 0 && (!e.UserStackRequested || e.StackID >= 0) {
		return Event{}, errors.New("bpf probe: contradictory stack flags")
	}
	e.ExecID = words[19]
	e.ExecIDKnown = words[17]&(1<<23) == 0
	e.ThreadGeneration = words[18]
	e.ThreadGenerationKnown = words[17]&(1<<22) == 0 && e.ThreadGeneration != 0
	e.OutputKnown = words[17]&(1<<17) != 0
	e.OutputError = uint32(words[17]>>18) & 15
	if e.OutputKnown {
		if !e.ReturnKnown || e.OutputError != 0 {
			return Event{}, errors.New("bpf probe: contradictory output flags")
		}
		e.Output = words[3]
	}
	if !e.ReturnKnown {
		copy(e.Arguments[:], words[3:14])
	}
	if len(data) == 240 || len(data) == 256 || len(data) == 304 || len(data) == 320 {
		capacity := 64
		if len(data) == 304 || len(data) == 320 {
			capacity = 128
		}
		meta := binary.LittleEndian.Uint64(data[168+capacity:])
		size := int(meta & 0xffff)
		e.MemoryRequested = meta&(1<<16) != 0
		e.MemoryKnown = meta&(1<<17) != 0
		e.MemoryError = uint32(meta>>18) & 15
		if meta & ^uint64(0x3fffff) != 0 || size > capacity || (capacity == 128 && e.MemoryRequested && size <= 64) || (e.MemoryRequested && size == 0) || (!e.MemoryRequested && meta != 0) || (e.MemoryKnown && (!e.MemoryRequested || e.MemoryError != 0)) {
			return Event{}, errors.New("bpf probe: invalid memory flags")
		}
		if e.MemoryKnown {
			e.Memory = append([]byte(nil), data[168:168+size]...)
		}
	}
	if len(data) == 184 || len(data) == 256 || len(data) == 320 {
		offset := len(data) - 16
		value := binary.LittleEndian.Uint64(data[offset:])
		flags := binary.LittleEndian.Uint64(data[offset+8:])
		e.ProcessGenerationRequested = flags&1 != 0
		e.ProcessGenerationKnown = flags&2 != 0
		e.ProcessGenerationError = uint32(flags >> 2)
		if flags & ^uint64(7) != 0 || !e.ProcessGenerationRequested || (e.ProcessGenerationKnown && (value == 0 || e.ProcessGenerationError != 0)) || (!e.ProcessGenerationKnown && (value != 0 || e.ProcessGenerationError != 1)) {
			return Event{}, errors.New("bpf probe: invalid process generation flags")
		}
		e.ProcessGeneration = value
	}
	return e, nil
}

// Probe owns a perf-event attachment, loaded BPF program, and ring buffer.
// Closing disables capture and unmaps buffers; Close is idempotent.
type Probe struct {
	closeErr                           error
	stacks                             *bpfload.Object
	TaskExecOffset, TaskExecSize       uint32
	KernelBTFHash                      string
	TaskStartOffset                    uint32
	TaskGroupLeaderOffset              uint32
	TaskSignalOffset, SignalLiveOffset uint32
	mu                                 sync.Mutex
	ring                               *Ring
	perf                               *os.File
	program, events, counts            *bpfload.Object
	extras                             []*bpfload.Object
	closed                             bool
}

// Read waits for and decodes the next record. It may be canceled by ctx or
// Close. It does not infer device timestamps or request identities.
func (p *Probe) Read(ctx context.Context) (Event, error) {
	if p == nil {
		return Event{}, errors.New("bpf probe: nil probe")
	}
	if p.ring == nil {
		return Event{}, errors.New("bpf probe: uninitialized probe")
	}
	raw, err := p.ring.Read(ctx)
	if err != nil {
		return Event{}, err
	}
	e, err := DecodeEvent(raw)
	if err != nil {
		return Event{}, err
	}
	if e.UserStackRequested {
		if e.StackID < 0 {
			e.StackUnavailable = fmt.Sprintf("kernel_stack_error:%d", e.StackID)
		} else {
			p.mu.Lock()
			if p.closed || p.stacks == nil {
				e.StackUnavailable = "stack_map_closed"
			} else {
				key := make([]byte, 4)
				binary.LittleEndian.PutUint32(key, uint32(e.StackID))
				value := make([]byte, 64)
				if err := p.stacks.Lookup(key, value); err != nil {
					e.StackUnavailable = fmt.Sprintf("stack_lookup:%v", err)
				} else {
					for i := 0; i < 8; i++ {
						address := binary.LittleEndian.Uint64(value[i*8:])
						if address == 0 {
							break
						}
						e.Stack = append(e.Stack, address)
					}
					if len(e.Stack) == 0 {
						e.StackUnavailable = "empty_stack"
					}
				}
			}
			p.mu.Unlock()
		}
	}
	return e, nil
}

// Counts reports successful ring submissions and failed submissions. Counts
// are monotonic kernel counters; callers should sample after disabling capture
// when they need a final completeness decision.
func (p *Probe) Counts() (submitted, dropped uint64, err error) {
	if p == nil {
		return 0, 0, errors.New("bpf probe: nil probe")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return 0, 0, errors.New("bpf probe: closed")
	}
	key := make([]byte, 4)
	value := make([]byte, 8)
	if err = p.counts.Lookup(key, value); err != nil {
		return
	}
	submitted = binary.LittleEndian.Uint64(value)
	binary.LittleEndian.PutUint32(key, 1)
	if err = p.counts.Lookup(key, value); err != nil {
		return
	}
	dropped = binary.LittleEndian.Uint64(value)
	return
}

func (p *Probe) Close() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return p.closeErr
	}
	p.closed = true
	var errs []error
	if p.perf != nil {
		errs = append(errs, p.perf.Close())
	}
	if p.ring != nil {
		errs = append(errs, p.ring.Close())
	}
	errs = append(errs, p.program.Close(), p.events.Close(), p.counts.Close(), p.stacks.Close())
	for _, o := range p.extras {
		errs = append(errs, o.Close())
	}
	p.closeErr = errors.Join(errs...)
	return p.closeErr
}

func validateConfig(c Config) (Config, error) {
	if c.ArgumentsMask & ^uint16(0x7ff) != 0 || c.NoArguments && c.ArgumentsMask != 0 {
		return c, errors.New("bpf probe: invalid argument capture mask")
	}
	if c.OutputPointer && argumentMask(c)&(1<<c.OutputArgument) == 0 {
		return c, errors.New("bpf probe: output pointer argument must be captured")
	}
	if c.MemoryRead != nil && argumentMask(c)&(1<<c.MemoryRead.Argument) == 0 {
		return c, errors.New("bpf probe: memory pointer argument must be captured")
	}

	if c.InheritThreads {
		return c, errors.New("bpf probe: perf uprobe inheritance unsupported: child initialization can fail")
	}
	if c.OutputArgument > 10 {
		return c, errors.New("bpf probe: output argument outside 0..10")
	}
	if m := c.MemoryRead; m != nil {
		if c.OutputPointer {
			return c, errors.New("bpf probe: conflicting memory reads")
		}
		if m.Argument > 10 || m.Size == 0 || m.Size > 128 || m.Offset > 4096 {
			return c, errors.New("bpf probe: invalid memory read bounds")
		}
		if m.AtReturn && c.CorrelationTag == 0 {
			return c, errors.New("bpf probe: memory correlation tag required")
		}
		if !m.AtReturn && (c.Return || m.SuccessOnly) {
			return c, errors.New("bpf probe: entry memory read cannot require return")
		}
		copy := *m
		c.MemoryRead = &copy
	}
	if c.OutputPointer && c.CorrelationTag == 0 {
		return c, errors.New("bpf probe: output correlation tag required")
	}
	if c.PID <= 0 {
		return c, errors.New("bpf probe: positive task id required")
	}
	if c.Path == "" {
		return c, errors.New("bpf probe: missing path")
	}
	info, err := os.Stat(c.Path)
	if err != nil {
		return c, fmt.Errorf("bpf probe: stat binary: %w", err)
	}
	if !info.Mode().IsRegular() || c.Offset >= uint64(info.Size()) {
		return c, errors.New("bpf probe: invalid binary file offset")
	}
	if c.Capacity == 0 {
		c.Capacity = 1 << 20
	}
	return c, nil
}

// ProcessGenerationFailures reports refused leader identity reads, including
// events dropped by a full ring. Probes configured without ProcessGeneration
// have no such counter; their map lookup returns an error, never a zero count.
func (p *Probe) ProcessGenerationFailures() (uint64, error) {
	if p == nil {
		return 0, errors.New("bpf probe: nil probe")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return 0, errors.New("bpf probe: closed")
	}
	key := make([]byte, 4)
	value := make([]byte, 8)
	binary.LittleEndian.PutUint32(key, 9)
	if err := p.counts.Lookup(key, value); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(value), nil
}

func argumentMask(c Config) uint16 {
	if c.NoArguments || c.lifecycle {
		return 0
	}
	if c.ArgumentsMask == 0 {
		return 0x7ff
	}
	return c.ArgumentsMask
}
