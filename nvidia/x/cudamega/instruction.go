package cudamega

import (
	"errors"
	"fmt"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// Instruction layout, in uint32 words from the start of a slot.
const (
	InstrTag      = 0  // tag word, release-stored last
	InstrVersion  = 1  // [InstructionVersion]
	InstrStepLo   = 2  // step id, low word
	InstrStepHi   = 3  // step id, high word
	InstrEpochLo  = 4  // membership epoch, low word
	InstrEpochHi  = 5  // membership epoch, high word
	InstrBudgetLo = 6  // device-time budget of the step in ns, low word
	InstrBudgetHi = 7  // device-time budget of the step in ns, high word
	InstrRows     = 8  // number of rows
	InstrOutputs  = 9  // number of output rows
	InstrFlags    = 10 // stepdesc.Flags
	InstrAbort    = 11 // nonzero: a cause code; exit with it instead of running
	InstrControl  = 12 // [InstructionStop] and future control bits
	InstrRowBase  = 16 // InstructionMaxRows rows of four words: token, pos, slot, seq
	InstrOutBase  = InstrRowBase + 4*InstructionMaxRows

	// InstructionWords is the size of one instruction slot in words.
	InstructionWords = (InstrOutBase + InstructionMaxRows + 31) &^ 31
)

// Completion layout, in uint32 words from the start of a slot.
const (
	DoneTag       = 0 // tag word, release-stored last
	DoneCause     = 1 // zero, or the cause code the step ended with
	DoneStepLo    = 2
	DoneStepHi    = 3
	DoneTokens    = 4 // number of output tokens
	DoneTokenBase = 8 // InstructionMaxRows output tokens

	// CompletionWords is the size of one completion slot in words.
	CompletionWords = (DoneTokenBase + InstructionMaxRows + 31) &^ 31
)

const (
	// InstructionVersion is the record version this package writes and
	// reads.
	InstructionVersion = 1

	// InstructionMaxRows is the most rows one instruction carries: the
	// c=16 decode bucket with room for four times as many.
	InstructionMaxRows = 64

	// InstructionStop in the control word tells the kernel to exit
	// cleanly, with no abort, without running the step. Its rows must be
	// empty.
	InstructionStop = 1 << 0
)

// InstructionTag returns the tag word of step s.
//
// It is the low 32 bits of s+1. A slot holds the tag of s or of s-N for a
// ring of N < 2³² slots, and those two always differ, so the truncation
// cannot make one step's slot read as another's.
func InstructionTag(s uint64) uint32 { return uint32(s + 1) }

// An Instruction is one step as the persistent kernel reads it.
type Instruction struct {
	StepID uint64
	Epoch  uint64
	// BudgetNs bounds, in nanoseconds of device clock, how long the
	// step's own waits may take once its instruction has been read.
	// Zero means the kernel's default.
	BudgetNs uint64
	Flags    stepdesc.Flags
	// Abort is zero to run the step, or a cause code the kernel exits
	// with instead.
	Abort   uint32
	Stop    bool
	Rows    []stepdesc.Row
	Outputs []uint32
}

// NewInstruction returns the instruction for descriptor d on a single GPU.
//
// The descriptor may name at most one active rank, since one persistent
// kernel runs one rank's rows; splitting a multi-rank step is the planner's
// job. d's DeadlineNs is host monotonic time, which the device cannot
// read, so the caller converts what is left of it into budgetNs.
func NewInstruction(d *stepdesc.Descriptor, budgetNs uint64) (Instruction, error) {
	if err := d.Validate(); err != nil {
		return Instruction{}, fmt.Errorf("cudamega: instruction from step %d: %w", d.StepID, err)
	}
	active := 0
	for r := range stepdesc.MaxRanks {
		if d.Active(r) {
			active++
		}
	}
	if active > 1 {
		return Instruction{}, fmt.Errorf("cudamega: instruction from step %d: %d active ranks, want at most 1", d.StepID, active)
	}
	in := Instruction{
		StepID:   d.StepID,
		Epoch:    d.Epoch,
		BudgetNs: budgetNs,
		Flags:    d.Flags,
		Abort:    d.Abort,
		Rows:     d.Rows,
		Outputs:  d.Outputs,
	}
	if err := in.validate(); err != nil {
		return Instruction{}, fmt.Errorf("cudamega: instruction from step %d: %w", d.StepID, err)
	}
	return in, nil
}

func (in *Instruction) validate() error {
	if len(in.Rows) > InstructionMaxRows {
		return fmt.Errorf("%d rows, more than %d", len(in.Rows), InstructionMaxRows)
	}
	if len(in.Outputs) > len(in.Rows) {
		return fmt.Errorf("%d outputs for %d rows", len(in.Outputs), len(in.Rows))
	}
	for i, o := range in.Outputs {
		if int64(o) >= int64(len(in.Rows)) {
			return fmt.Errorf("output %d names row %d of %d", i, o, len(in.Rows))
		}
	}
	if in.Stop && len(in.Rows) != 0 {
		return fmt.Errorf("stop instruction has %d rows", len(in.Rows))
	}
	return nil
}

// encode writes every word of in into slot except the tag.
func (in *Instruction) encode(slot []uint32) {
	clear(slot[1:])
	slot[InstrVersion] = InstructionVersion
	slot[InstrStepLo], slot[InstrStepHi] = uint32(in.StepID), uint32(in.StepID>>32)
	slot[InstrEpochLo], slot[InstrEpochHi] = uint32(in.Epoch), uint32(in.Epoch>>32)
	slot[InstrBudgetLo], slot[InstrBudgetHi] = uint32(in.BudgetNs), uint32(in.BudgetNs>>32)
	slot[InstrRows] = uint32(len(in.Rows))
	slot[InstrOutputs] = uint32(len(in.Outputs))
	slot[InstrFlags] = uint32(in.Flags)
	slot[InstrAbort] = in.Abort
	if in.Stop {
		slot[InstrControl] = InstructionStop
	}
	for i, r := range in.Rows {
		w := slot[InstrRowBase+4*i:]
		w[0], w[1], w[2], w[3] = uint32(r.Token), uint32(r.Pos), uint32(r.Slot), r.Seq
	}
	copy(slot[InstrOutBase:], in.Outputs)
}

// DecodeInstruction reads the instruction for step s from slot, as the
// kernel does once it has seen s's tag there. It returns an error, and the
// kernel exits with [stepdesc.AbortBadInstruction], when the record is not step s's
// or is malformed. Rows and Outputs are copies.
func DecodeInstruction(slot []uint32, s uint64) (Instruction, error) {
	if len(slot) < InstructionWords {
		return Instruction{}, fmt.Errorf("cudamega: decode instruction: %d words, want %d", len(slot), InstructionWords)
	}
	if v := slot[InstrVersion]; v != InstructionVersion {
		return Instruction{}, fmt.Errorf("cudamega: decode instruction: version %d, want %d", v, InstructionVersion)
	}
	in := Instruction{
		StepID:   uint64(slot[InstrStepLo]) | uint64(slot[InstrStepHi])<<32,
		Epoch:    uint64(slot[InstrEpochLo]) | uint64(slot[InstrEpochHi])<<32,
		BudgetNs: uint64(slot[InstrBudgetLo]) | uint64(slot[InstrBudgetHi])<<32,
		Flags:    stepdesc.Flags(slot[InstrFlags]),
		Abort:    slot[InstrAbort],
	}
	if in.StepID != s {
		return Instruction{}, fmt.Errorf("cudamega: decode instruction: step %d in the slot of step %d", in.StepID, s)
	}
	switch c := slot[InstrControl]; c {
	case 0:
	case InstructionStop:
		in.Stop = true
	default:
		return Instruction{}, fmt.Errorf("cudamega: decode instruction: control word %#x", c)
	}
	for _, w := range slot[InstrControl+1 : InstrRowBase] {
		if w != 0 {
			return Instruction{}, fmt.Errorf("cudamega: decode instruction: reserved word %#x", w)
		}
	}
	nrows, nout := slot[InstrRows], slot[InstrOutputs]
	if nrows > InstructionMaxRows || nout > InstructionMaxRows {
		return Instruction{}, fmt.Errorf("cudamega: decode instruction: %d rows and %d outputs, more than %d", nrows, nout, InstructionMaxRows)
	}
	if nrows > 0 {
		in.Rows = make([]stepdesc.Row, nrows)
	}
	for i := range in.Rows {
		w := slot[InstrRowBase+4*i:]
		in.Rows[i] = stepdesc.Row{Token: int32(w[0]), Pos: int32(w[1]), Slot: int32(w[2]), Seq: w[3]}
	}
	if nout > 0 {
		in.Outputs = append([]uint32(nil), slot[InstrOutBase:InstrOutBase+nout]...)
	}
	if err := in.validate(); err != nil {
		return Instruction{}, fmt.Errorf("cudamega: decode instruction: %w", err)
	}
	return in, nil
}

// A Completion is what the kernel reports for one step.
type Completion struct {
	StepID uint64
	// Cause is zero for a step that ran, or the cause code it ended with.
	Cause  uint32
	Tokens []int32
}

// PutCompletion writes c into the completion slot of its step and then
// stores the step's tag with release semantics. It is the kernel's side of
// the completion ring, for executors that model the kernel on the host.
func PutCompletion(slot []uint32, c Completion) error {
	if len(slot) < CompletionWords {
		return fmt.Errorf("cudamega: put completion: %d words, want %d", len(slot), CompletionWords)
	}
	if len(c.Tokens) > InstructionMaxRows {
		return fmt.Errorf("cudamega: put completion: %d tokens, more than %d", len(c.Tokens), InstructionMaxRows)
	}
	clear(slot[1:CompletionWords])
	slot[DoneCause] = c.Cause
	slot[DoneStepLo], slot[DoneStepHi] = uint32(c.StepID), uint32(c.StepID>>32)
	slot[DoneTokens] = uint32(len(c.Tokens))
	for i, t := range c.Tokens {
		slot[DoneTokenBase+i] = uint32(t)
	}
	atomic.StoreUint32(&slot[DoneTag], InstructionTag(c.StepID))
	return nil
}

// ErrRingFull is returned by [InstructionRing.Publish] when the slot the
// next step needs still holds a step the kernel has not completed.
var ErrRingFull = errors.New("cudamega: instruction ring full")

// An InstructionRing is the host's side of the rings through which a host
// drives a persistent decode kernel one step at a time without launching it
// again.
//
// The host and the kernel share two rings of fixed-size slots in
// GPU-visible memory: instruction slots, which only the host writes, and
// completion slots, which only the kernel writes. Step s uses slot s mod N
// of both rings. Each slot begins with a tag word, written last with a
// release store and read with an acquire load; the tag of step s is
// [InstructionTag](s). Every other word of a slot is written before its tag
// and read after it, so a reader that sees the tag of the step it wants sees
// the whole record.
//
// The host may write step s into a slot only after the kernel has
// completed step s-N there, which it learns from the completion slot's tag.
// So an instruction slot holds the tag of step s or of step s-N and nothing
// else; a kernel waiting for s that finds any third tag refuses it with
// [stepdesc.AbortBadInstruction] instead of waiting.
//
// Each record is a whole number of 128-byte lines, so a kernel polling one
// slot's tag shares its line with no other slot, and with no weight or KV
// data.
//
// An InstructionRing is not safe for concurrent use.
type InstructionRing struct {
	instr, done []uint32
	slots       int
	next        uint64 // the next step to publish
	seen        uint64 // the next step whose completion has not been read
}

// NewInstructionRing returns a ring over instr and done, which hold the
// same number of slots of [InstructionWords] and [CompletionWords] words,
// whose first step is base.
//
// It writes into every slot the tags of the step before base that would
// have used it, as both published and completed, so the kernel's first wait
// in each slot starts from the state every later wait does. The kernel must
// not be running yet.
func NewInstructionRing(instr, done []uint32, base uint64) (*InstructionRing, error) {
	n := len(instr) / InstructionWords
	if n == 0 || len(instr) != n*InstructionWords {
		return nil, fmt.Errorf("cudamega: instruction ring: %d words, not a positive multiple of %d", len(instr), InstructionWords)
	}
	if len(done) != n*CompletionWords {
		return nil, fmt.Errorf("cudamega: instruction ring: %d completion words, want %d for %d slots", len(done), n*CompletionWords, n)
	}
	clear(instr)
	clear(done)
	for k := range n {
		prev := base + uint64(k) - uint64(n)
		i := int((base + uint64(k)) % uint64(n))
		instr[i*InstructionWords+InstrTag] = InstructionTag(prev)
		done[i*CompletionWords+DoneTag] = InstructionTag(prev)
		done[i*CompletionWords+DoneStepLo] = uint32(prev)
		done[i*CompletionWords+DoneStepHi] = uint32(prev >> 32)
	}
	return &InstructionRing{instr: instr, done: done, slots: n, next: base, seen: base}, nil
}

// Slots returns the number of slots in the ring.
func (r *InstructionRing) Slots() int { return r.slots }

// Next returns the id of the next step to publish.
func (r *InstructionRing) Next() uint64 { return r.next }

func (r *InstructionRing) instrSlot(s uint64) []uint32 {
	i := int(s % uint64(r.slots))
	return r.instr[i*InstructionWords : (i+1)*InstructionWords]
}

func (r *InstructionRing) doneSlot(s uint64) []uint32 {
	i := int(s % uint64(r.slots))
	return r.done[i*CompletionWords : (i+1)*CompletionWords]
}

// Publish writes in as the next step and then stores its tag with release
// semantics. in.StepID must be [InstructionRing.Next]. It returns
// [ErrRingFull], writing nothing, while the completion of the step that
// last used the slot has not been returned by [InstructionRing.Poll]: the
// kernel would overwrite it.
func (r *InstructionRing) Publish(in *Instruction) error {
	if in.StepID != r.next {
		return fmt.Errorf("cudamega: publish step %d, want step %d", in.StepID, r.next)
	}
	if err := in.validate(); err != nil {
		return fmt.Errorf("cudamega: publish step %d: %w", in.StepID, err)
	}
	if r.next-r.seen >= uint64(r.slots) {
		return ErrRingFull
	}
	slot := r.instrSlot(in.StepID)
	in.encode(slot)
	atomic.StoreUint32(&slot[InstrTag], InstructionTag(in.StepID))
	r.next++
	return nil
}

// Poll returns the completion of the oldest published step not yet
// returned, and false if the kernel has not completed it.
func (r *InstructionRing) Poll() (Completion, bool) {
	if r.seen == r.next {
		return Completion{}, false
	}
	slot := r.doneSlot(r.seen)
	if atomic.LoadUint32(&slot[DoneTag]) != InstructionTag(r.seen) {
		return Completion{}, false
	}
	c := Completion{
		StepID: uint64(slot[DoneStepLo]) | uint64(slot[DoneStepHi])<<32,
		Cause:  slot[DoneCause],
	}
	n := min(slot[DoneTokens], InstructionMaxRows)
	if n > 0 {
		c.Tokens = make([]int32, n)
		for i := range c.Tokens {
			c.Tokens[i] = int32(slot[DoneTokenBase+i])
		}
	}
	r.seen++
	return c, true
}
