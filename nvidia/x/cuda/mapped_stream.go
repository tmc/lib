package cuda

import (
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
)

// mappedStreamHeaderBytes is the combined size of the 64-byte cacheline-aligned
// host-to-device command header and 64-byte device-to-host telemetry header.
const mappedStreamHeaderBytes = 128

// MappedStreamConfig configures a zero-copy host-mapped frame, token ring,
// and dynamic SM budget command bridge for a persistent megakernel.
type MappedStreamConfig struct {
	FrameWidth    int // Doom framebuffer width in pixels (e.g. 320)
	FrameHeight   int // Doom framebuffer height in pixels (e.g. 200)
	TokenRingSize int // Power-of-two byte capacity of the live token ring (e.g. 4096 or 65536)
	TotalSMs      int // Total streaming multiprocessors managed across roles (e.g. 48 on GB10)
}

// Validate checks that all dimensions, ring capacities, and SM counts in c are valid.
func (c MappedStreamConfig) Validate() error {
	if c.FrameWidth <= 0 || c.FrameHeight <= 0 {
		return fmt.Errorf("cudamem: frame dimensions must be > 0, got %dx%d", c.FrameWidth, c.FrameHeight)
	}
	if c.TokenRingSize <= 0 || (c.TokenRingSize&(c.TokenRingSize-1)) != 0 {
		return fmt.Errorf("cudamem: token ring size must be a positive power of two, got %d", c.TokenRingSize)
	}
	if c.TotalSMs < 3 {
		return fmt.Errorf("cudamem: total SMs must be >= 3 to assign at least 1 SM per role, got %d", c.TotalSMs)
	}
	return nil
}

// TotalMappedBytes returns the total page-locked mapped byte footprint required
// by c, or 0 if c is invalid.
func (c MappedStreamConfig) TotalMappedBytes() int {
	if err := c.Validate(); err != nil {
		return 0
	}
	return mappedStreamHeaderBytes + c.TokenRingSize + c.FrameWidth*c.FrameHeight
}

// SMBudgetCommand represents a lock-free host-to-device control word updating
// dynamic SM role allocations and Doom keyboard input masks without stopping
// the persistent kernel.
type SMBudgetCommand struct {
	Seq         uint64
	TrainSMs    uint32
	ServeSMs    uint32
	SimSMs      uint32
	DoomKeyMask uint32
	PromptReset uint32
}

// LiveStreamSnapshot holds a consistent host-side read of device telemetry,
// active SM role assignments, recent generated text, and framebuffer pixels.
type LiveStreamSnapshot struct {
	FrameSeq    uint64
	Steps       uint32
	Tokens      uint32
	Loss        float32
	TrainSMs    uint32
	ServeSMs    uint32
	SimSMs      uint32
	RecentText  string
	FramePixels []byte
}

type publishedFrameState struct {
	frameSeq uint64
	steps    uint32
	tokens   uint32
	loss     float32
	text     string
	pixels   []byte
}

// MappedStreamBridge provides lock-free host-side zero-copy streaming of
// persistent kernel telemetry, token ring bytes, and Doom framebuffer snapshots
// alongside dynamic host-to-device SM budget reallocation.
type MappedStreamBridge struct {
	cfg       MappedStreamConfig
	cmdSeq    atomic.Uint64
	frameSeq  atomic.Uint64
	latestCmd atomic.Pointer[SMBudgetCommand]
	latestFrm atomic.Pointer[publishedFrameState]
	ringAlloc MappedAllocation[byte]
	fbAlloc   MappedAllocation[byte]
}

// NewMappedStreamBridge validates cfg and allocates a zero-copy stream bridge
// with a balanced initial SM budget totaling cfg.TotalSMs.
func NewMappedStreamBridge(cfg MappedStreamConfig) (*MappedStreamBridge, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	ringAlloc, err := NewSimulatedMapped[byte](cfg.TokenRingSize)
	if err != nil {
		return nil, fmt.Errorf("cudamem: alloc token ring: %w", err)
	}
	fbBytes := cfg.FrameWidth * cfg.FrameHeight
	fbAlloc, err := NewSimulatedMapped[byte](fbBytes)
	if err != nil {
		_ = ringAlloc.Close()
		return nil, fmt.Errorf("cudamem: alloc framebuffer: %w", err)
	}

	simSMs := uint32(cfg.TotalSMs / 12)
	if simSMs < 1 {
		simSMs = 1
	}
	serveSMs := uint32(cfg.TotalSMs / 6)
	if serveSMs < 1 {
		serveSMs = 1
	}
	if int(simSMs+serveSMs) >= cfg.TotalSMs {
		simSMs = 1
		serveSMs = 1
	}
	trainSMs := uint32(cfg.TotalSMs) - serveSMs - simSMs

	b := &MappedStreamBridge{
		cfg:       cfg,
		ringAlloc: ringAlloc,
		fbAlloc:   fbAlloc,
	}
	initCmd := &SMBudgetCommand{
		Seq:      1,
		TrainSMs: trainSMs,
		ServeSMs: serveSMs,
		SimSMs:   simSMs,
	}
	b.cmdSeq.Store(1)
	b.latestCmd.Store(initCmd)
	b.latestFrm.Store(&publishedFrameState{
		pixels: make([]byte, fbBytes),
	})
	return b, nil
}

// Config returns the bridge's validated stream configuration.
func (b *MappedStreamBridge) Config() MappedStreamConfig {
	if b == nil {
		return MappedStreamConfig{}
	}
	return b.cfg
}

// SetSMBudget atomically publishes a new dynamic SM role partition to the
// persistent kernel. Each role must receive at least 1 SM and the sum must
// equal TotalSMs.
func (b *MappedStreamBridge) SetSMBudget(trainSMs, serveSMs, simSMs uint32) error {
	if b == nil {
		return errors.New("cudamem: nil mapped stream bridge")
	}
	if trainSMs < 1 || serveSMs < 1 || simSMs < 1 {
		return fmt.Errorf("cudamem: each SM role must have >= 1 SM, got train=%d serve=%d sim=%d",
			trainSMs, serveSMs, simSMs)
	}
	total := uint64(trainSMs) + uint64(serveSMs) + uint64(simSMs)
	if total != uint64(b.cfg.TotalSMs) {
		return fmt.Errorf("cudamem: SM budget sum %d (%d+%d+%d) does not equal TotalSMs %d",
			total, trainSMs, serveSMs, simSMs, b.cfg.TotalSMs)
	}
	prev := b.LatestCommand()
	seq := b.cmdSeq.Add(1)
	next := &SMBudgetCommand{
		Seq:         seq,
		TrainSMs:    trainSMs,
		ServeSMs:    serveSMs,
		SimSMs:      simSMs,
		DoomKeyMask: prev.DoomKeyMask,
		PromptReset: prev.PromptReset,
	}
	b.latestCmd.Store(next)
	return nil
}

// PushDoomKeys atomically updates the host-to-device Doom input key bitmask
// and advances the command sequence number.
func (b *MappedStreamBridge) PushDoomKeys(mask uint32) {
	if b == nil {
		return
	}
	prev := b.LatestCommand()
	seq := b.cmdSeq.Add(1)
	next := &SMBudgetCommand{
		Seq:         seq,
		TrainSMs:    prev.TrainSMs,
		ServeSMs:    prev.ServeSMs,
		SimSMs:      prev.SimSMs,
		DoomKeyMask: mask,
		PromptReset: prev.PromptReset,
	}
	b.latestCmd.Store(next)
}

// PublishDeviceFrame publishes a new device-to-host telemetry, token text, and
// framebuffer snapshot into the mapped stream bridge.
func (b *MappedStreamBridge) PublishDeviceFrame(steps, tokens uint32, loss float32, text []byte, fb []byte) {
	if b == nil {
		return
	}
	if len(text) > b.cfg.TokenRingSize {
		text = text[len(text)-b.cfg.TokenRingSize:]
	}
	if ringSlice := b.ringAlloc.HostSlice(); len(ringSlice) >= len(text) {
		copy(ringSlice, text)
	}

	fbSize := b.cfg.FrameWidth * b.cfg.FrameHeight
	pixels := make([]byte, fbSize)
	copy(pixels, fb)
	if fbSlice := b.fbAlloc.HostSlice(); len(fbSlice) == fbSize {
		copy(fbSlice, pixels)
	}

	seq := b.frameSeq.Add(1)
	b.latestFrm.Store(&publishedFrameState{
		frameSeq: seq,
		steps:    steps,
		tokens:   tokens,
		loss:     loss,
		text:     string(text),
		pixels:   pixels,
	})
}

// Snapshot returns a consistent, lock-free [LiveStreamSnapshot] combining the
// latest device frame and active SM budget command.
func (b *MappedStreamBridge) Snapshot() LiveStreamSnapshot {
	if b == nil {
		return LiveStreamSnapshot{}
	}
	cmd := b.LatestCommand()
	frm := b.latestFrm.Load()
	if frm == nil {
		return LiveStreamSnapshot{
			TrainSMs: cmd.TrainSMs,
			ServeSMs: cmd.ServeSMs,
			SimSMs:   cmd.SimSMs,
		}
	}
	pixelsCopy := make([]byte, len(frm.pixels))
	copy(pixelsCopy, frm.pixels)
	return LiveStreamSnapshot{
		FrameSeq:    frm.frameSeq,
		Steps:       frm.steps,
		Tokens:      frm.tokens,
		Loss:        frm.loss,
		TrainSMs:    cmd.TrainSMs,
		ServeSMs:    cmd.ServeSMs,
		SimSMs:      cmd.SimSMs,
		RecentText:  frm.text,
		FramePixels: pixelsCopy,
	}
}

// LatestCommand returns the most recently published [SMBudgetCommand].
func (b *MappedStreamBridge) LatestCommand() SMBudgetCommand {
	if b == nil {
		return SMBudgetCommand{}
	}
	cmd := b.latestCmd.Load()
	if cmd == nil {
		return SMBudgetCommand{}
	}
	return *cmd
}

// EmitCUDA generates a 64-byte aligned CUDA C++ mapped stream struct and
// lock-free device helper functions for polling host SM budget commands and
// publishing device telemetry frames over CU_MEMHOSTALLOC_DEVICEMAP memory.
func (b *MappedStreamBridge) EmitCUDA(structName string) (string, error) {
	if b == nil {
		return "", errors.New("cudamem: nil mapped stream bridge")
	}
	name := strings.TrimSpace(structName)
	if !isValidCIdentifier(name) {
		return "", fmt.Errorf("cudamem: invalid CUDA struct identifier %q", structName)
	}
	fbBytes := b.cfg.FrameWidth * b.cfg.FrameHeight
	code := fmt.Sprintf(`struct __align__(64) %s {
    // Host-to-device dynamic SM budget and input command cacheline (64B)
    unsigned long long cmd_seq;
    unsigned int train_sms;
    unsigned int serve_sms;
    unsigned int sim_sms;
    unsigned int doom_key_mask;
    unsigned int prompt_reset;
    unsigned char _pad_cmd[36];

    // Device-to-host telemetry cacheline (64B)
    unsigned long long frame_seq;
    unsigned int steps;
    unsigned int tokens;
    float loss;
    unsigned char _pad_telemetry[44];

    // Zero-copy device-to-host ring and Doom framebuffer
    unsigned char token_ring[%d];
    unsigned char framebuffer[%d];
};

__device__ __forceinline__ void %s_poll_command(
    const volatile %s* __restrict__ stream,
    unsigned long long* __restrict__ seq,
    unsigned int* __restrict__ train_sms,
    unsigned int* __restrict__ serve_sms,
    unsigned int* __restrict__ sim_sms,
    unsigned int* __restrict__ doom_key_mask
) {
    *seq = stream->cmd_seq;
    *train_sms = stream->train_sms;
    *serve_sms = stream->serve_sms;
    *sim_sms = stream->sim_sms;
    *doom_key_mask = stream->doom_key_mask;
}

__device__ __forceinline__ void %s_publish_frame(
    volatile %s* __restrict__ stream,
    unsigned long long next_frame_seq,
    unsigned int steps,
    unsigned int tokens,
    float loss
) {
    stream->steps = steps;
    stream->tokens = tokens;
    stream->loss = loss;
    __threadfence_system();
    stream->frame_seq = next_frame_seq;
}
`, name, b.cfg.TokenRingSize, fbBytes, name, name, name, name)
	return code, nil
}

func isValidCIdentifier(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		ch := s[i]
		isAlpha := (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_'
		isDigit := ch >= '0' && ch <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

// Close releases any owned mapped backing allocations. Close is idempotent and nil-safe.
func (b *MappedStreamBridge) Close() error {
	if b == nil {
		return nil
	}
	return errors.Join(b.ringAlloc.Close(), b.fbAlloc.Close())
}
