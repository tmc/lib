package nccldev

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/nccl"
)

// Requirements are the device resources a [DevCommSession] reserves.
type Requirements struct {
	// Barriers is the number of hybrid (LSA + GIN) barriers requested on
	// the device communicator (ncclDevCommRequirements.barrierCount).
	Barriers int
	// LsaBarriers is the number of LSA barriers, reserved with
	// [nccl.LsaBarrierCreateRequirement] on the LSA team.
	LsaBarriers int
	// LLA2ABlocks and LLA2ASlots size the low-latency all-to-all
	// buffer reserved with [nccl.LLA2ACreateRequirement]; zero
	// reserves none.
	LLA2ABlocks, LLA2ASlots int
	// Multimem asks for the LSA team's multicast handle.
	Multimem bool

	// GinConnection selects the GIN peer connectivity topology. When left
	// as [nccl.GinConnectionNone] and any GIN resource is requested,
	// [NewDevCommSession] defaults it to [nccl.GinConnectionFull] (or
	// [nccl.GinConnectionRail] when only RailGinBarriers is positive).
	GinConnection nccl.GinConnectionType
	// GinType selects a specific GIN backend, or [nccl.GinTypeNone] to
	// accept any backend supported by the communicator.
	GinType nccl.GinType
	// GinForceEnable forces GIN initialization even when no explicit
	// signals, counters or barriers are requested.
	GinForceEnable bool
	// GinContexts is a hint for the number of GIN contexts to allocate;
	// zero keeps the NCCL default (4).
	GinContexts int
	// GinSignals and GinCounters reserve device-accessible GIN signals and
	// counters starting at [DevCommSession.GinSignal0] and
	// [DevCommSession.GinCounter0].
	GinSignals, GinCounters int
	// GinQueueDepth overrides the GIN work-queue depth when positive.
	GinQueueDepth int
	// GinBarriers reserves GIN barrier handles via
	// [nccl.Comm.GinBarrierCreateRequirement] into
	// [DevCommSession.GinBarrier].
	GinBarriers int
	// WorldGinBarriers and RailGinBarriers reserve built-in GIN barriers
	// on the world and rail teams (ncclDevComm_WorldGinBarrier and
	// ncclDevComm_RailGinBarrier).
	WorldGinBarriers, RailGinBarriers int
}

func (r Requirements) needsGin() bool {
	return r.GinForceEnable ||
		r.GinConnection != nccl.GinConnectionNone ||
		r.GinType != nccl.GinTypeNone ||
		r.GinContexts > 0 ||
		r.GinSignals > 0 ||
		r.GinCounters > 0 ||
		r.GinQueueDepth > 0 ||
		r.GinBarriers > 0 ||
		r.WorldGinBarriers > 0 ||
		r.RailGinBarriers > 0
}

func (r Requirements) validate() error {
	if r.Barriers < 0 || r.LsaBarriers < 0 || r.LLA2ABlocks < 0 || r.LLA2ASlots < 0 ||
		r.GinContexts < 0 || r.GinSignals < 0 || r.GinCounters < 0 || r.GinQueueDepth < 0 ||
		r.GinBarriers < 0 || r.WorldGinBarriers < 0 || r.RailGinBarriers < 0 {
		return errors.New("nccldev: negative requirement")
	}
	if (r.LLA2ABlocks == 0) != (r.LLA2ASlots == 0) {
		return errors.New("nccldev: LLA2A blocks and slots must both be zero or both positive")
	}
	if r.GinConnection < nccl.GinConnectionNone || r.GinConnection > nccl.GinConnectionCustomStride {
		return fmt.Errorf("nccldev: invalid GIN connection type %v", r.GinConnection)
	}
	if r.GinType < nccl.GinTypeNone || r.GinType == 1 || r.GinType >= nccl.GinMaxTypes {
		return fmt.Errorf("nccldev: invalid GIN type %v", r.GinType)
	}
	return nil
}

// A DevCommSession is a device communicator and the resource handles a
// kernel passes to the device API.
type DevCommSession struct {
	// Comm is the device communicator. A kernel receives it by
	// pointer, from a copy of [DevCommSession.Bytes] in device memory.
	Comm nccl.DevComm
	// Lsa, World and Rail are the communicator's LSA, world and rail
	// teams, for the device calls that take a team.
	Lsa   nccl.Team
	World nccl.Team
	Rail  nccl.Team
	// LsaBarrier, LLA2A, GinBarrier, GinSignal0 and GinCounter0 are
	// valid once NewDevCommSession returns.
	LsaBarrier  nccl.LsaBarrierHandle
	LLA2A       nccl.LLA2AHandle
	GinBarrier  nccl.GinBarrierHandle
	GinSignal0  nccl.GinSignal
	GinCounter0 nccl.GinCounter

	comm nccl.Comm
	reqs nccl.DevCommRequirements
	res  [4]nccl.DevResourceRequirements
}

// NewDevCommSession creates a device communicator for comm with r's
// resources. It is collective: every rank of comm must call it.
func NewDevCommSession(comm nccl.Comm, r Requirements) (*DevCommSession, error) {
	if err := r.validate(); err != nil {
		return nil, err
	}
	// The session is heap-allocated and its address is stable: NCCL
	// writes the buffer handles through pointers into it.
	s := &DevCommSession{comm: comm, reqs: nccl.NewDevCommRequirements()}
	var err error
	if s.Lsa, err = comm.TeamLsa(); err != nil {
		return nil, fmt.Errorf("nccldev: lsa team: %w", err)
	}
	if s.World, err = comm.TeamWorld(); err != nil {
		return nil, fmt.Errorf("nccldev: world team: %w", err)
	}
	if s.Rail, err = comm.TeamRail(); err != nil {
		return nil, fmt.Errorf("nccldev: rail team: %w", err)
	}
	var list *nccl.DevResourceRequirements
	if r.LsaBarriers > 0 {
		if err := nccl.LsaBarrierCreateRequirement(s.Lsa, int32(r.LsaBarriers), &s.LsaBarrier, &s.res[0]); err != nil {
			return nil, fmt.Errorf("nccldev: lsa barrier requirement: %w", err)
		}
		s.res[0].Next, list = list, &s.res[0]
	}
	if r.LLA2ABlocks > 0 {
		if err := nccl.LLA2ACreateRequirement(int32(r.LLA2ABlocks), int32(r.LLA2ASlots), &s.LLA2A, &s.res[1]); err != nil {
			return nil, fmt.Errorf("nccldev: lla2a requirement: %w", err)
		}
		s.res[1].Next, list = list, &s.res[1]
	}
	if r.GinBarriers > 0 {
		team := s.World
		if r.GinConnection == nccl.GinConnectionRail {
			team = s.Rail
		}
		if err := comm.GinBarrierCreateRequirement(team, int32(r.GinBarriers), &s.GinBarrier, &s.res[2]); err != nil {
			return nil, fmt.Errorf("nccldev: gin barrier requirement: %w", err)
		}
		s.res[2].Next, list = list, &s.res[2]
	}
	if r.GinSignals > 0 || r.GinCounters > 0 {
		s.res[3] = nccl.DevResourceRequirements{
			Next:               list,
			GinSignalCount:     int32(r.GinSignals),
			GinCounterCount:    int32(r.GinCounters),
			OutGinSignalStart:  &s.GinSignal0,
			OutGinCounterStart: &s.GinCounter0,
		}
		list = &s.res[3]
	}
	s.reqs.ResourceRequirementsList = list
	s.reqs.LsaMultimem = r.Multimem
	s.reqs.BarrierCount = int32(r.Barriers)
	s.reqs.RailGinBarrierCount = int32(r.RailGinBarriers)
	s.reqs.WorldGinBarrierCount = int32(r.WorldGinBarriers)
	s.reqs.GinForceEnable = r.GinForceEnable
	if r.GinContexts > 0 {
		s.reqs.GinContextCount = int32(r.GinContexts)
	}
	s.reqs.GinSignalCount = int32(r.GinSignals)
	s.reqs.GinCounterCount = int32(r.GinCounters)
	s.reqs.GinQueueDepth = int32(r.GinQueueDepth)
	s.reqs.GinType = r.GinType
	conn := r.GinConnection
	if conn == nccl.GinConnectionNone && r.needsGin() {
		if r.RailGinBarriers > 0 && r.WorldGinBarriers == 0 && r.GinBarriers == 0 {
			conn = nccl.GinConnectionRail
		} else {
			conn = nccl.GinConnectionFull
		}
	}
	s.reqs.GinConnectionType = conn
	if err := comm.DevCommCreate(&s.reqs, &s.Comm); err != nil {
		return nil, fmt.Errorf("nccldev: create device communicator: %w", err)
	}
	return s, nil
}

// Bytes returns the device communicator's bytes, for copying to device
// memory. The slice aliases s.Comm.
func (s *DevCommSession) Bytes() []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&s.Comm)), unsafe.Sizeof(s.Comm))
}

// Close destroys the device communicator. No kernel using it may be
// running.
func (s *DevCommSession) Close() error {
	if err := s.comm.DevCommDestroy(&s.Comm); err != nil {
		return fmt.Errorf("nccldev: destroy device communicator: %w", err)
	}
	return nil
}
