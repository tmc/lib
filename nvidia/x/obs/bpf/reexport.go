package bpf

import (
	"context"
	re_obsbpfpolicy "github.com/tmc/lib/nvidia/x/obs/internal/obsbpfpolicy"
	"time"
)

type PrefetchDecision = re_obsbpfpolicy.PrefetchDecision
type PMMSnapshot = re_obsbpfpolicy.PMMSnapshot
type PMMRequest = re_obsbpfpolicy.PMMRequest
type PMMDecision = re_obsbpfpolicy.PMMDecision
type TaskInitContext = re_obsbpfpolicy.TaskInitContext
type BindContext = re_obsbpfpolicy.BindContext
type TaskDestroyContext = re_obsbpfpolicy.TaskDestroyContext
type TimesliceControlContext = re_obsbpfpolicy.TimesliceControlContext
type Destination = re_obsbpfpolicy.Destination
type Position = re_obsbpfpolicy.Position

const DestinationUnset = re_obsbpfpolicy.DestinationUnset
const DestinationUsed = re_obsbpfpolicy.DestinationUsed
const DestinationUnused = re_obsbpfpolicy.DestinationUnused
const PositionUnset = re_obsbpfpolicy.PositionUnset
const PositionHead = re_obsbpfpolicy.PositionHead
const PositionTail = re_obsbpfpolicy.PositionTail
const EngineGraphics = re_obsbpfpolicy.EngineGraphics
const EngineCopy = re_obsbpfpolicy.EngineCopy
const EngineNVDEC = re_obsbpfpolicy.EngineNVDEC
const EngineNVENC = re_obsbpfpolicy.EngineNVENC
const EngineNVJPEG = re_obsbpfpolicy.EngineNVJPEG

type InterleaveLevel = re_obsbpfpolicy.InterleaveLevel

const InterleaveLow = re_obsbpfpolicy.InterleaveLow
const InterleaveMedium = re_obsbpfpolicy.InterleaveMedium
const InterleaveHigh = re_obsbpfpolicy.InterleaveHigh

type FieldLayout = re_obsbpfpolicy.FieldLayout
type TypeLayout = re_obsbpfpolicy.TypeLayout

func InventoryLayouts() []re_obsbpfpolicy.TypeLayout { return re_obsbpfpolicy.InventoryLayouts() }
func GoLayouts() []re_obsbpfpolicy.TypeLayout        { return re_obsbpfpolicy.GoLayouts() }

type LayoutMismatch = re_obsbpfpolicy.LayoutMismatch

func CheckLayouts(p0 re_obsbpfpolicy.BTF) ([]string, error) { return re_obsbpfpolicy.CheckLayouts(p0) }
func CheckGoLayouts() error                                 { return re_obsbpfpolicy.CheckGoLayouts() }

var ErrDisabled = re_obsbpfpolicy.ErrDisabled
var ErrNotAttached = re_obsbpfpolicy.ErrNotAttached

type PolicyConfig = re_obsbpfpolicy.PolicyConfig
type Bridge = re_obsbpfpolicy.Bridge

func NewBridge(p0 re_obsbpfpolicy.Loader, p1 re_obsbpfpolicy.Kfuncs, p2 re_obsbpfpolicy.PolicyConfig) *re_obsbpfpolicy.Bridge {
	return re_obsbpfpolicy.NewBridge(p0, p1, p2)
}

type TypeAbsentError = re_obsbpfpolicy.TypeAbsentError
type KfuncAbsentError = re_obsbpfpolicy.KfuncAbsentError

var ErrNoBTF = re_obsbpfpolicy.ErrNoBTF

type Capabilities = re_obsbpfpolicy.Capabilities
type HookStatus = re_obsbpfpolicy.HookStatus
type KfuncStatus = re_obsbpfpolicy.KfuncStatus
type TypeStatus = re_obsbpfpolicy.TypeStatus
type Report = re_obsbpfpolicy.Report

func Discover(p0 context.Context, p1 re_obsbpfpolicy.Loader) (*re_obsbpfpolicy.Report, error) {
	return re_obsbpfpolicy.Discover(p0, p1)
}

type BlockState = re_obsbpfpolicy.BlockState
type HolderPolicy = re_obsbpfpolicy.HolderPolicy
type BTF = re_obsbpfpolicy.BTF
type KfuncSignature = re_obsbpfpolicy.KfuncSignature
type Loader = re_obsbpfpolicy.Loader
type Object = re_obsbpfpolicy.Object
type Link = re_obsbpfpolicy.Link
type Kfuncs = re_obsbpfpolicy.Kfuncs
type ProgramSpec = re_obsbpfpolicy.ProgramSpec
type StructOpsSpec = re_obsbpfpolicy.StructOpsSpec
type ObjectSpec = re_obsbpfpolicy.ObjectSpec

const MemOpsTable = re_obsbpfpolicy.MemOpsTable
const SchedOpsTable = re_obsbpfpolicy.SchedOpsTable

func MemOpsMembers() []string   { return re_obsbpfpolicy.MemOpsMembers() }
func SchedOpsMembers() []string { return re_obsbpfpolicy.SchedOpsMembers() }

type Observer = re_obsbpfpolicy.Observer
type Counters = re_obsbpfpolicy.Counters
type RecordSink = re_obsbpfpolicy.RecordSink
type SinkObserver = re_obsbpfpolicy.SinkObserver
type Reorder = re_obsbpfpolicy.Reorder
type Region = re_obsbpfpolicy.Region

var ErrBudgetExceeded = re_obsbpfpolicy.ErrBudgetExceeded

type PolicyBudget = re_obsbpfpolicy.PolicyBudget

func NewBudget(p0 int) *re_obsbpfpolicy.PolicyBudget { return re_obsbpfpolicy.NewBudget(p0) }

type MemoryPolicy = re_obsbpfpolicy.MemoryPolicy
type Outcome = re_obsbpfpolicy.Outcome

const Unmeasured = re_obsbpfpolicy.Unmeasured

type Timings = re_obsbpfpolicy.Timings

func UnmeasuredTimings() re_obsbpfpolicy.Timings { return re_obsbpfpolicy.UnmeasuredTimings() }

type PrefetchRequest = re_obsbpfpolicy.PrefetchRequest
type PrefetchResult = re_obsbpfpolicy.PrefetchResult
type PrefetchWorker = re_obsbpfpolicy.PrefetchWorker

func NewPrefetchWorker(p0 re_obsbpfpolicy.Kfuncs, p1 int, p2 func() time.Time) *re_obsbpfpolicy.PrefetchWorker {
	return re_obsbpfpolicy.NewPrefetchWorker(p0, p1, p2)
}

type SchedAttributes = re_obsbpfpolicy.SchedAttributes
type Limits = re_obsbpfpolicy.Limits

func DefaultLimits() re_obsbpfpolicy.Limits { return re_obsbpfpolicy.DefaultLimits() }

var ErrOutOfRange = re_obsbpfpolicy.ErrOutOfRange

type SchedPolicy = re_obsbpfpolicy.SchedPolicy
type BindDecision = re_obsbpfpolicy.BindDecision

const BindRejection = re_obsbpfpolicy.BindRejection
