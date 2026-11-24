package iket

import (
	"io"

	"github.com/tmc/lib/nvidia/x/host/timing"
	re_ikettrace "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

type DAGScope = re_ikettrace.DAGScope

const ScopeWarp = re_ikettrace.ScopeWarp
const ScopeBlock = re_ikettrace.ScopeBlock
const ScopeGrid = re_ikettrace.ScopeGrid

type PayloadType = re_ikettrace.PayloadType

const PayloadNone = re_ikettrace.PayloadNone
const PayloadI8 = re_ikettrace.PayloadI8
const PayloadUI8 = re_ikettrace.PayloadUI8
const PayloadI16 = re_ikettrace.PayloadI16
const PayloadUI16 = re_ikettrace.PayloadUI16
const PayloadI32 = re_ikettrace.PayloadI32
const PayloadUI32 = re_ikettrace.PayloadUI32
const PayloadI64 = re_ikettrace.PayloadI64
const PayloadCycles = re_ikettrace.PayloadCycles
const PayloadFP4 = re_ikettrace.PayloadFP4
const PayloadFP8 = re_ikettrace.PayloadFP8
const PayloadFP16 = re_ikettrace.PayloadFP16
const PayloadBF16 = re_ikettrace.PayloadBF16
const PayloadFP32 = re_ikettrace.PayloadFP32
const PayloadFP64 = re_ikettrace.PayloadFP64
const PayloadPTR = re_ikettrace.PayloadPTR
const PayloadPointer = re_ikettrace.PayloadPointer
const PayloadInt64 = re_ikettrace.PayloadInt64
const PayloadUint64 = re_ikettrace.PayloadUint64
const PayloadFloat64 = re_ikettrace.PayloadFloat64
const IKET_PAYLOAD_CYCLES = re_ikettrace.IKET_PAYLOAD_CYCLES

type Payload = re_ikettrace.Payload

func Int64Payload(p0 int64) re_ikettrace.Payload     { return re_ikettrace.Int64Payload(p0) }
func Uint64Payload(p0 uint64) re_ikettrace.Payload   { return re_ikettrace.Uint64Payload(p0) }
func Float64Payload(p0 float64) re_ikettrace.Payload { return re_ikettrace.Float64Payload(p0) }

const InternalFlushStart = re_ikettrace.InternalFlushStart
const InternalFlushEnd = re_ikettrace.InternalFlushEnd
const DefaultGlobalTimerToleranceNs = re_ikettrace.DefaultGlobalTimerToleranceNs

type GlobalTimerResolutionSpec = re_ikettrace.GlobalTimerResolutionSpec

func LookupGlobalTimerResolution(arch string) (re_ikettrace.GlobalTimerResolutionSpec, error) {
	return re_ikettrace.LookupGlobalTimerResolution(arch)
}

func MeasuredGlobalTimerTickNs(arch string) (uint64, error) {
	return re_ikettrace.MeasuredGlobalTimerTickNs(arch)
}

func SummarizeGlobalTimerDeltas(p0 []uint64) (uint64, uint64, uint64, uint64, map[uint64]int) {
	return re_ikettrace.SummarizeGlobalTimerDeltas(p0)
}

type RegionDiff = re_ikettrace.RegionDiff

func DiffTraces(p0, p1 *re_ikettrace.Trace) ([]re_ikettrace.RegionDiff, error) {
	return re_ikettrace.DiffTraces(p0, p1)
}

type DAGCheckOptions = re_ikettrace.DAGCheckOptions

func DefaultDAGCheckOptions() re_ikettrace.DAGCheckOptions {
	return re_ikettrace.DefaultDAGCheckOptions()
}

type CriticalPathNode = re_ikettrace.CriticalPathNode
type CriticalPathReport = re_ikettrace.CriticalPathReport

const DefaultCalibrationSamples = re_ikettrace.DefaultCalibrationSamples
const DefaultMinFitSpanNs = re_ikettrace.DefaultMinFitSpanNs
const DefaultMaxDriftPpm = re_ikettrace.DefaultMaxDriftPpm
const DefaultRawDriftFloorPPM = re_ikettrace.DefaultRawDriftFloorPPM
const DefaultRecalibrationIntervalNs = re_ikettrace.DefaultRecalibrationIntervalNs
const DefaultMaxSessionCalibrations = re_ikettrace.DefaultMaxSessionCalibrations

var ErrCausalStitchViolation = re_ikettrace.ErrCausalStitchViolation
var ErrUnresolvedGap = re_ikettrace.ErrUnresolvedGap

type ClockCalibration = re_ikettrace.ClockCalibration
type HostDeviceGap = re_ikettrace.HostDeviceGap
type ClockSample = re_ikettrace.ClockSample
type CalibrationConfig = re_ikettrace.CalibrationConfig

func ResolveTickQuantumFromTimestamps(p0 []uint64) uint64 {
	return re_ikettrace.ResolveTickQuantumFromTimestamps(p0)
}
func CalibrateFromSamples(p0 []re_ikettrace.ClockSample, p1 re_ikettrace.CalibrationConfig) (re_ikettrace.ClockCalibration, error) {
	return re_ikettrace.CalibrateFromSamples(p0, p1)
}

type HostInstant = re_ikettrace.HostInstant

func ReadHostInstant() (re_ikettrace.HostInstant, error) { return re_ikettrace.ReadHostInstant() }

type ClockTimeline = re_ikettrace.ClockTimeline

func NewClockTimeline(p0 []re_ikettrace.ClockCalibration, p1 re_ikettrace.CalibrationConfig) (*re_ikettrace.ClockTimeline, error) {
	return re_ikettrace.NewClockTimeline(p0, p1)
}

type ClockSession = re_ikettrace.ClockSession

func NewClockSession(p0 re_ikettrace.CalibrationConfig) *re_ikettrace.ClockSession {
	return re_ikettrace.NewClockSession(p0)
}
func MeasureClockCalibration(p0 re_ikettrace.CalibrationConfig, p1 func() (re_ikettrace.ClockSample, error)) (re_ikettrace.ClockCalibration, error) {
	return re_ikettrace.MeasureClockCalibration(p0, p1)
}
func MeasureDeviceClock(p0 re_ikettrace.CalibrationConfig, p1 func() (uint64, error)) (re_ikettrace.ClockCalibration, error) {
	return re_ikettrace.MeasureDeviceClock(p0, p1)
}

type SleepBracketResult = re_ikettrace.SleepBracketResult
type StitchedKernel = re_ikettrace.StitchedKernel
type CausalStepStitch = re_ikettrace.CausalStepStitch

func CalibrateTrace(p0 *re_ikettrace.Trace, p1 re_ikettrace.ClockCalibration) (*re_ikettrace.Trace, error) {
	return re_ikettrace.CalibrateTrace(p0, p1)
}
func MergeMultiRankTraces(p0 map[int]*re_ikettrace.Trace, p1 map[int]re_ikettrace.ClockCalibration) (*re_ikettrace.Trace, error) {
	return re_ikettrace.MergeMultiRankTraces(p0, p1)
}
func WritePerfettoFlowJSON(p0 io.Writer, p1 *re_ikettrace.Trace, p2 *re_ikettrace.DAG) error {
	return re_ikettrace.WritePerfettoFlowJSON(p0, p1, p2)
}
func MonotonicNanos() (uint64, error)    { return re_ikettrace.MonotonicNanos() }
func MonotonicRawNanos() (uint64, error) { return re_ikettrace.MonotonicRawNanos() }

type EnabledClusterRule = re_ikettrace.EnabledClusterRule

func ParseEnabledCluster(p0 string) ([3]int, error) { return re_ikettrace.ParseEnabledCluster(p0) }
func ParseEnabledClusterConfig(p0 io.Reader) (map[string]re_ikettrace.EnabledClusterRule, error) {
	return re_ikettrace.ParseEnabledClusterConfig(p0)
}
func ResolveEnabledCluster(p0 map[string]re_ikettrace.EnabledClusterRule, p1 *[3]int, p2 string) ([3]int, bool) {
	return re_ikettrace.ResolveEnabledCluster(p0, p1, p2)
}
func ClampEnabledCluster(p0, p1 [3]int) [3]int { return re_ikettrace.ClampEnabledCluster(p0, p1) }

type OTLPEdge = re_ikettrace.OTLPEdge

var Header = re_ikettrace.Header

const Magic = re_ikettrace.Magic
const Version = re_ikettrace.Version
const DefaultMaxTimestamps = re_ikettrace.DefaultMaxTimestamps
const DefaultMaxEventsPerWarp = re_ikettrace.DefaultMaxEventsPerWarp
const MaxEventID = re_ikettrace.MaxEventID
const EventPop = re_ikettrace.EventPop
const MaxClusterSelect = re_ikettrace.MaxClusterSelect
const FlagSubStages = re_ikettrace.FlagSubStages
const FlagRingWrap = re_ikettrace.FlagRingWrap
const ValidFlagsMask = re_ikettrace.ValidFlagsMask

type Names = re_ikettrace.Names

func NewNames(p0 ...string) (*re_ikettrace.Names, error) { return re_ikettrace.NewNames(p0...) }

type Config = re_ikettrace.Config

func NewBuffer(p0 re_ikettrace.Config) ([]byte, error) { return re_ikettrace.NewBuffer(p0) }
func Decode(p0 []byte, p1 re_ikettrace.LaunchInfo) (*re_ikettrace.Trace, error) {
	return re_ikettrace.Decode(p0, p1)
}
func Ranges(p0 []byte, p1 re_ikettrace.LaunchInfo, p2 func(r re_ikettrace.Range, name string, loc re_ikettrace.Location) error) error {
	return re_ikettrace.Ranges(p0, p1, p2)
}

type ABBAStep = re_ikettrace.ABBAStep

func CompareReplayJitterABBA(p0 []re_ikettrace.ABBAStep) (*timing.ReplayJitterReport, error) {
	return re_ikettrace.CompareReplayJitterABBA(p0)
}

const DefaultMaxUnsealedPolls = re_ikettrace.DefaultMaxUnsealedPolls

type StuckSegmentError = re_ikettrace.StuckSegmentError
type StuckRingError = re_ikettrace.StuckRingError
type LiveConsumer = re_ikettrace.LiveConsumer
type IKETLiveConsumer = re_ikettrace.IKETLiveConsumer

func NewLiveConsumer(p0 re_ikettrace.Config, p1 re_ikettrace.LaunchInfo) (*re_ikettrace.LiveConsumer, error) {
	return re_ikettrace.NewLiveConsumer(p0, p1)
}
func NewIKETLiveConsumer(p0 re_ikettrace.Config, p1 re_ikettrace.LaunchInfo) (*re_ikettrace.LiveConsumer, error) {
	return re_ikettrace.NewIKETLiveConsumer(p0, p1)
}

const TraceMarkDomain = re_ikettrace.TraceMarkDomain
const MaxTraceMarkEventID = re_ikettrace.MaxTraceMarkEventID

var ErrNoPTXMetadataSection = re_ikettrace.ErrNoPTXMetadataSection

func PTXMetadataLabel(p0 int) string { return re_ikettrace.PTXMetadataLabel(p0) }
func FormatPTXMetadataSection(p0 int, p1 map[int]string) (string, error) {
	return re_ikettrace.FormatPTXMetadataSection(p0, p1)
}
func InsertPTXMetadataSection(p0 []byte, p1 map[int]string) ([]byte, error) {
	return re_ikettrace.InsertPTXMetadataSection(p0, p1)
}
func ParsePTXMetadataSection(p0 []byte) (map[int]string, error) {
	return re_ikettrace.ParsePTXMetadataSection(p0)
}

type ABBASpanBlock = re_ikettrace.ABBASpanBlock
type OverheadSummary = re_ikettrace.OverheadSummary
type IKETOverheadSummary = re_ikettrace.IKETOverheadSummary
type OverheadReport = re_ikettrace.OverheadReport
type IKETOverheadReport = re_ikettrace.IKETOverheadReport

func ComputeABBAOverhead(p0 []re_ikettrace.ABBASpanBlock) (re_ikettrace.OverheadSummary, error) {
	return re_ikettrace.ComputeABBAOverhead(p0)
}
func MeasureInstrumentationOverhead(p0, p1 []re_ikettrace.ABBASpanBlock) (re_ikettrace.OverheadReport, error) {
	return re_ikettrace.MeasureInstrumentationOverhead(p0, p1)
}
func MeasureIKETInstrumentationOverhead(p0, p1 []re_ikettrace.ABBASpanBlock) (re_ikettrace.OverheadReport, error) {
	return re_ikettrace.MeasureIKETInstrumentationOverhead(p0, p1)
}
func SummarizePerfettoTrace(p0 io.Reader) (string, error) {
	return re_ikettrace.SummarizePerfettoTrace(p0)
}

var PhaseHeader = re_ikettrace.PhaseHeader
var Python = re_ikettrace.Python

type Phase = re_ikettrace.Phase
type Summary = re_ikettrace.Summary
type PhaseStat = re_ikettrace.PhaseStat

func Summarize(p0 string, p1 []uint64, p2 int, p3 []re_ikettrace.Phase, p4 int) (re_ikettrace.Summary, error) {
	return re_ikettrace.Summarize(p0, p1, p2, p3, p4)
}

type PhaseClock = re_ikettrace.PhaseClock

func SummarizeClock(p0 string, p1 []uint64, p2 int, p3 []re_ikettrace.Phase, p4 int, p5 re_ikettrace.PhaseClock) (re_ikettrace.Summary, error) {
	return re_ikettrace.SummarizeClock(p0, p1, p2, p3, p4, p5)
}

const Prefix = re_ikettrace.Prefix

func Parse(p0 io.Reader) ([]re_ikettrace.Summary, error) { return re_ikettrace.Parse(p0) }

var RingHeader = re_ikettrace.RingHeader

const EventSize = re_ikettrace.EventSize
const DefaultMaxStuckPolls = re_ikettrace.DefaultMaxStuckPolls

var ErrNoEvents = re_ikettrace.ErrNoEvents

type RingConfig = re_ikettrace.RingConfig
type Event = re_ikettrace.Event
type RingTrace = re_ikettrace.RingTrace
type DropError = re_ikettrace.DropError
type LiveStreamConsumer = re_ikettrace.LiveStreamConsumer

func NewRingBuffer(p0 re_ikettrace.RingConfig) ([]byte, error) { return re_ikettrace.NewRingBuffer(p0) }
func DecodeRing(p0 []byte) (*re_ikettrace.RingTrace, error)    { return re_ikettrace.DecodeRing(p0) }
func NewLiveStreamConsumer(p0 re_ikettrace.RingConfig) (*re_ikettrace.LiveStreamConsumer, error) {
	return re_ikettrace.NewLiveStreamConsumer(p0)
}

const MaxEventNameLen = re_ikettrace.MaxEventNameLen
const StringTableWarnThreshold = re_ikettrace.StringTableWarnThreshold

type RangeScope = re_ikettrace.RangeScope

const ScopeIntraWarp = re_ikettrace.ScopeIntraWarp
const ScopeInterWarpCTA = re_ikettrace.ScopeInterWarpCTA
const ScopeSM = re_ikettrace.ScopeSM
const ScopeTPC = re_ikettrace.ScopeTPC
const ScopeGPC = re_ikettrace.ScopeGPC

type RangeType = re_ikettrace.RangeType

const RangeInvalid = re_ikettrace.RangeInvalid
const RangeStartEnd = re_ikettrace.RangeStartEnd
const RangePushPop = re_ikettrace.RangePushPop
const RangeMultiEvent = re_ikettrace.RangeMultiEvent

type EventPos = re_ikettrace.EventPos

const EventPosNone = re_ikettrace.EventPosNone
const EventPosStart = re_ikettrace.EventPosStart
const EventPosEnd = re_ikettrace.EventPosEnd
const EventPosStartEnd = re_ikettrace.EventPosStartEnd
const EventPosInternal = re_ikettrace.EventPosInternal

type LibExt = re_ikettrace.LibExt
type Meta = re_ikettrace.Meta
type ClusterCoord = re_ikettrace.ClusterCoord
type Trace = re_ikettrace.Trace
type Location = re_ikettrace.Location
type LaunchInfo = re_ikettrace.LaunchInfo
type Launch = re_ikettrace.Launch
type Range = re_ikettrace.Range
type Marker = re_ikettrace.Marker
type WarpLifetime = re_ikettrace.WarpLifetime
type InternalEvent = re_ikettrace.InternalEvent

func ValidateName(p0 string) error { return re_ikettrace.ValidateName(p0) }
func FromSpanTrace(p0 *re_ikettrace.RingTrace, p1 string, p2, p3 [3]int, p4 map[uint16]string) (*re_ikettrace.Trace, error) {
	return re_ikettrace.FromSpanTrace(p0, p1, p2, p3, p4)
}
func FromSpanTraceWithInfo(p0 *re_ikettrace.RingTrace, p1 re_ikettrace.LaunchInfo) (*re_ikettrace.Trace, error) {
	return re_ikettrace.FromSpanTraceWithInfo(p0, p1)
}
func WriteSpanTrace(p0 io.Writer, p1 *re_ikettrace.RingTrace, p2 string, p3, p4 [3]int, p5 map[uint16]string) error {
	return re_ikettrace.WriteSpanTrace(p0, p1, p2, p3, p4, p5)
}
func WriteTrace(p0 io.Writer, p1 *re_ikettrace.Trace) error { return re_ikettrace.WriteTrace(p0, p1) }

type RegionSummary = re_ikettrace.RegionSummary

func ParseTrace(p0 io.Reader) (*re_ikettrace.Trace, error) { return re_ikettrace.ParseTrace(p0) }

type DAG = re_ikettrace.DAG
type DAGEdge = re_ikettrace.DAGEdge

func NewDAG(p0 string) (*re_ikettrace.DAG, error)      { return re_ikettrace.NewDAG(p0) }
func ParseDAG(p0 io.Reader) (*re_ikettrace.DAG, error) { return re_ikettrace.ParseDAG(p0) }

type DAGViolationKind = re_ikettrace.DAGViolationKind

const ViolationOrdering = re_ikettrace.ViolationOrdering
const ViolationCountMismatch = re_ikettrace.ViolationCountMismatch
const ViolationUnpairedEdge = re_ikettrace.ViolationUnpairedEdge

type DAGViolation = re_ikettrace.DAGViolation
type DAGEdgeSummary = re_ikettrace.DAGEdgeSummary

const ValidationSchemaVersion = re_ikettrace.ValidationSchemaVersion

var DefaultKnownDurationTargetsNs = re_ikettrace.DefaultKnownDurationTargetsNs
var DefaultHostRateTargetsNs = re_ikettrace.DefaultHostRateTargetsNs

const DefaultHostRateABBAPairs = re_ikettrace.DefaultHostRateABBAPairs
const DefaultHostRateGateMaxRelDiff = re_ikettrace.DefaultHostRateGateMaxRelDiff
const DefaultCrossSMRepeats = re_ikettrace.DefaultCrossSMRepeats
const DefaultValidationABBAPairs = re_ikettrace.DefaultValidationABBAPairs

type DeviceTimerResolution = re_ikettrace.DeviceTimerResolution

func SummarizeDeviceTimerResolution(p0, p1, p2, p3 string, p4 []uint64) (re_ikettrace.DeviceTimerResolution, error) {
	return re_ikettrace.SummarizeDeviceTimerResolution(p0, p1, p2, p3, p4)
}
func MeasureTraceTimerResolution(p0 *re_ikettrace.Trace) (uint64, int, error) {
	return re_ikettrace.MeasureTraceTimerResolution(p0)
}
func ExtractTraceMakespanNs(p0 *re_ikettrace.Trace) (uint64, error) {
	return re_ikettrace.ExtractTraceMakespanNs(p0)
}
func KnownDurationToleranceNs(p0, p1, p2 uint64) uint64 {
	return re_ikettrace.KnownDurationToleranceNs(p0, p1, p2)
}

type KnownDurationTrial = re_ikettrace.KnownDurationTrial
type KnownDurationControl = re_ikettrace.KnownDurationControl

func BuildKnownDurationControl(p0, p1, p2, p3, p4, p5, p6, p7, p8 uint64) (re_ikettrace.KnownDurationControl, error) {
	return re_ikettrace.BuildKnownDurationControl(p0, p1, p2, p3, p4, p5, p6, p7, p8)
}
func ValidateKnownDurationControl(p0 re_ikettrace.KnownDurationControl) error {
	return re_ikettrace.ValidateKnownDurationControl(p0)
}
func VerifyKnownDurationMutants(p0 []re_ikettrace.KnownDurationControl) (string, string, error) {
	return re_ikettrace.VerifyKnownDurationMutants(p0)
}
func PopulateAndValidateKnownDurations(p0 []re_ikettrace.KnownDurationControl) error {
	return re_ikettrace.PopulateAndValidateKnownDurations(p0)
}
func ValidateKnownDurations(p0 []re_ikettrace.KnownDurationControl) error {
	return re_ikettrace.ValidateKnownDurations(p0)
}

type HostRateABBABlock = re_ikettrace.HostRateABBABlock
type HostClockRateControl = re_ikettrace.HostClockRateControl

func BuildHostClockRateControl(p0, p1 uint64, p2 []re_ikettrace.HostRateABBABlock, p3, p4, p5 uint64) (re_ikettrace.HostClockRateControl, error) {
	return re_ikettrace.BuildHostClockRateControl(p0, p1, p2, p3, p4, p5)
}
func ValidateHostClockRateControl(p0 re_ikettrace.HostClockRateControl) error {
	return re_ikettrace.ValidateHostClockRateControl(p0)
}
func VerifySharedDeviceTimerRateMutant(p0 []re_ikettrace.HostClockRateControl) (bool, string, error) {
	return re_ikettrace.VerifySharedDeviceTimerRateMutant(p0)
}

type CrossSMSampleEntry = re_ikettrace.CrossSMSampleEntry
type CrossSMConsistencyReport = re_ikettrace.CrossSMConsistencyReport

func SummarizeCrossSMSpread(p0 [][]uint64, p1 []uint32, p2 int, p3 uint64) (re_ikettrace.CrossSMConsistencyReport, error) {
	return re_ikettrace.SummarizeCrossSMSpread(p0, p1, p2, p3)
}

type ModeOverheadComparison = re_ikettrace.ModeOverheadComparison

func CompareOverheadWithAA(p0 string, p1, p2 []re_ikettrace.ABBASpanBlock, p3 int) (re_ikettrace.ModeOverheadComparison, error) {
	return re_ikettrace.CompareOverheadWithAA(p0, p1, p2, p3)
}

type NegativeControlResult = re_ikettrace.NegativeControlResult

func CorruptBufferConstantTimestamps(p0 []byte, p1 uint64) ([]byte, error) {
	return re_ikettrace.CorruptBufferConstantTimestamps(p0, p1)
}
func VerifyNegativeControlConstantTimestamp(p0 []byte, p1 re_ikettrace.LaunchInfo, p2, p3, p4, p5, p6 uint64) (re_ikettrace.NegativeControlResult, error) {
	return re_ikettrace.VerifyNegativeControlConstantTimestamp(p0, p1, p2, p3, p4, p5, p6)
}

type ValidationReport = re_ikettrace.ValidationReport

func ParseValidationReport(p0 io.Reader) (*re_ikettrace.ValidationReport, error) {
	return re_ikettrace.ParseValidationReport(p0)
}

var FlightHeader = re_ikettrace.FlightHeader

const FlightModeOff = re_ikettrace.FlightModeOff
const FlightModeEntryExit = re_ikettrace.FlightModeEntryExit
const FlightModeFull = re_ikettrace.FlightModeFull
const FlightCfgSymbol = re_ikettrace.FlightCfgSymbol
const FlightCfgSize = re_ikettrace.FlightCfgSize

type FlightCfg = re_ikettrace.FlightConfig

func ParseFlightConfig(p0 []byte) (re_ikettrace.FlightConfig, error) {
	return re_ikettrace.ParseFlightConfig(p0)
}

const FlightRingMagic = re_ikettrace.FlightRingMagic
const FlightRingVersion = re_ikettrace.FlightRingVersion
const FlightRingHeaderSize = re_ikettrace.FlightRingHeaderSize
const FlightRecordSize = re_ikettrace.FlightRecordSize
const FlightRingWriteIdxOffset = re_ikettrace.FlightRingWriteIdxOffset
const FlightRingCapacityOffset = re_ikettrace.FlightRingCapacityOffset
const FlightFlagEntry = re_ikettrace.FlightFlagEntry
const FlightFlagExit = re_ikettrace.FlightFlagExit
const FlightFlagMark = re_ikettrace.FlightFlagMark
const FlightFlagOverflow = re_ikettrace.FlightFlagOverflow
const FlightValidFlagsMask = re_ikettrace.FlightValidFlagsMask
const FlightRingFlagWrap = re_ikettrace.FlightRingFlagWrap
const FlightRingFlagPowerOfTwo = re_ikettrace.FlightRingFlagPowerOfTwo
const FlightRingValidFlagsMask = re_ikettrace.FlightRingValidFlagsMask

var ErrFlightRingShortBuffer = re_ikettrace.ErrFlightRingShortBuffer
var ErrFlightRingInvalidMagic = re_ikettrace.ErrFlightRingInvalidMagic
var ErrFlightRingUnsupportedVersion = re_ikettrace.ErrFlightRingUnsupportedVersion
var ErrFlightRingInvalidLayout = re_ikettrace.ErrFlightRingInvalidLayout

type FlightRingHeader = re_ikettrace.FlightRingHeader
type FlightRecord = re_ikettrace.FlightRecord
type FlightRing = re_ikettrace.FlightRing

func NewFlightRingHeader(p0 uint32, p1 re_ikettrace.FlightConfig) re_ikettrace.FlightRingHeader {
	return re_ikettrace.NewFlightRingHeader(p0, p1)
}
func EncodeFlightRingHeader(p0 []byte, p1 re_ikettrace.FlightRingHeader) error {
	return re_ikettrace.EncodeFlightRingHeader(p0, p1)
}
func DecodeFlightRingHeader(p0 []byte) (re_ikettrace.FlightRingHeader, error) {
	return re_ikettrace.DecodeFlightRingHeader(p0)
}
func EncodeFlightRecord(p0 []byte, p1 re_ikettrace.FlightRecord) error {
	return re_ikettrace.EncodeFlightRecord(p0, p1)
}
func DecodeFlightRecord(p0 []byte) (re_ikettrace.FlightRecord, error) {
	return re_ikettrace.DecodeFlightRecord(p0)
}
func NewFlightRing(p0 uint32, p1 re_ikettrace.FlightConfig) (*re_ikettrace.FlightRing, error) {
	return re_ikettrace.NewFlightRing(p0, p1)
}
