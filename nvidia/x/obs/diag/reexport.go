package diag

import (
	"context"
	"io"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/dcgm"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	re_obsmodel "github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	re_obsprobe "github.com/tmc/lib/nvidia/x/obs/internal/obsprobe"
	re_obsworkload "github.com/tmc/lib/nvidia/x/obs/internal/obsworkload"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

type CeilingBasis = re_obsmodel.CeilingBasis

const NominalCeiling = re_obsmodel.NominalCeiling
const HostMeasuredCeiling = re_obsmodel.HostMeasuredCeiling
const BandwidthRecordVersion = re_obsmodel.BandwidthRecordVersion
const BandwidthRecordEnv = re_obsmodel.BandwidthRecordEnv

type BandwidthRecord = re_obsmodel.BandwidthRecord
type BandwidthPoint = re_obsmodel.BandwidthPoint

func DecodeBandwidthRecord(p0 []byte) (re_obsmodel.BandwidthRecord, error) {
	return re_obsmodel.DecodeBandwidthRecord(p0)
}
func BandwidthRecordDir() (string, error) { return re_obsmodel.BandwidthRecordDir() }
func ReadBandwidthRecords(p0 string) ([]re_obsmodel.BandwidthRecord, error) {
	return re_obsmodel.ReadBandwidthRecords(p0)
}
func SelectBandwidthRecord(p0 []re_obsmodel.BandwidthRecord, p1, p2 string, p3 re_obsmodel.Residency) (re_obsmodel.BandwidthRecord, bool) {
	return re_obsmodel.SelectBandwidthRecord(p0, p1, p2, p3)
}
func NewHostModel(p0, p1, p2 string, p3 re_obsmodel.Residency, p4 []re_obsmodel.BandwidthRecord) (*re_obsmodel.Model, error) {
	return re_obsmodel.NewHostModel(p0, p1, p2, p3, p4)
}

type Method = re_obsmodel.Method

const FromInstructionMix = re_obsmodel.FromInstructionMix
const FromCounterRatio = re_obsmodel.FromCounterRatio
const Unattributed = re_obsmodel.Unattributed

type InstructionMix = re_obsmodel.InstructionMix
type CalibrationReceipt = re_obsmodel.CalibrationReceipt
type Threshold = re_obsmodel.Threshold

func NewThreshold(p0 float64, p1 re_obsmodel.CalibrationReceipt) (re_obsmodel.Threshold, error) {
	return re_obsmodel.NewThreshold(p0, p1)
}

type Attribution = re_obsmodel.Attribution

func AttributeFromMix(p0 re_obsmodel.InstructionMix) (re_obsmodel.Attribution, error) {
	return re_obsmodel.AttributeFromMix(p0)
}
func AttributeFromCounters(p0 []re_obsmodel.Reading, p1 re_obsmodel.Threshold) (re_obsmodel.Attribution, error) {
	return re_obsmodel.AttributeFromCounters(p0, p1)
}

type Calibration = re_obsmodel.Calibration
type CensusLaunch = re_obsmodel.CensusLaunch
type Transfer = re_obsmodel.Transfer
type Span = re_obsmodel.Span
type CensusCapture = re_obsmodel.CensusCapture

func ReadDir(p0 string) (*re_obsmodel.CensusCapture, error) { return re_obsmodel.ReadDir(p0) }

const UnknownResidency = re_obsmodel.UnknownResidency

type Cost = re_obsmodel.Cost
type Coster = re_obsmodel.Coster
type CosterFunc = re_obsmodel.CosterFunc
type Entry = re_obsmodel.Entry

func Census(p0 []re_obsmodel.CensusLaunch, p1 re_obsmodel.Coster) []re_obsmodel.Entry {
	return re_obsmodel.Census(p0, p1)
}
func Coverage(p0 []re_obsmodel.Entry) (int64, int64) { return re_obsmodel.Coverage(p0) }
func Points(p0 *re_obsmodel.Model, p1 []re_obsmodel.Entry) ([]re_obsmodel.KernelPoint, error) {
	return re_obsmodel.Points(p0, p1)
}
func EvaluatedCoverage(p0 *re_obsmodel.Model, p1 []re_obsmodel.Entry) (int64, int64) {
	return re_obsmodel.EvaluatedCoverage(p0, p1)
}

type Granularity = re_obsmodel.Granularity

const DeviceWide = re_obsmodel.DeviceWide
const PerSM = re_obsmodel.PerSM
const PerWarp = re_obsmodel.PerWarp

type Counter = re_obsmodel.Counter

const GraphicsActive = re_obsmodel.GraphicsActive
const SMActive = re_obsmodel.SMActive
const SMOccupancy = re_obsmodel.SMOccupancy
const DRAMBandwidthUtil = re_obsmodel.DRAMBandwidthUtil
const FP64Active = re_obsmodel.FP64Active
const FP32Active = re_obsmodel.FP32Active
const FP16Active = re_obsmodel.FP16Active
const IntActive = re_obsmodel.IntActive
const AnyTensorActive = re_obsmodel.AnyTensorActive
const HMMATensorActive = re_obsmodel.HMMATensorActive
const IMMATensorActive = re_obsmodel.IMMATensorActive
const DMMATensorActive = re_obsmodel.DMMATensorActive
const DFMATensorActive = re_obsmodel.DFMATensorActive

func AllCounters() []re_obsmodel.Counter { return re_obsmodel.AllCounters() }
func GranularityOf(p0 re_obsmodel.Counter) (re_obsmodel.Granularity, error) {
	return re_obsmodel.GranularityOf(p0)
}

type Reading = re_obsmodel.Reading
type Sample = re_obsmodel.Sample
type Support = re_obsmodel.Support
type CensusIdentity = re_obsmodel.CensusIdentity
type StructVersions = re_obsmodel.StructVersions
type GPMSampler = re_obsmodel.GPMSampler

func OpenSampler(p0 nvml.Device, p1 []re_obsmodel.Counter, p2 re_obsmodel.StructVersions) (*re_obsmodel.GPMSampler, re_obsmodel.Support, error) {
	return re_obsmodel.OpenSampler(p0, p1, p2)
}
func SumByGranularity(p0 []re_obsmodel.Reading) (float64, re_obsmodel.Granularity, error) {
	return re_obsmodel.SumByGranularity(p0)
}
func DiscoverSupport(p0 nvml.Device, p1 []re_obsmodel.Counter, p2 re_obsmodel.StructVersions) (re_obsmodel.Support, error) {
	return re_obsmodel.DiscoverSupport(p0, p1, p2)
}
func ReadIdentity(p0 nvml.Device, p1 []re_obsmodel.Counter, p2 re_obsmodel.StructVersions) (re_obsmodel.CensusIdentity, error) {
	return re_obsmodel.ReadIdentity(p0, p1, p2)
}

type DCGMReader = re_obsmodel.DCGMReader
type DCGMSample = re_obsmodel.DCGMSample

func NewDCGMReader(p0 dcgm.Handle, p1 int32, p2 []re_obsmodel.Counter, p3 time.Duration) (*re_obsmodel.DCGMReader, error) {
	return re_obsmodel.NewDCGMReader(p0, p1, p2, p3)
}
func WatchDCGM(p0 *dcgm.Session, p1 string, p2 int32, p3 []re_obsmodel.Counter, p4, p5 time.Duration) (*re_obsmodel.DCGMReader, error) {
	return re_obsmodel.WatchDCGM(p0, p1, p2, p3, p4, p5)
}

type Confidence = re_obsmodel.Confidence

const ConfidenceIdle = re_obsmodel.ConfidenceIdle
const ConfidenceStaticMix = re_obsmodel.ConfidenceStaticMix
const ConfidenceCounterRatio = re_obsmodel.ConfidenceCounterRatio
const ConfidenceUnavailable = re_obsmodel.ConfidenceUnavailable

type Derivation = re_obsmodel.Derivation
type Estimate = re_obsmodel.Estimate
type Inputs = re_obsmodel.Inputs

func NewEstimate(p0 *re_obsmodel.Model, p1 re_obsmodel.Inputs) re_obsmodel.Estimate {
	return re_obsmodel.NewEstimate(p0, p1)
}

type CensusPhase = re_obsmodel.CensusPhase

func ActiveNs(p0 []re_obsmodel.CensusLaunch) int64      { return re_obsmodel.ActiveNs(p0) }
func TransfersActiveNs(p0 []re_obsmodel.Transfer) int64 { return re_obsmodel.TransfersActiveNs(p0) }
func ActiveIntervalNs(p0 [][2]int64) int64              { return re_obsmodel.ActiveIntervalNs(p0) }

type FamilyRule = re_obsmodel.FamilyRule

func ClassifySymbol(p0 string, p1 []re_obsmodel.FamilyRule) string {
	return re_obsmodel.ClassifySymbol(p0, p1)
}

type FamilySummary = re_obsmodel.FamilySummary
type PhaseReport = re_obsmodel.PhaseReport
type Report = re_obsmodel.Report
type Table = re_obsmodel.Table

func ParseTable(p0 io.Reader) (re_obsmodel.Table, error) { return re_obsmodel.ParseTable(p0) }

const DefaultMinWorkingSetBytes = re_obsmodel.DefaultMinWorkingSetBytes

var ErrWarmBufferReuse = re_obsmodel.ErrWarmBufferReuse
var ErrAboveCeiling = re_obsmodel.ErrAboveCeiling

type OperationalPoint = re_obsmodel.OperationalPoint
type ColdCheckInput = re_obsmodel.ColdCheckInput
type ColdCheckResult = re_obsmodel.ColdCheckResult

func ColdRingPlan(p0, p1 int64) (int, int64, error) { return re_obsmodel.ColdRingPlan(p0, p1) }
func FactsBandwidthRecords(p0 devicetable.Facts) ([]re_obsmodel.BandwidthRecord, error) {
	return re_obsmodel.FactsBandwidthRecords(p0)
}

type Operation = re_obsmodel.Operation
type Verdict = re_obsmodel.Verdict

const VerdictAccepted = re_obsmodel.VerdictAccepted
const VerdictRejected = re_obsmodel.VerdictRejected
const VerdictUnjudged = re_obsmodel.VerdictUnjudged

type FloorBasis = re_obsmodel.FloorBasis

const FloorFromBothAxes = re_obsmodel.FloorFromBothAxes
const FloorFromMemoryOnly = re_obsmodel.FloorFromMemoryOnly
const FloorFromComputeOnly = re_obsmodel.FloorFromComputeOnly
const FloorAbsent = re_obsmodel.FloorAbsent

type Judgment = re_obsmodel.Judgment

const FloorUnavailable = re_obsmodel.FloorUnavailable

type CompoundDataMovement = re_obsmodel.CompoundDataMovement

func AnalyticalDataMovement(p0, p1, p2 map[string]int, p3 map[string]bool) (re_obsmodel.CompoundDataMovement, error) {
	return re_obsmodel.AnalyticalDataMovement(p0, p1, p2, p3)
}

type TensorMovement = re_obsmodel.TensorMovement
type HierarchyLevel = re_obsmodel.HierarchyLevel
type HierarchyMovement = re_obsmodel.HierarchyMovement

func AnalyticalGEMMHierarchy(p0 layout.MapSpace, p1 map[layout.TensorRole]int) (re_obsmodel.HierarchyMovement, error) {
	return re_obsmodel.AnalyticalGEMMHierarchy(p0, p1)
}

type HardwareVerificationStatus = re_obsmodel.HardwareVerificationStatus

const VerificationPending = re_obsmodel.VerificationPending

type HardwareCalibration = re_obsmodel.HardwareCalibration
type HardwareProbe = re_obsmodel.HardwareProbe

func VerifyHardwareExecution(p0 string, p1 re_obsmodel.HardwareProbe) (re_obsmodel.HardwareCalibration, error) {
	return re_obsmodel.VerifyHardwareExecution(p0, p1)
}

type GEMMReductionRound = re_obsmodel.GEMMReductionRound
type GEMMSplitKMovement = re_obsmodel.GEMMSplitKMovement

func AnalyticalGEMMSplitK(p0 layout.MapSpace, p1 map[layout.TensorRole]int, p2 re_obsmodel.GEMMSpatialProfile) (re_obsmodel.GEMMSplitKMovement, error) {
	return re_obsmodel.AnalyticalGEMMSplitK(p0, p1, p2)
}

type GEMMSpatialProfile = re_obsmodel.GEMMSpatialProfile
type SpatialTensorMovement = re_obsmodel.SpatialTensorMovement
type SpatialHierarchyLevel = re_obsmodel.SpatialHierarchyLevel
type SpatialHierarchyMovement = re_obsmodel.SpatialHierarchyMovement

func AnalyticalGEMMSpatial(p0 layout.MapSpace, p1 map[layout.TensorRole]int, p2 re_obsmodel.GEMMSpatialProfile) (re_obsmodel.SpatialHierarchyMovement, error) {
	return re_obsmodel.AnalyticalGEMMSpatial(p0, p1, p2)
}

type RegionWork = re_obsmodel.RegionWork
type IKETRegionPoint = re_obsmodel.IKETRegionPoint

func KernelPoints(p0 []re_obsmodel.IKETRegionPoint) []re_obsmodel.KernelPoint {
	return re_obsmodel.KernelPoints(p0)
}

type Precision = re_obsmodel.Precision

const FP64 = re_obsmodel.FP64
const FP32 = re_obsmodel.FP32
const FP16 = re_obsmodel.FP16
const TF32Tensor = re_obsmodel.TF32Tensor
const FP16Tensor = re_obsmodel.FP16Tensor
const BF16Tensor = re_obsmodel.BF16Tensor
const FP8Tensor = re_obsmodel.FP8Tensor
const INT8Tensor = re_obsmodel.INT8Tensor

func PeakTFLOPSFor(p0 string, p1 re_obsmodel.Precision) (float64, re_obsmodel.Provenance, error) {
	return re_obsmodel.PeakTFLOPSFor(p0, p1)
}

const RecordVersion = re_obsmodel.RecordVersion
const GoldenVectorPath = re_obsmodel.GoldenVectorPath

type Record = re_obsmodel.Record
type DeviceRecord = re_obsmodel.DeviceRecord
type Triple = re_obsmodel.Triple

func NewRecord(p0 *re_obsmodel.Model, p1 []re_obsmodel.Judgment) re_obsmodel.Record {
	return re_obsmodel.NewRecord(p0, p1)
}
func DecodeRecord(p0 io.Reader) (re_obsmodel.Record, error) { return re_obsmodel.DecodeRecord(p0) }

type Class = re_obsmodel.Class

const Unread = re_obsmodel.Unread
const EvidenceMeasured = re_obsmodel.EvidenceMeasured
const Derived = re_obsmodel.Derived
const Inferred = re_obsmodel.Inferred
const Modeled = re_obsmodel.Modeled

type EvidenceIdentity = re_obsmodel.EvidenceIdentity
type EvidenceSource = re_obsmodel.EvidenceSource
type Loss = re_obsmodel.Loss
type EvidenceRecord = re_obsmodel.EvidenceRecord
type EvidenceValue = re_obsmodel.EvidenceValue

func NewEvidence(p0 obsevidence.EvidenceRecord) (obsevidence.EvidenceValue, error) {
	return re_obsmodel.NewEvidence(p0)
}
func DecodeEvidence(p0 []byte) (obsevidence.EvidenceValue, error) {
	return re_obsmodel.DecodeEvidence(p0)
}

type EvidenceVerdict = re_obsmodel.EvidenceVerdict

const Complete = re_obsmodel.Complete
const Incomplete = re_obsmodel.Incomplete
const Fail = re_obsmodel.Fail
const Unqualified = re_obsmodel.Unqualified

type EvidenceOutcome = re_obsmodel.EvidenceOutcome

const Passed = re_obsmodel.Passed
const Failed = re_obsmodel.Failed
const Errored = re_obsmodel.Errored

type EvidenceRun = re_obsmodel.EvidenceRun
type Planned = re_obsmodel.Planned
type ArmCount = re_obsmodel.ArmCount
type EvidenceJudgment = re_obsmodel.EvidenceJudgment

func Judge(p0 []obsevidence.Planned, p1 []obsevidence.EvidenceRun, p2 []string) obsevidence.EvidenceJudgment {
	return re_obsmodel.Judge(p0, p1, p2)
}

const MinRuns = re_obsmodel.MinRuns
const StatusMeasured = re_obsmodel.StatusMeasured
const StatusUnmeasured = re_obsmodel.StatusUnmeasured

type Statistic = re_obsmodel.Statistic

func Median(p0 []float64) obsevidence.Statistic { return re_obsmodel.Median(p0) }

const ClassMemoryBound = re_obsmodel.ClassMemoryBound
const ClassComputeBound = re_obsmodel.ClassComputeBound
const ClassUnconstrained = re_obsmodel.ClassUnconstrained
const ClassAboveCeiling = re_obsmodel.ClassAboveCeiling

type Residency = re_obsmodel.Residency

const DeviceResident = re_obsmodel.DeviceResident
const HostPageTableResident = re_obsmodel.HostPageTableResident

type Provenance = re_obsmodel.Provenance

const Measured = re_obsmodel.Measured
const Unverified = re_obsmodel.Unverified

type LimitingAxis = re_obsmodel.LimitingAxis

const NoLimit = re_obsmodel.NoLimit
const MemoryLimited = re_obsmodel.MemoryLimited
const ComputeLimited = re_obsmodel.ComputeLimited

type PrecisionPeak = re_obsmodel.PrecisionPeak
type Ceiling = re_obsmodel.Ceiling

func LookupCeiling(p0 string, p1 re_obsmodel.Residency) (re_obsmodel.Ceiling, error) {
	return re_obsmodel.LookupCeiling(p0, p1)
}
func LookupDeviceCeiling(p0 string, p1 re_obsmodel.Residency) (re_obsmodel.Ceiling, error) {
	return re_obsmodel.LookupDeviceCeiling(p0, p1)
}
func Devices() []string { return re_obsmodel.Devices() }

type Model = re_obsmodel.Model

func NewModel(p0 string, p1 re_obsmodel.Residency) (*re_obsmodel.Model, error) {
	return re_obsmodel.NewModel(p0, p1)
}
func NewModelWithCeiling(p0 re_obsmodel.Ceiling) *re_obsmodel.Model {
	return re_obsmodel.NewModelWithCeiling(p0)
}

type KernelPoint = re_obsmodel.KernelPoint

func ValidateCeiling(p0 re_obsmodel.Ceiling) error { return re_obsmodel.ValidateCeiling(p0) }

var ErrPopMismatch = re_obsworkload.ErrPopMismatch

type CorrelationHook = re_obsworkload.CorrelationHook
type AnnotatorOption = re_obsworkload.AnnotatorOption

func WithRunID(p0 string) re_obsworkload.AnnotatorOption { return re_obsworkload.WithRunID(p0) }
func WithCorrelationKind(p0 cupti.ExternalCorrelationKind) re_obsworkload.AnnotatorOption {
	return re_obsworkload.WithCorrelationKind(p0)
}
func WithCorrelationHook(p0 re_obsworkload.CorrelationHook) re_obsworkload.AnnotatorOption {
	return re_obsworkload.WithCorrelationHook(p0)
}
func WithDefaultLabels(p0 map[string]string) re_obsworkload.AnnotatorOption {
	return re_obsworkload.WithDefaultLabels(p0)
}

type Annotator = re_obsworkload.Annotator

func NewAnnotator(p0 re_obsworkload.ProcessGenID, p1 string, p2 ...re_obsworkload.AnnotatorOption) *re_obsworkload.Annotator {
	return re_obsworkload.NewAnnotator(p0, p1, p2...)
}

type ScopeOption = re_obsworkload.ScopeOption

func WithScopeLabels(p0 map[string]string) re_obsworkload.ScopeOption {
	return re_obsworkload.WithScopeLabels(p0)
}

type Scope = re_obsworkload.Scope

func WithOperation(p0 context.Context, p1 *re_obsworkload.Scope) context.Context {
	return re_obsworkload.WithOperation(p0, p1)
}
func OperationFromContext(p0 context.Context) (*re_obsworkload.Scope, bool) {
	return re_obsworkload.OperationFromContext(p0)
}

type OpID = re_obsworkload.OpID
type ProcessGenID = re_obsworkload.ProcessGenID
type WorkloadIdentity = re_obsworkload.WorkloadIdentity
type CorrelationProvenance = re_obsworkload.CorrelationProvenance

const ProvenanceUninstrumented = re_obsworkload.ProvenanceUninstrumented
const ProvenanceCUPTI = re_obsworkload.ProvenanceCUPTI
const ProvenanceUprobe = re_obsworkload.ProvenanceUprobe
const ProvenanceRuntimeAPI = re_obsworkload.ProvenanceRuntimeAPI
const ProvenanceGraphNode = re_obsworkload.ProvenanceGraphNode
const ProvenanceSynthetic = re_obsworkload.ProvenanceSynthetic

type ContextStreamID = re_obsworkload.ContextStreamID
type GraphReplayGeneration = re_obsworkload.GraphReplayGeneration
type RawIDs = re_obsworkload.RawIDs
type WorkloadOutcome = re_obsworkload.WorkloadOutcome

const OutcomeExact = re_obsworkload.OutcomeExact
const OutcomeAssociated = re_obsworkload.OutcomeAssociated
const OutcomeAmbiguous = re_obsworkload.OutcomeAmbiguous
const OutcomeMissing = re_obsworkload.OutcomeMissing

type Reason = re_obsworkload.Reason

const ReasonExplicitExternalMatch = re_obsworkload.ReasonExplicitExternalMatch
const ReasonExplicitNativeMatch = re_obsworkload.ReasonExplicitNativeMatch
const ReasonGraphReplayMatch = re_obsworkload.ReasonGraphReplayMatch
const ReasonStreamContextMatch = re_obsworkload.ReasonStreamContextMatch
const ReasonConflictingExternalID = re_obsworkload.ReasonConflictingExternalID
const ReasonConflictingOperations = re_obsworkload.ReasonConflictingOperations
const ReasonNoHostSubmission = re_obsworkload.ReasonNoHostSubmission
const ReasonNoDeviceActivity = re_obsworkload.ReasonNoDeviceActivity
const ReasonLateAttach = re_obsworkload.ReasonLateAttach
const ReasonExpiredFIFO = re_obsworkload.ReasonExpiredFIFO
const ReasonProcessGenMismatch = re_obsworkload.ReasonProcessGenMismatch
const ReasonUnannotatedActivity = re_obsworkload.ReasonUnannotatedActivity

type HostSubmission = re_obsworkload.HostSubmission
type DeviceActivity = re_obsworkload.DeviceActivity
type JoinResult = re_obsworkload.JoinResult
type JoinConfig = re_obsworkload.JoinConfig
type JoinMetrics = re_obsworkload.JoinMetrics
type Joiner = re_obsworkload.Joiner

func NewJoiner(p0 re_obsworkload.JoinConfig) *re_obsworkload.Joiner {
	return re_obsworkload.NewJoiner(p0)
}

type ActivityBatch = re_obsworkload.ActivityBatch
type ActivityJoin = re_obsworkload.ActivityJoin

func JoinActivities(p0 re_obsworkload.ActivityBatch, p1 []re_obsworkload.HostSubmission) ([]re_obsworkload.ActivityJoin, error) {
	return re_obsworkload.JoinActivities(p0, p1)
}

type Binding = re_obsprobe.Binding
type KernelIdentity = re_obsprobe.KernelIdentity

func IdentifyProbe(p0 re_obsprobe.Event, p1 []re_obsprobe.Binding) (re_obsprobe.KernelIdentity, error) {
	return re_obsprobe.IdentifyProbe(p0, p1)
}

type Name = re_obsprobe.Name
type DemangleReceipt = re_obsprobe.DemangleReceipt
type Demangler = re_obsprobe.Demangler

func NewDemangler(p0 string, p1 int) (*re_obsprobe.Demangler, error) {
	return re_obsprobe.NewDemangler(p0, p1)
}

type Process = re_obsprobe.Process
type ProbeIdentity = re_obsprobe.ProbeIdentity
type ProbeCapture = re_obsprobe.ProbeCapture
type ProbeSource = re_obsprobe.ProbeSource
type ProbeLaunch = re_obsprobe.ProbeLaunch
type Copy = re_obsprobe.Copy
type Sync = re_obsprobe.Sync
type Graph = re_obsprobe.Graph
type AsyncMemory = re_obsprobe.AsyncMemory
type Control = re_obsprobe.Control
type Event = re_obsprobe.Event

func DecodeProbe(p0 re_obsprobe.ProbeCapture) (re_obsprobe.Event, error) {
	return re_obsprobe.DecodeProbe(p0)
}

type Interposition = re_obsprobe.Interposition
type Count = re_obsprobe.Count
type Comparison = re_obsprobe.Comparison

func CompareCounts(p0, p1 re_obsprobe.Count) (re_obsprobe.Comparison, error) {
	return re_obsprobe.CompareCounts(p0, p1)
}

type Target = re_obsprobe.Target

func Targets() []re_obsprobe.Target { return re_obsprobe.Targets() }

type Resolution = re_obsprobe.Resolution
type Resolver = re_obsprobe.Resolver

func Resolve(p0 context.Context, p1 re_obsprobe.Resolver, p2 re_obsprobe.Target) (re_obsprobe.Resolution, error) {
	return re_obsprobe.Resolve(p0, p1, p2)
}
func Track(p0 context.Context, p1 re_obsprobe.ProbeSource, p2 *re_obsprobe.Tracker) error {
	return re_obsprobe.Track(p0, p1, p2)
}

type ProbeAllocation = re_obsprobe.ProbeAllocation
type Tracker = re_obsprobe.Tracker

func NewTracker(p0 re_obsprobe.Process, p1 int) (*re_obsprobe.Tracker, error) {
	return re_obsprobe.NewTracker(p0, p1)
}
