package cudaprof

import (
	"context"
	"io"
	"runtime/pprof"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	re_obsevidencebind "github.com/tmc/lib/nvidia/x/obs/internal/obsevidencebind"
	re_obsotlp "github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
	re_obsprofcore "github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

type ActivityRecord = re_obsprofcore.ActivityRecord
type APIRecord = re_obsprofcore.APIRecord

func AttachKernelLabels(p0 map[string][]string, p1 re_obsprofcore.ActivityRecord) {
	re_obsprofcore.AttachKernelLabels(p0, p1)
}
func BuildActivityProfile(p0 string, p1 uint64, p2 []re_obsprofcore.ActivityRecord, p3 []re_obsprofcore.APIRecord) *profile.Profile {
	return re_obsprofcore.BuildActivityProfile(p0, p1, p2, p3)
}
func BuildActivityProfileIndex(p0 string, p1 uint64, p2 []re_obsprofcore.ActivityRecord, p3 []re_obsprofcore.APIRecord) (*profile.Profile, []int) {
	return re_obsprofcore.BuildActivityProfileIndex(p0, p1, p2, p3)
}

type KernelArgs = re_obsprofcore.KernelArgs
type GraphNodeArgs = re_obsprofcore.GraphNodeArgs
type KernelParam = re_obsprofcore.KernelParam
type SystemInfo = re_obsprofcore.SystemInfo

const MaxCaptureFiles = re_obsprofcore.MaxCaptureFiles
const MaxCaptureFileBytes = re_obsprofcore.MaxCaptureFileBytes
const MaxCaptureTotalBytes = re_obsprofcore.MaxCaptureTotalBytes
const MaxCaptureInputBytes = re_obsprofcore.MaxCaptureInputBytes

type CodeFiles = re_obsprofcore.CodeFiles
type Module = re_obsprofcore.Module
type MetricDescriptor = re_obsprofcore.MetricDescriptor
type Observation = re_obsprofcore.Observation
type Capture = re_obsprofcore.Capture
type Manifest = re_obsprofcore.Manifest

func Write(p0 io.Writer, p1 *re_obsprofcore.Capture) error { return re_obsprofcore.Write(p0, p1) }
func WriteLimits(p0 io.Writer, p1 *re_obsprofcore.Capture, p2 re_obsprofcore.Limits) error {
	return re_obsprofcore.WriteLimits(p0, p1, p2)
}
func Read(p0 io.Reader) (*re_obsprofcore.Capture, error) { return re_obsprofcore.Read(p0) }
func ReadLimits(p0 io.Reader, p1 re_obsprofcore.Limits) (*re_obsprofcore.Capture, error) {
	return re_obsprofcore.ReadLimits(p0, p1)
}
func WriteDir(p0 string, p1 *re_obsprofcore.Capture) error { return re_obsprofcore.WriteDir(p0, p1) }
func WriteDirLimits(p0 string, p1 *re_obsprofcore.Capture, p2 re_obsprofcore.Limits) error {
	return re_obsprofcore.WriteDirLimits(p0, p1, p2)
}
func ReadDir(p0 string) (*re_obsprofcore.Capture, error) { return re_obsprofcore.ReadDir(p0) }
func ReadDirLimits(p0 string, p1 re_obsprofcore.Limits) (*re_obsprofcore.Capture, error) {
	return re_obsprofcore.ReadDirLimits(p0, p1)
}

type Code = re_obsprofcore.Code
type Kernel = re_obsprofcore.Kernel
type Instruction = re_obsprofcore.Instruction

func LoadCode(p0 *re_obsprofcore.Capture) (*re_obsprofcore.Code, error) {
	return re_obsprofcore.LoadCode(p0)
}

type SourceFusionError = re_obsprofcore.SourceFusionError
type SourceFusionFile = re_obsprofcore.SourceFusionFile

func VerifyModule(p0 *re_obsprofcore.Capture, p1, p2 string, p3 []string) (*re_obsprofcore.Code, error) {
	return re_obsprofcore.VerifyModule(p0, p1, p2, p3)
}

var ErrAmbiguousCorrelation = re_obsprofcore.ErrAmbiguousCorrelation
var ErrNoExternalStacks = re_obsprofcore.ErrNoExternalStacks

type RuntimeLaunch = re_obsprofcore.RuntimeLaunch
type CorrelationJoin = re_obsprofcore.CorrelationJoin
type AmbiguousCorrelation = re_obsprofcore.AmbiguousCorrelation
type CorrelationTracker = re_obsprofcore.CorrelationTracker

const ExternalStacksName = re_obsprofcore.ExternalStacksName

func NewCorrelationTracker() *re_obsprofcore.CorrelationTracker {
	return re_obsprofcore.NewCorrelationTracker()
}
func ExportJoinedFoldedStacks(p0 io.Writer, p1 []re_obsprofcore.CorrelationJoin) error {
	return re_obsprofcore.ExportJoinedFoldedStacks(p0, p1)
}

type Artifacts = re_obsprofcore.Artifacts
type PTXAddresses = re_obsprofcore.PTXAddresses

func NewPTXAddresses(p0 string) *re_obsprofcore.PTXAddresses {
	return re_obsprofcore.NewPTXAddresses(p0)
}

type FrameBuilder = re_obsprofcore.FrameBuilder

func NewFrameBuilder(p0 re_obsprofcore.Artifacts, p1 *re_obsprofcore.PTXAddresses) *re_obsprofcore.FrameBuilder {
	return re_obsprofcore.NewFrameBuilder(p0, p1)
}

var ErrModuleGenerationReuse = re_obsprofcore.ErrModuleGenerationReuse

type ModuleEntry = re_obsprofcore.ModuleEntry
type ModuleTracker = re_obsprofcore.ModuleTracker

func NewModuleTracker() *re_obsprofcore.ModuleTracker { return re_obsprofcore.NewModuleTracker() }

var ErrIneligibleComparison = re_obsprofcore.ErrIneligibleComparison

type ComparisonIdentity = re_obsprofcore.ComparisonIdentity
type InstructionTable = re_obsprofcore.InstructionTable
type InstructionBlock = re_obsprofcore.InstructionBlock
type TableInstruction = re_obsprofcore.TableInstruction

func NewInstructionTable(p0 string, p1 *sass.Disassembly, p2 func(name string) bool) *re_obsprofcore.InstructionTable {
	return re_obsprofcore.NewInstructionTable(p0, p1, p2)
}
func ModuleInstructions(p0 *re_obsprofcore.Capture, p1 re_obsprofcore.Module) (*re_obsprofcore.InstructionTable, error) {
	return re_obsprofcore.ModuleInstructions(p0, p1)
}

const JournalName = re_obsprofcore.JournalName
const JournalGzipSuffix = re_obsprofcore.JournalGzipSuffix

var ErrJournalTooLarge = re_obsprofcore.ErrJournalTooLarge

func IsJournalName(p0 string) bool { return re_obsprofcore.IsJournalName(p0) }
func CompressJournal(p0 io.Reader, p1 int64) ([]byte, error) {
	return re_obsprofcore.CompressJournal(p0, p1)
}

type Limits = re_obsprofcore.Limits
type LimitError = re_obsprofcore.LimitError
type RankCapture = re_obsprofcore.RankCapture

func MergeRanks(p0 []re_obsprofcore.RankCapture) (*re_obsprofcore.Capture, error) {
	return re_obsprofcore.MergeRanks(p0)
}

type ReannouncementLimits = re_obsprofcore.ReannouncementLimits
type Reannouncement = re_obsprofcore.Reannouncement
type SourceMap = re_obsprofcore.SourceMap

func RewriteSASSSources(p0 []byte, p1 re_obsprofcore.SourceMap) []byte {
	return re_obsprofcore.RewriteSASSSources(p0, p1)
}
func SASSSourcePaths(p0 []byte) []string { return re_obsprofcore.SASSSourcePaths(p0) }
func SourceMapByBase(p0 []byte, p1 ...string) (re_obsprofcore.SourceMap, error) {
	return re_obsprofcore.SourceMapByBase(p0, p1...)
}

type SyncMode = re_obsprofcore.SyncMode

const SyncAllow = re_obsprofcore.SyncAllow
const SyncWarn = re_obsprofcore.SyncWarn
const SyncReject = re_obsprofcore.SyncReject

var ErrForbiddenSync = re_obsprofcore.ErrForbiddenSync

type SyncViolation = re_obsprofcore.SyncViolation
type SyncArbiter = re_obsprofcore.SyncArbiter

func NewSyncArbiter(p0 re_obsprofcore.SyncMode, p1 func(re_obsprofcore.SyncViolation)) *re_obsprofcore.SyncArbiter {
	return re_obsprofcore.NewSyncArbiter(p0, p1)
}

type SampleType = re_obsprofcore.SampleType

const CorrelationOff = re_obsprofcore.CorrelationOff
const CorrelationPushing = re_obsprofcore.CorrelationPushing
const CorrelationUnavailable = re_obsprofcore.CorrelationUnavailable
const CorrelationPushFailed = re_obsprofcore.CorrelationPushFailed
const CorrelationPopMismatch = re_obsprofcore.CorrelationPopMismatch

func Correlate(p0 cupti.ExternalCorrelationKind) { re_obsprofcore.Correlate(p0) }
func CorrelationDisposition() string             { return re_obsprofcore.CorrelationDisposition() }
func Do(p0 context.Context, p1 pprof.LabelSet, p2 func(ctx context.Context)) {
	re_obsprofcore.Do(p0, p1, p2)
}
func DoID(p0 context.Context, p1 pprof.LabelSet, p2 func(ctx context.Context)) uint64 {
	return re_obsprofcore.DoID(p0, p1, p2)
}
func Labels(p0 ...string) pprof.LabelSet { return re_obsprofcore.Labels(p0...) }
func Label(p0 context.Context, p1, p2 string) context.Context {
	return re_obsprofcore.Label(p0, p1, p2)
}

const ExternalStacksEnv = re_obsprofcore.ExternalStacksEnv

func ExternalStack(p0 uint64) ([]string, bool)   { return re_obsprofcore.ExternalStack(p0) }
func RecordExternalStack(p0 uint64, p1 []string) { re_obsprofcore.RecordExternalStack(p0, p1) }
func ExternalStackKind(p0 cupti.ExternalCorrelationKind, p1 uint64) ([]string, bool) {
	return re_obsprofcore.ExternalStackKind(p0, p1)
}
func RecordExternalStackKind(p0 cupti.ExternalCorrelationKind, p1 uint64, p2 []string) bool {
	return re_obsprofcore.RecordExternalStackKind(p0, p1, p2)
}
func ResetExternalStacks()        { re_obsprofcore.ResetExternalStacks() }
func ExternalStackLosses() uint64 { return re_obsprofcore.ExternalStackLosses() }
func ExternalStacksSnapshot(p0 cupti.ExternalCorrelationKind) map[uint64][]string {
	return re_obsprofcore.ExternalStacksSnapshot(p0)
}
func ExternalLabels(p0 uint64) (map[string]string, bool) { return re_obsprofcore.ExternalLabels(p0) }
func ExternalLabelsKind(p0 cupti.ExternalCorrelationKind, p1 uint64) (map[string]string, bool) {
	return re_obsprofcore.ExternalLabelsKind(p0, p1)
}
func RecordExternalLabels(p0 uint64, p1 map[string]string) bool {
	return re_obsprofcore.RecordExternalLabels(p0, p1)
}
func RecordExternalLabelsKind(p0 cupti.ExternalCorrelationKind, p1 uint64, p2 map[string]string) bool {
	return re_obsprofcore.RecordExternalLabelsKind(p0, p1, p2)
}
func ExternalLabelsSnapshot(p0 cupti.ExternalCorrelationKind) map[uint64]map[string]string {
	return re_obsprofcore.ExternalLabelsSnapshot(p0)
}
func ResetExternalLabels()        { re_obsprofcore.ResetExternalLabels() }
func ExternalLabelLosses() uint64 { return re_obsprofcore.ExternalLabelLosses() }
func ActiveExternalID(p0 cupti.ExternalCorrelationKind) (uint64, bool) {
	return re_obsprofcore.ActiveExternalID(p0)
}

type ExternalStackRecord = re_obsprofcore.ExternalStackRecord
type ExternalStackTable = re_obsprofcore.ExternalStackTable

func WriteExternalStackTable(p0 io.Writer) error { return re_obsprofcore.WriteExternalStackTable(p0) }

type Symbol = re_obsprofcore.Symbol

func SynthesizeELFBinary(p0 []re_obsprofcore.Symbol) ([]byte, error) {
	return re_obsprofcore.SynthesizeELFBinary(p0)
}
func WriteELFBinary(p0 string, p1 []re_obsprofcore.Symbol) error {
	return re_obsprofcore.WriteELFBinary(p0, p1)
}
func SynthesizeKernelInstructions(p0 string) []byte {
	return re_obsprofcore.SynthesizeKernelInstructions(p0)
}

type KernelExecution = re_obsprofcore.KernelExecution

func ExportFoldedStacks(p0 io.Writer, p1 []re_obsprofcore.KernelExecution) error {
	return re_obsprofcore.ExportFoldedStacks(p0, p1)
}

type HostProfile = re_obsprofcore.HostProfile

func StartHostProfile(p0, p1 io.Writer) (*re_obsprofcore.HostProfile, error) {
	return re_obsprofcore.StartHostProfile(p0, p1)
}
func StartCaptureHostProfile() (*re_obsprofcore.HostProfile, error) {
	return re_obsprofcore.StartCaptureHostProfile()
}

type ComponentContract = re_obsprofcore.ComponentContract

const Prefix = re_obsprofcore.Prefix

var ErrNotMarker = re_obsprofcore.ErrNotMarker

type Metadata = re_obsprofcore.Metadata

func Encode(p0 re_obsprofcore.Metadata) (string, error)      { return re_obsprofcore.Encode(p0) }
func ParseMarker(p0 string) (re_obsprofcore.Metadata, error) { return re_obsprofcore.ParseMarker(p0) }
func ParseRange(p0 string) (re_obsprofcore.Metadata, error)  { return re_obsprofcore.ParseRange(p0) }

type StallReason = re_obsprofcore.StallReason

const StallMemory = re_obsprofcore.StallMemory
const StallScoreboard = re_obsprofcore.StallScoreboard
const StallLgThrottle = re_obsprofcore.StallLgThrottle

func CorrelateStall(p0 uint64, p1 re_obsprofcore.StallReason) string {
	return re_obsprofcore.CorrelateStall(p0, p1)
}

type SASSMetric = re_obsprofcore.SASSMetric
type Session = re_obsprofcore.Session
type Option = re_obsprofcore.Option

func WithPCSampling(p0 uint32) re_obsprofcore.Option { return re_obsprofcore.WithPCSampling(p0) }
func WithBinaryPath(p0 string) re_obsprofcore.Option { return re_obsprofcore.WithBinaryPath(p0) }
func WithSourceAttribution(p0 bool) re_obsprofcore.Option {
	return re_obsprofcore.WithSourceAttribution(p0)
}
func Start(p0 io.Writer, p1 ...re_obsprofcore.Option) error { return re_obsprofcore.Start(p0, p1...) }
func Stop() error                                           { return re_obsprofcore.Stop() }
func NewSession(p0 io.Writer) *re_obsprofcore.Session       { return re_obsprofcore.NewSession(p0) }

type SampleValues = re_obsprofcore.SampleValues
type Builder = re_obsprofcore.Builder
type Frame = re_obsprofcore.Frame

const DefaultMappingStart = re_obsprofcore.DefaultMappingStart
const PTXMappingStart = re_obsprofcore.PTXMappingStart
const TileIRMappingStart = re_obsprofcore.TileIRMappingStart

func PTXLineOffsets(p0 string) []uint64   { return re_obsprofcore.PTXLineOffsets(p0) }
func NewBuilder() *re_obsprofcore.Builder { return re_obsprofcore.NewBuilder() }
func SampleTypeNames() []string           { return re_obsprofcore.SampleTypeNames() }

const RecipeSchemaVersion = re_obsprofcore.RecipeSchemaVersion
const StateObserved = re_obsprofcore.StateObserved
const StateInferred = re_obsprofcore.StateInferred
const StateUnknown = re_obsprofcore.StateUnknown
const StateUnsupported = re_obsprofcore.StateUnsupported
const StateError = re_obsprofcore.StateError

type RecipeReport = re_obsprofcore.RecipeReport
type RecipeArtifact = re_obsprofcore.RecipeArtifact
type RecipeSelection = re_obsprofcore.RecipeSelection
type RecipeTarget = re_obsprofcore.RecipeTarget
type RecipeRequest = re_obsprofcore.RecipeRequest
type RecipeFeature = re_obsprofcore.RecipeFeature
type RecipeInstruction = re_obsprofcore.RecipeInstruction
type RecipeDiagnostic = re_obsprofcore.RecipeDiagnostic
type RecipeReceipt = re_obsprofcore.RecipeReceipt

func ReadRecipeReport(p0 io.Reader) (*re_obsprofcore.RecipeReport, error) {
	return re_obsprofcore.ReadRecipeReport(p0)
}
func Float64Ptr(p0 float64) *float64 { return re_obsprofcore.Float64Ptr(p0) }

const ProfileSnapshotVersion = re_obsprofcore.ProfileSnapshotVersion

type SamplingProvenance = re_obsprofcore.SamplingProvenance

var ErrWorkloadMismatch = re_obsprofcore.ErrWorkloadMismatch
var ErrProfileTargetMismatch = re_obsprofcore.ErrProfileTargetMismatch
var ErrDeviceMismatch = re_obsprofcore.ErrDeviceMismatch
var ErrGuidanceUnavailable = re_obsprofcore.ErrGuidanceUnavailable
var ErrInvalidSnapshotVersion = re_obsprofcore.ErrInvalidSnapshotVersion

type ProfileSnapshot = re_obsprofcore.ProfileSnapshot

func NewProfileSnapshot(p0 re_obsprofcore.ProfileSnapshot) (*re_obsprofcore.ProfileSnapshot, error) {
	return re_obsprofcore.NewProfileSnapshot(p0)
}

type SearchGuidance = re_obsprofcore.SearchGuidance
type ProfileTarget = re_obsprofcore.ProfileTarget
type GoTrace = re_obsprofcore.GoTrace
type ClockSnapshot = re_obsprofcore.ClockSnapshot

func ReadGoTraceDebug(p0 io.Reader, p1 re_obsprofcore.StackRecord, p2 re_obsprofcore.StackLimits) (*re_obsprofcore.GoTrace, error) {
	return re_obsprofcore.ReadGoTraceDebug(p0, p1, p2)
}
func QualifyGoMonotonic(p0 *re_obsprofcore.GoTrace, p1, p2 string) error {
	return re_obsprofcore.QualifyGoMonotonic(p0, p1, p2)
}

type GoTraceDecoder = re_obsprofcore.GoTraceDecoder
type GoTraceLimits = re_obsprofcore.GoTraceLimits
type GoProducer = re_obsprofcore.GoProducer
type GoTraceDecode = re_obsprofcore.GoTraceDecode

var ErrGoTraceDecoderUnselected = re_obsprofcore.ErrGoTraceDecoderUnselected
var ErrGoTraceScratch = re_obsprofcore.ErrGoTraceScratch
var ErrGoTraceLimits = re_obsprofcore.ErrGoTraceLimits
var ErrGoTraceLimit = re_obsprofcore.ErrGoTraceLimit
var ErrGoTraceHeader = re_obsprofcore.ErrGoTraceHeader
var ErrGoTraceUnadmitted = re_obsprofcore.ErrGoTraceUnadmitted
var ErrGoTraceCustody = re_obsprofcore.ErrGoTraceCustody
var ErrGoTraceStart = re_obsprofcore.ErrGoTraceStart
var ErrGoTraceSignal = re_obsprofcore.ErrGoTraceSignal
var ErrGoTraceReap = re_obsprofcore.ErrGoTraceReap
var ErrGoTraceDecoderFailed = re_obsprofcore.ErrGoTraceDecoderFailed
var ErrGoTraceMalformed = re_obsprofcore.ErrGoTraceMalformed
var ErrGoTraceUnproven = re_obsprofcore.ErrGoTraceUnproven
var ErrGoTraceCleanup = re_obsprofcore.ErrGoTraceCleanup

type StackSample = re_obsprofcore.StackSample

func ReadSamples(p0 io.Reader, p1 re_obsprofcore.StackLimits) ([]re_obsprofcore.StackSample, error) {
	return re_obsprofcore.ReadSamples(p0, p1)
}

const StackVersion = re_obsprofcore.StackVersion
const StackJournalName = re_obsprofcore.StackJournalName
const JournalEnv = re_obsprofcore.JournalEnv

type StackFrame = re_obsprofcore.StackFrame
type StackRecord = re_obsprofcore.StackRecord
type StackLimits = re_obsprofcore.StackLimits

func ReadStackJournal(p0 io.Reader, p1 re_obsprofcore.StackLimits) ([]re_obsprofcore.StackRecord, error) {
	return re_obsprofcore.ReadStackJournal(p0, p1)
}

type Journal = re_obsprofcore.Journal

func NewJournal(p0 io.Writer, p1 re_obsprofcore.StackLimits) *re_obsprofcore.Journal {
	return re_obsprofcore.NewJournal(p0, p1)
}
func WriteCoverage(p0 io.Writer, p1 re_obsprofcore.StackRecord) error {
	return re_obsprofcore.WriteCoverage(p0, p1)
}
func SetStackJournal(p0 *re_obsprofcore.Journal) { re_obsprofcore.SetStackJournal(p0) }
func StackFailures() uint64                      { return re_obsprofcore.StackFailures() }
func Submit(p0 func() error) error               { return re_obsprofcore.Submit(p0) }
func WriteStackCoverage(p0 io.Writer) error      { return re_obsprofcore.WriteStackCoverage(p0) }
func FinishStackRecording() error                { return re_obsprofcore.FinishStackRecording() }
func BindEvidence(p0 *kernel.Artifact, p1 nvrtc.WorkloadIdentity, p2 string) (obsevidence.EvidenceIdentity, error) {
	return re_obsevidencebind.BindEvidence(p0, p1, p2)
}

const ContinuousEventsPerMinute = re_obsotlp.ContinuousEventsPerMinute

type ExportOptions = re_obsotlp.ExportOptions

func PrepareExport(p0 []re_obsotlp.Span, p1 re_obsotlp.ExportOptions) ([]re_obsotlp.Span, re_obsotlp.ExportStats, error) {
	return re_obsotlp.PrepareExport(p0, p1)
}

type SessionCoverage = re_obsotlp.SessionCoverage

func CheckSessionCoverage(p0 []re_obsotlp.Span, p1 float64) (re_obsotlp.SessionCoverage, error) {
	return re_obsotlp.CheckSessionCoverage(p0, p1)
}

type DeltaComparison = re_obsotlp.DeltaComparison
type DeltaArm = re_obsotlp.DeltaArm
type DeltaGEMMShape = re_obsotlp.DeltaGEMMShape

func DeltaSpans(p0 re_obsotlp.DeltaComparison) ([]re_obsotlp.Span, error) {
	return re_obsotlp.DeltaSpans(p0)
}

const ClockHostMono = re_obsotlp.ClockHostMono
const ClockDeviceGlobaltimer = re_obsotlp.ClockDeviceGlobaltimer

type HostAPICall = re_obsotlp.HostAPICall
type HostAPICapture = re_obsotlp.HostAPICapture
type HostStepWindow = re_obsotlp.HostStepWindow
type HostAPIOptions = re_obsotlp.HostAPIOptions
type HostClock = re_obsotlp.HostClock

func NewHostClock(p0 any, p1 string) (re_obsotlp.HostClock, error) {
	return re_obsotlp.NewHostClock(p0, p1)
}
func HostAPIClass(p0 string) string { return re_obsotlp.HostAPIClass(p0) }
func HostAPISpans(p0 []re_obsotlp.HostAPICall, p1 re_obsotlp.HostAPICapture, p2 re_obsotlp.HostAPIOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.HostAPISpans(p0, p1, p2)
}

type HostStepSummary = re_obsotlp.HostStepSummary

func SummarizeHostSteps(p0 []re_obsotlp.HostAPICall, p1 []re_obsotlp.HostStepWindow, p2 re_obsotlp.HostClock) ([]re_obsotlp.HostStepSummary, error) {
	return re_obsotlp.SummarizeHostSteps(p0, p1, p2)
}

type IKETEdge = re_obsotlp.IKETEdge

func IKETDAGAttrs(p0 []re_obsotlp.Span) map[string]any { return re_obsotlp.IKETDAGAttrs(p0) }

type IKETDiffSummary = re_obsotlp.IKETDiffSummary
type IKETDiffNode = re_obsotlp.IKETDiffNode

func DiffIKETSpans(p0 string, p1 []re_obsotlp.Span, p2 string, p3 []re_obsotlp.Span) ([]re_obsotlp.Span, *re_obsotlp.IKETDiffSummary, error) {
	return re_obsotlp.DiffIKETSpans(p0, p1, p2, p3)
}

type StageLineRange = re_obsotlp.StageLineRange

func ParseIKETSourceStageLineRanges(p0 []byte, p1 map[string]uint32) ([]re_obsotlp.StageLineRange, error) {
	return re_obsotlp.ParseIKETSourceStageLineRanges(p0, p1)
}

type SourceLine = re_obsotlp.SourceLine
type PCSampleLine = re_obsotlp.PCSampleLine
type IKETSourceMap = re_obsotlp.IKETSourceMap
type PCSampleReport = re_obsotlp.PCSampleReport

func AttachIKETPCSamples(p0 []re_obsotlp.Span, p1 re_obsotlp.IKETSourceMap, p2 []re_obsotlp.PCSampleLine) (re_obsotlp.PCSampleReport, error) {
	return re_obsotlp.AttachIKETPCSamples(p0, p1, p2)
}

const DefaultGlobaltimerResolutionNs = re_obsotlp.DefaultGlobaltimerResolutionNs
const UnresolvedStageMultiplier = re_obsotlp.UnresolvedStageMultiplier

type StageSpan = re_obsotlp.StageSpan
type StageSummary = re_obsotlp.StageSummary
type IKETTrace = re_obsotlp.IKETTrace
type IKETLaunch = re_obsotlp.IKETLaunch
type IKETRange = re_obsotlp.IKETRange
type IKETInternalEvent = re_obsotlp.IKETInternalEvent
type IKETWarpLifetime = re_obsotlp.IKETWarpLifetime
type IKETLocation = re_obsotlp.IKETLocation
type IKETMarker = re_obsotlp.IKETMarker
type IKETOptions = re_obsotlp.IKETOptions

func CoerceIKETTrace(p0 any) (*re_obsotlp.IKETTrace, error) { return re_obsotlp.CoerceIKETTrace(p0) }
func SummarizeIKETStages(p0 any, p1 *re_obsotlp.IKETOptions) ([]re_obsotlp.StageSummary, error) {
	return re_obsotlp.SummarizeIKETStages(p0, p1)
}
func IKETChildSpans(p0, p1 string, p2 any, p3 any, p4 *re_obsotlp.IKETOptions) ([]re_obsotlp.Span, []re_obsotlp.StageSummary, error) {
	return re_obsotlp.IKETChildSpans(p0, p1, p2, p3, p4)
}
func AppendIKETChildSpans(p0 []re_obsotlp.Span, p1 string, p2 any, p3 any, p4 *re_obsotlp.IKETOptions) ([]re_obsotlp.Span, []re_obsotlp.StageSummary, error) {
	return re_obsotlp.AppendIKETChildSpans(p0, p1, p2, p3, p4)
}
func IKETWaveAttrs(p0 []re_obsotlp.Span) map[string]any { return re_obsotlp.IKETWaveAttrs(p0) }

const SpanKindABBAJitterComparison = re_obsotlp.SpanKindABBAJitterComparison
const SpanKindABBARegionJitter = re_obsotlp.SpanKindABBARegionJitter
const SpanKindIKETOverheadABBA = re_obsotlp.SpanKindIKETOverheadABBA
const SignificanceAlpha = re_obsotlp.SignificanceAlpha

type RegionJitterStats = re_obsotlp.RegionJitterStats
type ReplayJitterReport = re_obsotlp.ReplayJitterReport
type ReplayJitterOptions = re_obsotlp.ReplayJitterOptions
type OverheadSummary = re_obsotlp.OverheadSummary
type OverheadReport = re_obsotlp.OverheadReport
type OverheadOptions = re_obsotlp.OverheadOptions

func CoerceReplayJitterReport(p0 any) (*re_obsotlp.ReplayJitterReport, error) {
	return re_obsotlp.CoerceReplayJitterReport(p0)
}
func ReplayJitterSpans(p0, p1 string, p2 any, p3 *re_obsotlp.ReplayJitterOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.ReplayJitterSpans(p0, p1, p2, p3)
}
func BuildReplayJitterSpans(p0, p1 string, p2 any, p3 *re_obsotlp.ReplayJitterOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.BuildReplayJitterSpans(p0, p1, p2, p3)
}
func AppendReplayJitterSpans(p0 []re_obsotlp.Span, p1, p2 string, p3 any, p4 *re_obsotlp.ReplayJitterOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.AppendReplayJitterSpans(p0, p1, p2, p3, p4)
}
func CoerceOverheadReport(p0 any) (*re_obsotlp.OverheadReport, error) {
	return re_obsotlp.CoerceOverheadReport(p0)
}
func OverheadReportSpan(p0, p1 string, p2 any, p3 *re_obsotlp.OverheadOptions) (re_obsotlp.Span, error) {
	return re_obsotlp.OverheadReportSpan(p0, p1, p2, p3)
}
func OverheadReportSpans(p0, p1 string, p2 any, p3 *re_obsotlp.OverheadOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.OverheadReportSpans(p0, p1, p2, p3)
}
func BuildOverheadReportSpans(p0, p1 string, p2 any, p3 *re_obsotlp.OverheadOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.BuildOverheadReportSpans(p0, p1, p2, p3)
}
func AppendOverheadReportSpans(p0 []re_obsotlp.Span, p1, p2 string, p3 any, p4 *re_obsotlp.OverheadOptions) ([]re_obsotlp.Span, error) {
	return re_obsotlp.AppendOverheadReportSpans(p0, p1, p2, p3, p4)
}

type CandidateLineage = re_obsotlp.CandidateLineage

func CandidateLineageSpan(p0, p1 string, p2 re_obsotlp.CandidateLineage) (re_obsotlp.Span, error) {
	return re_obsotlp.CandidateLineageSpan(p0, p1, p2)
}
func AppendCandidateLineage(p0 []re_obsotlp.Span, p1, p2 string, p3 ...re_obsotlp.CandidateLineage) ([]re_obsotlp.Span, error) {
	return re_obsotlp.AppendCandidateLineage(p0, p1, p2, p3...)
}

type RankClock = re_obsotlp.RankClock
type CollectiveRank = re_obsotlp.CollectiveRank
type CollectiveTrace = re_obsotlp.CollectiveTrace

func CollectiveSpans(p0, p1 string, p2 re_obsotlp.CollectiveTrace) ([]re_obsotlp.Span, error) {
	return re_obsotlp.CollectiveSpans(p0, p1, p2)
}

type RankOperation = re_obsotlp.RankOperation
type RankStep = re_obsotlp.RankStep
type RankStraggler = re_obsotlp.RankStraggler

func AnalyzeRankStep(p0 []re_obsotlp.RankStep) (re_obsotlp.RankStraggler, error) {
	return re_obsotlp.AnalyzeRankStep(p0)
}
func RankStepSpans(p0, p1, p2 string, p3 uint64, p4 []re_obsotlp.RankStep) ([]re_obsotlp.Span, error) {
	return re_obsotlp.RankStepSpans(p0, p1, p2, p3, p4)
}
func NCCLCollectiveSpans(p0, p1 string, p2 ncclx.Scope, p3 ncclx.JoinedCollective, p4 map[int]re_obsotlp.CollectiveRank) ([]otlp.Span, error) {
	return re_obsotlp.NCCLCollectiveSpans(p0, p1, p2, p3, p4)
}
func ReadTracesJSON(p0 io.Reader) ([]otlp.Span, error) { return otlp.ReadTracesJSON(p0) }
func WritePerfetto(p0 io.Writer, p1 []otlp.Span) error { return re_obsotlp.WritePerfetto(p0, p1) }
func MarshalRankStep(p0, p1, p2 string, p3 uint64, p4 []re_obsotlp.RankStep, p5 *otlp.EncodeOptions) ([]byte, error) {
	return re_obsotlp.MarshalRankStep(p0, p1, p2, p3, p4, p5)
}
func MarshalRankStepJSON(p0, p1, p2 string, p3 uint64, p4 []re_obsotlp.RankStep, p5 *otlp.EncodeOptions) ([]byte, error) {
	return re_obsotlp.MarshalRankStepJSON(p0, p1, p2, p3, p4, p5)
}

const EngineLlamaInfer = re_obsotlp.EngineLlamaInfer
const EngineVLLM = re_obsotlp.EngineVLLM
const EngineSGLang = re_obsotlp.EngineSGLang
const RequestIDKey = re_obsotlp.RequestIDKey
const RequestInputTokensKey = re_obsotlp.RequestInputTokensKey
const RequestOutputTokensKey = re_obsotlp.RequestOutputTokensKey
const RequestQueueKey = re_obsotlp.RequestQueueKey
const RequestPrefillKey = re_obsotlp.RequestPrefillKey
const RequestTTFTKey = re_obsotlp.RequestTTFTKey
const RequestDecodeKey = re_obsotlp.RequestDecodeKey
const RequestE2EKey = re_obsotlp.RequestE2EKey
const RequestTTFTOtherKey = re_obsotlp.RequestTTFTOtherKey
const RequestSourcesKey = re_obsotlp.RequestSourcesKey
const RequestRejectedKey = re_obsotlp.RequestRejectedKey

func MapRequestSpans(p0 string, p1 []re_obsotlp.Span) ([]re_obsotlp.Span, error) {
	return re_obsotlp.MapRequestSpans(p0, p1)
}

type RooflineCeiling = re_obsotlp.RooflineCeiling
type KernelCost = re_obsotlp.KernelCost

func EnrichKernelSpan(p0 *re_obsotlp.Span, p1 re_obsotlp.KernelCost, p2 re_obsotlp.RooflineCeiling) error {
	return re_obsotlp.EnrichKernelSpan(p0, p1, p2)
}
func RollupKernelBytes(p0 []re_obsotlp.Span, p1 float64) error {
	return re_obsotlp.RollupKernelBytes(p0, p1)
}

var ErrInvertedStageSpan = otlp.ErrInvertedStageSpan
var ErrEmptyOTLPBatch = otlp.ErrEmptyOTLPBatch

const SpanKindCapture = otlp.SpanKindCapture
const SpanKindStep = otlp.SpanKindStep
const SpanKindPrefill = otlp.SpanKindPrefill
const SpanKindLayer = otlp.SpanKindLayer
const SpanKindKernel = otlp.SpanKindKernel
const SpanKindIKETStage = otlp.SpanKindIKETStage
const SpanKindIKETDiff = otlp.SpanKindIKETDiff
const SpanKindGPU = otlp.SpanKindGPU
const SpanKindCandidate = otlp.SpanKindCandidate
const SpanKindNVTX = otlp.SpanKindNVTX
const SpanKindRequest = otlp.SpanKindRequest
const PassTimeline = otlp.PassTimeline
const PassTiming = otlp.PassTiming
const PassPCSampling = otlp.PassPCSampling
const PassCounters = otlp.PassCounters
const PassTelemetry = otlp.PassTelemetry
const PassIKET = otlp.PassIKET
const PassLineage = otlp.PassLineage
const DefaultServiceName = otlp.DefaultServiceName
const DefaultScopeName = otlp.DefaultScopeName
const WhySlowerService = otlp.WhySlowerService
const WhySlowerScope = otlp.WhySlowerScope

type Span = otlp.Span
type Event = otlp.Event
type ResourceAttributer = otlp.ResourceAttributer
type OTLPSystemInfo = re_obsotlp.OTLPSystemInfo
type EncodeOptions = otlp.EncodeOptions

func DeterministicTraceID(p0 ...string) string         { return otlp.DeterministicTraceID(p0...) }
func DeterministicSpanID(p0 ...string) string          { return otlp.DeterministicSpanID(p0...) }
func ReadSpansJSONL(p0 io.Reader) ([]otlp.Span, error) { return otlp.ReadSpansJSONL(p0) }
func ReadSpansJSONLLimit(p0 io.Reader, p1 int) ([]otlp.Span, error) {
	return otlp.ReadSpansJSONLLimit(p0, p1)
}
func ReadSpansFile(p0 string, p1 int) ([]otlp.Span, error) {
	return otlp.ReadSpansFile(p0, p1)
}
func WriteSpansJSONL(p0 io.Writer, p1 []otlp.Span) error {
	return otlp.WriteSpansJSONL(p0, p1)
}
func KernelsSampleRate(p0 int) (bool, int) { return re_obsotlp.KernelsSampleRate(p0) }

type CaptureOptions = re_obsotlp.CaptureOptions
type KernelCounters = re_obsotlp.KernelCounters
type SASSHotspot = re_obsotlp.SASSHotspot
type GPUSample = re_obsotlp.GPUSample
type OTLPStepDeviceRecord = re_obsotlp.OTLPStepDeviceRecord
type OTLPStepSummary = re_obsotlp.OTLPStepSummary

func StepSummarySpans(p0 any, p1 re_obsotlp.CaptureOptions) ([]otlp.Span, error) {
	return re_obsotlp.StepSummarySpans(p0, p1)
}
func ActivitySpans(p0 []cuptix.ActivityRecord, p1 map[uint64]map[string]string, p2 re_obsotlp.CaptureOptions) ([]otlp.Span, error) {
	return re_obsotlp.ActivitySpans(p0, p1, p2)
}
func EncodeRequest(p0 string, p1 []otlp.Span) ([]byte, error) {
	return otlp.EncodeRequest(p0, p1)
}
func MarshalTraces(p0 []otlp.Span, p1 *otlp.EncodeOptions) ([]byte, error) {
	return otlp.MarshalTraces(p0, p1)
}
func MarshalTracesJSON(p0 []otlp.Span, p1 *otlp.EncodeOptions) ([]byte, error) {
	return otlp.MarshalTracesJSON(p0, p1)
}
func WriteTraces(p0 io.Writer, p1 []otlp.Span, p2 *otlp.EncodeOptions) error {
	return otlp.WriteTraces(p0, p1, p2)
}
func WriteTracesJSON(p0 io.Writer, p1 []otlp.Span, p2 *otlp.EncodeOptions) error {
	return otlp.WriteTracesJSON(p0, p1, p2)
}
func DecodeExportResponse(p0 []byte) (int, string, error) { return otlp.DecodeExportResponse(p0) }

type ExportStats = otlp.ExportStats

func InspectExport(p0 []otlp.Span) (otlp.ExportStats, error) {
	return otlp.InspectExport(p0)
}

type ServeShape = re_obsotlp.ServeShape

func ServeKernelCost(p0 string, p1 re_obsotlp.ServeShape) (re_obsotlp.KernelCost, bool) {
	return re_obsotlp.ServeKernelCost(p0, p1)
}

const SGLangSchemaVersion = re_obsotlp.SGLangSchemaVersion

type SGLangAttribution = re_obsotlp.SGLangAttribution
type SGLangTokenAttribution = re_obsotlp.SGLangTokenAttribution

func SGLangAttributeKeys() []string                     { return re_obsotlp.SGLangAttributeKeys() }
func ReadSGLangSpans(p0 io.Reader) ([]otlp.Span, error) { return re_obsotlp.ReadSGLangSpans(p0) }
func AttributeSGLang(p0 []otlp.Span) (re_obsotlp.SGLangAttribution, error) {
	return re_obsotlp.AttributeSGLang(p0)
}
func ParseTraceparent(p0 string) (string, string, bool, error) {
	return otlp.ParseTraceparent(p0)
}
func FormatTraceparent(p0, p1 string, p2 bool) string {
	return otlp.FormatTraceparent(p0, p1, p2)
}
func TraceStateValue(p0, p1 string) (string, error) { return otlp.TraceStateValue(p0, p1) }

type SpanLink = otlp.SpanLink
type TraceMode = re_obsotlp.TraceMode

const TraceModeOff = re_obsotlp.TraceModeOff
const TraceModeTelemetry = re_obsotlp.TraceModeTelemetry
const TraceModeStep = re_obsotlp.TraceModeStep
const TraceModeHost = re_obsotlp.TraceModeHost
const TraceModeKernelTimestamps = re_obsotlp.TraceModeKernelTimestamps
const TraceModeIKETKernel = re_obsotlp.TraceModeIKETKernel
const TraceModeIKETStage = re_obsotlp.TraceModeIKETStage
const TraceModeIKETWarps = re_obsotlp.TraceModeIKETWarps

func TraceModes() []re_obsotlp.TraceMode                     { return re_obsotlp.TraceModes() }
func ParseTraceMode(p0 string) (re_obsotlp.TraceMode, error) { return re_obsotlp.ParseTraceMode(p0) }

type TraceSampleKind = re_obsotlp.TraceSampleKind

const SampleAll = re_obsotlp.SampleAll
const SampleEvery = re_obsotlp.SampleEvery
const SampleRequest = re_obsotlp.SampleRequest
const SampleTail = re_obsotlp.SampleTail

type TraceSample = re_obsotlp.TraceSample

func ParseTraceSample(p0 string) (re_obsotlp.TraceSample, error) {
	return re_obsotlp.ParseTraceSample(p0)
}

type Transfer = re_obsotlp.Transfer

func TransferSpan(p0, p1 string, p2 re_obsotlp.Transfer) (re_obsotlp.Span, error) {
	return re_obsotlp.TransferSpan(p0, p1, p2)
}
