package httpapi

import (
	"context"
	"encoding/json"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// Service is the transport's complete service surface. Implementations must
// preserve the ownership and completion contracts of cudahotswap.Service.
type Service interface {
	Err() error
	Register(context.Context, string, hotswap.Source, string) (hotswap.State, error)
	Push(context.Context, string, hotswap.Source, string) (*hotswap.PushResult, error)
	List() []hotswap.State
	Status(string) (hotswap.State, error)
	Versions(string) ([]hotswap.Version, error)
	Select(context.Context, string, uint64, string) (hotswap.State, error)
	Revert(context.Context, string, string) (hotswap.State, error)
	SetCompileFlags(string, []string, string) (hotswap.State, error)
	SetGeometry(string, *hotswap.LaunchGeometry, string) (hotswap.State, error)
	SetCheck(string, hotswap.CheckConfig, string) (hotswap.State, error)
	SetWatchPaths(string, *hotswap.WatchPaths, string) (hotswap.State, error)
	WatchPaths(string) (*hotswap.WatchPaths, error)
	Watch(context.Context, hotswap.WatchConfig, func(string, *hotswap.PushResult, error) error) error
	Subscribe(context.Context, uint64) (*hotswap.Subscription, error)
	Pin(string) (*hotswap.Pin, error)
	Launch(context.Context, string, cuda.Config, ...any) (*hotswap.PendingLaunch, error)
	RecordFixture(context.Context, string, hotswap.FixtureConfig) (*hotswap.Fixture, error)
	RegisterGraph(context.Context, string, *graph.Exec, *graph.Node, *cuda.Stream, driver.Dim3, ...any) (hotswap.State, error)
	LaunchGraph(context.Context, *graph.Exec) (*hotswap.GraphLaunch, error)
	Close(context.Context) error
}

// Graph names an application-owned graph binding. Args and all referenced
// native allocations must remain live until Handler.Close succeeds.
type Graph struct {
	Exec   *graph.Exec
	Node   *graph.Node
	Stream *cuda.Stream
	Grid   driver.Dim3
	Args   []any
}

// Resources names objects supplied by the embedding application. Clients cannot
// supply device addresses, Go functions, streams or graph handles. The handler
// copies the maps; the application keeps the native owners alive and excludes
// concurrent buffer writes until Handler.Close succeeds. Checkers implement the
// application's reference policy; a transport never invents a correctness hook.
type Resources struct {
	// AdmissionGate requires trusted receipts on push. Nil leaves the
	// application's existing admission behavior unchanged.
	AdmissionGate *AdmissionGate
	// Arguments fixes each kernel's application-declared argument kinds.
	// PTX integer storage alone does not prove scalar versus pointer intent.
	// Launch and RecordFixture fail closed without this binding.
	Arguments map[string][]string
	Checkers  map[string]hotswap.Checker
	Buffers   map[string]cuda.Slice[byte]
	Streams   map[string]*cuda.Stream
	Graphs    map[string]Graph
	// Stages fixes each stage's builder, schema and named launch resources.
	// All owners remain live until Handler.Close succeeds.
	Stages map[string]StageBinding
	// QualifiedStagesOnly serves qualified stage registration and pushes plus
	// read-only status endpoints. Every stage must opt into qualifications.
	QualifiedStagesOnly bool
	// ReplayLimits bounds the replay policy a client requests in set_check,
	// record_fixture and record_stage_fixture, since that policy judges the
	// client's own pushes. Each tolerance is clamped to at most the limit's,
	// Rounds to at least the limit's, and an Exact limit forces exact
	// comparison. Nil means cudahotswap.DefaultReplayPolicy.
	ReplayLimits *hotswap.ReplayPolicy
	// AllowKeepOnFailure honors a client's keep_on_failure. Otherwise it is
	// cleared, and a failed application check rolls the push back.
	AllowKeepOnFailure bool
}

// Argument is a typed scalar or a named application buffer. Supported scalar
// types are u32, i32, u64, i64, f32 and f64. Buffer arguments have Type "buffer"
// and Name, with no Value. Pointer integers are never accepted.
type Argument struct {
	Type  string          `json:"type"`
	Name  string          `json:"name,omitempty"`
	Value json.RawMessage `json:"value,omitempty"`
}

// Buffer describes a fixture buffer by its server registry name and byte extent.
type Buffer struct {
	Name   string `json:"name"`
	Arg    int    `json:"arg"`
	Bytes  int    `json:"bytes"`
	Stable bool   `json:"stable"`
}

// Request is the bounded JSON request shared by endpoints. An endpoint checks
// required fields before calling its corresponding service method.
type Request struct {
	Name               string                  `json:"name,omitempty"`
	Label              string                  `json:"label,omitempty"`
	Source             hotswap.Source          `json:"source,omitempty"`
	PTX                string                  `json:"ptx,omitempty"`
	Receipt            json.RawMessage         `json:"receipt,omitempty"`
	StageCode          string                  `json:"stage_code,omitempty"`
	Version            uint64                  `json:"version,omitempty"`
	Flags              []string                `json:"flags,omitempty"`
	Geometry           *hotswap.LaunchGeometry `json:"geometry,omitempty"`
	Paths              *hotswap.WatchPaths     `json:"paths,omitempty"`
	Checker            string                  `json:"checker,omitempty"`
	Fixture            string                  `json:"fixture,omitempty"`
	Policy             *hotswap.ReplayPolicy   `json:"policy,omitempty"`
	KeepOnFailure      bool                    `json:"keep_on_failure,omitempty"`
	Stream             string                  `json:"stream,omitempty"`
	Graph              string                  `json:"graph,omitempty"`
	Args               []Argument              `json:"args,omitempty"`
	Buffers            []Buffer                `json:"buffers,omitempty"`
	Outputs            []hotswap.FixtureOutput `json:"outputs,omitempty"`
	Watch              hotswap.WatchConfig     `json:"watch,omitempty"`
	Handle             string                  `json:"handle,omitempty"`
	StageQualification string                  `json:"stage_qualification,omitempty"`
}

// Failure preserves a service failure without turning a failed check into a
// transport success. Admission refusals use HTTP 422; other non-poisoning
// service failures use 200.
type Failure struct {
	Code     string          `json:"code,omitempty"`
	Message  string          `json:"message"`
	Outcome  hotswap.Outcome `json:"outcome"`
	Poisoned bool            `json:"poisoned,omitempty"`
}

// Response returns service values and opaque lifetime handles. A nonempty
// Handle with Failure still owns resources and must be waited or released.
type Response struct {
	// RequestLabel identifies the transport request. It never replaces the
	// service's State.Label or invents a generation or configuration revision.
	RequestLabel string              `json:"request_label,omitempty"`
	State        *hotswap.State      `json:"state,omitempty"`
	States       []hotswap.State     `json:"states,omitempty"`
	Waiting      []hotswap.LockWait  `json:"waiting,omitempty"`
	Versions     []hotswap.Version   `json:"versions,omitempty"`
	Push         *hotswap.PushResult `json:"push,omitempty"`
	Paths        *hotswap.WatchPaths `json:"paths,omitempty"`
	Handle       string              `json:"handle,omitempty"`
	Failure      *Failure            `json:"failure,omitempty"`
}
