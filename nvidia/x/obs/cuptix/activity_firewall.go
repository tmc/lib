package cuptix

import (
	"errors"
	"fmt"
	"path"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
)

// ErrBlindAPIFirewall reports that a driver API firewall ruleset dropped all
// driver API calls during a workload that executed launches or driver activity.
var ErrBlindAPIFirewall = errors.New("cuptiactivity: blind driver API firewall dropped all driver APIs")

// FirewallOp specifies the action taken when a [FirewallRule] matches an API.
type FirewallOp string

const (
	// FirewallInclude marks matching APIs as traced and continues evaluating later rules.
	FirewallInclude FirewallOp = "include"
	// FirewallExclude marks matching APIs as untraced and continues evaluating later rules.
	FirewallExclude FirewallOp = "exclude"
	// FirewallAccept marks matching APIs as traced and stops rule evaluation immediately.
	FirewallAccept FirewallOp = "accept"
	// FirewallReject marks matching APIs as untraced and stops rule evaluation immediately.
	FirewallReject FirewallOp = "reject"
)

// DriverAPICategory classifies a CUDA or NVML driver API function by operational role.
type DriverAPICategory string

const (
	CategoryGetters          DriverAPICategory = "Getters"
	CategorySetters          DriverAPICategory = "Setters"
	CategoryMemory           DriverAPICategory = "Memory"
	CategoryLaunch           DriverAPICategory = "Launch"
	CategoryGraph            DriverAPICategory = "Graph"
	CategorySync             DriverAPICategory = "Sync"
	CategoryContext          DriverAPICategory = "Context"
	CategoryStream           DriverAPICategory = "Stream"
	CategoryEvent            DriverAPICategory = "Event"
	CategoryInitialization   DriverAPICategory = "Initialization"
	CategoryActions          DriverAPICategory = "Actions"
	CategoryQuery            DriverAPICategory = "Query"
	CategorySynchronization  DriverAPICategory = "Synchronization"
	CategoryMemoryAllocation DriverAPICategory = "MemoryAllocation"
	CategoryResource         DriverAPICategory = "Resource"
	CategorySetup            DriverAPICategory = "Setup"
)

// DriverAPIModule classifies a driver API function by library or functional module.
type DriverAPIModule string

const (
	ModuleCuda                      DriverAPIModule = "Cuda"
	ModuleNvml                      DriverAPIModule = "Nvml"
	ModuleMemory                    DriverAPIModule = "Memory"
	ModuleStream                    DriverAPIModule = "Stream"
	ModuleGraph                     DriverAPIModule = "Graph"
	ModuleLaunch                    DriverAPIModule = "Launch"
	ModuleContext                   DriverAPIModule = "Context"
	ModuleDevice                    DriverAPIModule = "Device"
	ModuleEvent                     DriverAPIModule = "Event"
	ModuleContextManagement         DriverAPIModule = "ContextManagement"
	ModuleDeviceManagement          DriverAPIModule = "DeviceManagement"
	ModuleErrorHandling             DriverAPIModule = "ErrorHandling"
	ModuleEventManagement           DriverAPIModule = "EventManagement"
	ModuleExecutionControl          DriverAPIModule = "ExecutionControl"
	ModuleGraphManagement           DriverAPIModule = "GraphManagement"
	ModuleGreenContexts             DriverAPIModule = "GreenContexts"
	ModuleInitialization            DriverAPIModule = "Initialization"
	ModuleLibraryManagement         DriverAPIModule = "LibraryManagement"
	ModuleMemoryManagement          DriverAPIModule = "MemoryManagement"
	ModuleModuleManagement          DriverAPIModule = "ModuleManagement"
	ModuleOccupancy                 DriverAPIModule = "Occupancy"
	ModulePeerContextMemoryAccess   DriverAPIModule = "PeerContextMemoryAccess"
	ModulePrimaryContextManagement  DriverAPIModule = "PrimaryContextManagement"
	ModuleProfilerControl           DriverAPIModule = "ProfilerControl"
	ModuleStreamManagement          DriverAPIModule = "StreamManagement"
	ModuleStreamMemoryOperations    DriverAPIModule = "StreamMemoryOperations"
	ModuleStreamOrderedMemoryAlloc  DriverAPIModule = "StreamOrderedMemoryAllocator"
	ModuleTensorMapObjectManagement DriverAPIModule = "TensorMapObjectManagement"
	ModuleUnifiedAddressing         DriverAPIModule = "UnifiedAddressing"
	ModuleVersionManagement         DriverAPIModule = "VersionManagement"
	ModuleVirtualMemoryManagement   DriverAPIModule = "VirtualMemoryManagement"
)

// FirewallRule is a single ordered rule in a [DriverAPIFirewall].
// Values within Categories, Modules, and Names are combined with logical OR;
// non-empty fields across Categories, Modules, and Names are combined with logical AND.
// A rule with all empty fields matches every driver API.
type FirewallRule struct {
	Op         FirewallOp          `json:"op" yaml:"firewallOp"`
	Categories []DriverAPICategory `json:"categories,omitempty" yaml:"cudaApiCategories,omitempty"`
	Modules    []DriverAPIModule   `json:"modules,omitempty" yaml:"cudaApiModules,omitempty"`
	Names      []string            `json:"names,omitempty" yaml:"cudaApiNameContains,omitempty"`
}

// DriverAPIFirewall evaluates ordered include/exclude/accept/reject rules for
// driver API activity records. By default, APIs start as traced before rule
// evaluation.
type DriverAPIFirewall struct {
	Rules []FirewallRule `json:"rules" yaml:"cudaApiFirewallRules"`
}

// FirewallStats summarizes driver API record counts before and after firewall filtering.
type FirewallStats struct {
	TotalDriverAPIs   uint64 `json:"total_driver_apis"`
	KeptDriverAPIs    uint64 `json:"kept_driver_apis"`
	DroppedDriverAPIs uint64 `json:"dropped_driver_apis"`
	CallbackNanos     uint64 `json:"callback_nanos,omitempty"`
}

// CheckBlind returns [ErrBlindAPIFirewall] if the firewall dropped all driver
// API records while device work or driver API calls occurred.
func (s FirewallStats) CheckBlind(deviceWork uint64) error {
	if s.KeptDriverAPIs == 0 && (deviceWork > 0 || s.DroppedDriverAPIs > 0) {
		return ErrBlindAPIFirewall
	}
	return nil
}

// sessionFirewall returns the firewall a session with config applies to
// its driver API records: config.Firewall, or the default one unless
// config.UnfilteredDriverAPIs is set. A session that collects no driver API
// records has nothing to filter, so it gets none, and Close cannot report
// it blind for device work it was never asked to attribute.
func sessionFirewall(config ActivityConfig) (*DriverAPIFirewall, error) {
	fw := config.Firewall
	if fw == nil && !config.UnfilteredDriverAPIs {
		fw = DefaultDriverAPIFirewall()
	}
	if err := fw.Validate(); err != nil {
		return nil, err
	}
	if !slices.Contains(config.Kinds, cupti.ActivityKindDriver) {
		return nil, nil
	}
	return fw, nil
}

// DefaultDriverAPIFirewall returns the default driver API firewall that excludes
// high-frequency low-value [CategoryGetters] and [CategorySetters] calls while
// retaining launches, memory copies, allocations, graphs, and synchronizations.
func DefaultDriverAPIFirewall() *DriverAPIFirewall {
	return &DriverAPIFirewall{
		Rules: []FirewallRule{
			{
				Op:         FirewallExclude,
				Categories: []DriverAPICategory{CategoryGetters, CategorySetters},
			},
		},
	}
}

var canonicalCategories = map[string]DriverAPICategory{
	"getters":          CategoryGetters,
	"setters":          CategorySetters,
	"memory":           CategoryMemory,
	"launch":           CategoryLaunch,
	"graph":            CategoryGraph,
	"sync":             CategorySync,
	"context":          CategoryContext,
	"stream":           CategoryStream,
	"event":            CategoryEvent,
	"initialization":   CategoryInitialization,
	"actions":          CategoryActions,
	"query":            CategoryQuery,
	"synchronization":  CategorySynchronization,
	"memoryallocation": CategoryMemoryAllocation,
	"resource":         CategoryResource,
	"setup":            CategorySetup,
}

var canonicalModules = map[string]DriverAPIModule{
	"cuda":                         ModuleCuda,
	"nvml":                         ModuleNvml,
	"memory":                       ModuleMemory,
	"stream":                       ModuleStream,
	"graph":                        ModuleGraph,
	"launch":                       ModuleLaunch,
	"context":                      ModuleContext,
	"device":                       ModuleDevice,
	"event":                        ModuleEvent,
	"contextmanagement":            ModuleContextManagement,
	"devicemanagement":             ModuleDeviceManagement,
	"errorhandling":                ModuleErrorHandling,
	"eventmanagement":              ModuleEventManagement,
	"executioncontrol":             ModuleExecutionControl,
	"graphmanagement":              ModuleGraphManagement,
	"greencontexts":                ModuleGreenContexts,
	"initialization":               ModuleInitialization,
	"librarymanagement":            ModuleLibraryManagement,
	"memorymanagement":             ModuleMemoryManagement,
	"modulemanagement":             ModuleModuleManagement,
	"occupancy":                    ModuleOccupancy,
	"peercontextmemoryaccess":      ModulePeerContextMemoryAccess,
	"primarycontextmanagement":     ModulePrimaryContextManagement,
	"profilercontrol":              ModuleProfilerControl,
	"streammanagement":             ModuleStreamManagement,
	"streammemoryoperations":       ModuleStreamMemoryOperations,
	"streamorderedmemoryallocator": ModuleStreamOrderedMemoryAlloc,
	"tensormapobjectmanagement":    ModuleTensorMapObjectManagement,
	"unifiedaddressing":            ModuleUnifiedAddressing,
	"versionmanagement":            ModuleVersionManagement,
	"virtualmemorymanagement":      ModuleVirtualMemoryManagement,
}

func normalizeOp(op FirewallOp) (FirewallOp, bool) {
	switch strings.ToLower(strings.TrimSpace(string(op))) {
	case "include":
		return FirewallInclude, true
	case "exclude":
		return FirewallExclude, true
	case "accept":
		return FirewallAccept, true
	case "reject":
		return FirewallReject, true
	default:
		return "", false
	}
}

// Validate checks that every rule in f has a valid operation, known categories,
// known modules, and well-formed name globs.
func (f *DriverAPIFirewall) Validate() error {
	if f == nil {
		return nil
	}
	for i, rule := range f.Rules {
		if _, ok := normalizeOp(rule.Op); !ok {
			return fmt.Errorf("cuptiactivity: firewall rule %d: invalid op %q", i, rule.Op)
		}
		for _, cat := range rule.Categories {
			if _, ok := canonicalCategories[strings.ToLower(strings.TrimSpace(string(cat)))]; !ok {
				return fmt.Errorf("cuptiactivity: firewall rule %d: unknown category %q", i, cat)
			}
		}
		for _, mod := range rule.Modules {
			if _, ok := canonicalModules[strings.ToLower(strings.TrimSpace(string(mod)))]; !ok {
				return fmt.Errorf("cuptiactivity: firewall rule %d: unknown module %q", i, mod)
			}
		}
		for _, pat := range rule.Names {
			if strings.TrimSpace(pat) == "" {
				return fmt.Errorf("cuptiactivity: firewall rule %d: empty name pattern", i)
			}
			if hasGlobMeta(pat) {
				if _, err := path.Match(pat, "cuLaunchKernel"); err != nil {
					return fmt.Errorf("cuptiactivity: firewall rule %d: invalid glob %q: %w", i, pat, err)
				}
			}
		}
	}
	return nil
}

// CheckLaunchCoverage returns [ErrBlindAPIFirewall] if f is non-empty and drops
// all core kernel launch driver APIs.
func (f *DriverAPIFirewall) CheckLaunchCoverage() error {
	if f == nil || len(f.Rules) == 0 {
		return nil
	}
	if !f.Allow("cuLaunchKernel") && !f.Allow("cuLaunchKernelEx") && !f.Allow("cuGraphLaunch") {
		return ErrBlindAPIFirewall
	}
	return nil
}

// Allow reports whether the driver API with the given symbol name is retained
// by the firewall ruleset. A nil firewall retains all APIs.
func (f *DriverAPIFirewall) Allow(name string) bool {
	if f == nil || len(f.Rules) == 0 {
		return true
	}
	info := classifyDriverAPIInfo(name)
	traced := true
	for _, rule := range f.Rules {
		if !ruleMatches(rule, info) {
			continue
		}
		op, ok := normalizeOp(rule.Op)
		if !ok {
			continue
		}
		switch op {
		case FirewallInclude:
			traced = true
		case FirewallExclude:
			traced = false
		case FirewallAccept:
			return true
		case FirewallReject:
			return false
		}
	}
	return traced
}

type apiClassification struct {
	rawName    string
	baseName   string
	lowerRaw   string
	lowerBase  string
	primaryCat DriverAPICategory
	primaryMod DriverAPIModule
	categories map[DriverAPICategory]bool
	modules    map[DriverAPIModule]bool
}

func ruleMatches(rule FirewallRule, info apiClassification) bool {
	if len(rule.Categories) > 0 {
		matched := false
		for _, cat := range rule.Categories {
			if canon, ok := canonicalCategories[strings.ToLower(strings.TrimSpace(string(cat)))]; ok && info.categories[canon] {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	if len(rule.Modules) > 0 {
		matched := false
		for _, mod := range rule.Modules {
			if canon, ok := canonicalModules[strings.ToLower(strings.TrimSpace(string(mod)))]; ok && info.modules[canon] {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	if len(rule.Names) > 0 {
		matched := false
		for _, pat := range rule.Names {
			if namePatternMatches(pat, info) {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}

func hasGlobMeta(s string) bool {
	return strings.ContainsAny(s, "*?[")
}

func namePatternMatches(pat string, info apiClassification) bool {
	p := strings.ToLower(strings.TrimSpace(pat))
	if p == "" {
		return false
	}
	if hasGlobMeta(p) {
		if ok, _ := path.Match(p, info.lowerRaw); ok {
			return true
		}
		if ok, _ := path.Match(p, info.lowerBase); ok {
			return true
		}
		return false
	}
	if p == info.lowerRaw || p == info.lowerBase {
		return true
	}
	if _, exactKnown := exactDriverAPITable[info.baseName]; exactKnown {
		for k := range exactDriverAPITable {
			if strings.ToLower(k) == p {
				return false
			}
		}
	}
	return strings.Contains(info.lowerRaw, p)
}

// ClassifyDriverAPI returns the primary category and module for a CUDA or NVML
// driver API function name. Version and per-thread stream suffixes such as
// _v2, _v3, _ptsz, and _ptds are normalized before classification.
func ClassifyDriverAPI(name string) (DriverAPICategory, DriverAPIModule) {
	info := classifyDriverAPIInfo(name)
	return info.primaryCat, info.primaryMod
}

func stripAPISuffix(name string) string {
	s := strings.TrimSpace(name)
	for {
		trimmed := false
		for _, suf := range []string{"_ptsz", "_ptds", "_v2", "_v3", "_v4"} {
			if strings.HasSuffix(s, suf) {
				s = strings.TrimSuffix(s, suf)
				trimmed = true
			}
		}
		if !trimmed {
			return s
		}
	}
}

type exactAPIEntry struct {
	cat       DriverAPICategory
	subMod    DriverAPIModule
	extraCats []DriverAPICategory
	extraMods []DriverAPIModule
}

var exactDriverAPITable = map[string]exactAPIEntry{
	// High-frequency Getters / Query
	"cuCtxGetCurrent":                             {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetDevice":                              {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetFlags":                               {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetLimit":                               {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetCacheConfig":                         {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetSharedMemConfig":                     {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetStreamPriorityRange":                 {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetApiVersion":                          {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxGetId":                                  {cat: CategoryGetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuDeviceGet":                                 {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetAttribute":                        {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetCount":                            {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetName":                             {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetUuid":                             {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceTotalMem":                            {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetProperties":                       {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetPCIBusId":                         {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetByPCIBusId":                       {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetDefaultMemPool":                   {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDeviceGetMemPool":                          {cat: CategoryGetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuDriverGetVersion":                          {cat: CategoryGetters, subMod: ModuleVersionManagement, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuGetErrorString":                            {cat: CategoryGetters, subMod: ModuleErrorHandling, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuGetErrorName":                              {cat: CategoryGetters, subMod: ModuleErrorHandling, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuStreamIsCapturing":                         {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamGetCaptureInfo":                      {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamGetFlags":                            {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamGetPriority":                         {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamGetCtx":                              {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamGetId":                               {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamGetAttribute":                        {cat: CategoryGetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuFuncGetAttribute":                          {cat: CategoryGetters, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuPointerGetAttribute":                       {cat: CategoryGetters, subMod: ModuleUnifiedAddressing, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuPointerGetAttributes":                      {cat: CategoryGetters, subMod: ModuleUnifiedAddressing, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuMemGetAddressRange":                        {cat: CategoryGetters, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemGetInfo":                                {cat: CategoryGetters, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuGraphGetNodes":                             {cat: CategoryGetters, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryGraph}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphGetEdges":                             {cat: CategoryGetters, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryGraph}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphGetRootNodes":                         {cat: CategoryGetters, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryGraph}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuOccupancyMaxActiveBlocksPerMultiprocessor": {cat: CategoryGetters, subMod: ModuleOccupancy, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuOccupancyMaxPotentialBlockSize":            {cat: CategoryGetters, subMod: ModuleOccupancy, extraCats: []DriverAPICategory{CategoryQuery}},
	"cuDevicePrimaryCtxGetState":                  {cat: CategoryGetters, subMod: ModulePrimaryContextManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},

	// Setters / Setup
	"cuCtxSetCurrent":            {cat: CategorySetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxSetLimit":              {cat: CategorySetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxSetCacheConfig":        {cat: CategorySetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxSetSharedMemConfig":    {cat: CategorySetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxSetFlags":              {cat: CategorySetters, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuFuncSetAttribute":         {cat: CategorySetters, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategorySetup}},
	"cuFuncSetCacheConfig":       {cat: CategorySetters, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategorySetup}},
	"cuFuncSetSharedMemConfig":   {cat: CategorySetters, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategorySetup}},
	"cuKernelSetAttribute":       {cat: CategorySetters, subMod: ModuleLibraryManagement, extraCats: []DriverAPICategory{CategorySetup}},
	"cuKernelSetCacheConfig":     {cat: CategorySetters, subMod: ModuleLibraryManagement, extraCats: []DriverAPICategory{CategorySetup}},
	"cuStreamSetAttribute":       {cat: CategorySetters, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuDeviceSetMemPool":         {cat: CategorySetters, subMod: ModuleDeviceManagement, extraCats: []DriverAPICategory{CategorySetup}, extraMods: []DriverAPIModule{ModuleDevice}},
	"cuMemPoolSetAttribute":      {cat: CategorySetters, subMod: ModuleStreamOrderedMemoryAlloc, extraCats: []DriverAPICategory{CategorySetup}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuPointerSetAttribute":      {cat: CategorySetters, subMod: ModuleUnifiedAddressing, extraCats: []DriverAPICategory{CategorySetup}},
	"cuDevicePrimaryCtxSetFlags": {cat: CategorySetters, subMod: ModulePrimaryContextManagement, extraCats: []DriverAPICategory{CategorySetup, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},

	// Launch / Actions
	"cuLaunchKernel":                       {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunchKernelEx":                     {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunchCooperativeKernel":            {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunchCooperativeKernelMultiDevice": {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunchHostFunc":                     {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunch":                             {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunchGrid":                         {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuLaunchGridAsync":                    {cat: CategoryLaunch, subMod: ModuleExecutionControl, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleLaunch}},
	"cuGraphLaunch":                        {cat: CategoryLaunch, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryGraph, CategoryActions}, extraMods: []DriverAPIModule{ModuleGraph, ModuleLaunch}},

	// Memory (copies, memsets, allocations)
	"cuMemcpy":            {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyHtoD":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyDtoH":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyDtoD":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyDtoA":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyAtoD":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyHtoA":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyAtoH":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyAtoA":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpy2D":          {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpy2DUnaligned": {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpy3D":          {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyPeer":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyAsync":       {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyHtoDAsync":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyDtoHAsync":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyDtoDAsync":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpy2DAsync":     {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpy3DAsync":     {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyPeerAsync":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemcpyBatchAsync":  {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD8":          {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD16":         {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD32":         {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD2D8":        {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD2D16":       {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD2D32":       {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD8Async":     {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD16Async":    {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD32Async":    {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD2D8Async":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD2D16Async":  {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemsetD2D32Async":  {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemPrefetchAsync":  {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemAdvise":         {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategorySetup}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemAlloc":          {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemAllocPitch":     {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemAllocHost":      {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemAllocManaged":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemAllocAsync":     {cat: CategoryMemory, subMod: ModuleStreamOrderedMemoryAlloc, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemFree":           {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemFreeHost":       {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemFreeAsync":      {cat: CategoryMemory, subMod: ModuleStreamOrderedMemoryAlloc, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemHostAlloc":      {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemHostRegister":   {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},
	"cuMemHostUnregister": {cat: CategoryMemory, subMod: ModuleMemoryManagement, extraCats: []DriverAPICategory{CategoryMemoryAllocation}, extraMods: []DriverAPIModule{ModuleMemory}},

	// Sync / Synchronization
	"cuCtxSynchronize":    {cat: CategorySync, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategorySynchronization, CategoryContext}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuStreamSynchronize": {cat: CategorySync, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategorySynchronization, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamWaitEvent":   {cat: CategorySync, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategorySynchronization, CategoryStream, CategoryEvent}, extraMods: []DriverAPIModule{ModuleStream, ModuleEvent}},
	"cuEventSynchronize":  {cat: CategorySync, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategorySynchronization, CategoryEvent}, extraMods: []DriverAPIModule{ModuleEvent}},
	"cuStreamQuery":       {cat: CategorySync, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryStream}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuEventQuery":        {cat: CategorySync, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategoryQuery, CategoryEvent}, extraMods: []DriverAPIModule{ModuleEvent}},

	// Graph
	"cuGraphCreate":               {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphDestroy":              {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphInstantiate":          {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphInstantiateWithFlags": {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphExecDestroy":          {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphExecUpdate":           {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategorySetup}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphAddKernelNode":        {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphAddMemcpyNode":        {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphAddMemsetNode":        {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},
	"cuGraphAddEmptyNode":         {cat: CategoryGraph, subMod: ModuleGraphManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleGraph}},

	// Context
	"cuCtxCreate":               {cat: CategoryContext, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxDestroy":              {cat: CategoryContext, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxPushCurrent":          {cat: CategoryContext, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuCtxPopCurrent":           {cat: CategoryContext, subMod: ModuleContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuDevicePrimaryCtxRetain":  {cat: CategoryContext, subMod: ModulePrimaryContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuDevicePrimaryCtxRelease": {cat: CategoryContext, subMod: ModulePrimaryContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},
	"cuDevicePrimaryCtxReset":   {cat: CategoryContext, subMod: ModulePrimaryContextManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleContext}},

	// Stream
	"cuStreamCreate":             {cat: CategoryStream, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamCreateWithPriority": {cat: CategoryStream, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamDestroy":            {cat: CategoryStream, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleStream}},
	"cuStreamBeginCapture":       {cat: CategoryStream, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryResource, CategoryGraph}, extraMods: []DriverAPIModule{ModuleStream, ModuleGraph}},
	"cuStreamEndCapture":         {cat: CategoryStream, subMod: ModuleStreamManagement, extraCats: []DriverAPICategory{CategoryResource, CategoryGraph}, extraMods: []DriverAPIModule{ModuleStream, ModuleGraph}},

	// Event
	"cuEventCreate":          {cat: CategoryEvent, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleEvent}},
	"cuEventDestroy":         {cat: CategoryEvent, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategoryResource}, extraMods: []DriverAPIModule{ModuleEvent}},
	"cuEventRecord":          {cat: CategoryEvent, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleEvent}},
	"cuEventRecordWithFlags": {cat: CategoryEvent, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategoryActions}, extraMods: []DriverAPIModule{ModuleEvent}},
	"cuEventElapsedTime":     {cat: CategoryEvent, subMod: ModuleEventManagement, extraCats: []DriverAPICategory{CategoryQuery}, extraMods: []DriverAPIModule{ModuleEvent}},

	// Initialization
	"cuInit": {cat: CategoryInitialization, subMod: ModuleInitialization},
}

func classifyDriverAPIInfo(name string) apiClassification {
	raw := strings.TrimSpace(name)
	base := stripAPISuffix(raw)
	info := apiClassification{
		rawName:    raw,
		baseName:   base,
		lowerRaw:   strings.ToLower(raw),
		lowerBase:  strings.ToLower(base),
		categories: make(map[DriverAPICategory]bool, 4),
		modules:    make(map[DriverAPIModule]bool, 4),
	}

	if strings.HasPrefix(info.lowerBase, "nvml") {
		info.primaryMod = ModuleNvml
		info.modules[ModuleNvml] = true
		if strings.Contains(info.lowerBase, "get") {
			info.primaryCat = CategoryGetters
			info.categories[CategoryGetters] = true
			info.categories[CategoryQuery] = true
		} else if strings.Contains(info.lowerBase, "set") {
			info.primaryCat = CategorySetters
			info.categories[CategorySetters] = true
			info.categories[CategorySetup] = true
		} else {
			info.primaryCat = CategoryContext
			info.categories[CategoryContext] = true
		}
		return info
	}

	info.primaryMod = ModuleCuda
	info.modules[ModuleCuda] = true

	if entry, ok := exactDriverAPITable[base]; ok {
		info.primaryCat = entry.cat
		info.categories[entry.cat] = true
		if entry.subMod != "" {
			info.modules[entry.subMod] = true
		}
		for _, c := range entry.extraCats {
			info.categories[c] = true
		}
		for _, m := range entry.extraMods {
			info.modules[m] = true
		}
		return info
	}

	// Fallback heuristic classification for unlisted CUDA Driver APIs.
	switch {
	case strings.HasPrefix(base, "cuLaunch"):
		info.primaryCat = CategoryLaunch
		info.categories[CategoryLaunch] = true
		info.categories[CategoryActions] = true
		info.modules[ModuleExecutionControl] = true
		info.modules[ModuleLaunch] = true
	case strings.Contains(base, "Get") || strings.Contains(base, "IsCapturing") || strings.HasPrefix(base, "cuOccupancy"):
		info.primaryCat = CategoryGetters
		info.categories[CategoryGetters] = true
		info.categories[CategoryQuery] = true
	case strings.Contains(base, "Set") && !strings.HasPrefix(base, "cuMemset"):
		info.primaryCat = CategorySetters
		info.categories[CategorySetters] = true
		info.categories[CategorySetup] = true
	case strings.HasPrefix(base, "cuMemcpy") || strings.HasPrefix(base, "cuMemset"):
		info.primaryCat = CategoryMemory
		info.categories[CategoryMemory] = true
		info.categories[CategoryActions] = true
		info.modules[ModuleMemoryManagement] = true
		info.modules[ModuleMemory] = true
	case strings.HasPrefix(base, "cuMem") || strings.HasPrefix(base, "cuArray") || strings.HasPrefix(base, "cuMipmappedArray"):
		info.primaryCat = CategoryMemory
		info.categories[CategoryMemory] = true
		info.categories[CategoryMemoryAllocation] = true
		info.modules[ModuleMemoryManagement] = true
		info.modules[ModuleMemory] = true
	case strings.Contains(base, "Synchronize") || strings.Contains(base, "WaitEvent") || strings.Contains(base, "WaitValue"):
		info.primaryCat = CategorySync
		info.categories[CategorySync] = true
		info.categories[CategorySynchronization] = true
	case strings.HasPrefix(base, "cuGraph"):
		info.primaryCat = CategoryGraph
		info.categories[CategoryGraph] = true
		info.categories[CategoryResource] = true
		info.modules[ModuleGraphManagement] = true
		info.modules[ModuleGraph] = true
	case strings.HasPrefix(base, "cuStream"):
		info.primaryCat = CategoryStream
		info.categories[CategoryStream] = true
		info.categories[CategoryResource] = true
		info.modules[ModuleStreamManagement] = true
		info.modules[ModuleStream] = true
	case strings.HasPrefix(base, "cuEvent"):
		info.primaryCat = CategoryEvent
		info.categories[CategoryEvent] = true
		info.categories[CategoryResource] = true
		info.modules[ModuleEventManagement] = true
		info.modules[ModuleEvent] = true
	case strings.HasPrefix(base, "cuCtx") || strings.HasPrefix(base, "cuDevicePrimaryCtx") || strings.HasPrefix(base, "cuGreenCtx"):
		info.primaryCat = CategoryContext
		info.categories[CategoryContext] = true
		info.categories[CategoryResource] = true
		info.modules[ModuleContextManagement] = true
		info.modules[ModuleContext] = true
	default:
		info.primaryCat = CategoryContext
		info.categories[CategoryContext] = true
		info.categories[CategoryResource] = true
	}
	return info
}

func isDeviceExecutionKind(kind cupti.ActivityKind) bool {
	switch kind {
	case cupti.ActivityKindConcurrentKernel, cupti.ActivityKindKernel, cupti.ActivityKindMemcpy, cupti.ActivityKindMemset:
		return true
	default:
		return false
	}
}

// ApplyDriverAPIFirewall filters a slice of activity records using fw, resolving
// empty driver API record names via resolveName when provided. Non-driver
// activity records are preserved unchanged. If fw drops all driver APIs while
// device launches/copies or driver APIs were present, [ErrBlindAPIFirewall] is returned.
func ApplyDriverAPIFirewall(records []ActivityRecord, fw *DriverAPIFirewall, resolveName func(uint32) (string, error)) ([]ActivityRecord, FirewallStats, error) {
	if err := fw.Validate(); err != nil {
		return nil, FirewallStats{}, err
	}
	var stats FirewallStats
	var deviceWork uint64
	out := make([]ActivityRecord, 0, len(records))
	for _, r := range records {
		switch r.Kind {
		case cupti.ActivityKindDriver:
			stats.TotalDriverAPIs++
			name := r.Name
			if name == "" && resolveName != nil {
				if resolved, err := resolveName(r.CallbackID); err == nil {
					name = resolved
					r.Name = resolved
				}
			}
			if name != "" && fw != nil && !fw.Allow(name) {
				stats.DroppedDriverAPIs++
				continue
			}
			stats.KeptDriverAPIs++
			out = append(out, r)
		default:
			if isDeviceExecutionKind(r.Kind) {
				deviceWork++
			}
			out = append(out, r)
		}
	}
	if fw != nil && len(fw.Rules) > 0 {
		if err := stats.CheckBlind(deviceWork); err != nil {
			return out, stats, err
		}
	}
	return out, stats, nil
}
