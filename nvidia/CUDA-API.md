# NVIDIA API availability

Generated from per-package api.gen.txt. Header availability is not runtime or device qualification. Generated Go helpers (`c=go:`) have no NVIDIA introduction date.

## CUDA 12.2

### cufft

Component version: `11.0.8.103`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `b146efb8bb500ee82519a7783b55c68c36f2c350a61cbba7d7b642ddc0d68bcb`.

Baseline: 201 API records. Coverage: complete.


### cufile

Component version: `1.7.2.10`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `60f9e442b09998d1937827b4f56982bfc22fa1c15ede9bc1261e9cc947a94087`.

Baseline: 593 API records. Coverage: complete.


### cupti

Component version: `12.2.142`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `b269a3616634c6bbab8b0c3929aae05d9f7d7dc5f0f1a07f35d8847196965b6e`.

Baseline: 9068 API records. Coverage: incomplete (existing floor/history binding inputs; release chronology and SDK availability completeness are not qualified).

Note: The recorded floor/history inputs support the binding plan. Full CUDA-release chronology is unqualified; unknown introduction dates are not inferred from these samples.


### curand

Component version: `10.3.3.141`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `105ce31a3e83e8e548e35efe8e3b9f18b4fdb30048d0305015c2cf62257a090c`.

Baseline: 239 API records. Coverage: complete.


### cusparse

Component version: `12.1.2.141`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `042d635487006837e08ebe0c307ee1ccfa026209d0ce2c64183581626c79ff3b`.

Baseline: 706 API records. Coverage: complete.


### driver

CUDA 12.2 (driver r535).

Component version: `12.2.140`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `baebd331249bca0edf36776ead90e6b2024ffee01ea26cd9dd07344bebeaff08`.

Baseline: 4347 API records. Coverage: complete.

- Deprecated (since CUDA 11.3): `pkg driver, func LaunchCooperativeKernelMultiDevice(*LaunchParams, uint32, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLaunchCooperativeKernelMultiDevice`); check `HasLaunchCooperativeKernelMultiDevice`.
- Deprecated (since CUDA 5.0): `pkg driver, method (Device) ComputeCapability() (int, int, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceComputeCapability`); check `HasDeviceComputeCapability`.
- Deprecated (since CUDA 5.0): `pkg driver, method (Device) Properties() (Devprop, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetProperties`); check `HasDeviceGetProperties`.

### nvjitlink

Component version: `12.2.140`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `1d6339ea90dc0d68e8e3d819c92ca1b3b1a0fab4837587d546a3289c152e5337`.

Baseline: 187 API records. Coverage: incomplete (existing floor/history binding inputs; release chronology and SDK availability completeness are not qualified).

Note: The recorded floor/history inputs support the binding plan. Full CUDA-release chronology is unqualified; unknown introduction dates are not inferred from these samples.


### nvml

CUDA 12.2 (driver r535).

Component version: `12.2.140`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `9542ff071138d5efd541071ed4211d515b90fc988afdf7ba5b8ff1e863630429`.

Baseline: 5405 API records. Coverage: complete.


### nvrtc

Component version: `12.2.140`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `d13903b5785f9c2157bec4c0d48f2217bfd9079dae5e9873901e4723a83a31d4`.

Baseline: 596 API records. Coverage: complete.

- Deprecated (since CUDA 12.0): `pkg nvrtc, method (Program) NVVM() ([]uint8, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetNVVM`); check `HasGetNVVM`; use `Program.LTOIR`.
- Deprecated (since CUDA 12.0): `pkg nvrtc, method (Program) NVVMSize() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetNVVMSize`); check `HasGetNVVMSize`; use `Program.LTOIRSize`.

### nvvm

Component version: `12.2.140`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `3feaab191e1ae3fded02c02b0f24453069ada96b2e3a750251293b36079dc2f1`.

Baseline: 113 API records. Coverage: complete.


### sanitizer

Component version: `12.2.140`. Source profile: `profiles/linux-x86_64/cuda-12.2.2/redistrib.json`; archive SHA256 `1d02913ab7a1389a13b4f66479be73fe6391df29a53123cf86efba5f88e991d2`.

Baseline: 3893 API records. Coverage: incomplete (existing floor/history binding inputs; release chronology and SDK availability completeness are not qualified).

Note: The recorded floor/history inputs support the binding plan. Full CUDA-release chronology is unqualified; unknown introduction dates are not inferred from these samples.


## CUDA 12.3

### cufft

Component version: `11.0.12.1`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `db057e20e123124fa43e71c97276a8bb02bb14dcdd467e901f542217ca603a48`.

No recorded API changes.

### cufile

Component version: `1.8.1.2`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `3f71f3497a7a87dffc3e8c7dc06e128bb4d876eebd8719be94f366c62975035e`.

- Added: `pkg cufile, const ParallelIoSupported` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_PARALLEL_IO_SUPPORTED`).
- Added: `pkg cufile, func GetVersion() (int32, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetVersion`); check `HasGetVersion`.

### cupti

Component version: `12.3.101`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `082c178c1b94671d2feac5f1cc241ea0e8b46860b1fd1aed530eca2d919e4360`.

No recorded API changes.

### curand

Component version: `10.3.4.107`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `ae34384e17563b2bb156f0491ef30a280298509a243e4c32e6edf507606bdb4d`.

No recorded API changes.

### cusparse

Component version: `12.2.0.103`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `2705bea3c1ae1f0eeb5850a32b9af58bd9d3ecacca6cd2a557236e11a1c46efa`.

No recorded API changes.

### driver

CUDA 12.3 (driver r545).

Component version: `12.3.101`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `e37d478d1e7a10490d55fb87a5ef379a18c648f3010e1d3687c4298ddc3e9e19`.

- Added: `pkg driver, const DevAttrHandleTypeFabricSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED`).
- Added: `pkg driver, const DevAttrMpsEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_MPS_ENABLED`).
- Added: `pkg driver, const ErrLossyQuery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_LOSSY_QUERY`).
- Added: `pkg driver, const GraphCondTypeIf` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_COND_TYPE_IF`).
- Added: `pkg driver, const GraphCondTypeWhile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_COND_TYPE_WHILE`).
- Added: `pkg driver, const GraphDebugDotFlagsConditionalNodeParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_DEBUG_DOT_FLAGS_CONDITIONAL_NODE_PARAMS`).
- Added: `pkg driver, const GraphDependencyTypeDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_DEPENDENCY_TYPE_DEFAULT`).
- Added: `pkg driver, const GraphDependencyTypeProgrammatic` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`).
- Added: `pkg driver, const GraphNodeTypeConditional` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_NODE_TYPE_CONDITIONAL`).
- Added: `pkg driver, const JITMinCtaPerSm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_JIT_MIN_CTA_PER_SM`).
- Added: `pkg driver, const LaunchAttributeLaunchCompletionEvent` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT`).
- Added: `pkg driver, const MemHandleTypeFabric` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_HANDLE_TYPE_FABRIC`).
- Added: `pkg driver, method (Function) Name() (string, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuFuncGetName`); check `HasFuncGetName`.
- New variant: `pkg driver, method (Graph) AddDependenciesV2(*GraphNode, *GraphNode, *GraphEdgeData, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphAddDependencies_v2`); check `HasGraphAddDependenciesV2`.
- New variant: `pkg driver, method (Graph) AddNodeV2(*GraphNode, *GraphEdgeData, uint, *GraphNodeParams) (GraphNode, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphAddNode_v2`); check `HasGraphAddNodeV2`.
- Added: `pkg driver, method (Graph) ConditionalHandleCreate(Context, uint32, uint32) (uint64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphConditionalHandleCreate`); check `HasGraphConditionalHandleCreate`.
- New variant: `pkg driver, method (Graph) EdgesV2(*GraphNode, *GraphNode, *GraphEdgeData, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphGetEdges_v2`); check `HasGraphGetEdgesV2`.
- New variant: `pkg driver, method (Graph) RemoveDependenciesV2(*GraphNode, *GraphNode, *GraphEdgeData, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphRemoveDependencies_v2`); check `HasGraphRemoveDependenciesV2`.
- New variant: `pkg driver, method (GraphNode) DependenciesV2(*GraphNode, *GraphEdgeData, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetDependencies_v2`); check `HasGraphNodeGetDependenciesV2`.
- New variant: `pkg driver, method (GraphNode) DependentNodesV2(*GraphNode, *GraphEdgeData, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetDependentNodes_v2`); check `HasGraphNodeGetDependentNodesV2`.
- Added: `pkg driver, method (Kernel) Name() (string, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuKernelGetName`); check `HasKernelGetName`.
- Added: `pkg driver, method (Stream) BeginCaptureToGraph(Graph, *GraphNode, *GraphEdgeData, uint, StreamCaptureMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamBeginCaptureToGraph`); check `HasStreamBeginCaptureToGraph`.
- New variant: `pkg driver, method (Stream) CaptureInfoV3(*StreamCaptureStatus, *uint64, *Graph, **GraphNode, **GraphEdgeData, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamGetCaptureInfo_v3`); check `HasStreamGetCaptureInfoV3`.
- New variant: `pkg driver, method (Stream) UpdateCaptureDependenciesV2(*GraphNode, *GraphEdgeData, uint, StreamupdatecapturedependenciesFlags) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamUpdateCaptureDependencies_v2`); check `HasStreamUpdateCaptureDependenciesV2`.
- Added: `pkg driver, type ConditionalNodeParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CONDITIONAL_NODE_PARAMS`).
- Added: `pkg driver, type ConditionalNodeParams struct, Ctx Context` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CONDITIONAL_NODE_PARAMS.ctx`).
- Added: `pkg driver, type ConditionalNodeParams struct, Handle uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CONDITIONAL_NODE_PARAMS.handle`).
- Added: `pkg driver, type ConditionalNodeParams struct, PhGraphOut uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CONDITIONAL_NODE_PARAMS.phGraph_out`).
- Added: `pkg driver, type ConditionalNodeParams struct, Size uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CONDITIONAL_NODE_PARAMS.size`).
- Added: `pkg driver, type ConditionalNodeParams struct, Type GraphConditionalNodeType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CONDITIONAL_NODE_PARAMS.type`).
- Added: `pkg driver, type GraphConditionalNodeType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphConditionalNodeType`).
- Added: `pkg driver, type GraphDependencyType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphDependencyType`).
- Added: `pkg driver, type GraphEdgeData struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphEdgeData`).
- Added: `pkg driver, type GraphEdgeData struct, FromPort uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphEdgeData.from_port`).
- Added: `pkg driver, type GraphEdgeData struct, Reserved [5]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphEdgeData.reserved`).
- Added: `pkg driver, type GraphEdgeData struct, ToPort uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphEdgeData.to_port`).
- Added: `pkg driver, type GraphEdgeData struct, Type uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphEdgeData.type`).
- Added: `pkg driver, type MemFabricHandle struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemFabricHandle_v1`).
- Added: `pkg driver, type MemFabricHandle struct, Data [64]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemFabricHandle_v1.data`).

### nvjitlink

Component version: `12.3.101`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `c66ebf27cf9bcfc584918c98eb7683ea2f5ab68c9c95c361ccb9e27d0520df13`.

No recorded API changes.

### nvml

CUDA 12.3 (driver r545).

Component version: `12.3.101`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `34ab12792d46a839012236608ec446a13f6e7775556f9122a7c33bc742b3b29d`.

- Added: `pkg nvml, const EncoderQueryAV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_ENCODER_QUERY_AV1`).
- Added: `pkg nvml, const ErrGpuNotFound` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_ERROR_GPU_NOT_FOUND`).
- Added: `pkg nvml, const GpuIntstanceProfileCapsP2P` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INTSTANCE_PROFILE_CAPS_P2P`).
- Added: `pkg nvml, const PowerScopeMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SCOPE_MEMORY`).
- Added: `pkg nvml, method (Device) C2cModeInfoV(*C2cModeInfoV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetC2cModeInfoV`); check `HasDeviceGetC2cModeInfoV`.
- Added: `pkg nvml, method (Device) LastBBXFlushTime(*uint64, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetLastBBXFlushTime`); check `HasDeviceGetLastBBXFlushTime`.
- Added: `pkg nvml, type C2cModeInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlC2cModeInfo_v1_t`).
- Added: `pkg nvml, type C2cModeInfoV1 struct, IsC2cEnabled uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlC2cModeInfo_v1_t.isC2cEnabled`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, Capabilities uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.capabilities`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, Id uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.id`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, InstanceCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.instanceCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, MultiprocessorCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.multiprocessorCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, Name [96]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.name`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, SharedCopyEngineCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.sharedCopyEngineCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, SharedDecoderCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.sharedDecoderCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, SharedEncoderCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.sharedEncoderCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, SharedJpegCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.sharedJpegCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, SharedOfaCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.sharedOfaCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, SliceCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.sliceCount`).
- Added: `pkg nvml, type ComputeInstanceProfileInfoV3 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlComputeInstanceProfileInfo_v3_t.version`).
- Added: `pkg nvml, type GpuFabricInfo struct, CliqueId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_t.cliqueId`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, Capabilities uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.capabilities`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, CopyEngineCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.copyEngineCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, DecoderCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.decoderCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, EncoderCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.encoderCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, Id uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.id`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, InstanceCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.instanceCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, JpegCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.jpegCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, MemorySizeMB uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.memorySizeMB`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, MultiprocessorCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.multiprocessorCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, Name [96]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.name`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, OfaCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.ofaCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, SliceCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.sliceCount`).
- Added: `pkg nvml, type GpuInstanceProfileInfoV3 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceProfileInfo_v3_t.version`).

### nvrtc

Component version: `12.3.107`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `bc9d2f9d8f8847f76cc936f61d66f55ea4a898294e1799e2a63480b553b60e0b`.

- Added: `pkg nvrtc, option --jump-table-density` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--jump-table-density`).
- Added: `pkg nvrtc, option -jtd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-jtd`).

### nvvm

Component version: `12.3.107`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `65dba017ed1dbbe819a6ccc1841a4add4dfbc652603aa89be773888e82a5629e`.

No recorded API changes.

### sanitizer

Component version: `12.3.101`. Source profile: `profiles/linux-x86_64/cuda-12.3.2/redistrib.json`; archive SHA256 `e65b92b71467efc156bbc3d1ebaf5b14dfbc4e9f269ab2995a37bbf84530666c`.

No recorded API changes.

## CUDA 12.4

### cufft

Component version: `11.2.1.3`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `0963b4b57fb7fe9217e97b494159ff4719f1abdc407b2dc215d71bae0576bb02`.

- Added: `pkg cufft, const NvfftPlanPropertyInt64PatientJit` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT`).
- Added: `pkg cufft, method (Handle) PlanPropertyInt64(Property) (int64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cufftGetPlanPropertyInt64`); check `HasGetPlanPropertyInt64`.
- Added: `pkg cufft, method (Handle) ResetPlanProperty(Property) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cufftResetPlanProperty`); check `HasResetPlanProperty`.
- Added: `pkg cufft, method (Handle) SetPlanPropertyInt64(Property, int64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cufftSetPlanPropertyInt64`); check `HasSetPlanPropertyInt64`.
- Added: `pkg cufft, type Property int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cufftProperty`).

### cufile

Component version: `1.9.1.3`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `5bf067c142e0e78d6b5eb9904f0703a1f5f814a27c44cff596f54630582bb2a9`.

No recorded API changes.

### cupti

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `232f4677a30335f4bafcd4a42b61d4cb65060680067e0dce32966d663f4224ac`.

No recorded API changes.

### curand

Component version: `10.3.5.147`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `f3752abef1ffae7bc9180bd9885905e971cc9c28d7f4d5860731a012e07638a3`.

No recorded API changes.

### cusparse

Component version: `12.3.1.170`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `21b7e5c3afd8c3e761471c644b8bbf36cd528dd0f9d274becbeb09b79dd9bec5`.

- Added: `pkg cusparse, const SpsmUpdateDiagonal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPSM_UPDATE_DIAGONAL`).
- Added: `pkg cusparse, const SpsmUpdateGeneral` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPSM_UPDATE_GENERAL`).
- Added: `pkg cusparse, method (Handle) SpMVPreprocess(Operation, Scalar, ConstSpMatDescr, ConstDnVecDescr, Scalar, DnVecDescr, DataType, SpMVAlg, driver.DevicePtr) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMV_preprocess`); check `HasSpMVPreprocess`.
- Added: `pkg cusparse, method (Handle) SpSMUpdateMatrix(SpSMDescr, driver.DevicePtr, SpSMUpdate) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpSM_updateMatrix`); check `HasSpSMUpdateMatrix`.
- Added: `pkg cusparse, type SpSMUpdate int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpSMUpdate_t`).

### driver

CUDA 12.4 (driver r550).

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `0483bff9a36e7a44465db3cd42874f6f70f019297dcf803fbefcbf58d7448c8f`.

- Added: `pkg driver, const AsyncNotificationTypeOverBudget` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ASYNC_NOTIFICATION_TYPE_OVER_BUDGET`).
- Added: `pkg driver, const DevResourceTypeInvalid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_RESOURCE_TYPE_INVALID`).
- Added: `pkg driver, const DevResourceTypeSm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_RESOURCE_TYPE_SM`).
- Added: `pkg driver, const ErrFunctionNotLoaded` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_FUNCTION_NOT_LOADED`).
- Added: `pkg driver, const ErrInvalidResourceConfiguration` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION`).
- Added: `pkg driver, const ErrInvalidResourceType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_INVALID_RESOURCE_TYPE`).
- Added: `pkg driver, const FunctionLoadingStateLoaded` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_FUNCTION_LOADING_STATE_LOADED`).
- Added: `pkg driver, const FunctionLoadingStateUnloaded` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_FUNCTION_LOADING_STATE_UNLOADED`).
- Added: `pkg driver, const GreenCtxDefaultStream` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GREEN_CTX_DEFAULT_STREAM`).
- Added: `pkg driver, const JITMaxThreadsPerBlock` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_JIT_MAX_THREADS_PER_BLOCK`).
- Added: `pkg driver, const JITOverrideDirectiveValues` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_JIT_OVERRIDE_DIRECTIVE_VALUES`).
- Added: `pkg driver, const LaunchAttributeDeviceUpdatableKernelNode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE`).
- Added: `pkg driver, func CtxFromGreenCtx(GreenCtx) (Context, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxFromGreenCtx`); check `HasCtxFromGreenCtx`.
- Added: `pkg driver, func DevResourceGenerateDesc(*DevResource, uint32) (DevResourceDesc, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDevResourceGenerateDesc`); check `HasDevResourceGenerateDesc`.
- Added: `pkg driver, func DevSmResourceSplitByCount(*DevResource, *uint32, *DevResource, *DevResource, DevsmresourcesplitbycountFlags, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDevSmResourceSplitByCount`); check `HasDevSmResourceSplitByCount`.
- Added: `pkg driver, func NewGreenCtx(DevResourceDesc, Device, GreenctxcreateFlags) (GreenCtx, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxCreate`); check `HasGreenCtxCreate`.
- Added: `pkg driver, method (*GreenCtx) Close() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxDestroy`); check `HasGreenCtxDestroy`.
- Added: `pkg driver, method (Context) DevResource(DevResourceType) (DevResource, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxGetDevResource`); check `HasCtxGetDevResource`.
- Added: `pkg driver, method (Device) DevResource(DevResourceType) (DevResource, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetDevResource`); check `HasDeviceGetDevResource`.
- Added: `pkg driver, method (Device) RegisterAsyncNotification(uintptr, uintptr) (AsyncCallbackHandle, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceRegisterAsyncNotification`); check `HasDeviceRegisterAsyncNotification`.
- Added: `pkg driver, method (Device) UnregisterAsyncNotification(AsyncCallbackHandle) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceUnregisterAsyncNotification`); check `HasDeviceUnregisterAsyncNotification`.
- Added: `pkg driver, method (Function) IsLoaded() (FunctionLoadingState, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuFuncIsLoaded`); check `HasFuncIsLoaded`.
- Added: `pkg driver, method (Function) Load() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuFuncLoad`); check `HasFuncLoad`.
- Added: `pkg driver, method (Function) ParamInfo(uint) (uint, uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuFuncGetParamInfo`); check `HasFuncGetParamInfo`.
- Added: `pkg driver, method (GreenCtx) DevResource(DevResourceType) (DevResource, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxGetDevResource`); check `HasGreenCtxGetDevResource`.
- Added: `pkg driver, method (GreenCtx) RecordEvent(Event) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxRecordEvent`); check `HasGreenCtxRecordEvent`.
- Added: `pkg driver, method (GreenCtx) WaitEvent(Event) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxWaitEvent`); check `HasGreenCtxWaitEvent`.
- Added: `pkg driver, method (Kernel) ParamInfo(uint) (uint, uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuKernelGetParamInfo`); check `HasKernelGetParamInfo`.
- Added: `pkg driver, method (Library) EnumerateKernels(*Kernel, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLibraryEnumerateKernels`); check `HasLibraryEnumerateKernels`.
- Added: `pkg driver, method (Library) KernelCount() (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLibraryGetKernelCount`); check `HasLibraryGetKernelCount`.
- Added: `pkg driver, method (Module) EnumerateFunctions(*Function, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuModuleEnumerateFunctions`); check `HasModuleEnumerateFunctions`.
- Added: `pkg driver, method (Module) FunctionCount() (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuModuleGetFunctionCount`); check `HasModuleGetFunctionCount`.
- Added: `pkg driver, method (Stream) GreenCtx() (GreenCtx, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamGetGreenCtx`); check `HasStreamGetGreenCtx`.
- Added: `pkg driver, type AsyncCallback func(uintptr, uintptr, AsyncCallbackHandle)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUasyncCallback`).
- Added: `pkg driver, type AsyncCallbackHandle uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUasyncCallbackHandle`).
- Added: `pkg driver, type AsyncNotificationInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUasyncNotificationInfo`).
- Added: `pkg driver, type AsyncNotificationInfo struct, Info [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUasyncNotificationInfo.info`).
- Added: `pkg driver, type AsyncNotificationInfo struct, Type AsyncNotificationType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUasyncNotificationInfo.type`).
- Added: `pkg driver, type AsyncNotificationType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUasyncNotificationType`).
- Added: `pkg driver, type DevResource struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResource_v1`).
- Added: `pkg driver, type DevResource struct, AnonymousUnion [10]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResource_v1.anonymousUnion`).
- Added: `pkg driver, type DevResource struct, InternalPadding [92]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResource_v1._internal_padding`).
- Added: `pkg driver, type DevResource struct, Type DevResourceType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResource_v1.type`).
- Added: `pkg driver, type DevResourceDesc uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResourceDesc`).
- Added: `pkg driver, type DevResourceType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResourceType`).
- Added: `pkg driver, type DevSmResource struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResource`).
- Added: `pkg driver, type DevSmResource struct, SmCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResource.smCount`).
- Added: `pkg driver, type FunctionLoadingState int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUfunctionLoadingState`).
- Added: `pkg driver, type GraphDeviceNode uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphDeviceNode`).
- Added: `pkg driver, type GreenCtx uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgreenCtx`).
- Added: `pkg driver, type GreenctxcreateFlags int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgreenCtxCreate_flags`).

### nvfatbin

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `1278f5f6562ed1ae78c3c0bfa665033c986472858bf38ab31e7a1e3091efae0e`.

Baseline: 106 API records. Coverage: complete.


### nvjitlink

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `0e0ec59ee56d3dfa29c66bd4e225b1a6330d42b36545ab4377880009d42b675c`.

No recorded API changes.

### nvml

CUDA 12.4 (driver r550).

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `15af54c7d909f6e24db8b557e34276d70778fcb26f1969b7a9fe42abaa919265`.

- Added: `pkg nvml, const CcKeyRotationThresholdAttackerAdvantageMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_KEY_ROTATION_THRESHOLD_ATTACKER_ADVANTAGE_MAX`).
- Added: `pkg nvml, const CcKeyRotationThresholdAttackerAdvantageMin` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_KEY_ROTATION_THRESHOLD_ATTACKER_ADVANTAGE_MIN`).
- Added: `pkg nvml, const CcSystemMultigpuNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_MULTIGPU_NONE`).
- Added: `pkg nvml, const CcSystemMultigpuProtectedPcie` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE`).
- Added: `pkg nvml, const DeviceVgpuCapComputeMediaEngineGpu` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_COMPUTE_MEDIA_ENGINE_GPU`).
- Added: `pkg nvml, const DeviceVgpuCapDeviceStreaming` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_DEVICE_STREAMING`).
- Added: `pkg nvml, const DeviceVgpuCapMiniQuarterGpu` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_MINI_QUARTER_GPU`).
- Added: `pkg nvml, const EncoderQueryUnknown` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_ENCODER_QUERY_UNKNOWN`).
- Added: `pkg nvml, const ErrInvalidState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_ERROR_INVALID_STATE`).
- Added: `pkg nvml, const FieldDevIsMigModeIndependentMigQueryCapable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_IS_MIG_MODE_INDEPENDENT_MIG_QUERY_CAPABLE`).
- Added: `pkg nvml, const GpuFabricHealthMaskDegradedBwFalse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_FALSE`).
- Added: `pkg nvml, const GpuFabricHealthMaskDegradedBwNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskDegradedBwTrue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_TRUE`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftDegradedBw` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_DEGRADED_BW`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthDegradedBw` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_DEGRADED_BW`).
- Added: `pkg nvml, const InvalidVgpuPlacementId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_INVALID_VGPU_PLACEMENT_ID`).
- Added: `pkg nvml, const JpgUtilizationSamples` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_JPG_UTILIZATION_SAMPLES`).
- Added: `pkg nvml, const OfaUtilizationSamples` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_OFA_UTILIZATION_SAMPLES`).
- Added: `pkg nvml, const P2PCapsIndexPci` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_P2P_CAPS_INDEX_PCI`).
- Added: `pkg nvml, func SystemGetConfComputeKeyRotationThresholdInfo(*ConfComputeGetKeyRotationThresholdInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemGetConfComputeKeyRotationThresholdInfo`); check `HasSystemGetConfComputeKeyRotationThresholdInfo`.
- Added: `pkg nvml, func SystemGetConfComputeSettings(*SystemConfComputeSettings) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemGetConfComputeSettings`); check `HasSystemGetConfComputeSettings`.
- Added: `pkg nvml, func SystemGetConfComputeSettingsV1(*SystemConfComputeSettings) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemGetConfComputeSettings`); check `HasSystemGetConfComputeSettingsV1`.
- Added: `pkg nvml, func SystemSetConfComputeKeyRotationThresholdInfo(*ConfComputeSetKeyRotationThresholdInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemSetConfComputeKeyRotationThresholdInfo`); check `HasSystemSetConfComputeKeyRotationThresholdInfo`.
- Buffer wrapper available: `pkg nvml, method (Device) GpuFabricInfoV(*GpuFabricInfoV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuFabricInfoV`); physical entry introduced in CUDA 12.4; buffer `nvmlGpuFabricInfo_v2_t` introduced in CUDA 12.4; check `HasDeviceGetGpuFabricInfoV`.
- Added: `pkg nvml, method (Device) NumaNodeId() (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNumaNodeId`); check `HasDeviceGetNumaNodeId`.
- Added: `pkg nvml, method (Device) PciInfoExt() (PciInfoExt, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPciInfoExt`); check `HasDeviceGetPciInfoExt`.
- Added: `pkg nvml, method (Device) ProcessesUtilizationInfo(*ProcessesUtilizationInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetProcessesUtilizationInfo`); check `HasDeviceGetProcessesUtilizationInfo`.
- Added: `pkg nvml, method (Device) SetVgpuCapabilities(DeviceVgpuCapability, EnableState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetVgpuCapabilities`); check `HasDeviceSetVgpuCapabilities`.
- Added: `pkg nvml, method (Device) SetVgpuHeterogeneousMode(*VgpuHeterogeneousMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetVgpuHeterogeneousMode`); check `HasDeviceSetVgpuHeterogeneousMode`.
- Added: `pkg nvml, method (Device) SramEccErrorStatus(*EccSramErrorStatus) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetSramEccErrorStatus`); check `HasDeviceGetSramEccErrorStatus`.
- Added: `pkg nvml, method (Device) VgpuHeterogeneousMode(*VgpuHeterogeneousMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuHeterogeneousMode`); check `HasDeviceGetVgpuHeterogeneousMode`.
- Added: `pkg nvml, method (Device) VgpuInstancesUtilizationInfo(*VgpuInstancesUtilizationInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuInstancesUtilizationInfo`); check `HasDeviceGetVgpuInstancesUtilizationInfo`.
- Added: `pkg nvml, method (Device) VgpuProcessesUtilizationInfo(*VgpuProcessesUtilizationInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuProcessesUtilizationInfo`); check `HasDeviceGetVgpuProcessesUtilizationInfo`.
- Buffer wrapper available: `pkg nvml, method (Device) VgpuTypeCreatablePlacements(VgpuTypeId, *VgpuPlacementListV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuTypeCreatablePlacements`); physical entry introduced in CUDA 12.4; buffer `nvmlVgpuPlacementList_v1_t` introduced in CUDA 12.4; check `HasDeviceGetVgpuTypeCreatablePlacements`.
- Buffer wrapper available: `pkg nvml, method (Device) VgpuTypeSupportedPlacements(VgpuTypeId, *VgpuPlacementListV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuTypeSupportedPlacements`); physical entry introduced in CUDA 12.4; buffer `nvmlVgpuPlacementList_v1_t` introduced in CUDA 12.4; check `HasDeviceGetVgpuTypeSupportedPlacements`.
- Added: `pkg nvml, method (VgpuInstance) PlacementId(*VgpuPlacementId) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceGetPlacementId`); check `HasVgpuInstanceGetPlacementId`.
- Added: `pkg nvml, method (VgpuTypeId) FbReservation() (uint64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeGetFbReservation`); check `HasVgpuTypeGetFbReservation`.
- Added: `pkg nvml, method (VgpuTypeId) GspHeapSize() (uint64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeGetGspHeapSize`); check `HasVgpuTypeGetGspHeapSize`.
- Added: `pkg nvml, type ConfComputeGetKeyRotationThresholdInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlConfComputeGetKeyRotationThresholdInfo_v1_t`).
- Added: `pkg nvml, type ConfComputeGetKeyRotationThresholdInfo struct, AttackerAdvantage uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlConfComputeGetKeyRotationThresholdInfo_v1_t.attackerAdvantage`).
- Added: `pkg nvml, type ConfComputeGetKeyRotationThresholdInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlConfComputeGetKeyRotationThresholdInfo_v1_t.version`).
- Added: `pkg nvml, type ConfComputeSetKeyRotationThresholdInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlConfComputeSetKeyRotationThresholdInfo_v1_t`).
- Added: `pkg nvml, type ConfComputeSetKeyRotationThresholdInfo struct, MaxAttackerAdvantage uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlConfComputeSetKeyRotationThresholdInfo_v1_t.maxAttackerAdvantage`).
- Added: `pkg nvml, type ConfComputeSetKeyRotationThresholdInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlConfComputeSetKeyRotationThresholdInfo_v1_t.version`).
- Added: `pkg nvml, type EccSramErrorStatus struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateCor uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateCor`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncBucketL2 uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncBucketL2`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncBucketMcu uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncBucketMcu`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncBucketOther uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncBucketOther`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncBucketPcie uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncBucketPcie`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncBucketSm uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncBucketSm`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncParity uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncParity`).
- Added: `pkg nvml, type EccSramErrorStatus struct, AggregateUncSecDed uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.aggregateUncSecDed`).
- Added: `pkg nvml, type EccSramErrorStatus struct, BThresholdExceeded uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.bThresholdExceeded`).
- Added: `pkg nvml, type EccSramErrorStatus struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.version`).
- Added: `pkg nvml, type EccSramErrorStatus struct, VolatileCor uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.volatileCor`).
- Added: `pkg nvml, type EccSramErrorStatus struct, VolatileUncParity uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.volatileUncParity`).
- Added: `pkg nvml, type EccSramErrorStatus struct, VolatileUncSecDed uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramErrorStatus_v1_t.volatileUncSecDed`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct, CliqueId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t.cliqueId`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct, ClusterUuid [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t.clusterUuid`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct, HealthMask uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t.healthMask`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct, State GpuFabricState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t.state`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct, Status Result` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t.status`).
- Added: `pkg nvml, type GpuFabricInfoV2 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v2_t.version`).
- Added: `pkg nvml, type PciInfoExt struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t`).
- Added: `pkg nvml, type PciInfoExt struct, BaseClass uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.baseClass`).
- Added: `pkg nvml, type PciInfoExt struct, Bus uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.bus`).
- Added: `pkg nvml, type PciInfoExt struct, BusId [32]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.busId`).
- Added: `pkg nvml, type PciInfoExt struct, Device uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.device`).
- Added: `pkg nvml, type PciInfoExt struct, Domain uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.domain`).
- Added: `pkg nvml, type PciInfoExt struct, PciDeviceId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.pciDeviceId`).
- Added: `pkg nvml, type PciInfoExt struct, PciSubSystemId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.pciSubSystemId`).
- Added: `pkg nvml, type PciInfoExt struct, SubClass uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.subClass`).
- Added: `pkg nvml, type PciInfoExt struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPciInfoExt_v1_t.version`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, DecUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.decUtil`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, EncUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.encUtil`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, JpgUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.jpgUtil`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, MemUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.memUtil`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, OfaUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.ofaUtil`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, Pid uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.pid`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, SmUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.smUtil`).
- Added: `pkg nvml, type ProcessUtilizationInfoV1 struct, TimeStamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessUtilizationInfo_v1_t.timeStamp`).
- Added: `pkg nvml, type ProcessesUtilizationInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessesUtilizationInfo_v1_t`).
- Added: `pkg nvml, type ProcessesUtilizationInfo struct, LastSeenTimeStamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessesUtilizationInfo_v1_t.lastSeenTimeStamp`).
- Added: `pkg nvml, type ProcessesUtilizationInfo struct, ProcUtilArray uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessesUtilizationInfo_v1_t.procUtilArray`).
- Added: `pkg nvml, type ProcessesUtilizationInfo struct, ProcessSamplesCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessesUtilizationInfo_v1_t.processSamplesCount`).
- Added: `pkg nvml, type ProcessesUtilizationInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessesUtilizationInfo_v1_t.version`).
- Added: `pkg nvml, type SystemConfComputeSettings struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v1_t`).
- Added: `pkg nvml, type SystemConfComputeSettings struct, CcFeature uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v1_t.ccFeature`).
- Added: `pkg nvml, type SystemConfComputeSettings struct, DevToolsMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v1_t.devToolsMode`).
- Added: `pkg nvml, type SystemConfComputeSettings struct, Environment uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v1_t.environment`).
- Added: `pkg nvml, type SystemConfComputeSettings struct, MultiGpuMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v1_t.multiGpuMode`).
- Added: `pkg nvml, type SystemConfComputeSettings struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v1_t.version`).
- Added: `pkg nvml, type VgpuHeterogeneousMode struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuHeterogeneousMode_v1_t`).
- Added: `pkg nvml, type VgpuHeterogeneousMode struct, Mode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuHeterogeneousMode_v1_t.mode`).
- Added: `pkg nvml, type VgpuHeterogeneousMode struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuHeterogeneousMode_v1_t.version`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, DecUtil Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.decUtil`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, EncUtil Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.encUtil`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, JpgUtil Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.jpgUtil`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, MemUtil Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.memUtil`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, OfaUtil Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.ofaUtil`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, SmUtil Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.smUtil`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, TimeStamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.timeStamp`).
- Added: `pkg nvml, type VgpuInstanceUtilizationInfoV1 struct, VgpuInstance VgpuInstance` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceUtilizationInfo_v1_t.vgpuInstance`).
- Added: `pkg nvml, type VgpuInstancesUtilizationInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstancesUtilizationInfo_v1_t`).
- Added: `pkg nvml, type VgpuInstancesUtilizationInfo struct, LastSeenTimeStamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstancesUtilizationInfo_v1_t.lastSeenTimeStamp`).
- Added: `pkg nvml, type VgpuInstancesUtilizationInfo struct, SampleValType ValueType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstancesUtilizationInfo_v1_t.sampleValType`).
- Added: `pkg nvml, type VgpuInstancesUtilizationInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstancesUtilizationInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuInstancesUtilizationInfo struct, VgpuInstanceCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstancesUtilizationInfo_v1_t.vgpuInstanceCount`).
- Added: `pkg nvml, type VgpuInstancesUtilizationInfo struct, VgpuUtilArray uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstancesUtilizationInfo_v1_t.vgpuUtilArray`).
- Added: `pkg nvml, type VgpuPlacementId struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementId_v1_t`).
- Added: `pkg nvml, type VgpuPlacementId struct, PlacementId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementId_v1_t.placementId`).
- Added: `pkg nvml, type VgpuPlacementId struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementId_v1_t.version`).
- Added: `pkg nvml, type VgpuPlacementListV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v1_t`).
- Added: `pkg nvml, type VgpuPlacementListV1 struct, Count uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v1_t.count`).
- Added: `pkg nvml, type VgpuPlacementListV1 struct, PlacementIds uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v1_t.placementIds`).
- Added: `pkg nvml, type VgpuPlacementListV1 struct, PlacementSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v1_t.placementSize`).
- Added: `pkg nvml, type VgpuPlacementListV1 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v1_t.version`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, DecUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.decUtil`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, EncUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.encUtil`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, JpgUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.jpgUtil`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, MemUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.memUtil`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, OfaUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.ofaUtil`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, Pid uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.pid`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, ProcessName [64]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.processName`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, SmUtil uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.smUtil`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, TimeStamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.timeStamp`).
- Added: `pkg nvml, type VgpuProcessUtilizationInfoV1 struct, VgpuInstance VgpuInstance` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessUtilizationInfo_v1_t.vgpuInstance`).
- Added: `pkg nvml, type VgpuProcessesUtilizationInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessesUtilizationInfo_v1_t`).
- Added: `pkg nvml, type VgpuProcessesUtilizationInfo struct, LastSeenTimeStamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessesUtilizationInfo_v1_t.lastSeenTimeStamp`).
- Added: `pkg nvml, type VgpuProcessesUtilizationInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessesUtilizationInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuProcessesUtilizationInfo struct, VgpuProcUtilArray uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessesUtilizationInfo_v1_t.vgpuProcUtilArray`).
- Added: `pkg nvml, type VgpuProcessesUtilizationInfo struct, VgpuProcessCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuProcessesUtilizationInfo_v1_t.vgpuProcessCount`).

### nvrtc

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `b5e7a984fcf05d3123684d7926e595306d31fbf99f9b19e9a0d268a02fc75827`.

- Added: `pkg nvrtc, option --fdevice-syntax-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--fdevice-syntax-only`).
- Added: `pkg nvrtc, option --minimal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--minimal`).
- Added: `pkg nvrtc, option -fdevice-syntax-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-fdevice-syntax-only`).
- Added: `pkg nvrtc, option -minimal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-minimal`).

### nvvm

Component version: `12.4.131`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `7ffba1ada0e4b8c17e451ac7a60d386aa2642ecd08d71202a0b100c98bd74681`.

No recorded API changes.

### sanitizer

Component version: `12.4.127`. Source profile: `profiles/linux-x86_64/cuda-12.4.1/redistrib.json`; archive SHA256 `b719c6b2a8cd330ab0e4361e41dda5493946fb7fa0c4b04c8dbd776fadc3b11b`.

No recorded API changes.

## CUDA 12.5

### cufft

Component version: `11.2.3.61`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `c69cc32712f2396aaf497894945572e8c3e2668b89614e1a56c2d8e3cece4e54`.

- Added: `pkg cufft, const NvfftPlanPropertyInt64MaxNumHostThreads` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS`).

### cufile

Component version: `1.10.1.7`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `4198c85cabadd8f3744d0a84b88d8d80173fca0ab2216b49214be05c5e6155d5`.

No recorded API changes.

### cupti

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `5054985d6454cdb1ef67a3baacd19cac98a89fe8d39fd31bd727bfa65eed6b0a`.

No recorded API changes.

### curand

Component version: `10.3.6.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `af41597788fd30eb5ccae390be5fe0db59b0a3285a8db97de604a75eeaac93f7`.

No recorded API changes.

### cusparse

Component version: `12.5.1.3`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `2b1c4295f7c5d57b986268086ee3e05b599afcc6fe303ccacf393cda2a7b1aff`.

- Added: `pkg cusparse, const SpmmBsrALG1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMM_BSR_ALG1`).

### driver

CUDA 12.5 (driver r555).

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `2e92179494712a41e9ba979ac81909cccbc7cbbadac9c3e0fd217fd410270df5`.

- Added: `pkg driver, const AdFormatAyuv` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_AYUV`).
- Added: `pkg driver, const AdFormatNV16` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_NV16`).
- Added: `pkg driver, const AdFormatP010` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_P010`).
- Added: `pkg driver, const AdFormatP016` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_P016`).
- Added: `pkg driver, const AdFormatP210` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_P210`).
- Added: `pkg driver, const AdFormatP216` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_P216`).
- Added: `pkg driver, const AdFormatY210` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_Y210`).
- Added: `pkg driver, const AdFormatY216` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_Y216`).
- Added: `pkg driver, const AdFormatY410` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_Y410`).
- Added: `pkg driver, const AdFormatY416` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_Y416`).
- Added: `pkg driver, const AdFormatY444Planar10` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_Y444_PLANAR10`).
- Added: `pkg driver, const AdFormatY444Planar8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_Y444_PLANAR8`).
- Added: `pkg driver, const AdFormatYUY2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_YUY2`).
- Added: `pkg driver, const CigDataTypeD3d12CommandQueue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CIG_DATA_TYPE_D3D12_COMMAND_QUEUE`).
- Added: `pkg driver, const CoredumpDefaultFlags` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_DEFAULT_FLAGS`).
- Added: `pkg driver, const CoredumpLightweightFlags` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_LIGHTWEIGHT_FLAGS`).
- Added: `pkg driver, const CoredumpSettingsCoredumpGenerationFlags` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_GENERATION_FLAGS`).
- Added: `pkg driver, const CoredumpSkipAbort` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_ABORT`).
- Added: `pkg driver, const CoredumpSkipGlobalMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_GLOBAL_MEMORY`).
- Added: `pkg driver, const CoredumpSkipLocalMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_LOCAL_MEMORY`).
- Added: `pkg driver, const CoredumpSkipNonrelocatedElfImages` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_NONRELOCATED_ELF_IMAGES`).
- Added: `pkg driver, const CoredumpSkipSharedMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_SHARED_MEMORY`).
- Added: `pkg driver, const DevAttrD3d12CigSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED`).
- Added: `pkg driver, const DevSmResourceSplitIgnoreSmCoscheduling` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`).
- Added: `pkg driver, const DevSmResourceSplitMaxPotentialClusterSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE`).
- Added: `pkg driver, const LaunchAttributePreferredSharedMemoryCarveout` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`).
- Added: `pkg driver, const LimitCigEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LIMIT_CIG_ENABLED`).
- Added: `pkg driver, const LimitCigShmemFallbackEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LIMIT_CIG_SHMEM_FALLBACK_ENABLED`).
- Added: `pkg driver, const LimitShmemSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LIMIT_SHMEM_SIZE`).
- New variant: `pkg driver, func CtxCreateV4(*CtxCreateParams, CtxFlags, Device) (Context, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxCreate_v4`); check `HasCtxCreateV4`.
- Added: `pkg driver, method (Context) RecordEvent(Event) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxRecordEvent`); check `HasCtxRecordEvent`.
- Added: `pkg driver, method (Context) WaitEvent(Event) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxWaitEvent`); check `HasCtxWaitEvent`.
- Added: `pkg driver, method (GreenCtx) StreamCreate(StreamFlags, int32) (Stream, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxStreamCreate`); check `HasGreenCtxStreamCreate`.
- Added: `pkg driver, method (Kernel) Library() (Library, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuKernelGetLibrary`); check `HasKernelGetLibrary`.
- New variant: `pkg driver, method (Stream) CtxV2() (Context, GreenCtx, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamGetCtx_v2`); check `HasStreamGetCtxV2`.
- Added: `pkg driver, type CigDataType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcigDataType`).
- Added: `pkg driver, type CoredumpGenerationFlags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUCoredumpGenerationFlags`).
- Added: `pkg driver, type CtxCigParam struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCigParam`).
- Added: `pkg driver, type CtxCigParam struct, SharedData uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCigParam.sharedData`).
- Added: `pkg driver, type CtxCigParam struct, SharedDataType CigDataType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCigParam.sharedDataType`).
- Added: `pkg driver, type CtxCreateParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCreateParams`).
- Added: `pkg driver, type CtxCreateParams struct, CigParams uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCreateParams.cigParams`).
- Added: `pkg driver, type CtxCreateParams struct, ExecAffinityParams uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCreateParams.execAffinityParams`).
- Added: `pkg driver, type CtxCreateParams struct, NumExecAffinityParams int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUctxCreateParams.numExecAffinityParams`).

### nvfatbin

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `d04cc1a3ff99cd2022a10293beec12f3590344fe23ef3dc0eff5178a65a8c728`.

- Added: `pkg nvfatbin, const ErrIdentifierReuse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFATBIN_ERROR_IDENTIFIER_REUSE`).
- Added: `pkg nvfatbin, const ErrInvalidIndex` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFATBIN_ERROR_INVALID_INDEX`).
- Added: `pkg nvfatbin, const ErrMissingFatbin` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFATBIN_ERROR_MISSING_FATBIN`).
- Added: `pkg nvfatbin, const ErrMissingPtxArch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFATBIN_ERROR_MISSING_PTX_ARCH`).
- Added: `pkg nvfatbin, const ErrPtxArchMismatch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFATBIN_ERROR_PTX_ARCH_MISMATCH`).
- Added: `pkg nvfatbin, method (Handle) AddIndex(unsafe.Pointer, uint, string) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvFatbinAddIndex`); check `HasAddIndex`.
- Added: `pkg nvfatbin, method (Handle) AddReloc(unsafe.Pointer, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvFatbinAddReloc`); check `HasAddReloc`.

### nvjitlink

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `cbe265b0b2db1e99468191d9cab896bf94a532dfb41827f17ed8e91d0ea0b5dd`.

No recorded API changes.

### nvml

CUDA 12.5 (driver r555).

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `52991dfd16427cf7c99b808b3ff259a1064cec11a8663c7a76611704d4990903`.

- Added: `pkg nvml, const DriverMcdm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DRIVER_MCDM`).
- Added: `pkg nvml, const FieldDevNvlinkGetPowerThresholdMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_GET_POWER_THRESHOLD_MAX`).
- Added: `pkg nvml, const FieldDevPcieCountRxBytes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_PCIE_COUNT_RX_BYTES`).
- Added: `pkg nvml, const FieldDevPcieCountTxBytes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_PCIE_COUNT_TX_BYTES`).
- Added: `pkg nvml, const TemperatureThresholdGpsCurr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_TEMPERATURE_THRESHOLD_GPS_CURR`).
- Added: `pkg nvml, method (Device) Capabilities() (DeviceCapabilities, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetCapabilities`); check `HasDeviceGetCapabilities`.
- Added: `pkg nvml, method (Device) ClockOffsets(*ClockOffset) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetClockOffsets`); check `HasDeviceGetClockOffsets`.
- New variant: `pkg nvml, method (Device) DriverModelV2(*DriverModel, *DriverModel) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetDriverModel_v2`); check `HasDeviceGetDriverModelV2`.
- Added: `pkg nvml, method (Device) SetClockOffsets(*ClockOffset) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetClockOffsets`); check `HasDeviceSetClockOffsets`.
- Added: `pkg nvml, type ClockOffset struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t`).
- Added: `pkg nvml, type ClockOffset struct, ClockOffsetMHz int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t.clockOffsetMHz`).
- Added: `pkg nvml, type ClockOffset struct, MaxClockOffsetMHz int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t.maxClockOffsetMHz`).
- Added: `pkg nvml, type ClockOffset struct, MinClockOffsetMHz int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t.minClockOffsetMHz`).
- Added: `pkg nvml, type ClockOffset struct, Pstate Pstates` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t.pstate`).
- Added: `pkg nvml, type ClockOffset struct, Type ClockType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t.type`).
- Added: `pkg nvml, type ClockOffset struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClockOffset_v1_t.version`).
- Added: `pkg nvml, type DeviceCapabilities struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceCapabilities_v1_t`).
- Added: `pkg nvml, type DeviceCapabilities struct, CapMask uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceCapabilities_v1_t.capMask`).
- Added: `pkg nvml, type DeviceCapabilities struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceCapabilities_v1_t.version`).
- Removed from NVIDIA headers: `pkg nvml, method (Device) DriverModelV1(*DriverModel, *DriverModel) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetDriverModel`); check `HasDeviceGetDriverModelV1`.

### nvrtc

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `6745275167fd1c84f95cab9117066a7c41178cd26d4615ae685cb1b777b456b1`.

No recorded API changes.

### nvvm

Component version: `12.5.82`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `ded05fe3c8d075c6c1bf892005d3c50bde3eceaa049b879fcdff6158e068e3be`.

No recorded API changes.

### sanitizer

Component version: `12.5.81`. Source profile: `profiles/linux-x86_64/cuda-12.5.1/redistrib.json`; archive SHA256 `2c86bd1b37bc9b085914076e0db0122c667da32aa62463edd8bdcfc047eb10e3`.

No recorded API changes.

## CUDA 12.6

### cufft

Component version: `11.3.0.4`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `63a046d51a45388e10612c3fd423bb7fa5127496aa9bb3951a609e8b9d996852`.

No recorded API changes.

### cufile

Component version: `1.11.1.6`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `99ee42e0ebf826f13cea9d15d63f54f225ddc42ff87be1427c58be9692ae25bc`.

No recorded API changes.

### cupti

Component version: `12.6.80`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `5ef9aa8229f81e16f243ebe5b710a8b6a871374bbe1aeb5b95c0ed35791592b7`.

No recorded API changes.

### curand

Component version: `10.3.7.77`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `981339cc86d7b8779e9a3c17e72d8c5e1a8a2d06c24db692eecabed8e746a3c7`.

No recorded API changes.

### cusparse

Component version: `12.5.4.2`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `a9ad797756a7bb9a92bf8a63768dec837af38064ee8be3c32e21382e03604bd8`.

No recorded API changes.

### driver

CUDA 12.6 (driver r560).

Component version: `12.6.77`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `f74689258a60fd9c5bdfa7679458527a55e22442691ba678dcfaeffbf4391ef9`.

- Added: `pkg driver, const CoredumpSkipConstbankMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_CONSTBANK_MEMORY`).
- Added: `pkg driver, type MemPoolProps struct, Usage uint16` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemPoolProps_v1.usage`).

### nvfatbin

Component version: `12.6.77`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `a4046f5337656af57bb3861dd80207143dc928c3ff9a12670fb982f1e3e17ee5`.

- Added: `pkg nvfatbin, const ErrInternalPtxOption` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFATBIN_ERROR_INTERNAL_PTX_OPTION`).

### nvjitlink

Component version: `12.6.85`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `1055077ce594fad6fd86d23604c60c64b673cdc8dd01fae7e0cbec633c35930d`.

No recorded API changes.

### nvml

CUDA 12.6 (driver r560).

Component version: `12.6.77`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `bf297acf16ddc9340859180c5395689fcd890c1e3295915851de3977f306d601`.

- Added: `pkg nvml, const DeviceArchBlackwell` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ARCH_BLACKWELL`).
- Added: `pkg nvml, const DeviceVgpuCapWarmUpdate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_WARM_UPDATE`).
- Added: `pkg nvml, const EventTypeDramRetirementEvent` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeDramRetirementEvent`).
- Added: `pkg nvml, const EventTypeDramRetirementFailure` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeDramRetirementFailure`).
- Added: `pkg nvml, const EventTypeFatalPoisonError` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeFatalPoisonError`).
- Added: `pkg nvml, const EventTypeNonFatalPoisonError` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeNonFatalPoisonError`).
- Added: `pkg nvml, const EventTypeSingleBitEccErrorStorm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeSingleBitEccErrorStorm`).
- Added: `pkg nvml, const FieldDevDrainAndResetStatus` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_DRAIN_AND_RESET_STATUS`).
- Added: `pkg nvml, const FieldDevNvlinkCountBufferOverrunErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_BUFFER_OVERRUN_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountEffectiveBer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_BER`).
- Added: `pkg nvml, const FieldDevNvlinkCountEffectiveErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_EFFECTIVE_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountLinkRecoveryEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_LINK_RECOVERY_EVENTS`).
- Added: `pkg nvml, const FieldDevNvlinkCountLinkRecoveryFailedEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_LINK_RECOVERY_FAILED_EVENTS`).
- Added: `pkg nvml, const FieldDevNvlinkCountLinkRecoverySuccessfulEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_LINK_RECOVERY_SUCCESSFUL_EVENTS`).
- Added: `pkg nvml, const FieldDevNvlinkCountLocalLinkIntegrityErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_LOCAL_LINK_INTEGRITY_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountMalformedPacketErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_MALFORMED_PACKET_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawBer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_BER`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawBerLane0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_BER_LANE0`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawBerLane1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_BER_LANE1`).
- Added: `pkg nvml, const FieldDevNvlinkCountRcvBytes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RCV_BYTES`).
- Added: `pkg nvml, const FieldDevNvlinkCountRcvErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RCV_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountRcvGeneralErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RCV_GENERAL_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountRcvPackets` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RCV_PACKETS`).
- Added: `pkg nvml, const FieldDevNvlinkCountRcvRemoteErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RCV_REMOTE_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountSymbolBer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_SYMBOL_BER`).
- Added: `pkg nvml, const FieldDevNvlinkCountSymbolErrors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_SYMBOL_ERRORS`).
- Added: `pkg nvml, const FieldDevNvlinkCountVL15Dropped` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_VL15_DROPPED`).
- Added: `pkg nvml, const FieldDevNvlinkCountXmitBytes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_XMIT_BYTES`).
- Added: `pkg nvml, const FieldDevNvlinkCountXmitDiscards` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_XMIT_DISCARDS`).
- Added: `pkg nvml, const FieldDevNvlinkCountXmitPackets` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_XMIT_PACKETS`).
- Added: `pkg nvml, const FieldDevNvlinkGetPowerThresholdMin` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_GET_POWER_THRESHOLD_MIN`).
- Added: `pkg nvml, const FieldDevNvlinkGetPowerThresholdSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_GET_POWER_THRESHOLD_SUPPORTED`).
- Added: `pkg nvml, const FieldDevNvlinkGetPowerThresholdUnits` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_GET_POWER_THRESHOLD_UNITS`).
- Added: `pkg nvml, const FieldDevPcieInboundAtomicsMask` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_PCIE_INBOUND_ATOMICS_MASK`).
- Added: `pkg nvml, const FieldDevPcieOutboundAtomicsMask` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_PCIE_OUTBOUND_ATOMICS_MASK`).
- Added: `pkg nvml, const FieldDevResetStatus` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_RESET_STATUS`).
- Added: `pkg nvml, const GpmMetricNvofa1Util` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVOFA_1_UTIL`).
- Added: `pkg nvml, const NvlinkLowPowerThresholdUnit100us` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_LOW_POWER_THRESHOLD_UNIT_100US`).
- Added: `pkg nvml, const NvlinkLowPowerThresholdUnit50US` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_LOW_POWER_THRESHOLD_UNIT_50US`).
- Added: `pkg nvml, const PcieAtomicsCapCas128` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_CAS128`).
- Added: `pkg nvml, const PcieAtomicsCapCas32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_CAS32`).
- Added: `pkg nvml, const PcieAtomicsCapCas64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_CAS64`).
- Added: `pkg nvml, const PcieAtomicsCapFetchadd32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_FETCHADD32`).
- Added: `pkg nvml, const PcieAtomicsCapFetchadd64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_FETCHADD64`).
- Added: `pkg nvml, const PcieAtomicsCapSwap32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_SWAP32`).
- Added: `pkg nvml, const PcieAtomicsCapSwap64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_CAP_SWAP64`).
- Added: `pkg nvml, const PcieAtomicsOpsMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PCIE_ATOMICS_OPS_MAX`).
- Added: `pkg nvml, const ValueTypeUnsignedShort` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VALUE_TYPE_UNSIGNED_SHORT`).
- Added: `pkg nvml, const VgpuDriverCapWarmUpdate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VGPU_DRIVER_CAP_WARM_UPDATE`).
- Added: `pkg nvml, func SystemGetDriverBranch(*SystemDriverBranchInfo, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemGetDriverBranch`); check `HasSystemGetDriverBranch`.
- Added: `pkg nvml, method (VgpuTypeId) BAR1Info(*VgpuTypeBar1Info) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeGetBAR1Info`); check `HasVgpuTypeGetBAR1Info`.
- Added: `pkg nvml, type SystemDriverBranchInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemDriverBranchInfo_v1_t`).
- Added: `pkg nvml, type SystemDriverBranchInfo struct, Branch [80]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemDriverBranchInfo_v1_t.branch`).
- Added: `pkg nvml, type SystemDriverBranchInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemDriverBranchInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuTypeBar1Info struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeBar1Info_v1_t`).
- Added: `pkg nvml, type VgpuTypeBar1Info struct, Bar1Size uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeBar1Info_v1_t.bar1Size`).
- Added: `pkg nvml, type VgpuTypeBar1Info struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeBar1Info_v1_t.version`).

### nvrtc

Component version: `12.6.85`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `a4289ba86f0deeccf4e1d94c58559eae4c8184fcb6eaade8fcab45584e6cf402`.

- Added: `pkg nvrtc, option --device-stack-protector` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--device-stack-protector`).
- Added: `pkg nvrtc, option --device-stack-protector=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--device-stack-protector=false`).
- Added: `pkg nvrtc, option --device-stack-protector=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--device-stack-protector=true`).
- Added: `pkg nvrtc, option -device-stack-protector` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-device-stack-protector`).
- Added: `pkg nvrtc, option -device-stack-protector=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-device-stack-protector=false`).
- Added: `pkg nvrtc, option -device-stack-protector=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-device-stack-protector=true`).

### nvvm

Component version: `12.6.85`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817`.

No recorded API changes.

### sanitizer

Component version: `12.6.77`. Source profile: `profiles/linux-x86_64/cuda-12.6.3/redistrib.json`; archive SHA256 `6839933c940fe023c133f0e2b41a5d02d4068359a1487ec8bcb82ea9a7237d57`.

No recorded API changes.

## CUDA 12.8

### cufft

Component version: `11.3.3.83`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `126fe08fc0df07a7420c2da05a2ae72ea19660fff79bf06de16520d1f915cb83`.

No recorded API changes.

### cufile

Component version: `1.13.1.3`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `34a4bfe8fe98cb97e7631dfd29969284287f7cf8e19b372d49a4ee8f1e7ed797`.

- Added: `pkg cufile, const NvmeP2PSupported` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_NVME_P2P_SUPPORTED`).

### cupti

Component version: `12.8.90`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `7bf5db86cb82f26a6a3cb9e2fa4dc2a131d25885f59fdbc647938929924405db`.

No recorded API changes.

### curand

Component version: `10.3.9.90`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `32a5ec30be446c1b7228d1bc502b2f029cc8b59a5e362c70d960754fa646778b`.

No recorded API changes.

### cusparse

Component version: `12.5.8.93`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `aa535ceb56690518c89257d985b13d505f951e4bba7591dbfaa179fc2fff329e`.

- Added: `pkg cusparse, const R4F_E2M1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_R_4F_E2M1`).
- Added: `pkg cusparse, const R6F_E2M3` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_R_6F_E2M3`).
- Added: `pkg cusparse, const R6F_E3M2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_R_6F_E3M2`).
- Added: `pkg cusparse, const R8F_UE4M3` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_R_8F_UE4M3`).
- Added: `pkg cusparse, const R8F_UE8M0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_R_8F_UE8M0`).

### driver

CUDA 12.8 (driver r570).

Component version: `12.8.90`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68`.

- Added: `pkg driver, const AdFormatUnormInt1010102` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UNORM_INT_101010_2`).
- Added: `pkg driver, const AdFormatYuv44416bitSemiplanar` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_YUV444_16bit_SemiPlanar`).
- Added: `pkg driver, const AdFormatYuv4448bitSemiplanar` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_YUV444_8bit_SemiPlanar`).
- Added: `pkg driver, const DevAttrGpuPciDeviceId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_GPU_PCI_DEVICE_ID`).
- Added: `pkg driver, const DevAttrGpuPciSubsystemId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_GPU_PCI_SUBSYSTEM_ID`).
- Added: `pkg driver, const DevAttrHostNumaMultinodeIpcSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_MULTINODE_IPC_SUPPORTED`).
- Added: `pkg driver, const DevAttrMemDecompressAlgorithmMask` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK`).
- Added: `pkg driver, const DevAttrMemDecompressMaximumLength` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH`).
- Added: `pkg driver, const ErrContained` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_CONTAINED`).
- Added: `pkg driver, const ErrKeyRotation` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_KEY_ROTATION`).
- Added: `pkg driver, const ErrTensorMemoryLeak` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_TENSOR_MEMORY_LEAK`).
- Added: `pkg driver, const GraphCondTypeSwitch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_COND_TYPE_SWITCH`).
- Added: `pkg driver, const GraphInstantiateConditionalHandleUnused` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_GRAPH_INSTANTIATE_CONDITIONAL_HANDLE_UNUSED`).
- Added: `pkg driver, const LaunchAttributePreferredClusterDimension` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION`).
- Added: `pkg driver, const MemDecompressAlgorithmDeflate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_DECOMPRESS_ALGORITHM_DEFLATE`).
- Added: `pkg driver, const MemDecompressAlgorithmSnappy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_DECOMPRESS_ALGORITHM_SNAPPY`).
- Added: `pkg driver, const MemDecompressUnsupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_DECOMPRESS_UNSUPPORTED`).
- Added: `pkg driver, const MemRangeFlagDmaBufMappingTypePcie` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE`).
- Added: `pkg driver, const MemcpyFlagDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_FLAG_DEFAULT`).
- Added: `pkg driver, const MemcpyFlagPreferOverlapWithCompute` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE`).
- Added: `pkg driver, const MemcpyOperandTypeArray` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_OPERAND_TYPE_ARRAY`).
- Added: `pkg driver, const MemcpyOperandTypePointer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_OPERAND_TYPE_POINTER`).
- Added: `pkg driver, const MemcpySrcAccessOrderAny` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_SRC_ACCESS_ORDER_ANY`).
- Added: `pkg driver, const MemcpySrcAccessOrderDuringApiCall` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL`).
- Added: `pkg driver, const MemcpySrcAccessOrderInvalid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_SRC_ACCESS_ORDER_INVALID`).
- Added: `pkg driver, const MemcpySrcAccessOrderStream` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMCPY_SRC_ACCESS_ORDER_STREAM`).
- Added: `pkg driver, const PointerAttributeIsHwDecompressCapable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE`).
- Added: `pkg driver, const ProcessStateCheckpointed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_PROCESS_STATE_CHECKPOINTED`).
- Added: `pkg driver, const ProcessStateFailed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_PROCESS_STATE_FAILED`).
- Added: `pkg driver, const ProcessStateLocked` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_PROCESS_STATE_LOCKED`).
- Added: `pkg driver, const ProcessStateRunning` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_PROCESS_STATE_RUNNING`).
- Added: `pkg driver, const TargetCompute100` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_100`).
- Added: `pkg driver, const TargetCompute100A` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_100A`).
- Added: `pkg driver, const TargetCompute120` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_120`).
- Added: `pkg driver, const TargetCompute120A` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_120A`).
- Added: `pkg driver, const TensorMapDataType16U4Align16b` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`).
- Added: `pkg driver, const TensorMapDataType16U4Align8b` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B`).
- Added: `pkg driver, const TensorMapDataType16U6Align16b` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B`).
- Added: `pkg driver, const TensorMapIm2colWideModeW` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_IM2COL_WIDE_MODE_W`).
- Added: `pkg driver, const TensorMapIm2colWideModeW128` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_IM2COL_WIDE_MODE_W128`).
- Added: `pkg driver, const TensorMapSwizzle128BAtom32B` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B`).
- Added: `pkg driver, const TensorMapSwizzle128BAtom32BFlip8B` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B`).
- Added: `pkg driver, const TensorMapSwizzle128BAtom64B` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B`).
- Added: `pkg driver, func CheckpointProcessCheckpoint(int32, *CheckpointCheckpointArgs) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointProcessCheckpoint`); check `HasCheckpointProcessCheckpoint`.
- Added: `pkg driver, func CheckpointProcessGetRestoreThreadId(int32) (int32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointProcessGetRestoreThreadId`); check `HasCheckpointProcessGetRestoreThreadId`.
- Added: `pkg driver, func CheckpointProcessGetState(int32) (ProcessState, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointProcessGetState`); check `HasCheckpointProcessGetState`.
- Added: `pkg driver, func CheckpointProcessLock(int32, *CheckpointLockArgs) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointProcessLock`); check `HasCheckpointProcessLock`.
- Added: `pkg driver, func CheckpointProcessRestore(int32, *CheckpointRestoreArgs) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointProcessRestore`); check `HasCheckpointProcessRestore`.
- Added: `pkg driver, func CheckpointProcessUnlock(int32, *CheckpointUnlockArgs) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointProcessUnlock`); check `HasCheckpointProcessUnlock`.
- Added: `pkg driver, func TensorMapEncodeIm2colWide(*TensorMap, TensorMapDataType, uint32, uintptr, *uint64, *uint64, int32, int32, uint32, uint32, *uint32, TensorMapInterleave, TensorMapIm2ColWideMode, TensorMapSwizzle, TensorMapL2promotion, TensorMapFloatOOBfill) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuTensorMapEncodeIm2colWide`); check `HasTensorMapEncodeIm2colWide`.
- New variant: `pkg driver, method (Event) ElapsedTimeV2(Event) (float32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuEventElapsedTime_v2`); check `HasEventElapsedTimeV2`.
- Added: `pkg driver, method (Stream) Device() (Device, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamGetDevice`); check `HasStreamGetDevice`.
- Added: `pkg driver, method (Stream) MemBatchDecompressAsync(*MemDecompressParams, uint, uint32) (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemBatchDecompressAsync`); check `HasMemBatchDecompressAsync`.
- New variant: `pkg driver, method (Stream) Memcpy3DBatchAsync(uint, *Memcpy3dBatchOp, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpy3DBatchAsync_v2`); check `HasMemcpy3DBatchAsync`.
- Added: `pkg driver, method (Stream) Memcpy3DBatchAsyncV1(uint, *Memcpy3dBatchOp, uint64) (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpy3DBatchAsync`); check `HasMemcpy3DBatchAsyncV1`.
- New variant: `pkg driver, method (Stream) MemcpyBatchAsync(*DevicePtr, *DevicePtr, *uint, uint, *MemcpyAttributes, *uint, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpyBatchAsync_v2`); check `HasMemcpyBatchAsync`.
- Added: `pkg driver, method (Stream) MemcpyBatchAsyncV1(*DevicePtr, *DevicePtr, *uint, uint, *MemcpyAttributes, *uint, uint, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpyBatchAsync`); check `HasMemcpyBatchAsyncV1`.
- Added: `pkg driver, type CheckpointCheckpointArgs struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCheckpointArgs`).
- Added: `pkg driver, type CheckpointCheckpointArgs struct, Reserved [56]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCheckpointArgs.reserved`).
- Added: `pkg driver, type CheckpointLockArgs struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointLockArgs`).
- Added: `pkg driver, type CheckpointLockArgs struct, Reserved0 uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointLockArgs.reserved0`).
- Added: `pkg driver, type CheckpointLockArgs struct, Reserved1 [7]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointLockArgs.reserved1`).
- Added: `pkg driver, type CheckpointLockArgs struct, TimeoutMs uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointLockArgs.timeoutMs`).
- Added: `pkg driver, type CheckpointRestoreArgs struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointRestoreArgs`).
- Added: `pkg driver, type CheckpointRestoreArgs struct, Reserved [40]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointRestoreArgs.reserved`).
- Added: `pkg driver, type CheckpointUnlockArgs struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointUnlockArgs`).
- Added: `pkg driver, type CheckpointUnlockArgs struct, Reserved [8]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointUnlockArgs.reserved`).
- Added: `pkg driver, type Extent3D struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUextent3D_v1`).
- Added: `pkg driver, type Extent3D struct, Depth uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUextent3D_v1.depth`).
- Added: `pkg driver, type Extent3D struct, Height uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUextent3D_v1.height`).
- Added: `pkg driver, type Extent3D struct, Width uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUextent3D_v1.width`).
- Added: `pkg driver, type MemDecompressAlgorithm int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressAlgorithm`).
- Added: `pkg driver, type MemDecompressParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams`).
- Added: `pkg driver, type MemDecompressParams struct, Algo MemDecompressAlgorithm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.algo`).
- Added: `pkg driver, type MemDecompressParams struct, Dst uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.dst`).
- Added: `pkg driver, type MemDecompressParams struct, DstActBytes uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.dstActBytes`).
- Added: `pkg driver, type MemDecompressParams struct, DstNumBytes uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.dstNumBytes`).
- Added: `pkg driver, type MemDecompressParams struct, Padding [20]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.padding`).
- Added: `pkg driver, type MemDecompressParams struct, Src uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.src`).
- Added: `pkg driver, type MemDecompressParams struct, SrcNumBytes uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemDecompressParams.srcNumBytes`).
- Added: `pkg driver, type MemRangeFlags int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemRangeFlags`).
- Added: `pkg driver, type Memcpy3DOperand struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpy3DOperand_v1`).
- Added: `pkg driver, type Memcpy3DOperand struct, Op [4]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpy3DOperand_v1.op`).
- Added: `pkg driver, type Memcpy3DOperand struct, Type Memcpy3DOperandType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpy3DOperand_v1.type`).
- Added: `pkg driver, type Memcpy3DOperandType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpy3DOperandType`).
- Added: `pkg driver, type Memcpy3dBatchOp struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY3D_BATCH_OP_v1`).
- Added: `pkg driver, type Memcpy3dBatchOp struct, Dst Memcpy3DOperand` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY3D_BATCH_OP_v1.dst`).
- Added: `pkg driver, type Memcpy3dBatchOp struct, Extent Extent3D` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY3D_BATCH_OP_v1.extent`).
- Added: `pkg driver, type Memcpy3dBatchOp struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY3D_BATCH_OP_v1.flags`).
- Added: `pkg driver, type Memcpy3dBatchOp struct, Src Memcpy3DOperand` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY3D_BATCH_OP_v1.src`).
- Added: `pkg driver, type Memcpy3dBatchOp struct, SrcAccessOrder MemcpySrcAccessOrder` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY3D_BATCH_OP_v1.srcAccessOrder`).
- Added: `pkg driver, type MemcpyAttributes struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpyAttributes_v1`).
- Added: `pkg driver, type MemcpyAttributes struct, DstLocHint MemLocation` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpyAttributes_v1.dstLocHint`).
- Added: `pkg driver, type MemcpyAttributes struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpyAttributes_v1.flags`).
- Added: `pkg driver, type MemcpyAttributes struct, SrcAccessOrder MemcpySrcAccessOrder` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpyAttributes_v1.srcAccessOrder`).
- Added: `pkg driver, type MemcpyAttributes struct, SrcLocHint MemLocation` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpyAttributes_v1.srcLocHint`).
- Added: `pkg driver, type MemcpyFlags int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpyFlags`).
- Added: `pkg driver, type MemcpySrcAccessOrder int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemcpySrcAccessOrder`).
- Added: `pkg driver, type Offset3D struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUoffset3D_v1`).
- Added: `pkg driver, type Offset3D struct, X uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUoffset3D_v1.x`).
- Added: `pkg driver, type Offset3D struct, Y uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUoffset3D_v1.y`).
- Added: `pkg driver, type Offset3D struct, Z uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUoffset3D_v1.z`).
- Added: `pkg driver, type ProcessState int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUprocessState`).
- Added: `pkg driver, type TensorMapIm2ColWideMode int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUtensorMapIm2ColWideMode`).

### nvfatbin

Component version: `12.8.90`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `3a8d0609961af2034c7c7c209f5efcfb25c39095435dd23a827b7ca0e48b0f3d`.

No recorded API changes.

### nvjitlink

Component version: `12.8.93`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `29220664ad272c513d3213133ace6d6590303e46b42a17b05bc2bee90e54a888`.

No recorded API changes.

### nvml

CUDA 12.8 (driver r570).

Component version: `12.8.90`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `d68109dcbf59691909c05b01213e5c3d19b4b27f7e7c18e42c6adc0a7f4f6f31`.

- Added: `pkg nvml, const CcSystemCpuCapsAmdSevSnp` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_CPU_CAPS_AMD_SEV_SNP`).
- Added: `pkg nvml, const CcSystemCpuCapsAmdSnpVtom` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_CPU_CAPS_AMD_SNP_VTOM`).
- Added: `pkg nvml, const ComputeInstanceProfileCapsGfx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_COMPUTE_INSTANCE_PROFILE_CAPS_GFX`).
- Added: `pkg nvml, const DeviceVgpuCapHomogeneousPlacements` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_HOMOGENEOUS_PLACEMENTS`).
- Added: `pkg nvml, const EventTypeGpuRecoveryAction` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeGpuRecoveryAction`).
- Added: `pkg nvml, const EventTypeGpuUnavailableError` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventTypeGpuUnavailableError`).
- Added: `pkg nvml, const FieldDevGetGpuRecoveryAction` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_0`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_1`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory10` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_10`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory11` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_11`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory12` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_12`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory13` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_13`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory14` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_14`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory15` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_15`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_2`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory3` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_3`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory4` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_4`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory5` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_5`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory6` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_6`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory7` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_7`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_8`).
- Added: `pkg nvml, const FieldDevNvlinkCountFecHistory9` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_FEC_HISTORY_9`).
- Added: `pkg nvml, const FieldPwrSmoothingActivePresetProfile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ACTIVE_PRESET_PROFILE`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverridePercentTmpFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_PERCENT_TMP_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverrideRampDownHystVal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_VAL`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverrideRampDownRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_RATE`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverrideRampUpRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_UP_RATE`).
- Added: `pkg nvml, const FieldPwrSmoothingAppliedTmpCeil` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_APPLIED_TMP_CEIL`).
- Added: `pkg nvml, const FieldPwrSmoothingAppliedTmpFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_APPLIED_TMP_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ENABLED`).
- Added: `pkg nvml, const FieldPwrSmoothingHwCircuitryPercentLifetimeRemaining` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_HW_CIRCUITRY_PERCENT_LIFETIME_REMAINING`).
- Added: `pkg nvml, const FieldPwrSmoothingImmRampDownEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_IMM_RAMP_DOWN_ENABLED`).
- Added: `pkg nvml, const FieldPwrSmoothingMaxNumPresetProfiles` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_MAX_NUM_PRESET_PROFILES`).
- Added: `pkg nvml, const FieldPwrSmoothingMaxPercentTmpFloorSetting` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_MAX_PERCENT_TMP_FLOOR_SETTING`).
- Added: `pkg nvml, const FieldPwrSmoothingMinPercentTmpFloorSetting` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_MIN_PERCENT_TMP_FLOOR_SETTING`).
- Added: `pkg nvml, const FieldPwrSmoothingPrivLvl` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PRIV_LVL`).
- Added: `pkg nvml, const FieldPwrSmoothingProfilePercentTmpFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_PERCENT_TMP_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingProfileRampDownHystVal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_VAL`).
- Added: `pkg nvml, const FieldPwrSmoothingProfileRampDownRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_DOWN_RATE`).
- Added: `pkg nvml, const FieldPwrSmoothingProfileRampUpRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_RAMP_UP_RATE`).
- Added: `pkg nvml, const GpuFabricHealthMaskAccessTimeoutRecoveryFalse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ACCESS_TIMEOUT_RECOVERY_FALSE`).
- Added: `pkg nvml, const GpuFabricHealthMaskAccessTimeoutRecoveryNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ACCESS_TIMEOUT_RECOVERY_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskAccessTimeoutRecoveryTrue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ACCESS_TIMEOUT_RECOVERY_TRUE`).
- Added: `pkg nvml, const GpuFabricHealthMaskRouteRecoveryFalse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ROUTE_RECOVERY_FALSE`).
- Added: `pkg nvml, const GpuFabricHealthMaskRouteRecoveryNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ROUTE_RECOVERY_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskRouteRecoveryTrue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ROUTE_RECOVERY_TRUE`).
- Added: `pkg nvml, const GpuFabricHealthMaskRouteUnhealthyFalse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ROUTE_UNHEALTHY_FALSE`).
- Added: `pkg nvml, const GpuFabricHealthMaskRouteUnhealthyNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ROUTE_UNHEALTHY_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskRouteUnhealthyTrue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_ROUTE_UNHEALTHY_TRUE`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftAccessTimeoutRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_ACCESS_TIMEOUT_RECOVERY`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftRouteRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_ROUTE_RECOVERY`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftRouteUnhealthy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_ROUTE_UNHEALTHY`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthAccessTimeoutRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_ACCESS_TIMEOUT_RECOVERY`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthRouteRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_ROUTE_RECOVERY`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthRouteUnhealthy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_ROUTE_UNHEALTHY`).
- Added: `pkg nvml, const GpuInstanceProfile1SliceGfx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_1_SLICE_GFX`).
- Added: `pkg nvml, const GpuInstanceProfile2SliceGfx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_2_SLICE_GFX`).
- Added: `pkg nvml, const GpuInstanceProfile4SliceGfx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_4_SLICE_GFX`).
- Added: `pkg nvml, const GpuInstanceProfileCapsGfx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_CAPS_GFX`).
- Added: `pkg nvml, const GpuInstanceProfileCapsP2P` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_CAPS_P2P`).
- Added: `pkg nvml, const GpuRecoveryActionDrainAndReset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_DRAIN_AND_RESET`).
- Added: `pkg nvml, const GpuRecoveryActionDrainP2P` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_DRAIN_P2P`).
- Added: `pkg nvml, const GpuRecoveryActionGpuReset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_GPU_RESET`).
- Added: `pkg nvml, const GpuRecoveryActionNodeReboot` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_NODE_REBOOT`).
- Added: `pkg nvml, const GpuRecoveryActionNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_NONE`).
- Added: `pkg nvml, const InforomDen` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_INFOROM_DEN`).
- Added: `pkg nvml, const N255MaskBitsPerElem` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_255_MASK_BITS_PER_ELEM`).
- Added: `pkg nvml, const N255MaskNumElems` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_255_MASK_NUM_ELEMS`).
- Added: `pkg nvml, const NvlinkBerExpShift` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_BER_EXP_SHIFT`).
- Added: `pkg nvml, const NvlinkBerExpWidth` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_BER_EXP_WIDTH`).
- Added: `pkg nvml, const NvlinkBerMantissaShift` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_BER_MANTISSA_SHIFT`).
- Added: `pkg nvml, const NvlinkBerMantissaWidth` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_BER_MANTISSA_WIDTH`).
- Added: `pkg nvml, const NvlinkStateActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_STATE_ACTIVE`).
- Added: `pkg nvml, const NvlinkStateInactive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_STATE_INACTIVE`).
- Added: `pkg nvml, const NvlinkStateSleep` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_STATE_SLEEP`).
- Added: `pkg nvml, const NvlinkTotalSupportedBwModes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_TOTAL_SUPPORTED_BW_MODES`).
- Added: `pkg nvml, const NvlinkVersion10` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_1_0`).
- Added: `pkg nvml, const NvlinkVersion20` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_2_0`).
- Added: `pkg nvml, const NvlinkVersion22` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_2_2`).
- Added: `pkg nvml, const NvlinkVersion30` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_3_0`).
- Added: `pkg nvml, const NvlinkVersion31` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_3_1`).
- Added: `pkg nvml, const NvlinkVersion40` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_4_0`).
- Added: `pkg nvml, const NvlinkVersion50` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_5_0`).
- Added: `pkg nvml, const NvlinkVersionInvalid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_INVALID`).
- Added: `pkg nvml, const PerfModesBufferSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_MODES_BUFFER_SIZE`).
- Added: `pkg nvml, const PowerProfileBalanced` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_BALANCED`).
- Added: `pkg nvml, const PowerProfileCompute` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_COMPUTE`).
- Added: `pkg nvml, const PowerProfileDcpcie` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_DCPCIE`).
- Added: `pkg nvml, const PowerProfileHmmaDense` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_HMMA_DENSE`).
- Added: `pkg nvml, const PowerProfileHmmaSparse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_HMMA_SPARSE`).
- Added: `pkg nvml, const PowerProfileHpc` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_HPC`).
- Added: `pkg nvml, const PowerProfileLlmInference` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_LLM_INFERENCE`).
- Added: `pkg nvml, const PowerProfileLlmTraining` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_LLM_TRAINING`).
- Added: `pkg nvml, const PowerProfileMaxP` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MAX_P`).
- Added: `pkg nvml, const PowerProfileMaxQ` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MAX_Q`).
- Added: `pkg nvml, const PowerProfileMemoryBound` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MEMORY_BOUND`).
- Added: `pkg nvml, const PowerProfileMig` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MIG`).
- Added: `pkg nvml, const PowerProfileNetwork` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_NETWORK`).
- Added: `pkg nvml, const PowerProfileRbm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_RBM`).
- Added: `pkg nvml, const PowerProfileSyncBalanced` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_SYNC_BALANCED`).
- Added: `pkg nvml, const PowerSmoothingAdminOverrideNotSet` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_ADMIN_OVERRIDE_NOT_SET`).
- Added: `pkg nvml, const PowerSmoothingMaxNumProfiles` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_MAX_NUM_PROFILES`).
- Added: `pkg nvml, const PowerSmoothingNumProfileParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_NUM_PROFILE_PARAMS`).
- Added: `pkg nvml, const PowerSmoothingProfileParamPercentTmpFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_PERCENT_TMP_FLOOR`).
- Added: `pkg nvml, const PowerSmoothingProfileParamRampDownHysteresis` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_RAMP_DOWN_HYSTERESIS`).
- Added: `pkg nvml, const PowerSmoothingProfileParamRampDownRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_RAMP_DOWN_RATE`).
- Added: `pkg nvml, const PowerSmoothingProfileParamRampUpRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_RAMP_UP_RATE`).
- Added: `pkg nvml, const ThermalCoolerSignalCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_SIGNAL_COUNT`).
- Added: `pkg nvml, const ThermalCoolerSignalNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_SIGNAL_NONE`).
- Added: `pkg nvml, const ThermalCoolerSignalToggle` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_SIGNAL_TOGGLE`).
- Added: `pkg nvml, const ThermalCoolerSignalVariable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_SIGNAL_VARIABLE`).
- Added: `pkg nvml, const ThermalCoolerTargetGpu` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_TARGET_GPU`).
- Added: `pkg nvml, const ThermalCoolerTargetGpuRelated` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_TARGET_GPU_RELATED`).
- Added: `pkg nvml, const ThermalCoolerTargetMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_TARGET_MEMORY`).
- Added: `pkg nvml, const ThermalCoolerTargetNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_TARGET_NONE`).
- Added: `pkg nvml, const ThermalCoolerTargetPowerSupply` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_THERMAL_COOLER_TARGET_POWER_SUPPLY`).
- Added: `pkg nvml, const VgpuPgpuHeterogeneousMode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VGPU_PGPU_HETEROGENEOUS_MODE`).
- Added: `pkg nvml, const VgpuPgpuHomogeneousMode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VGPU_PGPU_HOMOGENEOUS_MODE`).
- Added: `pkg nvml, const WorkloadPowerMaxProfiles` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_WORKLOAD_POWER_MAX_PROFILES`).
- Added: `pkg nvml, method (Device) CoolerInfo(*CoolerInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetCoolerInfo`); check `HasDeviceGetCoolerInfo`.
- Added: `pkg nvml, method (Device) CurrentClockFreqs(*DeviceCurrentClockFreqs) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetCurrentClockFreqs`); check `HasDeviceGetCurrentClockFreqs`.
- Added: `pkg nvml, method (Device) DramEncryptionMode(*DramEncryptionInfo, *DramEncryptionInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetDramEncryptionMode`); check `HasDeviceGetDramEncryptionMode`.
- Added: `pkg nvml, method (Device) FanSpeedRPM(*FanSpeedInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetFanSpeedRPM`); check `HasDeviceGetFanSpeedRPM`.
- Added: `pkg nvml, method (Device) MarginTemperature() (MarginTemperature, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetMarginTemperature`); check `HasDeviceGetMarginTemperature`.
- Added: `pkg nvml, method (Device) NvlinkBwMode(*NvlinkGetBwMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvlinkBwMode`); check `HasDeviceGetNvlinkBwMode`.
- Added: `pkg nvml, method (Device) NvlinkSupportedBwModes(*NvlinkSupportedBwModes) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvlinkSupportedBwModes`); check `HasDeviceGetNvlinkSupportedBwModes`.
- Added: `pkg nvml, method (Device) PerformanceModes(*DevicePerfModes) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPerformanceModes`); check `HasDeviceGetPerformanceModes`.
- Added: `pkg nvml, method (Device) PlatformInfo(*PlatformInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPlatformInfo`); check `HasDeviceGetPlatformInfo`.
- Added: `pkg nvml, method (Device) PowerSmoothingActivatePresetProfile(*PowerSmoothingProfile) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerSmoothingActivatePresetProfile`); check `HasDevicePowerSmoothingActivatePresetProfile`.
- Added: `pkg nvml, method (Device) PowerSmoothingSetState(*PowerSmoothingState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerSmoothingSetState`); check `HasDevicePowerSmoothingSetState`.
- Added: `pkg nvml, method (Device) PowerSmoothingUpdatePresetProfileParam(*PowerSmoothingProfile) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerSmoothingUpdatePresetProfileParam`); check `HasDevicePowerSmoothingUpdatePresetProfileParam`.
- Added: `pkg nvml, method (Device) SetDramEncryptionMode(*DramEncryptionInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetDramEncryptionMode`); check `HasDeviceSetDramEncryptionMode`.
- Added: `pkg nvml, method (Device) SetNvlinkBwMode(*NvlinkSetBwMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetNvlinkBwMode`); check `HasDeviceSetNvlinkBwMode`.
- Added: `pkg nvml, method (Device) TemperatureV(*Temperature) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetTemperatureV`); check `HasDeviceGetTemperatureV`.
- Buffer wrapper available: `pkg nvml, method (Device) VgpuTypeCreatablePlacementsWithV2Buffer(VgpuTypeId, *VgpuPlacementList) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuTypeCreatablePlacements`); physical entry introduced in CUDA 12.4; buffer `nvmlVgpuPlacementList_v2_t` introduced in CUDA 12.8; check `HasDeviceGetVgpuTypeCreatablePlacements`.
- Buffer wrapper available: `pkg nvml, method (Device) VgpuTypeSupportedPlacementsWithV2Buffer(VgpuTypeId, *VgpuPlacementList) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuTypeSupportedPlacements`); physical entry introduced in CUDA 12.4; buffer `nvmlVgpuPlacementList_v2_t` introduced in CUDA 12.8; check `HasDeviceGetVgpuTypeSupportedPlacements`.
- Added: `pkg nvml, method (Device) WorkloadPowerProfileClearRequestedProfiles(*WorkloadPowerProfileRequestedProfiles) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileClearRequestedProfiles`); check `HasDeviceWorkloadPowerProfileClearRequestedProfiles`.
- Added: `pkg nvml, method (Device) WorkloadPowerProfileGetCurrentProfiles(*WorkloadPowerProfileCurrentProfiles) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileGetCurrentProfiles`); check `HasDeviceWorkloadPowerProfileGetCurrentProfiles`.
- Added: `pkg nvml, method (Device) WorkloadPowerProfileGetProfilesInfo(*WorkloadPowerProfileProfilesInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileGetProfilesInfo`); check `HasDeviceWorkloadPowerProfileGetProfilesInfo`.
- Added: `pkg nvml, method (Device) WorkloadPowerProfileSetRequestedProfiles(*WorkloadPowerProfileRequestedProfiles) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileSetRequestedProfiles`); check `HasDeviceWorkloadPowerProfileSetRequestedProfiles`.
- Added: `pkg nvml, method (VgpuInstance) RuntimeStateSize() (VgpuRuntimeState, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceGetRuntimeStateSize`); check `HasVgpuInstanceGetRuntimeStateSize`.
- Added: `pkg nvml, type CoolerControl int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerControl_t`).
- Added: `pkg nvml, type CoolerInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerInfo_v1_t`).
- Added: `pkg nvml, type CoolerInfo struct, Index uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerInfo_v1_t.index`).
- Added: `pkg nvml, type CoolerInfo struct, SignalType CoolerControl` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerInfo_v1_t.signalType`).
- Added: `pkg nvml, type CoolerInfo struct, Target CoolerTarget` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerInfo_v1_t.target`).
- Added: `pkg nvml, type CoolerInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerInfo_v1_t.version`).
- Added: `pkg nvml, type CoolerTarget int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoolerTarget_t`).
- Added: `pkg nvml, type DeviceCurrentClockFreqs struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceCurrentClockFreqs_v1_t`).
- Added: `pkg nvml, type DeviceCurrentClockFreqs struct, Str [2048]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceCurrentClockFreqs_v1_t.str`).
- Added: `pkg nvml, type DeviceCurrentClockFreqs struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceCurrentClockFreqs_v1_t.version`).
- Added: `pkg nvml, type DeviceGpuRecoveryAction int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGpuRecoveryAction_t`).
- Added: `pkg nvml, type DevicePerfModes struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePerfModes_v1_t`).
- Added: `pkg nvml, type DevicePerfModes struct, Str [2048]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePerfModes_v1_t.str`).
- Added: `pkg nvml, type DevicePerfModes struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePerfModes_v1_t.version`).
- Added: `pkg nvml, type DramEncryptionInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDramEncryptionInfo_v1_t`).
- Added: `pkg nvml, type DramEncryptionInfo struct, EncryptionState EnableState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDramEncryptionInfo_v1_t.encryptionState`).
- Added: `pkg nvml, type DramEncryptionInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDramEncryptionInfo_v1_t.version`).
- Added: `pkg nvml, type FanSpeedInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlFanSpeedInfo_v1_t`).
- Added: `pkg nvml, type FanSpeedInfo struct, Fan uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlFanSpeedInfo_v1_t.fan`).
- Added: `pkg nvml, type FanSpeedInfo struct, Speed uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlFanSpeedInfo_v1_t.speed`).
- Added: `pkg nvml, type FanSpeedInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlFanSpeedInfo_v1_t.version`).
- Added: `pkg nvml, type MarginTemperature struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlMarginTemperature_v1_t`).
- Added: `pkg nvml, type MarginTemperature struct, MarginTemperature int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlMarginTemperature_v1_t.marginTemperature`).
- Added: `pkg nvml, type MarginTemperature struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlMarginTemperature_v1_t.version`).
- Added: `pkg nvml, type Mask255 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlMask255_t`).
- Added: `pkg nvml, type Mask255 struct, Mask [8]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlMask255_t.mask`).
- Added: `pkg nvml, type NvlinkGetBwMode struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetBwMode_v1_t`).
- Added: `pkg nvml, type NvlinkGetBwMode struct, BIsBest uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetBwMode_v1_t.bIsBest`).
- Added: `pkg nvml, type NvlinkGetBwMode struct, BwMode uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetBwMode_v1_t.bwMode`).
- Added: `pkg nvml, type NvlinkGetBwMode struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetBwMode_v1_t.version`).
- Added: `pkg nvml, type NvlinkSetBwMode struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwMode_v1_t`).
- Added: `pkg nvml, type NvlinkSetBwMode struct, BSetBest uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwMode_v1_t.bSetBest`).
- Added: `pkg nvml, type NvlinkSetBwMode struct, BwMode uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwMode_v1_t.bwMode`).
- Added: `pkg nvml, type NvlinkSetBwMode struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwMode_v1_t.version`).
- Added: `pkg nvml, type NvlinkSupportedBwModes struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSupportedBwModes_v1_t`).
- Added: `pkg nvml, type NvlinkSupportedBwModes struct, BwModes [23]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSupportedBwModes_v1_t.bwModes`).
- Added: `pkg nvml, type NvlinkSupportedBwModes struct, TotalBwModes uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSupportedBwModes_v1_t.totalBwModes`).
- Added: `pkg nvml, type NvlinkSupportedBwModes struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSupportedBwModes_v1_t.version`).
- Added: `pkg nvml, type NvlinkVersion int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkVersion_t`).
- Added: `pkg nvml, type PlatformInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t`).
- Added: `pkg nvml, type PlatformInfo struct, ChassisSerialNumber [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.chassisSerialNumber`).
- Added: `pkg nvml, type PlatformInfo struct, HostId uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.hostId`).
- Added: `pkg nvml, type PlatformInfo struct, IbGuid [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.ibGuid`).
- Added: `pkg nvml, type PlatformInfo struct, ModuleId uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.moduleId`).
- Added: `pkg nvml, type PlatformInfo struct, PeerType uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.peerType`).
- Added: `pkg nvml, type PlatformInfo struct, SlotNumber uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.slotNumber`).
- Added: `pkg nvml, type PlatformInfo struct, TrayIndex uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.trayIndex`).
- Added: `pkg nvml, type PlatformInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v2_t.version`).
- Added: `pkg nvml, type PlatformInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t`).
- Added: `pkg nvml, type PlatformInfoV1 struct, ChassisPhysicalSlotNumber uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.chassisPhysicalSlotNumber`).
- Added: `pkg nvml, type PlatformInfoV1 struct, ComputeSlotIndex uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.computeSlotIndex`).
- Added: `pkg nvml, type PlatformInfoV1 struct, IbGuid [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.ibGuid`).
- Added: `pkg nvml, type PlatformInfoV1 struct, ModuleId uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.moduleId`).
- Added: `pkg nvml, type PlatformInfoV1 struct, NodeIndex uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.nodeIndex`).
- Added: `pkg nvml, type PlatformInfoV1 struct, PeerType uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.peerType`).
- Added: `pkg nvml, type PlatformInfoV1 struct, RackGuid [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.rackGuid`).
- Added: `pkg nvml, type PlatformInfoV1 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPlatformInfo_v1_t.version`).
- Added: `pkg nvml, type PowerProfileType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerProfileType_t`).
- Added: `pkg nvml, type PowerSmoothingProfile struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingProfile_v1_t`).
- Added: `pkg nvml, type PowerSmoothingProfile struct, ParamId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingProfile_v1_t.paramId`).
- Added: `pkg nvml, type PowerSmoothingProfile struct, ProfileId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingProfile_v1_t.profileId`).
- Added: `pkg nvml, type PowerSmoothingProfile struct, Value float64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingProfile_v1_t.value`).
- Added: `pkg nvml, type PowerSmoothingProfile struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingProfile_v1_t.version`).
- Added: `pkg nvml, type PowerSmoothingState struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingState_v1_t`).
- Added: `pkg nvml, type PowerSmoothingState struct, State EnableState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingState_v1_t.state`).
- Added: `pkg nvml, type PowerSmoothingState struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerSmoothingState_v1_t.version`).
- Added: `pkg nvml, type Temperature struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlTemperature_v1_t`).
- Added: `pkg nvml, type Temperature struct, SensorType TemperatureSensors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlTemperature_v1_t.sensorType`).
- Added: `pkg nvml, type Temperature struct, Temperature int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlTemperature_v1_t.temperature`).
- Added: `pkg nvml, type Temperature struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlTemperature_v1_t.version`).
- Added: `pkg nvml, type VgpuPlacementList struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v2_t`).
- Added: `pkg nvml, type VgpuPlacementList struct, Count uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v2_t.count`).
- Added: `pkg nvml, type VgpuPlacementList struct, Mode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v2_t.mode`).
- Added: `pkg nvml, type VgpuPlacementList struct, PlacementIds uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v2_t.placementIds`).
- Added: `pkg nvml, type VgpuPlacementList struct, PlacementSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v2_t.placementSize`).
- Added: `pkg nvml, type VgpuPlacementList struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuPlacementList_v2_t.version`).
- Added: `pkg nvml, type VgpuRuntimeState struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuRuntimeState_v1_t`).
- Added: `pkg nvml, type VgpuRuntimeState struct, Size uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuRuntimeState_v1_t.size`).
- Added: `pkg nvml, type VgpuRuntimeState struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuRuntimeState_v1_t.version`).
- Added: `pkg nvml, type WorkloadPowerProfileCurrentProfiles struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileCurrentProfiles_v1_t`).
- Added: `pkg nvml, type WorkloadPowerProfileCurrentProfiles struct, EnforcedProfilesMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileCurrentProfiles_v1_t.enforcedProfilesMask`).
- Added: `pkg nvml, type WorkloadPowerProfileCurrentProfiles struct, PerfProfilesMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileCurrentProfiles_v1_t.perfProfilesMask`).
- Added: `pkg nvml, type WorkloadPowerProfileCurrentProfiles struct, RequestedProfilesMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileCurrentProfiles_v1_t.requestedProfilesMask`).
- Added: `pkg nvml, type WorkloadPowerProfileCurrentProfiles struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileCurrentProfiles_v1_t.version`).
- Added: `pkg nvml, type WorkloadPowerProfileInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileInfo_v1_t`).
- Added: `pkg nvml, type WorkloadPowerProfileInfo struct, ConflictingMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileInfo_v1_t.conflictingMask`).
- Added: `pkg nvml, type WorkloadPowerProfileInfo struct, Priority uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileInfo_v1_t.priority`).
- Added: `pkg nvml, type WorkloadPowerProfileInfo struct, ProfileId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileInfo_v1_t.profileId`).
- Added: `pkg nvml, type WorkloadPowerProfileInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileInfo_v1_t.version`).
- Added: `pkg nvml, type WorkloadPowerProfileProfilesInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileProfilesInfo_v1_t`).
- Added: `pkg nvml, type WorkloadPowerProfileProfilesInfo struct, PerfProfile [255]WorkloadPowerProfileInfo` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileProfilesInfo_v1_t.perfProfile`).
- Added: `pkg nvml, type WorkloadPowerProfileProfilesInfo struct, PerfProfilesMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileProfilesInfo_v1_t.perfProfilesMask`).
- Added: `pkg nvml, type WorkloadPowerProfileProfilesInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileProfilesInfo_v1_t.version`).
- Added: `pkg nvml, type WorkloadPowerProfileRequestedProfiles struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileRequestedProfiles_v1_t`).
- Added: `pkg nvml, type WorkloadPowerProfileRequestedProfiles struct, RequestedProfilesMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileRequestedProfiles_v1_t.requestedProfilesMask`).
- Added: `pkg nvml, type WorkloadPowerProfileRequestedProfiles struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileRequestedProfiles_v1_t.version`).

### nvrtc

Component version: `12.8.93`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `992f5e4d95cb499f41e442245efa877dbd60c711451afe680a26700d61eb3843`.

- Added: `pkg nvrtc, const ErrCancelled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVRTC_ERROR_CANCELLED`).
- Added: `pkg nvrtc, const ErrNoPchCreateAttempted` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED`).
- Added: `pkg nvrtc, const ErrPchCreate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVRTC_ERROR_PCH_CREATE`).
- Added: `pkg nvrtc, const ErrPchCreateHeapExhausted` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED`).
- Added: `pkg nvrtc, func GetPCHHeapSize() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetPCHHeapSize`); check `HasGetPCHHeapSize`.
- Added: `pkg nvrtc, func SetPCHHeapSize(uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcSetPCHHeapSize`); check `HasSetPCHHeapSize`.
- Added: `pkg nvrtc, method (Program) PCHCreateStatus() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetPCHCreateStatus`); check `HasGetPCHCreateStatus`.
- Added: `pkg nvrtc, method (Program) PCHHeapSizeRequired() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetPCHHeapSizeRequired`); check `HasGetPCHHeapSizeRequired`.
- Added: `pkg nvrtc, method (Program) SetFlowCallback(uintptr, uintptr) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcSetFlowCallback`); check `HasSetFlowCallback`.
- Added: `pkg nvrtc, option --create-pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--create-pch`).
- Added: `pkg nvrtc, option --device-float128` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--device-float128`).
- Added: `pkg nvrtc, option --fdevice-time-trace` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--fdevice-time-trace`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_100` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_100`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_100a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_100a`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_100` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_100`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_100a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_100a`).
- Added: `pkg nvrtc, option --instantiate-templates-in-pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--instantiate-templates-in-pch`).
- Added: `pkg nvrtc, option --instantiate-templates-in-pch=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--instantiate-templates-in-pch=false`).
- Added: `pkg nvrtc, option --instantiate-templates-in-pch=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--instantiate-templates-in-pch=true`).
- Added: `pkg nvrtc, option --pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--pch`).
- Added: `pkg nvrtc, option --pch-dir` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--pch-dir`).
- Added: `pkg nvrtc, option --pch-messages` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--pch-messages`).
- Added: `pkg nvrtc, option --pch-messages=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--pch-messages=false`).
- Added: `pkg nvrtc, option --pch-messages=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--pch-messages=true`).
- Added: `pkg nvrtc, option --pch-verbose` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--pch-verbose`).
- Added: `pkg nvrtc, option --pch-verbose=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--pch-verbose=false`).
- Added: `pkg nvrtc, option --pch-verbose=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--pch-verbose=true`).
- Added: `pkg nvrtc, option --use-pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--use-pch`).
- Added: `pkg nvrtc, option -arch=compute_100` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_100`).
- Added: `pkg nvrtc, option -arch=compute_100a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_100a`).
- Added: `pkg nvrtc, option -arch=sm_100` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_100`).
- Added: `pkg nvrtc, option -arch=sm_100a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_100a`).
- Added: `pkg nvrtc, option -create-pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-create-pch`).
- Added: `pkg nvrtc, option -device-float128` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-device-float128`).
- Added: `pkg nvrtc, option -fdevice-time-trace` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-fdevice-time-trace`).
- Added: `pkg nvrtc, option -instantiate-templates-in-pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-instantiate-templates-in-pch`).
- Added: `pkg nvrtc, option -instantiate-templates-in-pch=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-instantiate-templates-in-pch=false`).
- Added: `pkg nvrtc, option -instantiate-templates-in-pch=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-instantiate-templates-in-pch=true`).
- Added: `pkg nvrtc, option -pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-pch`).
- Added: `pkg nvrtc, option -pch-dir` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-pch-dir`).
- Added: `pkg nvrtc, option -pch-messages` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-pch-messages`).
- Added: `pkg nvrtc, option -pch-messages=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-pch-messages=false`).
- Added: `pkg nvrtc, option -pch-messages=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-pch-messages=true`).
- Added: `pkg nvrtc, option -pch-verbose` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-pch-verbose`).
- Added: `pkg nvrtc, option -pch-verbose=false` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-pch-verbose=false`).
- Added: `pkg nvrtc, option -pch-verbose=true` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-pch-verbose=true`).
- Added: `pkg nvrtc, option -use-pch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-use-pch`).

### nvvm

Component version: `12.8.93`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3`.

- Added: `pkg nvvm, const ErrCancelled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVVM_ERROR_CANCELLED`).

### sanitizer

Component version: `12.8.93`. Source profile: `profiles/linux-x86_64/cuda-12.8.2/redistrib.json`; archive SHA256 `ae3574f052c0e06c95305962668eb1fe6ab571dfbb58b305fdb14d523bb1b240`.

No recorded API changes.

## CUDA 12.9

### cufft

Component version: `11.4.1.4`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `b0e65af59b0c2f6c8ed9f5552a9b375890855b7926ae2c0404d15dcf2565bda4`.

No recorded API changes.

### cufile

Component version: `1.14.1.1`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `7ba9834b8dc2f8cdb1710a49f3de3f627bbcd4cc1f8a754019c66c8c80fdaee7`.

- Added: `pkg cufile, const CufileParamEnvLogfilePath` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_ENV_LOGFILE_PATH`).
- Added: `pkg cufile, const CufileParamExecutionMaxIoQueueDepth` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_EXECUTION_MAX_IO_QUEUE_DEPTH`).
- Added: `pkg cufile, const CufileParamExecutionMaxIoThreads` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_EXECUTION_MAX_IO_THREADS`).
- Added: `pkg cufile, const CufileParamExecutionMaxRequestParallelism` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_EXECUTION_MAX_REQUEST_PARALLELISM`).
- Added: `pkg cufile, const CufileParamExecutionMinIoThresholdSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_EXECUTION_MIN_IO_THRESHOLD_SIZE_KB`).
- Added: `pkg cufile, const CufileParamExecutionParallelIo` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_EXECUTION_PARALLEL_IO`).
- Added: `pkg cufile, const CufileParamForceCompatMode` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_FORCE_COMPAT_MODE`).
- Added: `pkg cufile, const CufileParamForceOdirectMode` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_FORCE_ODIRECT_MODE`).
- Added: `pkg cufile, const CufileParamFsMiscApiCheckAggressive` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_FS_MISC_API_CHECK_AGGRESSIVE`).
- Added: `pkg cufile, const CufileParamLogDir` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_LOG_DIR`).
- Added: `pkg cufile, const CufileParamLoggingLevel` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_LOGGING_LEVEL`).
- Added: `pkg cufile, const CufileParamPollthresholdSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_POLLTHRESHOLD_SIZE_KB`).
- Added: `pkg cufile, const CufileParamPreferIoUring` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PREFER_IO_URING`).
- Added: `pkg cufile, const CufileParamProfileNvtx` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROFILE_NVTX`).
- Added: `pkg cufile, const CufileParamProfileStats` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROFILE_STATS`).
- Added: `pkg cufile, const CufileParamPropertiesAllowCompatMode` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE`).
- Added: `pkg cufile, const CufileParamPropertiesAllowSystemMemory` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_ALLOW_SYSTEM_MEMORY`).
- Added: `pkg cufile, const CufileParamPropertiesBatchIoTimeoutMs` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_BATCH_IO_TIMEOUT_MS`).
- Added: `pkg cufile, const CufileParamPropertiesIoBatchsize` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_IO_BATCHSIZE`).
- Added: `pkg cufile, const CufileParamPropertiesMaxDeviceCacheSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_MAX_DEVICE_CACHE_SIZE_KB`).
- Added: `pkg cufile, const CufileParamPropertiesMaxDevicePinnedMemSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_MAX_DEVICE_PINNED_MEM_SIZE_KB`).
- Added: `pkg cufile, const CufileParamPropertiesMaxDirectIoSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_MAX_DIRECT_IO_SIZE_KB`).
- Added: `pkg cufile, const CufileParamPropertiesPerBufferCacheSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_PER_BUFFER_CACHE_SIZE_KB`).
- Added: `pkg cufile, const CufileParamPropertiesUsePollMode` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_USE_POLL_MODE`).
- Added: `pkg cufile, const CufileParamSkipTopologyDetection` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_SKIP_TOPOLOGY_DETECTION`).
- Added: `pkg cufile, const CufileParamStreamMemopsBypass` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_STREAM_MEMOPS_BYPASS`).
- Added: `pkg cufile, const CufileParamUsePcip2pdma` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_USE_PCIP2PDMA`).
- Added: `pkg cufile, const ScatefsSupported` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_SCATEFS_SUPPORTED`).
- Added: `pkg cufile, func GetParameterBool(CUFileBoolConfigParameter) (bool, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetParameterBool`); check `HasGetParameterBool`.
- Added: `pkg cufile, func GetParameterSizeT(CUFileSizeTConfigParameter) (uint, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetParameterSizeT`); check `HasGetParameterSizeT`.
- Added: `pkg cufile, func GetParameterString(CUFileStringConfigParameter, *uint8, int32) error` [Go targets: linux-amd64,linux-arm64] (`cuFileGetParameterString`); check `HasGetParameterString`.
- Added: `pkg cufile, func SetParameterBool(CUFileBoolConfigParameter, bool) error` [Go targets: linux-amd64,linux-arm64] (`cuFileSetParameterBool`); check `HasSetParameterBool`.
- Added: `pkg cufile, func SetParameterSizeT(CUFileSizeTConfigParameter, uint) error` [Go targets: linux-amd64,linux-arm64] (`cuFileSetParameterSizeT`); check `HasSetParameterSizeT`.
- Added: `pkg cufile, func SetParameterString(CUFileStringConfigParameter, *uint8) error` [Go targets: linux-amd64,linux-arm64] (`cuFileSetParameterString`); check `HasSetParameterString`.
- Added: `pkg cufile, type CUFileBoolConfigParameter int32` [Go targets: linux-amd64,linux-arm64] (`CUFileBoolConfigParameter_t`).
- Added: `pkg cufile, type CUFileSizeTConfigParameter int32` [Go targets: linux-amd64,linux-arm64] (`CUFileSizeTConfigParameter_t`).
- Added: `pkg cufile, type CUFileStringConfigParameter int32` [Go targets: linux-amd64,linux-arm64] (`CUFileStringConfigParameter_t`).

### cupti

Component version: `12.9.79`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `f779a24e8f0177b4ce45cbf118cb470139fb5107858df96689d0a0aa01f0fba1`.

No recorded API changes.

### curand

Component version: `10.3.10.19`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `48281b4caadb1cf790d44ac76b23c77d06f474c0b1799814f314aafec9258ad6`.

No recorded API changes.

### cusparse

Component version: `12.5.10.65`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `a83415dcd3e1183afe363d4740f9f0309cfe560c6c08016c2a61468304f4b848`.

No recorded API changes.

### driver

CUDA 12.9 (driver r575).

Component version: `12.9.79`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99`.

- Added: `pkg driver, const CigDataTypeNvBlob` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CIG_DATA_TYPE_NV_BLOB`).
- Added: `pkg driver, const DevAttrHostNumaMemoryPoolsSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_MEMORY_POOLS_SUPPORTED`).
- Added: `pkg driver, const DevAttrHostNumaVirtualMemoryManagementSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`).
- Added: `pkg driver, const DevAttrVulkanCigSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED`).
- Added: `pkg driver, const GraphChildGraphOwnershipClone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE`).
- Added: `pkg driver, const GraphChildGraphOwnershipMove` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE`).
- Added: `pkg driver, const LogLevelError` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOG_LEVEL_ERROR`).
- Added: `pkg driver, const LogLevelWarning` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOG_LEVEL_WARNING`).
- Added: `pkg driver, const MemDecompressAlgorithmLZ4` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_DECOMPRESS_ALGORITHM_LZ4`).
- Added: `pkg driver, const TargetCompute100F` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_100F`).
- Added: `pkg driver, const TargetCompute103` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_103`).
- Added: `pkg driver, const TargetCompute103A` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_103A`).
- Added: `pkg driver, const TargetCompute103F` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_103F`).
- Added: `pkg driver, const TargetCompute120F` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_120F`).
- Added: `pkg driver, const TargetCompute121` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_121`).
- Added: `pkg driver, const TargetCompute121A` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_121A`).
- Added: `pkg driver, const TargetCompute121F` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_121F`).
- Added: `pkg driver, func LogsCurrent(uint32) (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogsCurrent`); check `HasLogsCurrent`.
- Added: `pkg driver, func LogsDumpToFile(*uint32, string, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogsDumpToFile`); check `HasLogsDumpToFile`.
- Added: `pkg driver, func LogsDumpToMemory(*uint32, *uint8, *uint, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogsDumpToMemory`); check `HasLogsDumpToMemory`.
- Added: `pkg driver, func LogsRegisterCallback(uintptr, uintptr) (LogsCallbackHandle, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogsRegisterCallback`); check `HasLogsRegisterCallback`.
- Added: `pkg driver, method (*LogsCallbackHandle) Close() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogsUnregisterCallback`); check `HasLogsUnregisterCallback`.
- Added: `pkg driver, type ChildGraphNodeParams struct, Ownership GraphChildGraphNodeOwnership` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_CHILD_GRAPH_NODE_PARAMS.ownership`).
- Added: `pkg driver, type GraphChildGraphNodeOwnership int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphChildGraphNodeOwnership`).
- Added: `pkg driver, type LogLevel int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogLevel`).
- Added: `pkg driver, type LogsCallback func(uintptr, LogLevel, uintptr, uint)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogsCallback`).
- Added: `pkg driver, type LogsCallbackHandle uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogsCallbackHandle`).

### nvfatbin

Component version: `12.9.82`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `315be969a303437329bf72d7141babed024fc54f90a10aa748b03be8f826d57b`.

No recorded API changes.

### nvjitlink

Component version: `12.9.86`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `392cac3144b52ba14900bc7259ea6405ae6da88a8c704eab9bbbcc9ba4824b07`.

No recorded API changes.

### nvml

CUDA 12.9 (driver r575).

Component version: `12.9.79`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `1ad0866dbfff6a9e2661f5348e4ca4c2a4e40882b90014ab127f2734856ecccb`.

- Added: `pkg nvml, const C2CPowerStateFullPower` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_C2C_POWER_STATE_FULL_POWER`).
- Added: `pkg nvml, const C2CPowerStateLowPower` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_C2C_POWER_STATE_LOW_POWER`).
- Added: `pkg nvml, const DeviceUuidAsciiLen` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_UUID_ASCII_LEN`).
- Added: `pkg nvml, const DeviceUuidBinaryLen` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_UUID_BINARY_LEN`).
- Added: `pkg nvml, const DeviceVgpuCapMigTimeslicingEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_MIG_TIMESLICING_ENABLED`).
- Added: `pkg nvml, const DeviceVgpuCapMigTimeslicingSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_MIG_TIMESLICING_SUPPORTED`).
- Added: `pkg nvml, const FieldDevC2CLinkErrorIntr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_C2C_LINK_ERROR_INTR`).
- Added: `pkg nvml, const FieldDevC2CLinkErrorReplay` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_C2C_LINK_ERROR_REPLAY`).
- Added: `pkg nvml, const FieldDevC2CLinkErrorReplayB2B` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_C2C_LINK_ERROR_REPLAY_B2B`).
- Added: `pkg nvml, const FieldDevC2CLinkPowerState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_C2C_LINK_POWER_STATE`).
- Added: `pkg nvml, const FieldDevClocksEventReasonHwPowerBrakeSlowdown` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN`).
- Added: `pkg nvml, const FieldDevClocksEventReasonHwThermSlowdown` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN`).
- Added: `pkg nvml, const FieldDevClocksEventReasonSwThermSlowdown` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN`).
- Added: `pkg nvml, const FieldDevPowerSyncBalancingAf` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_POWER_SYNC_BALANCING_AF`).
- Added: `pkg nvml, const FieldDevPowerSyncBalancingFreq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_POWER_SYNC_BALANCING_FREQ`).
- Added: `pkg nvml, const GpmMetricC2CDataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CDataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink0DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK0_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink0DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK0_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink0TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK0_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink0TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK0_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink10DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK10_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink10DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK10_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink10TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK10_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink10TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK10_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink11DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK11_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink11DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK11_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink11TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK11_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink11TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK11_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink12DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK12_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink12DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK12_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink12TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK12_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink12TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK12_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink13DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK13_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink13DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK13_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink13TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK13_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink13TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK13_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink1DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK1_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink1DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK1_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink1TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK1_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink1TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK1_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink2DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK2_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink2DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK2_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink2TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK2_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink2TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK2_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink3DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK3_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink3DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK3_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink3TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK3_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink3TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK3_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink4DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK4_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink4DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK4_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink4TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK4_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink4TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK4_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink5DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK5_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink5DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK5_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink5TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK5_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink5TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK5_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink6DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK6_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink6DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK6_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink6TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK6_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink6TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK6_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink7DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK7_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink7DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK7_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink7TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK7_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink7TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK7_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink8DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK8_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink8DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK8_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink8TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK8_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink8TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK8_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink9DataRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK9_DATA_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink9DataTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK9_DATA_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink9TotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK9_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CLink9TotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_LINK9_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CTotalRxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_TOTAL_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricC2CTotalTxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_C2C_TOTAL_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricDramCacheHit` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_DRAM_CACHE_HIT`).
- Added: `pkg nvml, const GpmMetricDramCacheMiss` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_DRAM_CACHE_MISS`).
- Added: `pkg nvml, const GpmMetricGR0CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR0_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR0CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR0_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR0CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR0_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR0CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR0_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR0CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR0_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR1CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR1_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR1CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR1_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR1CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR1_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR1CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR1_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR1CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR1_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR2CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR2_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR2CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR2_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR2CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR2_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR2CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR2_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR2CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR2_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR3CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR3_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR3CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR3_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR3CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR3_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR3CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR3_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR3CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR3_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR4CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR4_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR4CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR4_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR4CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR4_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR4CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR4_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR4CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR4_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR5CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR5_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR5CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR5_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR5CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR5_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR5CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR5_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR5CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR5_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR6CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR6_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR6CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR6_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR6CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR6_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR6CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR6_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR6CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR6_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricGR7CtxswActivePct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR7_CTXSW_ACTIVE_PCT`).
- Added: `pkg nvml, const GpmMetricGR7CtxswCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR7_CTXSW_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricGR7CtxswCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR7_CTXSW_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpmMetricGR7CtxswCyclesPerReq` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR7_CTXSW_CYCLES_PER_REQ`).
- Added: `pkg nvml, const GpmMetricGR7CtxswRequests` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_GR7_CTXSW_REQUESTS`).
- Added: `pkg nvml, const GpmMetricHostmemCacheHit` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_HOSTMEM_CACHE_HIT`).
- Added: `pkg nvml, const GpmMetricHostmemCacheMiss` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_HOSTMEM_CACHE_MISS`).
- Added: `pkg nvml, const GpmMetricNvenc0Util` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVENC_0_UTIL`).
- Added: `pkg nvml, const GpmMetricNvenc1Util` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVENC_1_UTIL`).
- Added: `pkg nvml, const GpmMetricNvenc2Util` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVENC_2_UTIL`).
- Added: `pkg nvml, const GpmMetricNvenc3Util` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVENC_3_UTIL`).
- Added: `pkg nvml, const GpmMetricPeermemCacheHit` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_PEERMEM_CACHE_HIT`).
- Added: `pkg nvml, const GpmMetricPeermemCacheMiss` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_PEERMEM_CACHE_MISS`).
- Added: `pkg nvml, const GpuInstanceProfile1SliceAllMe` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_1_SLICE_ALL_ME`).
- Added: `pkg nvml, const GpuInstanceProfile1SliceNoMe` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_1_SLICE_NO_ME`).
- Added: `pkg nvml, const GpuInstanceProfile2SliceAllMe` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_2_SLICE_ALL_ME`).
- Added: `pkg nvml, const GpuInstanceProfile2SliceNoMe` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_2_SLICE_NO_ME`).
- Added: `pkg nvml, const SystemEventTypeCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventTypeCount`).
- Added: `pkg nvml, const SystemEventTypeGpuDriverBind` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventTypeGpuDriverBind`).
- Added: `pkg nvml, const SystemEventTypeGpuDriverUnbind` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventTypeGpuDriverUnbind`).
- Added: `pkg nvml, const UuidTypeAscii` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_UUID_TYPE_ASCII`).
- Added: `pkg nvml, const UuidTypeBinary` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_UUID_TYPE_BINARY`).
- Added: `pkg nvml, const UuidTypeNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_UUID_TYPE_NONE`).
- Added: `pkg nvml, const VgpuSchedulerEngineTypeGraphics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VGPU_SCHEDULER_ENGINE_TYPE_GRAPHICS`).
- Added: `pkg nvml, func NewDeviceByUUIDV(*UUID) (Device, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetHandleByUUIDV`); check `HasDeviceGetHandleByUUIDV`.
- Added: `pkg nvml, func SystemEventSetCreate(*SystemEventSetCreateRequest) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetCreate`); check `HasSystemEventSetCreate`.
- Added: `pkg nvml, func SystemEventSetFree(*SystemEventSetFreeRequest) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetFree`); check `HasSystemEventSetFree`.
- Added: `pkg nvml, func SystemEventSetWait(*SystemEventSetWaitRequest) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWait`); check `HasSystemEventSetWait`.
- Added: `pkg nvml, func SystemRegisterEvents(*SystemRegisterEventRequest) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemRegisterEvents`); check `HasSystemRegisterEvents`.
- Added: `pkg nvml, func VgpuTypeGetMaxInstancesPerGpuInstance(*VgpuTypeMaxInstance) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeGetMaxInstancesPerGpuInstance`); check `HasVgpuTypeGetMaxInstancesPerGpuInstance`.
- Added: `pkg nvml, method (GpuInstance) ActiveVgpus(*ActiveVgpuInstanceInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetActiveVgpus`); check `HasGpuInstanceGetActiveVgpus`.
- Added: `pkg nvml, method (GpuInstance) CreatableVgpus(*VgpuTypeIdInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetCreatableVgpus`); check `HasGpuInstanceGetCreatableVgpus`.
- Added: `pkg nvml, method (GpuInstance) SetVgpuHeterogeneousMode(*VgpuHeterogeneousMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceSetVgpuHeterogeneousMode`); check `HasGpuInstanceSetVgpuHeterogeneousMode`.
- Added: `pkg nvml, method (GpuInstance) SetVgpuSchedulerState(*VgpuSchedulerState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceSetVgpuSchedulerState`); check `HasGpuInstanceSetVgpuSchedulerState`.
- Added: `pkg nvml, method (GpuInstance) SetVgpuSchedulerStateV1(*VgpuSchedulerState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceSetVgpuSchedulerState`); check `HasGpuInstanceSetVgpuSchedulerStateV1`.
- Added: `pkg nvml, method (GpuInstance) VgpuHeterogeneousMode(*VgpuHeterogeneousMode) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuHeterogeneousMode`); check `HasGpuInstanceGetVgpuHeterogeneousMode`.
- Added: `pkg nvml, method (GpuInstance) VgpuSchedulerLog(*VgpuSchedulerLogInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerLog`); check `HasGpuInstanceGetVgpuSchedulerLog`.
- Added: `pkg nvml, method (GpuInstance) VgpuSchedulerLogV1(*VgpuSchedulerLogInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerLog`); check `HasGpuInstanceGetVgpuSchedulerLogV1`.
- Added: `pkg nvml, method (GpuInstance) VgpuSchedulerState(*VgpuSchedulerStateInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerState`); check `HasGpuInstanceGetVgpuSchedulerState`.
- Added: `pkg nvml, method (GpuInstance) VgpuSchedulerStateV1(*VgpuSchedulerStateInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerState`); check `HasGpuInstanceGetVgpuSchedulerStateV1`.
- Added: `pkg nvml, method (GpuInstance) VgpuTypeCreatablePlacements(*VgpuCreatablePlacementInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuTypeCreatablePlacements`); check `HasGpuInstanceGetVgpuTypeCreatablePlacements`.
- Added: `pkg nvml, type ActiveVgpuInstanceInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlActiveVgpuInstanceInfo_v1_t`).
- Added: `pkg nvml, type ActiveVgpuInstanceInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlActiveVgpuInstanceInfo_v1_t.version`).
- Added: `pkg nvml, type ActiveVgpuInstanceInfo struct, VgpuCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlActiveVgpuInstanceInfo_v1_t.vgpuCount`).
- Added: `pkg nvml, type ActiveVgpuInstanceInfo struct, VgpuInstances uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlActiveVgpuInstanceInfo_v1_t.vgpuInstances`).
- Added: `pkg nvml, type SystemEventDataV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventData_v1_t`).
- Added: `pkg nvml, type SystemEventDataV1 struct, EventType uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventData_v1_t.eventType`).
- Added: `pkg nvml, type SystemEventDataV1 struct, GpuId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventData_v1_t.gpuId`).
- Added: `pkg nvml, type SystemEventSet uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSet_t`).
- Added: `pkg nvml, type SystemEventSetCreateRequest struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetCreateRequest_v1_t`).
- Added: `pkg nvml, type SystemEventSetCreateRequest struct, Set SystemEventSet` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetCreateRequest_v1_t.set`).
- Added: `pkg nvml, type SystemEventSetCreateRequest struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetCreateRequest_v1_t.version`).
- Added: `pkg nvml, type SystemEventSetFreeRequest struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetFreeRequest_v1_t`).
- Added: `pkg nvml, type SystemEventSetFreeRequest struct, Set SystemEventSet` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetFreeRequest_v1_t.set`).
- Added: `pkg nvml, type SystemEventSetFreeRequest struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetFreeRequest_v1_t.version`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct, Data uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t.data`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct, DataSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t.dataSize`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct, NumEvent uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t.numEvent`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct, Set SystemEventSet` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t.set`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct, Timeoutms uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t.timeoutms`).
- Added: `pkg nvml, type SystemEventSetWaitRequest struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemEventSetWaitRequest_v1_t.version`).
- Added: `pkg nvml, type SystemRegisterEventRequest struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemRegisterEventRequest_v1_t`).
- Added: `pkg nvml, type SystemRegisterEventRequest struct, EventTypes uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemRegisterEventRequest_v1_t.eventTypes`).
- Added: `pkg nvml, type SystemRegisterEventRequest struct, Set SystemEventSet` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemRegisterEventRequest_v1_t.set`).
- Added: `pkg nvml, type SystemRegisterEventRequest struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemRegisterEventRequest_v1_t.version`).
- Added: `pkg nvml, type UUID struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUUID_v1_t`).
- Added: `pkg nvml, type UUID struct, Type uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUUID_v1_t.type`).
- Added: `pkg nvml, type UUID struct, Value UUIDValue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUUID_v1_t.value`).
- Added: `pkg nvml, type UUID struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUUID_v1_t.version`).
- Added: `pkg nvml, type UUIDType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUUIDType_t`).
- Added: `pkg nvml, type UUIDValue struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUUIDValue_t`).
- Added: `pkg nvml, type VgpuCreatablePlacementInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuCreatablePlacementInfo_v1_t`).
- Added: `pkg nvml, type VgpuCreatablePlacementInfo struct, Count uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuCreatablePlacementInfo_v1_t.count`).
- Added: `pkg nvml, type VgpuCreatablePlacementInfo struct, PlacementIds uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuCreatablePlacementInfo_v1_t.placementIds`).
- Added: `pkg nvml, type VgpuCreatablePlacementInfo struct, PlacementSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuCreatablePlacementInfo_v1_t.placementSize`).
- Added: `pkg nvml, type VgpuCreatablePlacementInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuCreatablePlacementInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuCreatablePlacementInfo struct, VgpuTypeId VgpuTypeId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuCreatablePlacementInfo_v1_t.vgpuTypeId`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, ArrMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.arrMode`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, EngineId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.engineId`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, EntriesCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.entriesCount`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, LogEntries [200]VgpuSchedulerLogEntry` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.logEntries`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, SchedulerParams VgpuSchedulerParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.schedulerParams`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, SchedulerPolicy uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.schedulerPolicy`).
- Added: `pkg nvml, type VgpuSchedulerLogInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuSchedulerState struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v1_t`).
- Added: `pkg nvml, type VgpuSchedulerState struct, EnableARRMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v1_t.enableARRMode`).
- Added: `pkg nvml, type VgpuSchedulerState struct, EngineId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v1_t.engineId`).
- Added: `pkg nvml, type VgpuSchedulerState struct, SchedulerParams VgpuSchedulerSetParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v1_t.schedulerParams`).
- Added: `pkg nvml, type VgpuSchedulerState struct, SchedulerPolicy uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v1_t.schedulerPolicy`).
- Added: `pkg nvml, type VgpuSchedulerState struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v1_t.version`).
- Added: `pkg nvml, type VgpuSchedulerStateInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v1_t`).
- Added: `pkg nvml, type VgpuSchedulerStateInfo struct, ArrMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v1_t.arrMode`).
- Added: `pkg nvml, type VgpuSchedulerStateInfo struct, EngineId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v1_t.engineId`).
- Added: `pkg nvml, type VgpuSchedulerStateInfo struct, SchedulerParams VgpuSchedulerParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v1_t.schedulerParams`).
- Added: `pkg nvml, type VgpuSchedulerStateInfo struct, SchedulerPolicy uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v1_t.schedulerPolicy`).
- Added: `pkg nvml, type VgpuSchedulerStateInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuTypeIdInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeIdInfo_v1_t`).
- Added: `pkg nvml, type VgpuTypeIdInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeIdInfo_v1_t.version`).
- Added: `pkg nvml, type VgpuTypeIdInfo struct, VgpuCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeIdInfo_v1_t.vgpuCount`).
- Added: `pkg nvml, type VgpuTypeIdInfo struct, VgpuTypeIds uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeIdInfo_v1_t.vgpuTypeIds`).
- Added: `pkg nvml, type VgpuTypeMaxInstance struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeMaxInstance_v1_t`).
- Added: `pkg nvml, type VgpuTypeMaxInstance struct, MaxInstancePerGI uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeMaxInstance_v1_t.maxInstancePerGI`).
- Added: `pkg nvml, type VgpuTypeMaxInstance struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeMaxInstance_v1_t.version`).
- Added: `pkg nvml, type VgpuTypeMaxInstance struct, VgpuTypeId VgpuTypeId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuTypeMaxInstance_v1_t.vgpuTypeId`).

### nvrtc

Component version: `12.9.86`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `82913658363892dbc0f2638b070476234476e06e084fed60db861cb7e161a6af`.

- Added: `pkg nvrtc, option --Ofast-compile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--Ofast-compile`).
- Added: `pkg nvrtc, option --Ofast-compile=0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--Ofast-compile=0`).
- Added: `pkg nvrtc, option --Ofast-compile=max` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--Ofast-compile=max`).
- Added: `pkg nvrtc, option --Ofast-compile=mid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--Ofast-compile=mid`).
- Added: `pkg nvrtc, option --Ofast-compile=min` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--Ofast-compile=min`).
- Added: `pkg nvrtc, option --frandom-seed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--frandom-seed`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_100f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_100f`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_101` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_101`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_101a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_101a`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_101f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_101f`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_103` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_103`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_103a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_103a`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_103f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_103f`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_120` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_120`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_120a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_120a`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_120f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_120f`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_121` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_121`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_121a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_121a`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_121f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_121f`).
- Added: `pkg nvrtc, option --gpu-architecture=compute_86` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_86`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_100f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_100f`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_101` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_101`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_101a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_101a`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_101f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_101f`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_103` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_103`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_103a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_103a`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_103f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_103f`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_120` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_120`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_120a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_120a`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_120f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_120f`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_121` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_121`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_121a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_121a`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_121f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_121f`).
- Added: `pkg nvrtc, option --gpu-architecture=sm_86` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_86`).
- Added: `pkg nvrtc, option --no-cache` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--no-cache`).
- Added: `pkg nvrtc, option -Ofc` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-Ofc`).
- Added: `pkg nvrtc, option -Ofc=0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Ofc=0`).
- Added: `pkg nvrtc, option -Ofc=max` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Ofc=max`).
- Added: `pkg nvrtc, option -Ofc=mid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Ofc=mid`).
- Added: `pkg nvrtc, option -Ofc=min` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Ofc=min`).
- Added: `pkg nvrtc, option -arch=compute_100f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_100f`).
- Added: `pkg nvrtc, option -arch=compute_101` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_101`).
- Added: `pkg nvrtc, option -arch=compute_101a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_101a`).
- Added: `pkg nvrtc, option -arch=compute_101f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_101f`).
- Added: `pkg nvrtc, option -arch=compute_103` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_103`).
- Added: `pkg nvrtc, option -arch=compute_103a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_103a`).
- Added: `pkg nvrtc, option -arch=compute_103f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_103f`).
- Added: `pkg nvrtc, option -arch=compute_120` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_120`).
- Added: `pkg nvrtc, option -arch=compute_120a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_120a`).
- Added: `pkg nvrtc, option -arch=compute_120f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_120f`).
- Added: `pkg nvrtc, option -arch=compute_121` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_121`).
- Added: `pkg nvrtc, option -arch=compute_121a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_121a`).
- Added: `pkg nvrtc, option -arch=compute_121f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_121f`).
- Added: `pkg nvrtc, option -arch=compute_86` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_86`).
- Added: `pkg nvrtc, option -arch=sm_100f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_100f`).
- Added: `pkg nvrtc, option -arch=sm_101` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_101`).
- Added: `pkg nvrtc, option -arch=sm_101a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_101a`).
- Added: `pkg nvrtc, option -arch=sm_101f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_101f`).
- Added: `pkg nvrtc, option -arch=sm_103` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_103`).
- Added: `pkg nvrtc, option -arch=sm_103a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_103a`).
- Added: `pkg nvrtc, option -arch=sm_103f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_103f`).
- Added: `pkg nvrtc, option -arch=sm_120` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_120`).
- Added: `pkg nvrtc, option -arch=sm_120a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_120a`).
- Added: `pkg nvrtc, option -arch=sm_120f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_120f`).
- Added: `pkg nvrtc, option -arch=sm_121` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_121`).
- Added: `pkg nvrtc, option -arch=sm_121a` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_121a`).
- Added: `pkg nvrtc, option -arch=sm_121f` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_121f`).
- Added: `pkg nvrtc, option -arch=sm_86` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_86`).
- Added: `pkg nvrtc, option -frandom-seed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-frandom-seed`).
- Added: `pkg nvrtc, option -no-cache` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-no-cache`).

### nvvm

Component version: `12.9.86`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35`.

No recorded API changes.

### sanitizer

Component version: `12.9.79`. Source profile: `profiles/linux-x86_64/cuda-12.9.2/redistrib.json`; archive SHA256 `e23aad21132ff58b92a22aad372a7048793400b79c625665d325d4ecec6979bf`.

No recorded API changes.

## CUDA 13.0

### cufft

Component version: `12.0.0.61`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `5cdef1238c270f8f148da18587fdba8b9478c596e40f5490bba2b15c94915dd9`.

- Added: `pkg cufft, const ErrMissingDependency` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUFFT_MISSING_DEPENDENCY`).
- Added: `pkg cufft, const ErrNvjitlinkFailure` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUFFT_NVJITLINK_FAILURE`).
- Added: `pkg cufft, const ErrNvrtcFailure` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUFFT_NVRTC_FAILURE`).
- Added: `pkg cufft, const ErrNvshmemFailure` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUFFT_NVSHMEM_FAILURE`).

### cufile

Component version: `1.15.1.6`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `2c1f544ab1b0e215590d943cbd1b0a192a066e9b7592e605c2e28b22e886688f`.

- Added: `pkg cufile, const BatchNocompatError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_BATCH_NOCOMPAT_ERROR`).
- Added: `pkg cufile, const CufileGpuUuidLen` [Go targets: linux-amd64,linux-arm64] (`CUFILE_GPU_UUID_LEN`).
- Added: `pkg cufile, const CufileParamPosixPoolSlabCount` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_POSIX_POOL_SLAB_COUNT`).
- Added: `pkg cufile, const CufileParamPosixPoolSlabSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_POSIX_POOL_SLAB_SIZE_KB`).
- Added: `pkg cufile, const HashOprError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_HASH_OPR_ERROR`).
- Added: `pkg cufile, const InternalBatchCancelError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_INTERNAL_BATCH_CANCEL_ERROR`).
- Added: `pkg cufile, const InternalBatchGetstatusError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_INTERNAL_BATCH_GETSTATUS_ERROR`).
- Added: `pkg cufile, const InternalBatchSetupError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_INTERNAL_BATCH_SETUP_ERROR`).
- Added: `pkg cufile, const InternalBatchSubmitError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_INTERNAL_BATCH_SUBMIT_ERROR`).
- Added: `pkg cufile, const InternalBufRegisterError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_INTERNAL_BUF_REGISTER_ERROR`).
- Added: `pkg cufile, const InvalidContextError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_INVALID_CONTEXT_ERROR`).
- Added: `pkg cufile, const IoError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_IO_ERROR`).
- Added: `pkg cufile, const NomemError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_NOMEM_ERROR`).
- Added: `pkg cufile, const NvfsInternalDriverError` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_NVFS_INTERNAL_DRIVER_ERROR`).
- Added: `pkg cufile, func GetBARSizeInKB(int32) (uint, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetBARSizeInKB`); check `HasGetBARSizeInKB`.
- Added: `pkg cufile, func GetParameterMinMaxValue(CUFileSizeTConfigParameter) (uint, uint, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetParameterMinMaxValue`); check `HasGetParameterMinMaxValue`.
- Added: `pkg cufile, func GetParameterPosixPoolSlabArray(*uint, *uint, int32) error` [Go targets: linux-amd64,linux-arm64] (`cuFileGetParameterPosixPoolSlabArray`); check `HasGetParameterPosixPoolSlabArray`.
- Added: `pkg cufile, func GetStatsL1() (StatsLevel1, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetStatsL1`); check `HasGetStatsL1`.
- Added: `pkg cufile, func GetStatsL2() (StatsLevel2, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetStatsL2`); check `HasGetStatsL2`.
- Added: `pkg cufile, func GetStatsL3() (StatsLevel3, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetStatsL3`); check `HasGetStatsL3`.
- Added: `pkg cufile, func GetStatsLevel() (int32, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileGetStatsLevel`); check `HasGetStatsLevel`.
- Added: `pkg cufile, func SetParameterPosixPoolSlabArray(*uint, *uint, int32) error` [Go targets: linux-amd64,linux-arm64] (`cuFileSetParameterPosixPoolSlabArray`); check `HasSetParameterPosixPoolSlabArray`.
- Added: `pkg cufile, func SetStatsLevel(int32) error` [Go targets: linux-amd64,linux-arm64] (`cuFileSetStatsLevel`); check `HasSetStatsLevel`.
- Added: `pkg cufile, func StatsReset() error` [Go targets: linux-amd64,linux-arm64] (`cuFileStatsReset`); check `HasStatsReset`.
- Added: `pkg cufile, func StatsStart() error` [Go targets: linux-amd64,linux-arm64] (`cuFileStatsStart`); check `HasStatsStart`.
- Added: `pkg cufile, func StatsStop() error` [Go targets: linux-amd64,linux-arm64] (`cuFileStatsStop`); check `HasStatsStop`.
- Added: `pkg cufile, type CUFileArrayConfigParameter int32` [Go targets: linux-amd64,linux-arm64] (`CUFileArrayConfigParameter_t`).
- Added: `pkg cufile, type OpCounter struct` [Go targets: linux-amd64,linux-arm64] (`CUfileOpCounter_t`).
- Added: `pkg cufile, type OpCounter struct, Err uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileOpCounter_t.err`).
- Added: `pkg cufile, type OpCounter struct, Ok uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileOpCounter_t.ok`).
- Added: `pkg cufile, type PerGpuStats struct` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t`).
- Added: `pkg cufile, type PerGpuStats struct, NDrReads uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_dr_reads`).
- Added: `pkg cufile, type PerGpuStats struct, NDrWrites uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_dr_writes`).
- Added: `pkg cufile, type PerGpuStats struct, NInlineRegions uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_inline_regions`).
- Added: `pkg cufile, type PerGpuStats struct, NMmap uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_mmap`).
- Added: `pkg cufile, type PerGpuStats struct, NMmapErr uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_mmap_err`).
- Added: `pkg cufile, type PerGpuStats struct, NMmapFree uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_mmap_free`).
- Added: `pkg cufile, type PerGpuStats struct, NMmapOk uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_mmap_ok`).
- Added: `pkg cufile, type PerGpuStats struct, NNvfsReads uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_nvfs_reads`).
- Added: `pkg cufile, type PerGpuStats struct, NNvfsWrites uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_nvfs_writes`).
- Added: `pkg cufile, type PerGpuStats struct, NP2pReads uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_p2p_reads`).
- Added: `pkg cufile, type PerGpuStats struct, NP2pWrites uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_p2p_writes`).
- Added: `pkg cufile, type PerGpuStats struct, NPosixReads uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_posix_reads`).
- Added: `pkg cufile, type PerGpuStats struct, NPosixWrites uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_posix_writes`).
- Added: `pkg cufile, type PerGpuStats struct, NReadsErr uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_reads_err`).
- Added: `pkg cufile, type PerGpuStats struct, NSparseRegions uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_sparse_regions`).
- Added: `pkg cufile, type PerGpuStats struct, NTotalReads uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_total_reads`).
- Added: `pkg cufile, type PerGpuStats struct, NTotalWrites uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_total_writes`).
- Added: `pkg cufile, type PerGpuStats struct, NUnalignedReads uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_unaligned_reads`).
- Added: `pkg cufile, type PerGpuStats struct, NUnalignedWrites uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_unaligned_writes`).
- Added: `pkg cufile, type PerGpuStats struct, NWritesErr uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.n_writes_err`).
- Added: `pkg cufile, type PerGpuStats struct, ReadBwBytesPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.read_bw_bytes_per_sec`).
- Added: `pkg cufile, type PerGpuStats struct, ReadBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.read_bytes`).
- Added: `pkg cufile, type PerGpuStats struct, ReadDurationUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.read_duration_us`).
- Added: `pkg cufile, type PerGpuStats struct, ReadUtilization uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.read_utilization`).
- Added: `pkg cufile, type PerGpuStats struct, RegBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.reg_bytes`).
- Added: `pkg cufile, type PerGpuStats struct, Uuid [16]uint8` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.uuid`).
- Added: `pkg cufile, type PerGpuStats struct, WriteBwBytesPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.write_bw_bytes_per_sec`).
- Added: `pkg cufile, type PerGpuStats struct, WriteDurationUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.write_duration_us`).
- Added: `pkg cufile, type PerGpuStats struct, WriteUtilization uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.write_utilization`).
- Added: `pkg cufile, type PerGpuStats struct, WritesBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfilePerGpuStats_t.writes_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchAioSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_aio_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchCancelOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_cancel_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchCompleteOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_complete_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchCompleteOpsPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_complete_ops_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchCompletionLatAvgUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_completion_lat_avg_us`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchCompletionLatSumUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_completion_lat_sum_us`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchDestroyOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_destroy_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchEnqueuedOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_enqueued_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchIouringSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_iouring_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchMixedIoSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_mixed_io_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchNvfsSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_nvfs_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchP2pSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_p2p_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchPosixEnqueuedOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_posix_enqueued_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchPosixProcessedOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_posix_processed_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchProcessedOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_processed_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchReadBwBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_read_bw_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchReadBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_read_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchSetupOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_setup_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchSubmitLatAvgUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_submit_lat_avg_us`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchSubmitLatSumUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_submit_lat_sum_us`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchSubmitOpsPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_submit_ops_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchTotalSubmitOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_total_submit_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchWriteBwBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_write_bw_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, BatchWriteBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.batch_write_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, BufDeregisterOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.buf_deregister_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, BufRegisterOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.buf_register_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, HdlDeregisterOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.hdl_deregister_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, HdlRegisterOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.hdl_register_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, LastBatchReadBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.last_batch_read_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, LastBatchWriteBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.last_batch_write_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadBwBytesPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.read_bw_bytes_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.read_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadLatAvgUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.read_lat_avg_us`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadLatSumUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.read_lat_sum_us`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.read_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadOpsPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.read_ops_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, WriteBwBytesPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.write_bw_bytes_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, WriteBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.write_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, WriteLatAvgUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.write_lat_avg_us`).
- Added: `pkg cufile, type StatsLevel1 struct, WriteLatSumUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.write_lat_sum_us`).
- Added: `pkg cufile, type StatsLevel1 struct, WriteOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.write_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, WriteOpsPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.write_ops_per_sec`).
- Added: `pkg cufile, type StatsLevel2 struct` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel2_t`).
- Added: `pkg cufile, type StatsLevel2 struct, Basic StatsLevel1` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel2_t.basic`).
- Added: `pkg cufile, type StatsLevel2 struct, ReadSizeKbHist [32]uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel2_t.read_size_kb_hist`).
- Added: `pkg cufile, type StatsLevel2 struct, WriteSizeKbHist [32]uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel2_t.write_size_kb_hist`).
- Added: `pkg cufile, type StatsLevel3 struct` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel3_t`).
- Added: `pkg cufile, type StatsLevel3 struct, Detailed StatsLevel2` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel3_t.detailed`).
- Added: `pkg cufile, type StatsLevel3 struct, NumGpus uint32` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel3_t.num_gpus`).
- Added: `pkg cufile, type StatsLevel3 struct, PerGpuStats [16]PerGpuStats` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel3_t.per_gpu_stats`).

### cupti

Component version: `13.0.85`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `92fb7e0430521517174c4c171173b888aaa8d78d8762e59752dea2ed14a0ad7d`.

No recorded API changes.

### curand

Component version: `10.4.0.35`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `ee0dbf473998050bda876cb945634bec87d44b90b05a5550e9c2499ab7c1a5c3`.

No recorded API changes.

### cusparse

Component version: `12.6.3.3`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `b9de356c3478329e2589d91284f2a685a36f041060f3cb897441ab46a480a30a`.

- Added: `pkg cusparse, const SpmvBsrALG1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMV_BSR_ALG1`).

### driver

CUDA 13.0 (driver r580).

Component version: `13.0.96`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1`.

- Added: `pkg driver, const AtomicCapabilityReduction` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_REDUCTION`).
- Added: `pkg driver, const AtomicCapabilityScalar128` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_SCALAR_128`).
- Added: `pkg driver, const AtomicCapabilityScalar32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_SCALAR_32`).
- Added: `pkg driver, const AtomicCapabilityScalar64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_SCALAR_64`).
- Added: `pkg driver, const AtomicCapabilitySigned` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_SIGNED`).
- Added: `pkg driver, const AtomicCapabilityUnsigned` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_UNSIGNED`).
- Added: `pkg driver, const AtomicCapabilityVector32x4` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_CAPABILITY_VECTOR_32x4`).
- Added: `pkg driver, const AtomicOperationAnd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_AND`).
- Added: `pkg driver, const AtomicOperationCas` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_CAS`).
- Added: `pkg driver, const AtomicOperationExchange` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_EXCHANGE`).
- Added: `pkg driver, const AtomicOperationFloatAdd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_FLOAT_ADD`).
- Added: `pkg driver, const AtomicOperationFloatMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_FLOAT_MAX`).
- Added: `pkg driver, const AtomicOperationFloatMin` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_FLOAT_MIN`).
- Added: `pkg driver, const AtomicOperationIntegerAdd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_INTEGER_ADD`).
- Added: `pkg driver, const AtomicOperationIntegerDecrement` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_INTEGER_DECREMENT`).
- Added: `pkg driver, const AtomicOperationIntegerIncrement` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_INTEGER_INCREMENT`).
- Added: `pkg driver, const AtomicOperationIntegerMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_INTEGER_MAX`).
- Added: `pkg driver, const AtomicOperationIntegerMin` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_INTEGER_MIN`).
- Added: `pkg driver, const AtomicOperationOr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_OR`).
- Added: `pkg driver, const AtomicOperationXor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_ATOMIC_OPERATION_XOR`).
- Added: `pkg driver, const DevAttrHostAllocDmaBufSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED`).
- Added: `pkg driver, const DevAttrHostMemoryPoolsSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HOST_MEMORY_POOLS_SUPPORTED`).
- Added: `pkg driver, const DevAttrHostVirtualMemoryManagementSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_HOST_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`).
- Added: `pkg driver, const DevAttrOnlyPartialHostNativeAtomicSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_ONLY_PARTIAL_HOST_NATIVE_ATOMIC_SUPPORTED`).
- Added: `pkg driver, const DeviceP2PAttributeOnlyPartialNativeAtomicSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED`).
- Added: `pkg driver, const ErrCallRequiresNewerDriver` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER`).
- Added: `pkg driver, const ExternalMemoryHandleTypeDmabufFd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD`).
- Added: `pkg driver, const JITSplitCompile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_JIT_SPLIT_COMPILE`).
- Added: `pkg driver, const LaunchAttributeNvlinkUtilCentricScheduling` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING`).
- Added: `pkg driver, const MemAllocationTypeManaged` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_ALLOCATION_TYPE_MANAGED`).
- Added: `pkg driver, const MemLocationTypeNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_LOCATION_TYPE_NONE`).
- Added: `pkg driver, const TargetCompute110` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_110`).
- Added: `pkg driver, const TargetCompute110A` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_110A`).
- Added: `pkg driver, const TargetCompute110F` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_110F`).
- Added: `pkg driver, func MemGetDefaultMemPool(*MemLocation, MemAllocationType) (MemoryPool, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemGetDefaultMemPool`); check `HasMemGetDefaultMemPool`.
- Added: `pkg driver, func MemGetMemPool(*MemLocation, MemAllocationType) (MemoryPool, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemGetMemPool`); check `HasMemGetMemPool`.
- New variant: `pkg driver, method (Context) DeviceV2() (Device, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxGetDevice_v2`); check `HasCtxGetDeviceV2`.
- New variant: `pkg driver, method (Context) SynchronizeV2() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxSynchronize_v2`); check `HasCtxSynchronizeV2`.
- Added: `pkg driver, method (Device) HostAtomicCapabilities(*AtomicOperation, uint32) (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetHostAtomicCapabilities`); check `HasDeviceGetHostAtomicCapabilities`.
- Added: `pkg driver, method (Device) P2PAtomicCapabilities(*AtomicOperation, uint32, Device) (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetP2PAtomicCapabilities`); check `HasDeviceGetP2PAtomicCapabilities`.
- Added: `pkg driver, method (GreenCtx) Id() (uint64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGreenCtxGetId`); check `HasGreenCtxGetId`.
- Added: `pkg driver, method (MemoryPool) MemSetMemPool(*MemLocation, MemAllocationType) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemSetMemPool`); check `HasMemSetMemPool`.
- Added: `pkg driver, method (Stream) MemDiscardAndPrefetchBatchAsync(*DevicePtr, *uint, uint, *MemLocation, *uint, uint, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemDiscardAndPrefetchBatchAsync`); check `HasMemDiscardAndPrefetchBatchAsync`.
- Added: `pkg driver, method (Stream) MemDiscardBatchAsync(*DevicePtr, *uint, uint, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemDiscardBatchAsync`); check `HasMemDiscardBatchAsync`.
- Added: `pkg driver, method (Stream) MemPrefetchBatchAsync(*DevicePtr, *uint, uint, *MemLocation, *uint, uint, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemPrefetchBatchAsync`); check `HasMemPrefetchBatchAsync`.
- New variant: `pkg driver, method (Stream) Memcpy3DBatchAsyncV2(uint, *Memcpy3dBatchOp, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpy3DBatchAsync_v2`); check `HasMemcpy3DBatchAsyncV2`.
- New variant: `pkg driver, method (Stream) MemcpyBatchAsyncV2(*DevicePtr, *DevicePtr, *uint, uint, *MemcpyAttributes, *uint, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpyBatchAsync_v2`); check `HasMemcpyBatchAsyncV2`.
- Added: `pkg driver, type AtomicOperation int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUatomicOperation`).
- Added: `pkg driver, type AtomicOperationCapability int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUatomicOperationCapability`).
- Added: `pkg driver, type CheckpointGpuPair struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointGpuPair`).
- Added: `pkg driver, type CheckpointGpuPair struct, NewUuid Uuid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointGpuPair.newUuid`).
- Added: `pkg driver, type CheckpointGpuPair struct, OldUuid Uuid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointGpuPair.oldUuid`).
- Added: `pkg driver, type CheckpointRestoreArgs struct, GpuPairs uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointRestoreArgs.gpuPairs`).
- Added: `pkg driver, type CheckpointRestoreArgs struct, GpuPairsCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointRestoreArgs.gpuPairsCount`).
- Added: `pkg driver, type DevSmResource struct, MinSmPartitionSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResource.minSmPartitionSize`).
- Added: `pkg driver, type DevSmResource struct, SmCoscheduledAlignment uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResource.smCoscheduledAlignment`).
- Removed from NVIDIA headers: `pkg driver, func CtxCreateV2(CtxFlags, Device) (Context, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxCreate_v2`); check `HasCtxCreateV2`.
- Removed from NVIDIA headers: `pkg driver, func CtxCreateV3(*ExecAffinityParam, int32, CtxFlags, Device) (Context, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCtxCreate_v3`); check `HasCtxCreateV3`.
- Removed from NVIDIA headers: `pkg driver, method (Device) UuidV1() (Uuid, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetUuid`); check `HasDeviceGetUuidV1`.
- Removed from NVIDIA headers: `pkg driver, method (DevicePtr) MemAdvise(uint, MemAdvise, Device) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemAdvise`); check `HasMemAdvise`.
- Removed from NVIDIA headers: `pkg driver, method (DevicePtr) MemAdviseV1(uint, MemAdvise, Device) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemAdvise`); check `HasMemAdviseV1`.
- Removed from NVIDIA headers: `pkg driver, method (DevicePtr) MemPrefetchAsync(uint, Device, Stream) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemPrefetchAsync`); check `HasMemPrefetchAsync`.
- Removed from NVIDIA headers: `pkg driver, method (DevicePtr) MemPrefetchAsyncV1(uint, Device, Stream) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemPrefetchAsync`); check `HasMemPrefetchAsyncV1`.
- Removed from NVIDIA headers: `pkg driver, method (Event) ElapsedTimeV1(Event) (float32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuEventElapsedTime`); check `HasEventElapsedTimeV1`.
- Removed from NVIDIA headers: `pkg driver, method (Graph) AddDependenciesV1(*GraphNode, *GraphNode, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphAddDependencies`); check `HasGraphAddDependenciesV1`.
- Removed from NVIDIA headers: `pkg driver, method (Graph) AddNodeV1(*GraphNode, uint, *GraphNodeParams) (GraphNode, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphAddNode`); check `HasGraphAddNodeV1`.
- Removed from NVIDIA headers: `pkg driver, method (Graph) EdgesV1(*GraphNode, *GraphNode, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphGetEdges`); check `HasGraphGetEdgesV1`.
- Removed from NVIDIA headers: `pkg driver, method (Graph) RemoveDependenciesV1(*GraphNode, *GraphNode, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphRemoveDependencies`); check `HasGraphRemoveDependenciesV1`.
- Removed from NVIDIA headers: `pkg driver, method (GraphNode) DependenciesV1(*GraphNode, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetDependencies`); check `HasGraphNodeGetDependenciesV1`.
- Removed from NVIDIA headers: `pkg driver, method (GraphNode) DependentNodesV1(*GraphNode, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetDependentNodes`); check `HasGraphNodeGetDependentNodesV1`.
- Removed from NVIDIA headers: `pkg driver, method (Stream) CaptureInfoV2(*StreamCaptureStatus, *uint64, *Graph, **GraphNode, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamGetCaptureInfo_v2`); check `HasStreamGetCaptureInfoV2`.
- Removed from NVIDIA headers: `pkg driver, method (Stream) Memcpy3DBatchAsyncV1(uint, *Memcpy3dBatchOp, uint64) (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpy3DBatchAsync`); check `HasMemcpy3DBatchAsyncV1`.
- Removed from NVIDIA headers: `pkg driver, method (Stream) MemcpyBatchAsyncV1(*DevicePtr, *DevicePtr, *uint, uint, *MemcpyAttributes, *uint, uint, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpyBatchAsync`); check `HasMemcpyBatchAsyncV1`.
- Removed from NVIDIA headers: `pkg driver, method (Stream) UpdateCaptureDependenciesV1(*GraphNode, uint, StreamupdatecapturedependenciesFlags) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamUpdateCaptureDependencies`); check `HasStreamUpdateCaptureDependenciesV1`.

### nvfatbin

Component version: `13.0.85`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `2f23e25c90517aefd0417304a6b428760373bac78a57d0137645b1bd326f754d`.

No recorded API changes.

### nvml

CUDA 13.0 (driver r580).

Component version: `13.0.87`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `92d441fa7ae41bba92e06c928cacdb32f4703763512f68d10c9c230f09ffe6d8`.

- Added: `pkg nvml, const CcSystemMultigpuNvle` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_MULTIGPU_NVLE`).
- Added: `pkg nvml, const DeviceAddressingModeAts` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ADDRESSING_MODE_ATS`).
- Added: `pkg nvml, const DeviceAddressingModeHmm` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ADDRESSING_MODE_HMM`).
- Added: `pkg nvml, const DeviceAddressingModeNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ADDRESSING_MODE_NONE`).
- Added: `pkg nvml, const DeviceHostnameBufferSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_HOSTNAME_BUFFER_SIZE`).
- Added: `pkg nvml, const ErrResetTypeNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_ERROR_RESET_TYPE_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationIncompatibleGpuFw` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_INCOMPATIBLE_GPU_FW`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationIncorrectChassisSn` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_INCORRECT_CHASSIS_SN`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationIncorrectSysguid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_INCORRECT_SYSGUID`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationInsufficientNvlinks` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_INSUFFICIENT_NVLINKS`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationInvalidLocation` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_INVALID_LOCATION`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationNoPartition` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_NO_PARTITION`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_NONE`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftIncorrectConfiguration` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_INCORRECT_CONFIGURATION`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthIncorrectConfiguration` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_INCORRECT_CONFIGURATION`).
- Added: `pkg nvml, const GpuFabricHealthSummaryHealthy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_SUMMARY_HEALTHY`).
- Added: `pkg nvml, const GpuFabricHealthSummaryLimitedCapacity` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_SUMMARY_LIMITED_CAPACITY`).
- Added: `pkg nvml, const GpuFabricHealthSummaryNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_SUMMARY_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthSummaryUnhealthy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_SUMMARY_UNHEALTHY`).
- Added: `pkg nvml, const NvlinkFirmwareUcodeTypeMse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_FIRMWARE_UCODE_TYPE_MSE`).
- Added: `pkg nvml, const NvlinkFirmwareUcodeTypeNetir` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_FIRMWARE_UCODE_TYPE_NETIR`).
- Added: `pkg nvml, const NvlinkFirmwareUcodeTypeNetirCln` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_FIRMWARE_UCODE_TYPE_NETIR_CLN`).
- Added: `pkg nvml, const NvlinkFirmwareUcodeTypeNetirDln` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_FIRMWARE_UCODE_TYPE_NETIR_DLN`).
- Added: `pkg nvml, const NvlinkFirmwareUcodeTypeNetirUphy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_FIRMWARE_UCODE_TYPE_NETIR_UPHY`).
- Added: `pkg nvml, const NvlinkFirmwareVersionLength` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_FIRMWARE_VERSION_LENGTH`).
- Added: `pkg nvml, const PowerMizerModeAdaptive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_MIZER_MODE_ADAPTIVE`).
- Added: `pkg nvml, const PowerMizerModeAuto` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_MIZER_MODE_AUTO`).
- Added: `pkg nvml, const PowerMizerModePreferConsistentPerformance` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_MIZER_MODE_PREFER_CONSISTENT_PERFORMANCE`).
- Added: `pkg nvml, const PowerMizerModePreferMaximumPerformance` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_MIZER_MODE_PREFER_MAXIMUM_PERFORMANCE`).
- Added: `pkg nvml, const PrmDataMaxSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_DATA_MAX_SIZE`).
- Added: `pkg nvml, method (Device) AddressingMode() (DeviceAddressingMode, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetAddressingMode`); check `HasDeviceGetAddressingMode`.
- Buffer wrapper available: `pkg nvml, method (Device) GpuFabricInfoVWithV3Buffer(*GpuFabricInfoV) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuFabricInfoV`); physical entry introduced in CUDA 12.4; buffer `nvmlGpuFabricInfo_v3_t` introduced in CUDA 13.0; check `HasDeviceGetGpuFabricInfoV`.
- Added: `pkg nvml, method (Device) GpuInstanceProfileInfoByIdV(uint32) (GpuInstanceProfileInfoV2, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuInstanceProfileInfoByIdV`); check `HasDeviceGetGpuInstanceProfileInfoByIdV`.
- New variant: `pkg nvml, method (Device) Hostname(*HostnameV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetHostname_v1`); check `HasDeviceGetHostname`.
- Added: `pkg nvml, method (Device) NvLinkInfo() (NvLinkInfo, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvLinkInfo`); check `HasDeviceGetNvLinkInfo`.
- Added: `pkg nvml, method (Device) NvLinkInfoV1() (NvLinkInfo, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvLinkInfo`); check `HasDeviceGetNvLinkInfoV1`.
- Added: `pkg nvml, method (Device) Pdi() (Pdi, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPdi`); check `HasDeviceGetPdi`.
- New variant: `pkg nvml, method (Device) PowerMizerMode(*DevicePowerMizerModesV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPowerMizerMode_v1`); check `HasDeviceGetPowerMizerMode`.
- New variant: `pkg nvml, method (Device) ReadWritePRM(*PRMTLVV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceReadWritePRM_v1`); check `HasDeviceReadWritePRM`.
- Added: `pkg nvml, method (Device) RepairStatus() (RepairStatus, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetRepairStatus`); check `HasDeviceGetRepairStatus`.
- New variant: `pkg nvml, method (Device) SetHostname(*HostnameV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetHostname_v1`); check `HasDeviceSetHostname`.
- New variant: `pkg nvml, method (Device) SetPowerMizerMode(*DevicePowerMizerModesV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetPowerMizerMode_v1`); check `HasDeviceSetPowerMizerMode`.
- Added: `pkg nvml, method (Device) SramUniqueUncorrectedEccErrorCounts(*EccSramUniqueUncorrectedErrorCounts) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts`); check `HasDeviceGetSramUniqueUncorrectedEccErrorCounts`.
- Added: `pkg nvml, type DeviceAddressingMode struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceAddressingMode_v1_t`).
- Added: `pkg nvml, type DeviceAddressingMode struct, Value uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceAddressingMode_v1_t.value`).
- Added: `pkg nvml, type DeviceAddressingMode struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceAddressingMode_v1_t.version`).
- Added: `pkg nvml, type DeviceAddressingModeType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceAddressingModeType_t`).
- Added: `pkg nvml, type DevicePowerMizerModesV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerMizerModes_v1_t`).
- Added: `pkg nvml, type DevicePowerMizerModesV1 struct, CurrentMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerMizerModes_v1_t.currentMode`).
- Added: `pkg nvml, type DevicePowerMizerModesV1 struct, Mode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerMizerModes_v1_t.mode`).
- Added: `pkg nvml, type DevicePowerMizerModesV1 struct, SupportedPowerMizerModes uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePowerMizerModes_v1_t.supportedPowerMizerModes`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorCounts struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorCounts_v1_t`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorCounts struct, Entries uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorCounts_v1_t.entries`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorCounts struct, EntryCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorCounts_v1_t.entryCount`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorCounts struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorCounts_v1_t.version`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, Address uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.address`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, Count uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.count`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, Extlocation uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.extlocation`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, IsParity uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.isParity`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, Location uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.location`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, Sublocation uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.sublocation`).
- Added: `pkg nvml, type EccSramUniqueUncorrectedErrorEntryV1 struct, Unit uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccSramUniqueUncorrectedErrorEntry_v1_t.unit`).
- Added: `pkg nvml, type GpuFabricInfoV struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t`).
- Added: `pkg nvml, type GpuFabricInfoV struct, CliqueId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.cliqueId`).
- Added: `pkg nvml, type GpuFabricInfoV struct, ClusterUuid [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.clusterUuid`).
- Added: `pkg nvml, type GpuFabricInfoV struct, HealthMask uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.healthMask`).
- Added: `pkg nvml, type GpuFabricInfoV struct, HealthSummary uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.healthSummary`).
- Added: `pkg nvml, type GpuFabricInfoV struct, State GpuFabricState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.state`).
- Added: `pkg nvml, type GpuFabricInfoV struct, Status Result` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.status`).
- Added: `pkg nvml, type GpuFabricInfoV struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v3_t.version`).
- Added: `pkg nvml, type HostnameV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlHostname_v1_t`).
- Added: `pkg nvml, type HostnameV1 struct, Value [64]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlHostname_v1_t.value`).
- Added: `pkg nvml, type NvLinkInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v2_t`).
- Added: `pkg nvml, type NvLinkInfo struct, FirmwareInfo NvlinkFirmwareInfo` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v2_t.firmwareInfo`).
- Added: `pkg nvml, type NvLinkInfo struct, IsNvleEnabled uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v2_t.isNvleEnabled`).
- Added: `pkg nvml, type NvLinkInfo struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v2_t.version`).
- Added: `pkg nvml, type NvLinkInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v1_t`).
- Added: `pkg nvml, type NvLinkInfoV1 struct, IsNvleEnabled uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v1_t.isNvleEnabled`).
- Added: `pkg nvml, type NvLinkInfoV1 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v1_t.version`).
- Added: `pkg nvml, type NvlinkFirmwareInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareInfo_t`).
- Added: `pkg nvml, type NvlinkFirmwareInfo struct, FirmwareVersion [100]NvlinkFirmwareVersion` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareInfo_t.firmwareVersion`).
- Added: `pkg nvml, type NvlinkFirmwareInfo struct, NumValidEntries uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareInfo_t.numValidEntries`).
- Added: `pkg nvml, type NvlinkFirmwareVersion struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareVersion_t`).
- Added: `pkg nvml, type NvlinkFirmwareVersion struct, Major uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareVersion_t.major`).
- Added: `pkg nvml, type NvlinkFirmwareVersion struct, Minor uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareVersion_t.minor`).
- Added: `pkg nvml, type NvlinkFirmwareVersion struct, SubMinor uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareVersion_t.subMinor`).
- Added: `pkg nvml, type NvlinkFirmwareVersion struct, UcodeType uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkFirmwareVersion_t.ucodeType`).
- Added: `pkg nvml, type PRMTLVV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMTLV_v1_t`).
- Added: `pkg nvml, type PRMTLVV1 struct, AnonymousUnion [496]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMTLV_v1_t.anonymousUnion`).
- Added: `pkg nvml, type PRMTLVV1 struct, DataSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMTLV_v1_t.dataSize`).
- Added: `pkg nvml, type PRMTLVV1 struct, Status uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMTLV_v1_t.status`).
- Added: `pkg nvml, type Pdi struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPdi_v1_t`).
- Added: `pkg nvml, type Pdi struct, Value uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPdi_v1_t.value`).
- Added: `pkg nvml, type Pdi struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPdi_v1_t.version`).
- Added: `pkg nvml, type RepairStatus struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRepairStatus_v1_t`).
- Added: `pkg nvml, type RepairStatus struct, BChannelRepairPending uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRepairStatus_v1_t.bChannelRepairPending`).
- Added: `pkg nvml, type RepairStatus struct, BTpcRepairPending uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRepairStatus_v1_t.bTpcRepairPending`).
- Added: `pkg nvml, type RepairStatus struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRepairStatus_v1_t.version`).
- Deprecated: `pkg nvml, func NewDeviceBySerial(*uint8) (Device, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetHandleBySerial`); check `HasDeviceGetHandleBySerial`.
- Deprecated: `pkg nvml, method (Device) ApplicationsClock(ClockType) (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetApplicationsClock`); check `HasDeviceGetApplicationsClock`.
- Deprecated: `pkg nvml, method (Device) CurrentClocksThrottleReasons(*uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetCurrentClocksThrottleReasons`); check `HasDeviceGetCurrentClocksThrottleReasons`.
- Deprecated: `pkg nvml, method (Device) DefaultApplicationsClock(ClockType) (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetDefaultApplicationsClock`); check `HasDeviceGetDefaultApplicationsClock`.
- Deprecated: `pkg nvml, method (Device) DetailedEccErrors(MemoryErrorType, EccCounterType) (EccErrorCounts, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetDetailedEccErrors`); check `HasDeviceGetDetailedEccErrors`.
- Deprecated: `pkg nvml, method (Device) FreezeNvLinkUtilizationCounter(uint32, uint32, EnableState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceFreezeNvLinkUtilizationCounter`); check `HasDeviceFreezeNvLinkUtilizationCounter`.
- Deprecated: `pkg nvml, method (Device) GpuFabricInfo(*GpuFabricInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuFabricInfo`); check `HasDeviceGetGpuFabricInfo`.
- Deprecated: `pkg nvml, method (Device) GpuFabricInfoV1(*GpuFabricInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuFabricInfo`); check `HasDeviceGetGpuFabricInfoV1`.
- Deprecated: `pkg nvml, method (Device) NvLinkUtilizationControl(uint32, uint32, *NvLinkUtilizationControl) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvLinkUtilizationControl`); check `HasDeviceGetNvLinkUtilizationControl`.
- Deprecated: `pkg nvml, method (Device) NvLinkUtilizationCounter(uint32, uint32, *uint64, *uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvLinkUtilizationCounter`); check `HasDeviceGetNvLinkUtilizationCounter`.
- Deprecated: `pkg nvml, method (Device) PowerManagementMode() (EnableState, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPowerManagementMode`); check `HasDeviceGetPowerManagementMode`.
- Deprecated: `pkg nvml, method (Device) PowerState() (Pstates, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetPowerState`); check `HasDeviceGetPowerState`.
- Deprecated: `pkg nvml, method (Device) ResetApplicationsClocks() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceResetApplicationsClocks`); check `HasDeviceResetApplicationsClocks`.
- Deprecated: `pkg nvml, method (Device) ResetNvLinkUtilizationCounter(uint32, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceResetNvLinkUtilizationCounter`); check `HasDeviceResetNvLinkUtilizationCounter`.
- Deprecated: `pkg nvml, method (Device) SetApplicationsClocks(uint32, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetApplicationsClocks`); check `HasDeviceSetApplicationsClocks`.
- Deprecated: `pkg nvml, method (Device) SetGpcClkVfOffset(int32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetGpcClkVfOffset`); check `HasDeviceSetGpcClkVfOffset`.
- Deprecated: `pkg nvml, method (Device) SetMemClkVfOffset(int32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetMemClkVfOffset`); check `HasDeviceSetMemClkVfOffset`.
- Deprecated: `pkg nvml, method (Device) SetNvLinkUtilizationControl(uint32, uint32, *NvLinkUtilizationControl, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetNvLinkUtilizationControl`); check `HasDeviceSetNvLinkUtilizationControl`.
- Deprecated: `pkg nvml, method (Device) SetVgpuSchedulerState(*VgpuSchedulerSetState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetVgpuSchedulerState`); check `HasDeviceSetVgpuSchedulerState`.
- Deprecated: `pkg nvml, method (Device) SetVgpuSchedulerStateV1(*VgpuSchedulerSetState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetVgpuSchedulerState`); check `HasDeviceSetVgpuSchedulerStateV1`.
- Deprecated: `pkg nvml, method (Device) SupportedClocksThrottleReasons(*uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetSupportedClocksThrottleReasons`); check `HasDeviceGetSupportedClocksThrottleReasons`.
- Deprecated: `pkg nvml, method (Device) Temperature(TemperatureSensors) (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetTemperature`); check `HasDeviceGetTemperature`.
- Deprecated: `pkg nvml, method (Device) VgpuSchedulerLog(*VgpuSchedulerLog) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuSchedulerLog`); check `HasDeviceGetVgpuSchedulerLog`.
- Deprecated: `pkg nvml, method (Device) VgpuSchedulerLogV1(*VgpuSchedulerLog) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuSchedulerLog`); check `HasDeviceGetVgpuSchedulerLogV1`.
- Deprecated: `pkg nvml, method (Device) VgpuSchedulerState(*VgpuSchedulerGetState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuSchedulerState`); check `HasDeviceGetVgpuSchedulerState`.
- Deprecated: `pkg nvml, method (Device) VgpuSchedulerStateV1(*VgpuSchedulerGetState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuSchedulerState`); check `HasDeviceGetVgpuSchedulerStateV1`.
- Deprecated: `pkg nvml, method (Device) ViolationStatus(PerfPolicyType, *ViolationTime) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetViolationStatus`); check `HasDeviceGetViolationStatus`.
- Deprecated: `pkg nvml, method (GpuInstance) SetVgpuSchedulerState(*VgpuSchedulerState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceSetVgpuSchedulerState`); check `HasGpuInstanceSetVgpuSchedulerState`.
- Deprecated: `pkg nvml, method (GpuInstance) SetVgpuSchedulerStateV1(*VgpuSchedulerState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceSetVgpuSchedulerState`); check `HasGpuInstanceSetVgpuSchedulerStateV1`.
- Deprecated: `pkg nvml, method (GpuInstance) VgpuSchedulerLog(*VgpuSchedulerLogInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerLog`); check `HasGpuInstanceGetVgpuSchedulerLog`.
- Deprecated: `pkg nvml, method (GpuInstance) VgpuSchedulerLogV1(*VgpuSchedulerLogInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerLog`); check `HasGpuInstanceGetVgpuSchedulerLogV1`.
- Deprecated: `pkg nvml, method (GpuInstance) VgpuSchedulerState(*VgpuSchedulerStateInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerState`); check `HasGpuInstanceGetVgpuSchedulerState`.
- Deprecated: `pkg nvml, method (GpuInstance) VgpuSchedulerStateV1(*VgpuSchedulerStateInfo) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerState`); check `HasGpuInstanceGetVgpuSchedulerStateV1`.
- Deprecated: `pkg nvml, method (VgpuInstance) LicenseStatus(*uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuInstanceGetLicenseStatus`); check `HasVgpuInstanceGetLicenseStatus`.

### nvrtc

Component version: `13.0.88`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `00038aac08e1dba6f1933237dbfb217ac6452ae24fab970edcac808f103ca64b`.

- Added: `pkg nvrtc, const ErrTimeTraceFileWriteFailed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVRTC_ERROR_TIME_TRACE_FILE_WRITE_FAILED`).
- Removed from NVIDIA headers: `pkg nvrtc, method (Program) NVVM() ([]uint8, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetNVVM`); check `HasGetNVVM`; use `Program.LTOIR`.
- Removed from NVIDIA headers: `pkg nvrtc, method (Program) NVVMSize() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetNVVMSize`); check `HasGetNVVMSize`; use `Program.LTOIRSize`.
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_50` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_50`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_52` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_52`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_53` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_53`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_60` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_60`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_61` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_61`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_62` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_62`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_70` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_70`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=compute_72` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=compute_72`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_50` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_50`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_52` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_52`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_53` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_53`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_60` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_60`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_61` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_61`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_62` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_62`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_70` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_70`).
- Dropped from documentation: `pkg nvrtc, option --gpu-architecture=sm_72` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--gpu-architecture=sm_72`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_50` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_50`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_52` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_52`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_53` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_53`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_60` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_60`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_61` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_61`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_62` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_62`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_70` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_70`).
- Dropped from documentation: `pkg nvrtc, option -arch=compute_72` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=compute_72`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_50` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_50`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_52` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_52`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_53` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_53`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_60` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_60`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_61` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_61`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_62` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_62`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_70` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_70`).
- Dropped from documentation: `pkg nvrtc, option -arch=sm_72` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-arch=sm_72`).

### nvvm

Component version: `13.0.88`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `17ef1665b63670887eeba7d908da5669fa8c66bb73b5b4c1367f49929c086353`.

No recorded API changes.

### sanitizer

Component version: `13.0.85`. Source profile: `profiles/linux-x86_64/cuda-13.0.3/redistrib.json`; archive SHA256 `8eeba425f66fdd17e78d0dff49baa8b3e4599fc0579984eab7ad9c486a95ebf2`.

No recorded API changes.

## CUDA 13.1

### cufft

Component version: `12.1.0.78`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `336732ded69b9f7f5cdca3e7e942732f1446933f2dccaf563c84b5caf058ad75`.

No recorded API changes.

### cufile

Component version: `1.16.1.26`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `f03d7d54aca5b94c679e6d6d078f3804e7115b77780981f73aa66fb208707084`.

- Added: `pkg cufile, const CufileC2C` [Go targets: linux-amd64,linux-arm64] (`CUFILE_C2C`).
- Added: `pkg cufile, const CufileDmabuf` [Go targets: linux-amd64,linux-arm64] (`CUFILE_DMABUF`).
- Added: `pkg cufile, const CufileNvfs` [Go targets: linux-amd64,linux-arm64] (`CUFILE_NVFS`).
- Added: `pkg cufile, const CufileNvidiaPeermem` [Go targets: linux-amd64,linux-arm64] (`CUFILE_NVIDIA_PEERMEM`).
- Added: `pkg cufile, const CufileP2pdma` [Go targets: linux-amd64,linux-arm64] (`CUFILE_P2PDMA`).
- Added: `pkg cufile, const MaxTargetTypes` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_MAX_TARGET_TYPES`).
- Added: `pkg cufile, const P2PSupported` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_P2P_SUPPORTED`).
- Added: `pkg cufile, const VirtiofsSupported` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_VIRTIOFS_SUPPORTED`).
- Added: `pkg cufile, func DriverGetP2PFlags(DriverStatusFlags) (P2PFlags, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileDriverGetP2PFlags`); check `HasDriverGetP2PFlags`.
- Added: `pkg cufile, func DriverSetP2PFlags(DriverStatusFlags, P2PFlags) error` [Go targets: linux-amd64,linux-arm64] (`cuFileDriverSetP2PFlags`); check `HasDriverSetP2PFlags`.
- Added: `pkg cufile, type P2PFlags int32` [Go targets: linux-amd64,linux-arm64] (`CUfileP2PFlags_t`).

### cupti

Component version: `13.1.115`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `c712f0181a63484d843897e39ced6bb32167e79c96181a3ca3fd33626b6a6b11`.

No recorded API changes.

### curand

Component version: `10.4.1.81`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `e15c2a59c29a0f3eb2b33c34c06cc1e1abba5b1b9ccf5e34c43d9787e84498dc`.

No recorded API changes.

### cusparse

Component version: `12.7.3.1`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `ad050ba0a2c43d7ad5e21b500459d9c7efa05d10ca870c0cc3413107ac4a8e73`.

- Added: `pkg cusparse, method (Handle) SpMVOp(SpMVOpPlan, Scalar, Scalar, ConstDnVecDescr, ConstDnVecDescr, DnVecDescr) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp`); check `HasSpMVOp`.
- Added: `pkg cusparse, method (Handle) SpMVOpBufferSize(Operation, ConstSpMatDescr, ConstDnVecDescr, DnVecDescr, DnVecDescr, DataType) (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_bufferSize`); check `HasSpMVOpBufferSize`.
- Added: `pkg cusparse, method (Handle) SpMVOpCreateDescr(Operation, ConstSpMatDescr, ConstDnVecDescr, DnVecDescr, DnVecDescr, DataType, driver.DevicePtr) (SpMVOpDescr, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_createDescr`); check `HasSpMVOpCreateDescr`.
- Added: `pkg cusparse, method (Handle) SpMVOpCreatePlan(SpMVOpDescr, uintptr, uint) (SpMVOpPlan, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_createPlan`); check `HasSpMVOpCreatePlan`.
- Added: `pkg cusparse, method (Handle) SpMVOpSetGlobalUserData(SpMVOpPlan, *uint8, uintptr, uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_setGlobalUserData`); check `HasSpMVOpSetGlobalUserData`.
- Added: `pkg cusparse, method (SpMVOpDescr) MVOpDestroyDescr() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_destroyDescr`); check `HasSpMVOpDestroyDescr`.
- Added: `pkg cusparse, method (SpMVOpPlan) MVOpDestroyPlan() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_destroyPlan`); check `HasSpMVOpDestroyPlan`.
- Added: `pkg cusparse, type SpMVOpDescr uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOpDescr_t`).
- Added: `pkg cusparse, type SpMVOpPlan uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOpPlan_t`).

### driver

CUDA 13.1 (driver r590).

Component version: `13.1.80`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `b626f4790f46bc9324a1047f2fbcc9a42bc4a722b053056e61cc00da54ad6f32`.

- Added: `pkg driver, const AdFormatUint16Planar420` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT16_PLANAR_420`).
- Added: `pkg driver, const AdFormatUint16Planar422` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT16_PLANAR_422`).
- Added: `pkg driver, const AdFormatUint16Planar444` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT16_PLANAR_444`).
- Added: `pkg driver, const AdFormatUint16Semiplanar420` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT16_SEMIPLANAR_420`).
- Added: `pkg driver, const AdFormatUint16Semiplanar422` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT16_SEMIPLANAR_422`).
- Added: `pkg driver, const AdFormatUint16Semiplanar444` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT16_SEMIPLANAR_444`).
- Added: `pkg driver, const AdFormatUint8Packed422` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_PACKED_422`).
- Added: `pkg driver, const AdFormatUint8Packed444` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_PACKED_444`).
- Added: `pkg driver, const AdFormatUint8Planar420` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_PLANAR_420`).
- Added: `pkg driver, const AdFormatUint8Planar422` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_PLANAR_422`).
- Added: `pkg driver, const AdFormatUint8Planar444` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_PLANAR_444`).
- Added: `pkg driver, const AdFormatUint8Semiplanar420` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_SEMIPLANAR_420`).
- Added: `pkg driver, const AdFormatUint8Semiplanar422` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_SEMIPLANAR_422`).
- Added: `pkg driver, const AdFormatUint8Semiplanar444` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_AD_FORMAT_UINT8_SEMIPLANAR_444`).
- Added: `pkg driver, const CoredumpGzipCompress` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_GZIP_COMPRESS`).
- Added: `pkg driver, const DevAttrAtomicReductionSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED`).
- Added: `pkg driver, const DevResourceTypeWorkqueue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_RESOURCE_TYPE_WORKQUEUE`).
- Added: `pkg driver, const DevResourceTypeWorkqueueConfig` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG`).
- Added: `pkg driver, const DevSmResourceGroupBackfill` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_BACKFILL`).
- Added: `pkg driver, const DevSmResourceGroupDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_DEFAULT`).
- Added: `pkg driver, const ErrStreamDetached` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_STREAM_DETACHED`).
- Added: `pkg driver, const JITBinaryLoaderThreadCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_JIT_BINARY_LOADER_THREAD_COUNT`).
- Added: `pkg driver, const StreamAtomicReductionOpAdd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_STREAM_ATOMIC_REDUCTION_OP_ADD`).
- Added: `pkg driver, const StreamAtomicReductionOpAnd` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_STREAM_ATOMIC_REDUCTION_OP_AND`).
- Added: `pkg driver, const StreamAtomicReductionOpOr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_STREAM_ATOMIC_REDUCTION_OP_OR`).
- Added: `pkg driver, const StreamAtomicReductionUnsigned32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32`).
- Added: `pkg driver, const StreamAtomicReductionUnsigned64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_64`).
- Added: `pkg driver, const StreamMemOpAtomicReduction` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_STREAM_MEM_OP_ATOMIC_REDUCTION`).
- Added: `pkg driver, const WorkqueueScopeDeviceCtx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_WORKQUEUE_SCOPE_DEVICE_CTX`).
- Added: `pkg driver, const WorkqueueScopeGreenCtxBalanced` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED`).
- Added: `pkg driver, func DevSmResourceSplit(*DevResource, uint32, *DevResource, *DevResource, uint32, *CuDevSmResourceGroupParams) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDevSmResourceSplit`); check `HasDevSmResourceSplit`.
- New variant: `pkg driver, method (Device) MulticastBindAddrV2(uint64, uint, DevicePtr, uint, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMulticastBindAddr_v2`); check `HasMulticastBindAddrV2`.
- New variant: `pkg driver, method (Device) MulticastBindMemV2(uint64, uint, uint64, uint, uint, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMulticastBindMem_v2`); check `HasMulticastBindMemV2`.
- Added: `pkg driver, method (Graph) Id() (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphGetId`); check `HasGraphGetId`.
- Added: `pkg driver, method (GraphExec) Id() (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphExecGetId`); check `HasGraphExecGetId`.
- Added: `pkg driver, method (GraphNode) ContainingGraph() (Graph, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetContainingGraph`); check `HasGraphNodeGetContainingGraph`.
- Added: `pkg driver, method (GraphNode) LocalId() (uint32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetLocalId`); check `HasGraphNodeGetLocalId`.
- Added: `pkg driver, method (GraphNode) ToolsId() (uint64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetToolsId`); check `HasGraphNodeGetToolsId`.
- Added: `pkg driver, method (Stream) DevResource(DevResourceType) (DevResource, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamGetDevResource`); check `HasStreamGetDevResource`.
- Added: `pkg driver, type CuDevSmResourceGroupParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS`).
- Added: `pkg driver, type CuDevSmResourceGroupParams struct, CoscheduledSmCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS.coscheduledSmCount`).
- Added: `pkg driver, type CuDevSmResourceGroupParams struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS.flags`).
- Added: `pkg driver, type CuDevSmResourceGroupParams struct, PreferredCoscheduledSmCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS.preferredCoscheduledSmCount`).
- Added: `pkg driver, type CuDevSmResourceGroupParams struct, Reserved [11]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS.reserved`).
- Added: `pkg driver, type CuDevSmResourceGroupParams struct, SmCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS.smCount`).
- Added: `pkg driver, type DevResource struct, NextResource uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevResource_v1.nextResource`).
- Added: `pkg driver, type DevSmResource struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResource.flags`).
- Added: `pkg driver, type DevWorkqueueConfigResource struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueConfigResource`).
- Added: `pkg driver, type DevWorkqueueConfigResource struct, Device Device` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueConfigResource.device`).
- Added: `pkg driver, type DevWorkqueueConfigResource struct, SharingScope DevWorkqueueConfigScope` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueConfigResource.sharingScope`).
- Added: `pkg driver, type DevWorkqueueConfigResource struct, WqConcurrencyLimit uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueConfigResource.wqConcurrencyLimit`).
- Added: `pkg driver, type DevWorkqueueConfigScope int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueConfigScope`).
- Added: `pkg driver, type DevWorkqueueResource struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueResource`).
- Added: `pkg driver, type DevWorkqueueResource struct, Reserved [40]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevWorkqueueResource.reserved`).
- Added: `pkg driver, type DevsmresourcegroupFlags int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResourceGroup_flags`).
- Added: `pkg driver, type DevsmresourcesplitbycountFlags int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResourceSplitByCount_flags`).
- Added: `pkg driver, type StreamAtomicReductionDataType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamAtomicReductionDataType`).
- Added: `pkg driver, type StreamAtomicReductionOpType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamAtomicReductionOpType`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, Address DevicePtr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.address`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, Alias DevicePtr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.alias`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, DataType StreamAtomicReductionDataType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.dataType`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.flags`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, Operation StreamBatchMemOpType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.operation`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, ReductionOp StreamAtomicReductionOpType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.reductionOp`).
- Added: `pkg driver, type StreammemopatomicreductionparamsSt struct, Value uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamMemOpAtomicReductionParams_st.value`).

### nvfatbin

Component version: `13.1.115`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `208ddde872520aaf9fe388cff6a92ece1de7c033a9fdd573dbbf9829829bfb51`.

- Added: `pkg nvfatbin, method (Handle) AddTileIR(unsafe.Pointer, uint, string, string) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvFatbinAddTileIR`); check `HasAddTileIR`.

### nvml

CUDA 13.1 (driver r590).

Component version: `13.1.115`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `88fe69c3b2e73d414eea2101813ae5819b0f7c9a1c5e4e98fb44e1ef88748c7d`.

- Added: `pkg nvml, const FieldDevEdppMultiplier` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_EDPP_MULTIPLIER`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverridePrimaryFloorActOffset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_PRIMARY_FLOOR_ACT_OFFSET`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverridePrimaryFloorActWinMult` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_PRIMARY_FLOOR_ACT_WIN_MULT`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverridePrimaryFloorTarWinMult` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_PRIMARY_FLOOR_TAR_WIN_MULT`).
- Added: `pkg nvml, const FieldPwrSmoothingAdminOverrideSecondaryPowerFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_ADMIN_OVERRIDE_SECONDARY_POWER_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingDelayedPwrSmoothingSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_DELAYED_PWR_SMOOTHING_SUPPORTED`).
- Added: `pkg nvml, const FieldPwrSmoothingMinPrimaryFloorActOffset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_MIN_PRIMARY_FLOOR_ACT_OFFSET`).
- Added: `pkg nvml, const FieldPwrSmoothingMinPrimaryFloorActPoint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_MIN_PRIMARY_FLOOR_ACT_POINT`).
- Added: `pkg nvml, const FieldPwrSmoothingPrimaryPowerFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PRIMARY_POWER_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingProfilePrimaryFloorActOffset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_PRIMARY_FLOOR_ACT_OFFSET`).
- Added: `pkg nvml, const FieldPwrSmoothingProfilePrimaryFloorActWinMult` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_PRIMARY_FLOOR_ACT_WIN_MULT`).
- Added: `pkg nvml, const FieldPwrSmoothingProfilePrimaryFloorTarWinMult` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_PRIMARY_FLOOR_TAR_WIN_MULT`).
- Added: `pkg nvml, const FieldPwrSmoothingProfileSecondaryPowerFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_PROFILE_SECONDARY_POWER_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingSecondaryPowerFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_SECONDARY_POWER_FLOOR`).
- Added: `pkg nvml, const FieldPwrSmoothingWindowMultiplier` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_WINDOW_MULTIPLIER`).
- Added: `pkg nvml, const PowerProfileOperationClear` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_OPERATION_CLEAR`).
- Added: `pkg nvml, const PowerProfileOperationSet` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_OPERATION_SET`).
- Added: `pkg nvml, const PowerProfileOperationSetAndOverwrite` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_OPERATION_SET_AND_OVERWRITE`).
- Added: `pkg nvml, const PowerSmoothingProfileParamPrimaryFloorActOffset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_PRIMARY_FLOOR_ACT_OFFSET`).
- Added: `pkg nvml, const PowerSmoothingProfileParamPrimaryFloorActWinMult` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_PRIMARY_FLOOR_ACT_WIN_MULT`).
- Added: `pkg nvml, const PowerSmoothingProfileParamPrimaryFloorTarWinMult` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_PRIMARY_FLOOR_TAR_WIN_MULT`).
- Added: `pkg nvml, const PowerSmoothingProfileParamSecondaryPowerFloor` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SMOOTHING_PROFILE_PARAM_SECONDARY_POWER_FLOOR`).
- Added: `pkg nvml, const PrmCounterIdNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_NONE`).
- Added: `pkg nvml, const PrmCounterIdPpcntPhysicalLayerCtrsLinkDownEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PHYSICAL_LAYER_CTRS_LINK_DOWN_EVENTS`).
- Added: `pkg nvml, const PrmCounterIdPpcntPhysicalLayerCtrsSuccessfulRecoveryEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PHYSICAL_LAYER_CTRS_SUCCESSFUL_RECOVERY_EVENTS`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrRcvCodeErr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_RCV_CODE_ERR`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrRcvCodes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_RCV_CODES`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrRcvUncorrectableCode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_RCV_UNCORRECTABLE_CODE`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrSyncEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_SYNC_EVENTS`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrXmitCodes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_XMIT_CODES`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrXmitRetryCodes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_XMIT_RETRY_CODES`).
- Added: `pkg nvml, const PrmCounterIdPpcntPlrXmitRetryEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PLR_XMIT_RETRY_EVENTS`).
- Added: `pkg nvml, const PrmCounterIdPpcntPortcountersPortXmitWait` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_PORTCOUNTERS_PORT_XMIT_WAIT`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTimeBetweenLastTwoRecoveries` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TIME_BETWEEN_LAST_TWO_RECOVERIES`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTimeSinceLastRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TIME_SINCE_LAST_RECOVERY`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTotalSuccessfulRecoveryEvents` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TOTAL_SUCCESSFUL_RECOVERY_EVENTS`).
- Added: `pkg nvml, const PrmCounterIdPprmOperRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPRM_OPER_RECOVERY`).
- Added: `pkg nvml, const RusdPollAll` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_ALL`).
- Added: `pkg nvml, const RusdPollClock` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_CLOCK`).
- Added: `pkg nvml, const RusdPollFan` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_FAN`).
- Added: `pkg nvml, const RusdPollMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_MEMORY`).
- Added: `pkg nvml, const RusdPollNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_NONE`).
- Added: `pkg nvml, const RusdPollPci` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_PCI`).
- Added: `pkg nvml, const RusdPollPerf` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_PERF`).
- Added: `pkg nvml, const RusdPollPower` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_POWER`).
- Added: `pkg nvml, const RusdPollProcUtil` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_PROC_UTIL`).
- Added: `pkg nvml, const RusdPollThermal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_RUSD_POLL_THERMAL`).
- New variant: `pkg nvml, method (Device) ReadPRMCounters(*PRMCounterListV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceReadPRMCounters_v1`); check `HasDeviceReadPRMCounters`.
- New variant: `pkg nvml, method (Device) SetRusdSettings(*RusdSettingsV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetRusdSettings_v1`); check `HasDeviceSetRusdSettings`.
- New variant: `pkg nvml, method (Device) UnrepairableMemoryFlag() (UnrepairableMemoryStatusV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetUnrepairableMemoryFlag_v1`); check `HasDeviceGetUnrepairableMemoryFlag`.
- New variant: `pkg nvml, method (Device) WorkloadPowerProfileUpdateProfiles(*WorkloadPowerProfileUpdateProfilesV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileUpdateProfiles_v1`); check `HasDeviceWorkloadPowerProfileUpdateProfiles`.
- Added: `pkg nvml, type PRMCounterId int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterId_t`).
- Added: `pkg nvml, type PRMCounterInputV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterInput_v1_t`).
- Added: `pkg nvml, type PRMCounterInputV1 struct, LocalPort uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterInput_v1_t.localPort`).
- Added: `pkg nvml, type PRMCounterListV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterList_v1_t`).
- Added: `pkg nvml, type PRMCounterListV1 struct, Counters uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterList_v1_t.counters`).
- Added: `pkg nvml, type PRMCounterListV1 struct, NumCounters uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterList_v1_t.numCounters`).
- Added: `pkg nvml, type PRMCounterV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounter_v1_t`).
- Added: `pkg nvml, type PRMCounterV1 struct, CounterId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounter_v1_t.counterId`).
- Added: `pkg nvml, type PRMCounterV1 struct, CounterValue PRMCounterValueV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounter_v1_t.counterValue`).
- Added: `pkg nvml, type PRMCounterV1 struct, InData PRMCounterInputV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounter_v1_t.inData`).
- Added: `pkg nvml, type PRMCounterValueV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterValue_v1_t`).
- Added: `pkg nvml, type PRMCounterValueV1 struct, OutputType ValueType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterValue_v1_t.outputType`).
- Added: `pkg nvml, type PRMCounterValueV1 struct, OutputValue Value` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterValue_v1_t.outputValue`).
- Added: `pkg nvml, type PRMCounterValueV1 struct, Status Result` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPRMCounterValue_v1_t.status`).
- Added: `pkg nvml, type PowerProfileOperation int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPowerProfileOperation_t`).
- Added: `pkg nvml, type RusdSettingsV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRusdSettings_v1_t`).
- Added: `pkg nvml, type RusdSettingsV1 struct, PollMask uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRusdSettings_v1_t.pollMask`).
- Added: `pkg nvml, type RusdSettingsV1 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRusdSettings_v1_t.version`).
- Added: `pkg nvml, type UnrepairableMemoryStatusV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUnrepairableMemoryStatus_v1_t`).
- Added: `pkg nvml, type UnrepairableMemoryStatusV1 struct, BUnrepairableMemory uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlUnrepairableMemoryStatus_v1_t.bUnrepairableMemory`).
- Added: `pkg nvml, type WorkloadPowerProfileUpdateProfilesV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileUpdateProfiles_v1_t`).
- Added: `pkg nvml, type WorkloadPowerProfileUpdateProfilesV1 struct, Operation PowerProfileOperation` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileUpdateProfiles_v1_t.operation`).
- Added: `pkg nvml, type WorkloadPowerProfileUpdateProfilesV1 struct, UpdateProfilesMask Mask255` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlWorkloadPowerProfileUpdateProfiles_v1_t.updateProfilesMask`).
- Deprecated: `pkg nvml, method (Device) WorkloadPowerProfileClearRequestedProfiles(*WorkloadPowerProfileRequestedProfiles) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileClearRequestedProfiles`); check `HasDeviceWorkloadPowerProfileClearRequestedProfiles`.
- Deprecated: `pkg nvml, method (Device) WorkloadPowerProfileSetRequestedProfiles(*WorkloadPowerProfileRequestedProfiles) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceWorkloadPowerProfileSetRequestedProfiles`); check `HasDeviceWorkloadPowerProfileSetRequestedProfiles`.
- Removed from NVIDIA headers: `pkg nvml, const InitFlagNoAttach` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_INIT_FLAG_NO_ATTACH`).
- Removed from NVIDIA headers: `pkg nvml, const InitFlagNoGpus` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_INIT_FLAG_NO_GPUS`).

### nvrtc

Component version: `13.1.115`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `86077f16674ccea3e621ade9678887a37aca8f7500091aee4cabb1915e0c527b`.

- Added: `pkg nvrtc, option --Wreorder` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--Wreorder`).
- Added: `pkg nvrtc, option --warning-as-error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--warning-as-error`).
- Added: `pkg nvrtc, option --warning-as-error=all-warnings` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--warning-as-error=all-warnings`).
- Added: `pkg nvrtc, option --warning-as-error=deprecated-declarations` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--warning-as-error=deprecated-declarations`).
- Added: `pkg nvrtc, option --warning-as-error=reorder` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--warning-as-error=reorder`).
- Added: `pkg nvrtc, option -Werror` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-Werror`).
- Added: `pkg nvrtc, option -Werror=all-warnings` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Werror=all-warnings`).
- Added: `pkg nvrtc, option -Werror=deprecated-declarations` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Werror=deprecated-declarations`).
- Added: `pkg nvrtc, option -Werror=reorder` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Werror=reorder`).
- Added: `pkg nvrtc, option -Wreorder` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-Wreorder`).

### nvvm

Component version: `13.1.115`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `9038a2bf1237d9decdf99d90c4b43639536c9dbe4b3a40d1e6add5413a02096f`.

- Added: `pkg nvvm, func LLVMVersion(string) (int32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvvmLLVMVersion`); check `HasLLVMVersion`.

### sanitizer

Component version: `13.1.118`. Source profile: `profiles/linux-x86_64/cuda-13.1.2/redistrib.json`; archive SHA256 `b9637777a31cd0f0ffe1e965523e8b0d382019b8496855fd688c886988583cf4`.

No recorded API changes.

## CUDA 13.2

### cufft

Component version: `12.2.0.57`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `2bc1d6a45ee85bb2ab79bb3d534a924d121988179b7c5ffbf7a4bae2579d1f17`.

No recorded API changes.

### cufile

Component version: `1.17.1.22`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `f34cf7f5c174a210647e06ac63f708e1b16eedcc30ff1396c4fa7a9da4ab010e`.

- Added: `pkg cufile, const CufileParamGpuBounceBufferSlabCount` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_GPU_BOUNCE_BUFFER_SLAB_COUNT`).
- Added: `pkg cufile, const CufileParamGpuBounceBufferSlabSizeKb` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_GPU_BOUNCE_BUFFER_SLAB_SIZE_KB`).
- Added: `pkg cufile, const FallbackIoMode` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_FALLBACK_IO_MODE`).
- Added: `pkg cufile, const PosixIoMode` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_POSIX_IO_MODE`).
- Added: `pkg cufile, func ExportPCIeTopology(*uint8) error` [Go targets: linux-amd64,linux-arm64] (`cuFileExportPCIeTopology`); check `HasExportPCIeTopology`.
- Added: `pkg cufile, func GetParameterGpuBounceBufferSlabArray(*uint, *uint, int32) error` [Go targets: linux-amd64,linux-arm64] (`cuFileGetParameterGpuBounceBufferSlabArray`); check `HasGetParameterGpuBounceBufferSlabArray`.
- Added: `pkg cufile, func SetParameterGpuBounceBufferSlabArray(*uint, *uint, int32) error` [Go targets: linux-amd64,linux-arm64] (`cuFileSetParameterGpuBounceBufferSlabArray`); check `HasSetParameterGpuBounceBufferSlabArray`.

### cupti

Component version: `13.2.86`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `453099a771052573c007426d837ff2031bf7bbe4970d50d1e8b7133eebc6d658`.

No recorded API changes.

### curand

Component version: `10.4.2.66`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `f682166d50b81d3f1833c1d5a29cfe06871ec8e48991ffdeac367ba6430cf6a7`.

No recorded API changes.

### cusparse

Component version: `12.7.10.12`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `4ec34b152aef761ed707b95b890886c5b38c2310374093f1c16d4d7663787021`.

No recorded API changes.

### driver

CUDA 13.2 (driver r595).

Component version: `13.2.86`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `d6be2b3546fa93e5dec9e3d118d31f9540d0b7af5319ee3c6726f202dfc5b5d4`.

- Added: `pkg driver, const GraphChildGraphOwnershipInvalid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_CHILD_GRAPH_OWNERSHIP_INVALID`).
- Added: `pkg driver, const HostTaskBlocking` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_HOST_TASK_BLOCKING`).
- Added: `pkg driver, const HostTaskSpinwait` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_HOST_TASK_SPINWAIT`).
- Added: `pkg driver, const LaunchAttributePortableClusterSizeMode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE`).
- Added: `pkg driver, const LaunchAttributeSharedMemoryMode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE`).
- Added: `pkg driver, const LaunchPortableClusterModeAllowNonPortable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_PORTABLE_CLUSTER_MODE_ALLOW_NON_PORTABLE`).
- Added: `pkg driver, const LaunchPortableClusterModeDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_PORTABLE_CLUSTER_MODE_DEFAULT`).
- Added: `pkg driver, const LaunchPortableClusterModeRequirePortable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LAUNCH_PORTABLE_CLUSTER_MODE_REQUIRE_PORTABLE`).
- Added: `pkg driver, const MemLocationTypeInvisible` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_LOCATION_TYPE_INVISIBLE`).
- Added: `pkg driver, const MempoolAttrAllocationType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_ALLOCATION_TYPE`).
- Added: `pkg driver, const MempoolAttrExportHandleTypes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_EXPORT_HANDLE_TYPES`).
- Added: `pkg driver, const MempoolAttrHwDecompressEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_HW_DECOMPRESS_ENABLED`).
- Added: `pkg driver, const MempoolAttrLocationId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_LOCATION_ID`).
- Added: `pkg driver, const MempoolAttrLocationType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_LOCATION_TYPE`).
- Added: `pkg driver, const MempoolAttrMaxPoolSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_MAX_POOL_SIZE`).
- Added: `pkg driver, const SharedMemoryModeAllowNonPortable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_SHARED_MEMORY_MODE_ALLOW_NON_PORTABLE`).
- Added: `pkg driver, const SharedMemoryModeDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_SHARED_MEMORY_MODE_DEFAULT`).
- Added: `pkg driver, const SharedMemoryModeRequirePortable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_SHARED_MEMORY_MODE_REQUIRE_PORTABLE`).
- Added: `pkg driver, const StreamCigDataTypeD3d12CommandList` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`STREAM_CIG_DATA_TYPE_D3D12_COMMAND_LIST`).
- Added: `pkg driver, func CoredumpRegisterCompleteCallback(uintptr, uintptr) (CoredumpCallbackHandle, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCoredumpRegisterCompleteCallback`); check `HasCoredumpRegisterCompleteCallback`.
- Added: `pkg driver, func CoredumpRegisterStartCallback(uintptr, uintptr) (CoredumpCallbackHandle, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCoredumpRegisterStartCallback`); check `HasCoredumpRegisterStartCallback`.
- Added: `pkg driver, method (CoredumpCallbackHandle) DeregisterCompleteCallback() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCoredumpDeregisterCompleteCallback`); check `HasCoredumpDeregisterCompleteCallback`.
- Added: `pkg driver, method (CoredumpCallbackHandle) DeregisterStartCallback() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCoredumpDeregisterStartCallback`); check `HasCoredumpDeregisterStartCallback`.
- Added: `pkg driver, method (DevicePtr) MemcpyWithAttributesAsync(DevicePtr, uint, *MemcpyAttributes, Stream) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpyWithAttributesAsync`); check `HasMemcpyWithAttributesAsync`.
- Added: `pkg driver, method (Function) ParamCount() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuFuncGetParamCount`); check `HasFuncGetParamCount`.
- Added: `pkg driver, method (GraphNode) Params() (GraphNodeParams, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeGetParams`); check `HasGraphNodeGetParams`.
- Added: `pkg driver, method (Kernel) ParamCount() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuKernelGetParamCount`); check `HasKernelGetParamCount`.
- Added: `pkg driver, method (Stream) BeginCaptureToCig(*StreamCigCaptureParams) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamBeginCaptureToCig`); check `HasStreamBeginCaptureToCig`.
- Added: `pkg driver, method (Stream) EndCaptureToCig() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamEndCaptureToCig`); check `HasStreamEndCaptureToCig`.
- New variant: `pkg driver, method (Stream) LaunchHostFuncV2(uintptr, uintptr, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLaunchHostFunc_v2`); check `HasLaunchHostFuncV2`.
- Added: `pkg driver, method (Stream) Memcpy3DWithAttributesAsync(*Memcpy3dBatchOp, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemcpy3DWithAttributesAsync`); check `HasMemcpy3DWithAttributesAsync`.
- Added: `pkg driver, type CoredumpCallbackHandle uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcoredumpCallbackHandle`).
- Added: `pkg driver, type CoredumpStatusCallback func(uintptr, int32, Device)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcoredumpStatusCallback`).
- Added: `pkg driver, type HostNodeParamsV2 struct, SyncMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_HOST_NODE_PARAMS_v2.syncMode`).
- Added: `pkg driver, type HostTaskSyncMode int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUhostTaskSyncMode`).
- Added: `pkg driver, type LaunchAttributePortableClusterMode int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlaunchAttributePortableClusterMode`).
- Added: `pkg driver, type SharedMemoryMode int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUsharedMemoryMode`).
- Added: `pkg driver, type StreamCigCaptureParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamCigCaptureParams`).
- Added: `pkg driver, type StreamCigCaptureParams struct, StreamCigParams uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamCigCaptureParams.streamCigParams`).
- Added: `pkg driver, type StreamCigDataType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamCigDataType`).
- Added: `pkg driver, type StreamCigParam struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamCigParam`).
- Added: `pkg driver, type StreamCigParam struct, StreamSharedData uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamCigParam.streamSharedData`).
- Added: `pkg driver, type StreamCigParam struct, StreamSharedDataType StreamCigDataType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUstreamCigParam.streamSharedDataType`).

### nvfatbin

Component version: `13.2.86`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `ebb8159ba8ff4eb0804070b7a139c34fccd815651e4fd0e06151c1d0cff4a09d`.

No recorded API changes.

### nvml

CUDA 13.2 (driver r595).

Component version: `13.2.86`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `28ef22331ee9a20b7875c658db21e9364b4a3fecaac15280640154fc9c892cc7`.

- Added: `pkg nvml, const FieldDevNvlinkCountRawBerLane0V2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_BER_LANE0_V2`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawBerLane1V2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_BER_LANE1_V2`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawBerV2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_BER_V2`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawErrorsLane0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_ERRORS_LANE0`).
- Added: `pkg nvml, const FieldDevNvlinkCountRawErrorsLane1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_COUNT_RAW_ERRORS_LANE1`).
- Added: `pkg nvml, const FieldDevNvlinkPlrXmitBlocks` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_PLR_XMIT_BLOCKS`).
- Added: `pkg nvml, const FieldDevNvlinkPlrXmitRetryBlocks` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_PLR_XMIT_RETRY_BLOCKS`).
- Added: `pkg nvml, const FieldDevRemappedRowsCorInactive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_REMAPPED_ROWS_COR_INACTIVE`).
- Added: `pkg nvml, const FieldDevRemappedRowsUncInactive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_REMAPPED_ROWS_UNC_INACTIVE`).
- Added: `pkg nvml, const GpmMetricDfmaCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_DFMA_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricDmmaCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_DMMA_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricDmmaTensorUtil` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_DMMA_TENSOR_UTIL`).
- Added: `pkg nvml, const GpmMetricFP16CyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_FP16_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricFP32CyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_FP32_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricFP64CyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_FP64_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricHmmaCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_HMMA_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricImmaCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_IMMA_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricIntegerCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_INTEGER_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricMmaCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_MMA_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricNvlinkL0Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L0_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL0Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L0_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL10Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L10_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL10Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L10_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL11Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L11_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL11Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L11_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL12Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L12_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL12Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L12_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL13Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L13_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL13Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L13_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL14Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L14_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL14Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L14_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL15Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L15_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL15Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L15_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL16Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L16_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL16Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L16_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL17Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L17_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL17Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L17_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL1Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L1_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL1Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L1_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL2Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L2_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL2Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L2_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL3Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L3_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL3Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L3_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL4Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L4_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL4Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L4_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL5Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L5_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL5Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L5_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL6Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L6_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL6Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L6_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL7Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L7_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL7Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L7_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL8Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L8_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL8Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L8_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL9Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L9_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL9Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L9_TX`).
- Added: `pkg nvml, const GpmMetricPcieRx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_PCIE_RX`).
- Added: `pkg nvml, const GpmMetricPcieTx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_PCIE_TX`).
- Added: `pkg nvml, const GpmMetricSmCyclesActive` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_SM_CYCLES_ACTIVE`).
- Added: `pkg nvml, const GpmMetricSmCyclesElapsed` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_SM_CYCLES_ELAPSED`).
- Added: `pkg nvml, const GpuFabricHealthMaskIncorrectConfigurationGpuStateInvalid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_GPU_STATE_INVALID`).
- Added: `pkg nvml, const GpuFabricHealthMaskPartitionAssignedFalse` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_PARTITION_ASSIGNED_FALSE`).
- Added: `pkg nvml, const GpuFabricHealthMaskPartitionAssignedNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_PARTITION_ASSIGNED_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskPartitionAssignedTrue` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_PARTITION_ASSIGNED_TRUE`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftPartitionAssigned` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_PARTITION_ASSIGNED`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthPartitionAssigned` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_PARTITION_ASSIGNED`).
- Added: `pkg nvml, const GpuInstanceProfile3SliceGfx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_PROFILE_3_SLICE_GFX`).
- Added: `pkg nvml, const VgpuSchedulerEngineTypeNvenc0` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VGPU_SCHEDULER_ENGINE_TYPE_NVENC0`).
- Added: `pkg nvml, const VgpuSchedulerEngineTypeNvenc1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_VGPU_SCHEDULER_ENGINE_TYPE_NVENC1`).
- New variant: `pkg nvml, method (Device) RemappedRowsV2() (RemappedRowsInfoV2, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetRemappedRows_v2`); check `HasDeviceGetRemappedRowsV2`.
- New variant: `pkg nvml, method (Device) SetVgpuSchedulerStateV2(*VgpuSchedulerStateV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetVgpuSchedulerState_v2`); check `HasDeviceSetVgpuSchedulerStateV2`.
- Added: `pkg nvml, method (Device) VgpuForceGspUnload() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceVgpuForceGspUnload`); check `HasDeviceVgpuForceGspUnload`.
- New variant: `pkg nvml, method (Device) VgpuSchedulerLogV2(*VgpuSchedulerLogInfoV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuSchedulerLog_v2`); check `HasDeviceGetVgpuSchedulerLogV2`.
- New variant: `pkg nvml, method (Device) VgpuSchedulerStateV2(*VgpuSchedulerStateInfoV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetVgpuSchedulerState_v2`); check `HasDeviceGetVgpuSchedulerStateV2`.
- New variant: `pkg nvml, method (GpuInstance) SetVgpuSchedulerStateV2(*VgpuSchedulerStateV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceSetVgpuSchedulerState_v2`); check `HasGpuInstanceSetVgpuSchedulerStateV2`.
- New variant: `pkg nvml, method (GpuInstance) VgpuSchedulerLogV2(*VgpuSchedulerLogInfoV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerLog_v2`); check `HasGpuInstanceGetVgpuSchedulerLogV2`.
- New variant: `pkg nvml, method (GpuInstance) VgpuSchedulerStateV2(*VgpuSchedulerStateInfoV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuInstanceGetVgpuSchedulerState_v2`); check `HasGpuInstanceGetVgpuSchedulerStateV2`.
- Added: `pkg nvml, type RemappedRowsInfoV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t`).
- Added: `pkg nvml, type RemappedRowsInfoV2 struct, BFailureOccurred uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t.bFailureOccurred`).
- Added: `pkg nvml, type RemappedRowsInfoV2 struct, BPending uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t.bPending`).
- Added: `pkg nvml, type RemappedRowsInfoV2 struct, CorrActiveRemaps uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t.corrActiveRemaps`).
- Added: `pkg nvml, type RemappedRowsInfoV2 struct, CorrInactiveRemaps uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t.corrInactiveRemaps`).
- Added: `pkg nvml, type RemappedRowsInfoV2 struct, UncActiveRemaps uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t.uncActiveRemaps`).
- Added: `pkg nvml, type RemappedRowsInfoV2 struct, UncInactiveRemaps uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRemappedRowsInfo_v2_t.uncInactiveRemaps`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, CumulativePreemptionTime uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.cumulativePreemptionTime`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, SwRunlistId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.swRunlistId`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, TargetTimeSlice uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.targetTimeSlice`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, TimeRun uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.timeRun`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, TimeRunTotal uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.timeRunTotal`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, Timestamp uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.timestamp`).
- Added: `pkg nvml, type VgpuSchedulerLogEntryV2 struct, Weight uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogEntry_v2_t.weight`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct, AvgFactor uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t.avgFactor`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct, EngineId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t.engineId`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct, EntriesCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t.entriesCount`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct, LogEntries [200]VgpuSchedulerLogEntryV2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t.logEntries`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct, SchedulerPolicy uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t.schedulerPolicy`).
- Added: `pkg nvml, type VgpuSchedulerLogInfoV2 struct, Timeslice uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerLogInfo_v2_t.timeslice`).
- Added: `pkg nvml, type VgpuSchedulerStateInfoV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v2_t`).
- Added: `pkg nvml, type VgpuSchedulerStateInfoV2 struct, AvgFactor uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v2_t.avgFactor`).
- Added: `pkg nvml, type VgpuSchedulerStateInfoV2 struct, EngineId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v2_t.engineId`).
- Added: `pkg nvml, type VgpuSchedulerStateInfoV2 struct, SchedulerPolicy uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v2_t.schedulerPolicy`).
- Added: `pkg nvml, type VgpuSchedulerStateInfoV2 struct, Timeslice uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerStateInfo_v2_t.timeslice`).
- Added: `pkg nvml, type VgpuSchedulerStateV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v2_t`).
- Added: `pkg nvml, type VgpuSchedulerStateV2 struct, AvgFactor uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v2_t.avgFactor`).
- Added: `pkg nvml, type VgpuSchedulerStateV2 struct, EngineId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v2_t.engineId`).
- Added: `pkg nvml, type VgpuSchedulerStateV2 struct, Frequency uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v2_t.frequency`).
- Added: `pkg nvml, type VgpuSchedulerStateV2 struct, SchedulerPolicy uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlVgpuSchedulerState_v2_t.schedulerPolicy`).

### nvrtc

Component version: `13.2.86`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `6e0661e31a43c22ad030637adeb881822249ffb2a14a19691828f117f5ab2de9`.

- Added: `pkg nvrtc, method (Program) TileIR() ([]uint8, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetTileIR`); check `HasGetTileIR`.
- Added: `pkg nvrtc, method (Program) TileIRSize() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetTileIRSize`); check `HasGetTileIRSize`.

### nvvm

Component version: `13.2.86`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `029fc2a43904a2208a83dfd5834c4c343394d1117279f849863ae94208a88b8a`.

No recorded API changes.

### sanitizer

Component version: `13.2.87`. Source profile: `profiles/linux-x86_64/cuda-13.2.2/redistrib.json`; archive SHA256 `664570679f04d7ca1a124e1fcf1a84f0d9f511c857b01bae188a1d783025a15c`.

No recorded API changes.

## CUDA 13.3

### cufft

Component version: `12.3.0.29`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `b2404952a5d630fbbc13e12d36975ef87a9c05c71c321c2cb5b3820789e47462`.

No recorded API changes.

### cufile

Component version: `1.18.1.6`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `5c67df2f09fb5538bf1687e0ad03bbda438f816808049ff4975547b91a6a71a6`.

No recorded API changes.

### cupti

Component version: `13.3.75`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `5f9df946729a39830ebee4f3467cd28b5bf05740bf753fb780706e66531cc53e`.

No recorded API changes.

### curand

Component version: `10.4.3.29`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `0218e62ab413e435dcd0274ec8e63b62214e6aba8519201061d1597e73caadbb`.

No recorded API changes.

### cusparse

Component version: `12.8.2.51`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `291ed8fe182ef19774363ea8194a760098fd24ffd39dae06145f06b5f237d2e2`.

- Added: `pkg cusparse, const SpgeamALG1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPGEAM_ALG1`).
- Added: `pkg cusparse, const SpgeamAlgDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPGEAM_ALG_DEFAULT`).
- Added: `pkg cusparse, const SpmvopALG1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMVOP_ALG1`).
- Added: `pkg cusparse, const SpmvopALG2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMVOP_ALG2`).
- Added: `pkg cusparse, const SpmvopAlgDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMVOP_ALG_DEFAULT`).
- Added: `pkg cusparse, func HasSpMVOpBufferSizeWithAlgorithm() bool` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_bufferSize`); check `HasSpMVOpBufferSizeWithAlgorithm`.
- Added: `pkg cusparse, func HasSpMVOpCreateDescrWithAlgorithm() bool` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_createDescr`); check `HasSpMVOpCreateDescrWithAlgorithm`.
- Added: `pkg cusparse, method (Handle) SpMVOpBufferSizeWithAlgorithm(Operation, ConstSpMatDescr, ConstDnVecDescr, DnVecDescr, DnVecDescr, DataType, SpMVOpAlg) (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_bufferSize`); check `HasSpMVOpBufferSizeWithAlgorithm`.
- Added: `pkg cusparse, method (Handle) SpMVOpCreateDescrWithAlgorithm(Operation, ConstSpMatDescr, ConstDnVecDescr, DnVecDescr, DnVecDescr, DataType, SpMVOpAlg, driver.DevicePtr) (SpMVOpDescr, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOp_createDescr`); check `HasSpMVOpCreateDescrWithAlgorithm`.
- Added: `pkg cusparse, type SpGEAMAlg int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpGEAMAlg_t`).
- Added: `pkg cusparse, type SpGEAMDescr uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpGEAMDescr_t`).
- Added: `pkg cusparse, type SpMVOpAlg int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVOpAlg_t`).

### driver

CUDA 13.3 (driver r610).

Component version: `13.3.29`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `1e59c4888267d27ba1a9bd0f3669a6439db1334a96e754cd9013c7c73e18dc9d`.

- Added: `pkg driver, const CoredumpFaultedContextsOnly` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_FAULTED_CONTEXTS_ONLY`).
- Added: `pkg driver, const CoredumpLogOnly` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_LOG_ONLY`).
- Added: `pkg driver, const CoredumpNoErrbarAtExit` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_NO_ERRBAR_AT_EXIT`).
- Added: `pkg driver, const DevAttrD3d12CigStreamsSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_D3D12_CIG_STREAMS_SUPPORTED`).
- Added: `pkg driver, const DevAttrDmaBufMmapSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED`).
- Added: `pkg driver, const DevAttrLogicalEndpointCountedOpsSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED`).
- Added: `pkg driver, const DevAttrLogicalEndpointMulticastSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_MULTICAST_SUPPORTED`).
- Added: `pkg driver, const DevAttrLogicalEndpointUnicastAccessOnOwnerDeviceSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_OWNER_DEVICE_SUPPORTED`).
- Added: `pkg driver, const DevAttrLogicalEndpointUnicastSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED`).
- Added: `pkg driver, const ErrGraphRecaptureFailure` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_GRAPH_RECAPTURE_FAILURE`).
- Added: `pkg driver, const FuncAttributeDeviceNodeUpdateSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_FUNC_ATTRIBUTE_DEVICE_NODE_UPDATE_SUPPORTED`).
- Added: `pkg driver, const GraphNodeTypeReserved16` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_NODE_TYPE_RESERVED_16`).
- Added: `pkg driver, const GraphRecaptureEligibleForUpdate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_RECAPTURE_ELIGIBLE_FOR_UPDATE`).
- Added: `pkg driver, const GraphRecaptureError` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_RECAPTURE_ERROR`).
- Added: `pkg driver, const GraphRecaptureIneligibleForUpdate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_RECAPTURE_INELIGIBLE_FOR_UPDATE`).
- Added: `pkg driver, const GreenCtxNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GREEN_CTX_NONE`).
- Added: `pkg driver, const LogicalEndpointFlagCountedOps` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS`).
- Added: `pkg driver, const LogicalEndpointFlagNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_FLAG_NONE`).
- Added: `pkg driver, const LogicalEndpointIpcHandleTypeFabric` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC`).
- Added: `pkg driver, const LogicalEndpointIpcHandleTypeNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_NONE`).
- Added: `pkg driver, const LogicalEndpointTypeInvalid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_TYPE_INVALID`).
- Added: `pkg driver, const LogicalEndpointTypeMulticast` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_TYPE_MULTICAST`).
- Added: `pkg driver, const LogicalEndpointTypeUnicast` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LOGICAL_ENDPOINT_TYPE_UNICAST`).
- Added: `pkg driver, func LogicalEndpointCreate(LogicalEndpointId, *LogicalEndpointProp) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointCreate`); check `HasLogicalEndpointCreate`.
- Added: `pkg driver, func LogicalEndpointDestroy(LogicalEndpointId) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointDestroy`); check `HasLogicalEndpointDestroy`.
- Added: `pkg driver, func LogicalEndpointExport(uintptr, LogicalEndpointId, LogicalEndpointIpcHandleType) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointExport`); check `HasLogicalEndpointExport`.
- Added: `pkg driver, func LogicalEndpointGetLimits(*LogicalEndpointProp) (uint64, uint64, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointGetLimits`); check `HasLogicalEndpointGetLimits`.
- Added: `pkg driver, func LogicalEndpointIdRelease(LogicalEndpointId, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointIdRelease`); check `HasLogicalEndpointIdRelease`.
- Added: `pkg driver, func LogicalEndpointIdReserve(uint32) (LogicalEndpointId, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointIdReserve`); check `HasLogicalEndpointIdReserve`.
- Added: `pkg driver, func LogicalEndpointImport(LogicalEndpointId, uintptr, LogicalEndpointIpcHandleType) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointImport`); check `HasLogicalEndpointImport`.
- Added: `pkg driver, func LogicalEndpointQuery(LogicalEndpointId, uint32) (int32, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointQuery`); check `HasLogicalEndpointQuery`.
- Added: `pkg driver, method (Device) LogicalEndpointAdd(LogicalEndpointId) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointAddDevice`); check `HasLogicalEndpointAddDevice`.
- Added: `pkg driver, method (Device) LogicalEndpointBindAddr(LogicalEndpointId, uint64, uintptr, uint64, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointBindAddr`); check `HasLogicalEndpointBindAddr`.
- Added: `pkg driver, method (Device) LogicalEndpointBindMem(LogicalEndpointId, uint64, uint64, uint64, uint64, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointBindMem`); check `HasLogicalEndpointBindMem`.
- Added: `pkg driver, method (Device) LogicalEndpointUnbind(LogicalEndpointId, uint64, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuLogicalEndpointUnbind`); check `HasLogicalEndpointUnbind`.
- Added: `pkg driver, method (Stream) BeginRecaptureToGraph(StreamCaptureMode, Graph, uintptr, uintptr) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuStreamBeginRecaptureToGraph`); check `HasStreamBeginRecaptureToGraph`.
- Added: `pkg driver, type GraphRecaptureCallback func(uintptr, GraphNode, uintptr, uintptr, GraphRecaptureStatus) Result` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphRecaptureCallback`).
- Added: `pkg driver, type GraphRecaptureStatus int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUgraphRecaptureStatus`).
- Added: `pkg driver, type LogicalEndpointFabricHandle struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointFabricHandle`).
- Added: `pkg driver, type LogicalEndpointFabricHandle struct, Data [64]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointFabricHandle.data`).
- Added: `pkg driver, type LogicalEndpointFlag int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointFlag`).
- Added: `pkg driver, type LogicalEndpointId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointId`).
- Added: `pkg driver, type LogicalEndpointIpcHandleType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointIpcHandleType`).
- Added: `pkg driver, type LogicalEndpointProp struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointProp`).
- Added: `pkg driver, type LogicalEndpointProp struct, AnonymousUnion [1]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointProp.anonymousUnion`).
- Added: `pkg driver, type LogicalEndpointProp struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointProp.flags`).
- Added: `pkg driver, type LogicalEndpointProp struct, IpcHandleTypes uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointProp.ipcHandleTypes`).
- Added: `pkg driver, type LogicalEndpointProp struct, Size uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointProp.size`).
- Added: `pkg driver, type LogicalEndpointProp struct, Type LogicalEndpointType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointProp.type`).
- Added: `pkg driver, type LogicalEndpointType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUlogicalEndpointType`).

### nvfatbin

Component version: `13.3.29`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `f3e933b61a26f7b1f8b053bac4a66193e115b006911e2e493623ca01ec8560d4`.

No recorded API changes.

### nvml

CUDA 13.3 (driver r610).

Component version: `13.3.29`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `b62508923dadc0ac79fb1846eeb444296813cb077964e0c8348ba051bc0160aa`.

- Added: `pkg nvml, const ComputeInstanceProfile7SliceNvl` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_COMPUTE_INSTANCE_PROFILE_7_SLICE_NVL`).
- Added: `pkg nvml, const CperAccessTypeGpu` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CPER_ACCESS_TYPE_GPU`).
- Added: `pkg nvml, const DeviceArchRubin` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ARCH_RUBIN`).
- Added: `pkg nvml, const FieldDevMclkMinSwitchIntervalMilliseconds` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_MCLK_MIN_SWITCH_INTERVAL_MILLISECONDS`).
- Added: `pkg nvml, const FieldDevMclkSwitchType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_MCLK_SWITCH_TYPE`).
- Added: `pkg nvml, const FieldDevMmaStallPercent` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_MMA_STALL_PERCENT`).
- Added: `pkg nvml, const FieldDevNvlinkGetDataRate` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_NVLINK_GET_DATA_RATE`).
- Added: `pkg nvml, const FieldPwrSmoothingSocPowerSmoothingEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_SOC_POWER_SMOOTHING_ENABLED`).
- Added: `pkg nvml, const GpmMetricNvlinkL18Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L18_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL18RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L18_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL18Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L18_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL18TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L18_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL19Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L19_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL19RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L19_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL19Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L19_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL19TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L19_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL20Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L20_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL20RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L20_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL20Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L20_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL20TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L20_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL21Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L21_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL21RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L21_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL21Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L21_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL21TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L21_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL22Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L22_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL22RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L22_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL22Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L22_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL22TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L22_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL23Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L23_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL23RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L23_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL23Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L23_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL23TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L23_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL24Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L24_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL24RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L24_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL24Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L24_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL24TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L24_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL25Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L25_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL25RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L25_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL25Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L25_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL25TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L25_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL26Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L26_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL26RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L26_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL26Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L26_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL26TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L26_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL27Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L27_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL27RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L27_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL27Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L27_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL27TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L27_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL28Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L28_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL28RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L28_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL28Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L28_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL28TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L28_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL29Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L29_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL29RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L29_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL29Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L29_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL29TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L29_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL30Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L30_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL30RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L30_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL30Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L30_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL30TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L30_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL31Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L31_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL31RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L31_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL31Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L31_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL31TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L31_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL32Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L32_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL32RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L32_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL32Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L32_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL32TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L32_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL33Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L33_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL33RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L33_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL33Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L33_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL33TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L33_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL34Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L34_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL34RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L34_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL34Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L34_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL34TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L34_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL35Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L35_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL35RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L35_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL35Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L35_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL35TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L35_TX_PER_SEC`).
- Added: `pkg nvml, const GpuRecoveryActionRecoverImexDomain` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_RECOVER_IMEX_DOMAIN`).
- Added: `pkg nvml, const MclkSwitchTypeDeferred` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_MCLK_SWITCH_TYPE_DEFERRED`).
- Added: `pkg nvml, const MclkSwitchTypeNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_MCLK_SWITCH_TYPE_NOT_SUPPORTED`).
- Added: `pkg nvml, const MclkSwitchTypeRuntime` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_MCLK_SWITCH_TYPE_RUNTIME`).
- Added: `pkg nvml, const NvlinkVersion60` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_VERSION_6_0`).
- Added: `pkg nvml, const PowerScopeCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SCOPE_COUNT`).
- Added: `pkg nvml, const PowerScopeGpuBase` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_SCOPE_GPU_BASE`).
- Added: `pkg nvml, const ProcessModeAll` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PROCESS_MODE_ALL`).
- Added: `pkg nvml, const ProcessModeCompute` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PROCESS_MODE_COMPUTE`).
- Added: `pkg nvml, const ProcessModeGraphics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PROCESS_MODE_GRAPHICS`).
- Added: `pkg nvml, const ProcessModeMps` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PROCESS_MODE_MPS`).
- New variant: `pkg nvml, func SystemGetCPER(*GetCPERV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemGetCPER_v1`); check `HasSystemGetCPER`.
- New variant: `pkg nvml, method (Device) AccountingStatsV2(*AccountingStatsV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetAccountingStats_v2`); check `HasDeviceGetAccountingStatsV2`.
- New variant: `pkg nvml, method (Device) BBXTimeData(*BBXTimeDataV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetBBXTimeData_v1`); check `HasDeviceGetBBXTimeData`.
- Added: `pkg nvml, type AccountingStatsV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t`).
- Added: `pkg nvml, type AccountingStatsV2 struct, GpuUtilization uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.gpuUtilization`).
- Added: `pkg nvml, type AccountingStatsV2 struct, IsRunning uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.isRunning`).
- Added: `pkg nvml, type AccountingStatsV2 struct, MaxMemoryUsage uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.maxMemoryUsage`).
- Added: `pkg nvml, type AccountingStatsV2 struct, MemoryUtilization uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.memoryUtilization`).
- Added: `pkg nvml, type AccountingStatsV2 struct, Pid uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.pid`).
- Added: `pkg nvml, type AccountingStatsV2 struct, SampleCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.sampleCount`).
- Added: `pkg nvml, type AccountingStatsV2 struct, StartTime uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.startTime`).
- Added: `pkg nvml, type AccountingStatsV2 struct, SumFbUtil uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.sumFbUtil`).
- Added: `pkg nvml, type AccountingStatsV2 struct, SumGpuUtil uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.sumGpuUtil`).
- Added: `pkg nvml, type AccountingStatsV2 struct, Time uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAccountingStats_v2_t.time`).
- Added: `pkg nvml, type BBXTimeDataV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlBBXTimeData_v1_t`).
- Added: `pkg nvml, type BBXTimeDataV1 struct, TimeRun uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlBBXTimeData_v1_t.timeRun`).
- Added: `pkg nvml, type CPERCursorV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCPERCursor_v1_t`).
- Added: `pkg nvml, type CPERCursorV1 struct, CperTypeMask uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCPERCursor_v1_t.cperTypeMask`).
- Added: `pkg nvml, type CPERCursorV1 struct, Handle uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCPERCursor_v1_t.handle`).
- Added: `pkg nvml, type CPERCursorV1 struct, Uuid [80]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCPERCursor_v1_t.uuid`).
- Added: `pkg nvml, type CPERType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCPERType_t`).
- Added: `pkg nvml, type GetCPERV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetCPER_v1_t`).
- Added: `pkg nvml, type GetCPERV1 struct, Buffer uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetCPER_v1_t.buffer`).
- Added: `pkg nvml, type GetCPERV1 struct, BufferSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetCPER_v1_t.bufferSize`).
- Added: `pkg nvml, type GetCPERV1 struct, Cursor CPERCursorV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetCPER_v1_t.cursor`).
- Added: `pkg nvml, type ProcessMode int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlProcessMode_t`).

### nvrtc

Component version: `13.3.33`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `9e8f78278215babd1236b137252424ca7912c185bd093201f5d97f7dd763b74a`.

- Added: `pkg nvrtc, const ErrBusy` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVRTC_ERROR_BUSY`).
- Added: `pkg nvrtc, func GetBundledHeadersInfo() (BundledHeadersInfo, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcGetBundledHeadersInfo`); check `HasGetBundledHeadersInfo`.
- Added: `pkg nvrtc, func InstallBundledHeaders(string, uint32) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcInstallBundledHeaders`); check `HasInstallBundledHeaders`.
- Added: `pkg nvrtc, func RemoveBundledHeaders(string) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcRemoveBundledHeaders`); check `HasRemoveBundledHeaders`.
- Added: `pkg nvrtc, option --default-tile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--default-tile`).
- Added: `pkg nvrtc, option --diagnose-implicit-tile-var` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--diagnose-implicit-tile-var`).
- Added: `pkg nvrtc, option --enable-tile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--enable-tile`).
- Added: `pkg nvrtc, option --simt-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--simt-only`).
- Added: `pkg nvrtc, option --std=c++23` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--std=c++23`).
- Added: `pkg nvrtc, option --tile-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--tile-only`).
- Added: `pkg nvrtc, option --use-bundled-headers` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--use-bundled-headers`).
- Added: `pkg nvrtc, option -diagnose-implicit-tile-var` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-diagnose-implicit-tile-var`).
- Added: `pkg nvrtc, option -enable-tile` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-enable-tile`).
- Added: `pkg nvrtc, option -simt-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-simt-only`).
- Added: `pkg nvrtc, option -std=c++23` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-std=c++23`).
- Added: `pkg nvrtc, option -tile-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-tile-only`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct, Available int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo.available`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct, CompressedSize uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo.compressedSize`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct, CudaVersionMajor int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo.cudaVersionMajor`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct, CudaVersionMinor int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo.cudaVersionMinor`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct, NumFiles uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo.numFiles`).
- Added: `pkg nvrtc, type BundledHeadersInfo struct, UncompressedSize uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvrtcBundledHeadersInfo.uncompressedSize`).

### nvvm

Component version: `13.3.73`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `206b1ab4979c09b5c32f8bf907c42bc9e16cd7454cf6036f524c45a58d060f93`.

No recorded API changes.

### sanitizer

Component version: `13.3.75`. Source profile: `profiles/linux-x86_64/cuda-13.3.1/redistrib.json`; archive SHA256 `f409be1ba58f44a0a1c826933fa6d557659bfb5b29f4d175979d1cf9c530e3cf`.

No recorded API changes.

## CUDA 13.4

### cufft

Component version: `12.4.0.34`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `8c55942458475fb06f0b8592d3080a0cf3d488aa25273771f4dbb674771c14fd`.

- Added: `pkg cufft, const NvfftPlanPropertyInt64BluesteinOnly` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFFT_PLAN_PROPERTY_INT64_BLUESTEIN_ONLY`).
- Added: `pkg cufft, const NvfftPlanPropertyInt64DisableFma` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVFFT_PLAN_PROPERTY_INT64_DISABLE_FMA`).

### cufile

Component version: `1.19.0.109`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `2a595bc0e8e5d5d9b6b468dce508e8ce7e85056425b4e92cb0d060243a3cbd66`.

- Added: `pkg cufile, const CufileParamGdsFallbackIo` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_GDS_FALLBACK_IO`).
- Added: `pkg cufile, const CufileParamPropertiesPosixIoMode` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_PROPERTIES_POSIX_IO_MODE`).
- Added: `pkg cufile, const CufileParamRdmaTransport` [Go targets: linux-amd64,linux-arm64] (`CUFILE_PARAM_RDMA_TRANSPORT`).
- Added: `pkg cufile, const RdmaErrBase` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_RDMA_ERR_BASE`).
- Added: `pkg cufile, const RdmaSuccess` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_RDMA_SUCCESS`).
- Added: `pkg cufile, const VanillaPosixIoMode` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_VANILLA_POSIX_IO_MODE`).
- Added: `pkg cufile, method (Handle) Readv(*IOVec, uint, int64, uint32) (int64, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileReadv`); check `HasReadv`.
- Added: `pkg cufile, method (Handle) Writev(*IOVec, uint, int64, uint32) (int64, error)` [Go targets: linux-amd64,linux-arm64] (`cuFileWritev`); check `HasWritev`.
- Added: `pkg cufile, type IOVec struct` [Go targets: linux-amd64,linux-arm64] (`CUfileIOVec_t`).
- Added: `pkg cufile, type IOVec struct, Base uintptr` [Go targets: linux-amd64,linux-arm64] (`CUfileIOVec_t.base`).
- Added: `pkg cufile, type IOVec struct, Len uint` [Go targets: linux-amd64,linux-arm64] (`CUfileIOVec_t.len`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadvBwBytesPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.readv_bw_bytes_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadvBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.readv_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadvLatAvgUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.readv_lat_avg_us`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadvLatSumUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.readv_lat_sum_us`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadvOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.readv_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, ReadvOpsPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.readv_ops_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, WritevBwBytesPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.writev_bw_bytes_per_sec`).
- Added: `pkg cufile, type StatsLevel1 struct, WritevBytes uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.writev_bytes`).
- Added: `pkg cufile, type StatsLevel1 struct, WritevLatAvgUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.writev_lat_avg_us`).
- Added: `pkg cufile, type StatsLevel1 struct, WritevLatSumUs uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.writev_lat_sum_us`).
- Added: `pkg cufile, type StatsLevel1 struct, WritevOps OpCounter` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.writev_ops`).
- Added: `pkg cufile, type StatsLevel1 struct, WritevOpsPerSec uint64` [Go targets: linux-amd64,linux-arm64] (`CUfileStatsLevel1_t.writev_ops_per_sec`).

### cupti

Component version: `13.4.58`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `1e449e94b4201d5fca5499040d1c69c33e938e5151ab151375aeee5ba5679a61`.

No recorded API changes.

### curand

Component version: `10.4.4.49`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `f08512d67cf25de22026638127a1635280e594b03a92f0592d33acfacad4c7fc`.

No recorded API changes.

### cusparse

Component version: `12.8.6.49`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `a6b0e29003dac4aec7507dcfc100383cad53c77164e9cafb0dac7ae42ba9b2bd`.

- Added: `pkg cusparse, const R8FUe5m3` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_R_8F_UE5M3`).

### driver

CUDA 13.4 (driver r615).

Component version: `13.4.49`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `ec3df9f91560db23a064c6b395d4fde17b2893f5bf954c6bd193dd03a44de522`.

- Added: `pkg driver, const CliqueTypeMulticastLogicalEndpoint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_CLIQUE_TYPE_MULTICAST_LOGICAL_ENDPOINT`).
- Added: `pkg driver, const CliqueTypeMulticastPointer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_CLIQUE_TYPE_MULTICAST_POINTER`).
- Added: `pkg driver, const CliqueTypeUnicastLogicalEndpoint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT`).
- Added: `pkg driver, const CliqueTypeUnicastPointer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_CLIQUE_TYPE_UNICAST_POINTER`).
- Added: `pkg driver, const ClusterSchedulingPolicyRubinDsmemLocality` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY`).
- Added: `pkg driver, const DevAttrGpuDirectRdmaWithLocalizedMemorySupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_LOCALIZED_MEMORY_SUPPORTED`).
- Added: `pkg driver, const DevAttrLocalityDomainCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT`).
- Added: `pkg driver, const DevAttrLocalityDomainMultiprocessorCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT`).
- Added: `pkg driver, const DevAttrLogicalEndpointSupportedHandleTypes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_SUPPORTED_HANDLE_TYPES`).
- Added: `pkg driver, const DevAttrMaxOversizedSharedMemoryPerBlock` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK`).
- Added: `pkg driver, const DevSmResourceGroupLocalityDomainId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID`).
- Added: `pkg driver, const ErrFabricNotReady` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_FABRIC_NOT_READY`).
- Added: `pkg driver, const ErrInsufficientLoaderVersion` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_INSUFFICIENT_LOADER_VERSION`).
- Added: `pkg driver, const ErrMulticastResourceFull` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_ERROR_MULTICAST_RESOURCE_FULL`).
- Added: `pkg driver, const FuncAttributeSharedMemoryMode` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE`).
- Added: `pkg driver, const LimitPerBlockMemorySize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_LIMIT_PER_BLOCK_MEMORY_SIZE`).
- Added: `pkg driver, const MemLocationTypeDeviceLocalityDomain` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`).
- Added: `pkg driver, const MempoolAttrLocalityDomainId` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID`).
- Added: `pkg driver, const PointerAttributeLocalityDomainOrdinal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL`).
- Added: `pkg driver, const ProcessStateCheckpointing` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_PROCESS_STATE_CHECKPOINTING`).
- Added: `pkg driver, const ProcessStateRestoring` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_PROCESS_STATE_RESTORING`).
- Added: `pkg driver, const SharedMemoryModeAllowOversizedSharedMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY`).
- Added: `pkg driver, const SharedMemoryModePreferOversizedSharedMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_SHARED_MEMORY_MODE_PREFER_OVERSIZED_SHARED_MEMORY`).
- Added: `pkg driver, const TargetCompute107` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_107`).
- Added: `pkg driver, const TargetCompute107A` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_107A`).
- Added: `pkg driver, const TargetCompute107F` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TARGET_COMPUTE_107F`).
- Added: `pkg driver, method (CheckpointOperationHandle) Complete() error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuCheckpointOperationComplete`); check `HasCheckpointOperationComplete`.
- Added: `pkg driver, method (Device) CliqueCount() (uint, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetCliqueCount`); check `HasDeviceGetCliqueCount`.
- Added: `pkg driver, method (Device) CliqueInfo(*CliqueInfo, *uint) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetCliqueInfo`); check `HasDeviceGetCliqueInfo`.
- Added: `pkg driver, method (Device) FabricClusterUuid() (Uuid, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuDeviceGetFabricClusterUuid`); check `HasDeviceGetFabricClusterUuid`.
- Added: `pkg driver, method (DevicePtr) MemGetLocationInfo(uint, uint, uint, *MemLocation) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuMemGetLocationInfo`); check `HasMemGetLocationInfo`.
- New variant: `pkg driver, method (Graph) AddNodeV3(*GraphNode, *GraphEdgeData, uint, *GraphNodeParams) (GraphNode, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphAddNode_v3`); check `HasGraphAddNodeV3`.
- New variant: `pkg driver, method (GraphNode) SetParamsV2(*GraphNodeParams) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuGraphNodeSetParams_v2`); check `HasGraphNodeSetParamsV2`.
- Added: `pkg driver, type CheckpointCheckpointArgs struct, CustomStorageInfoOut uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCheckpointArgs.customStorageInfo_out`).
- Added: `pkg driver, type CheckpointCustomStorageInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStorageInfo`).
- Added: `pkg driver, type CheckpointCustomStorageInfo struct, DeviceCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStorageInfo.deviceCount`).
- Added: `pkg driver, type CheckpointCustomStorageInfo struct, Handle CheckpointOperationHandle` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStorageInfo.handle`).
- Added: `pkg driver, type CheckpointCustomStorageInfo struct, PerDeviceData uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStorageInfo.perDeviceData`).
- Added: `pkg driver, type CheckpointCustomStoragePerDeviceData struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStoragePerDeviceData`).
- Added: `pkg driver, type CheckpointCustomStoragePerDeviceData struct, DevPtr DevicePtr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStoragePerDeviceData.devPtr`).
- Added: `pkg driver, type CheckpointCustomStoragePerDeviceData struct, Size uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStoragePerDeviceData.size`).
- Added: `pkg driver, type CheckpointCustomStoragePerDeviceData struct, Stream Stream` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointCustomStoragePerDeviceData.stream`).
- Added: `pkg driver, type CheckpointOperationHandle uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointOperationHandle`).
- Added: `pkg driver, type CheckpointRestoreArgs struct, CustomStorageInfoOut uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointRestoreArgs.customStorageInfo_out`).
- Added: `pkg driver, type CheckpointRestoreArgs struct, Padding0 uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcheckpointRestoreArgs.padding0`).
- Added: `pkg driver, type CliqueInfo struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcliqueInfo`).
- Added: `pkg driver, type CliqueInfo struct, Id uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcliqueInfo.id`).
- Added: `pkg driver, type CliqueInfo struct, Type CliqueType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcliqueInfo.type`).
- Added: `pkg driver, type CliqueType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUcliqueType`).
- Added: `pkg driver, type CuDevSmResourceGroupParams struct, LocalityDomainId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_PARAMS.localityDomainId`).
- Added: `pkg driver, type DevSmResource struct, LocalityDomainId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUdevSmResource.localityDomainId`).
- Added: `pkg driver, type EventRecordNodeParams struct, AnonymousUnion [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_EVENT_RECORD_NODE_PARAMS.anonymousUnion`).
- Added: `pkg driver, type ExtSemSignalNodeParamsV2 struct, AnonymousUnion [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2.anonymousUnion`).
- Added: `pkg driver, type ExtSemWaitNodeParamsV2 struct, AnonymousUnion [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2.anonymousUnion`).
- Added: `pkg driver, type HostNodeParamsV2 struct, AnonymousUnion [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_HOST_NODE_PARAMS_v2.anonymousUnion`).
- Added: `pkg driver, type MemPoolProps struct, GpuDirectRDMACapable uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUmemPoolProps_v1.gpuDirectRDMACapable`).

### nvfatbin

Component version: `13.4.49`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `83774b25cd54caefae9e9e1e9d7007d18589ee81a11565dc7cafcd12c6114dba`.

No recorded API changes.

### nvjitlink

Component version: `13.4.52`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `564b6f0c17b119e3f37930aec8d30a2373f39cad3ac1d4c4cae57976734c8c25`.

No recorded API changes.

### nvml

CUDA 13.4 (driver r615).

Component version: `13.4.61`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `20cdc2af7ceefed099c287fe8654a9e9092aabe2ac7c443195aede62a23446a1`.

- Added: `pkg nvml, const BrandNvidiaDla` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_BRAND_NVIDIA_DLA`).
- Added: `pkg nvml, const BrandNvidiaNpu` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_BRAND_NVIDIA_NPU`).
- Added: `pkg nvml, const BrandNvidiaVgamedev` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_BRAND_NVIDIA_VGAMEDEV`).
- Added: `pkg nvml, const ClocksEventReasonBoardLimit` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClocksEventReasonBoardLimit`).
- Added: `pkg nvml, const ClocksEventReasonReliability` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlClocksEventReasonReliability`).
- Added: `pkg nvml, const ComputeInstanceIdAny` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_COMPUTE_INSTANCE_ID_ANY`).
- Added: `pkg nvml, const DeviceArchDLA2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ARCH_DLA2`).
- Added: `pkg nvml, const DeviceArchDla` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ARCH_DLA`).
- Added: `pkg nvml, const DeviceArchNPU3` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_ARCH_NPU3`).
- Added: `pkg nvml, const DeviceMemoryLimitMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_MEMORY_LIMIT_MAX`).
- Added: `pkg nvml, const EventDataTypeGpuOperationalEvent` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_EVENT_DATA_TYPE_GPU_OPERATIONAL_EVENT`).
- Added: `pkg nvml, const EventDataTypeNvmlEvent` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_EVENT_DATA_TYPE_NVML_EVENT`).
- Added: `pkg nvml, const FieldDevActiveBankRemappings` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_ACTIVE_BANK_REMAPPINGS`).
- Added: `pkg nvml, const FieldDevBankRemapperHistogramMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_BANK_REMAPPER_HISTOGRAM_MAX`).
- Added: `pkg nvml, const FieldDevBankRemapperHistogramNone` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_BANK_REMAPPER_HISTOGRAM_NONE`).
- Added: `pkg nvml, const FieldDevInactiveBankRemappings` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_INACTIVE_BANK_REMAPPINGS`).
- Added: `pkg nvml, const FieldDevPendingBankRemapping` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_PENDING_BANK_REMAPPING`).
- Added: `pkg nvml, const GpmMetricNvlinkL36Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L36_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL36RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L36_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL36Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L36_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL36TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L36_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL37Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L37_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL37RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L37_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL37Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L37_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL37TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L37_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL38Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L38_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL38RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L38_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL38Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L38_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL38TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L38_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL39Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L39_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL39RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L39_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL39Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L39_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL39TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L39_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL40Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L40_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL40RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L40_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL40Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L40_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL40TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L40_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL41Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L41_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL41RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L41_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL41Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L41_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL41TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L41_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL42Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L42_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL42RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L42_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL42Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L42_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL42TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L42_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL43Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L43_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL43RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L43_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL43Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L43_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL43TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L43_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL44Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L44_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL44RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L44_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL44Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L44_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL44TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L44_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL45Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L45_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL45RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L45_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL45Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L45_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL45TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L45_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL46Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L46_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL46RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L46_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL46Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L46_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL46TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L46_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL47Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L47_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL47RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L47_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL47Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L47_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL47TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L47_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL48Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L48_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL48RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L48_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL48Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L48_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL48TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L48_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL49Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L49_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL49RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L49_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL49Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L49_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL49TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L49_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL50Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L50_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL50RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L50_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL50Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L50_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL50TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L50_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL51Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L51_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL51RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L51_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL51Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L51_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL51TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L51_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL52Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L52_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL52RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L52_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL52Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L52_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL52TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L52_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL53Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L53_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL53RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L53_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL53Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L53_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL53TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L53_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL54Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L54_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL54RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L54_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL54Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L54_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL54TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L54_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL55Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L55_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL55RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L55_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL55Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L55_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL55TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L55_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL56Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L56_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL56RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L56_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL56Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L56_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL56TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L56_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL57Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L57_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL57RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L57_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL57Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L57_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL57TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L57_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL58Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L58_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL58RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L58_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL58Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L58_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL58TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L58_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL59Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L59_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL59RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L59_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL59Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L59_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL59TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L59_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL60Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L60_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL60RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L60_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL60Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L60_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL60TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L60_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL61Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L61_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL61RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L61_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL61Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L61_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL61TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L61_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL62Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L62_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL62RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L62_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL62Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L62_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL62TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L62_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL63Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L63_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL63RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L63_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL63Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L63_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL63TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L63_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL64Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L64_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL64RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L64_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL64Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L64_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL64TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L64_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL65Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L65_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL65RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L65_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL65Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L65_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL65TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L65_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL66Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L66_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL66RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L66_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL66Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L66_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL66TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L66_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL67Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L67_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL67RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L67_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL67Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L67_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL67TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L67_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL68Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L68_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL68RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L68_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL68Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L68_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL68TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L68_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL69Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L69_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL69RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L69_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL69Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L69_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL69TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L69_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL70Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L70_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL70RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L70_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL70Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L70_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL70TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L70_TX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL71Rx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L71_RX`).
- Added: `pkg nvml, const GpmMetricNvlinkL71RxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L71_RX_PER_SEC`).
- Added: `pkg nvml, const GpmMetricNvlinkL71Tx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L71_TX`).
- Added: `pkg nvml, const GpmMetricNvlinkL71TxPerSec` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPM_METRIC_NVLINK_L71_TX_PER_SEC`).
- Added: `pkg nvml, const GpuFabricCliqueMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_CLIQUE_MAX`).
- Added: `pkg nvml, const GpuFabricCliqueTypeMulticastLogicalEndpoint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_CLIQUE_TYPE_MULTICAST_LOGICAL_ENDPOINT`).
- Added: `pkg nvml, const GpuFabricCliqueTypeMulticastPointer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_CLIQUE_TYPE_MULTICAST_POINTER`).
- Added: `pkg nvml, const GpuFabricCliqueTypeUnicastLogicalEndpoint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT`).
- Added: `pkg nvml, const GpuFabricCliqueTypeUnicastPointer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_CLIQUE_TYPE_UNICAST_POINTER`).
- Added: `pkg nvml, const GpuFabricHealthMaskGfmStateConnected` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_GFM_STATE_CONNECTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskGfmStateDisconnected` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_GFM_STATE_DISCONNECTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskGfmStateNotSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_GFM_STATE_NOT_SUPPORTED`).
- Added: `pkg nvml, const GpuFabricHealthMaskShiftGfmState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_SHIFT_GFM_STATE`).
- Added: `pkg nvml, const GpuFabricHealthMaskWidthGfmState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_GFM_STATE`).
- Added: `pkg nvml, const GpuInstanceIdAny` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_INSTANCE_ID_ANY`).
- Added: `pkg nvml, const GpuOperationalEventContextTypeLegacyXid` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_CONTEXT_TYPE_LEGACY_XID`).
- Added: `pkg nvml, const GpuOperationalEventContextTypeUnknown` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_CONTEXT_TYPE_UNKNOWN`).
- Added: `pkg nvml, const GpuOperationalEventLogLevelAll` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_ALL`).
- Added: `pkg nvml, const GpuOperationalEventLogLevelDiag` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_DIAG`).
- Added: `pkg nvml, const GpuOperationalEventLogLevelError` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_ERROR`).
- Added: `pkg nvml, const GpuOperationalEventLogLevelNotice` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_NOTICE`).
- Added: `pkg nvml, const GpuOperationalEventLogLevelTelemetry` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_TELEMETRY`).
- Added: `pkg nvml, const GpuOperationalEventLogLevelWarning` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_OPERATIONAL_EVENT_LOG_LEVEL_WARNING`).
- Added: `pkg nvml, const GpuRecoveryActionBusReset` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_BUS_RESET`).
- Added: `pkg nvml, const GpuRecoveryActionSystemReboot` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GPU_RECOVERY_ACTION_SYSTEM_REBOOT`).
- Added: `pkg nvml, const GridLicenseFeatureCodeVgamedev` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_GRID_LICENSE_FEATURE_CODE_VGAMEDEV`).
- Added: `pkg nvml, const NvlinkStateActiveTrafficDisabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_STATE_ACTIVE_TRAFFIC_DISABLED`).
- Added: `pkg nvml, const NvlinkTelemetrySampleTypeCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_TELEMETRY_SAMPLE_TYPE_COUNT`).
- Added: `pkg nvml, const NvlinkTelemetrySampleTypeThroughputRawRx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_TELEMETRY_SAMPLE_TYPE_THROUGHPUT_RAW_RX`).
- Added: `pkg nvml, const NvlinkTelemetrySampleTypeThroughputRawTx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_TELEMETRY_SAMPLE_TYPE_THROUGHPUT_RAW_TX`).
- Added: `pkg nvml, const OperationalEventSeverityAll` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_OPERATIONAL_EVENT_SEVERITY_ALL`).
- Added: `pkg nvml, const OperationalEventSeverityCorrected` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_OPERATIONAL_EVENT_SEVERITY_CORRECTED`).
- Added: `pkg nvml, const OperationalEventSeverityFatal` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_OPERATIONAL_EVENT_SEVERITY_FATAL`).
- Added: `pkg nvml, const OperationalEventSeverityInformational` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_OPERATIONAL_EVENT_SEVERITY_INFORMATIONAL`).
- Added: `pkg nvml, const OperationalEventSeverityRecoverable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_OPERATIONAL_EVENT_SEVERITY_RECOVERABLE`).
- Added: `pkg nvml, const PerfCfPmSensorMaxSignals` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_CF_PM_SENSOR_MAX_SIGNALS`).
- Added: `pkg nvml, const PerfMetricsControllerDlppc2XPwrPolicyRelationshipSetLimitsMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_CONTROLLER_DLPPC_2X_PWR_POLICY_RELATIONSHIP_SET_LIMITS_MAX`).
- Added: `pkg nvml, const PerfMetricsControllerSampleControllerMaxNum` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_CONTROLLER_SAMPLE_CONTROLLER_MAX_NUM`).
- Added: `pkg nvml, const PerfMetricsControllerStatusDlppc2XDramclkNum` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_CONTROLLER_STATUS_DLPPC_2X_DRAMCLK_NUM`).
- Added: `pkg nvml, const PerfMetricsControllerTypeDlppc2X` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_CONTROLLER_TYPE_DLPPC_2X`).
- Added: `pkg nvml, const PerfMetricsControllerTypePfpp1X` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_CONTROLLER_TYPE_PFPP_1X`).
- Added: `pkg nvml, const PerfMetricsNneDescInferenceLoopsMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_NNE_DESC_INFERENCE_LOOPS_MAX`).
- Added: `pkg nvml, const PerfMetricsPwrModelDlppm1XMaxCoreRails` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_PWR_MODEL_DLPPM_1X_MAX_CORE_RAILS`).
- Added: `pkg nvml, const PerfMetricsPwrModelMetricsDlppm1XObesrvedIntialDramclkEstimatesMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_PWR_MODEL_METRICS_DLPPM_1X_OBESRVED_INTIAL_DRAMCLK_ESTIMATES_MAX`).
- Added: `pkg nvml, const PerfMetricsPwrModelScaleLoopsMaxPfpp1X` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_PWR_MODEL_SCALE_LOOPS_MAX_PFPP_1X`).
- Added: `pkg nvml, const PerfMetricsPwrModelScaleMetricsInputMax` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_PWR_MODEL_SCALE_METRICS_INPUT_MAX`).
- Added: `pkg nvml, const PerfMetricsPwrModelScaleMetricsPfpp1XGpcclkIdx` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_PWR_MODEL_SCALE_METRICS_PFPP_1X_GPCCLK_IDX`).
- Added: `pkg nvml, const PerfMetricsSampleCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PERF_METRICS_SAMPLE_COUNT`).
- Added: `pkg nvml, const PowerProfileHighThroughputInference` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_HIGH_THROUGHPUT_INFERENCE`).
- Added: `pkg nvml, const PowerProfileInference` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_INFERENCE`).
- Added: `pkg nvml, const PowerProfileLowLatencyInference` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_LOW_LATENCY_INFERENCE`).
- Added: `pkg nvml, const PowerProfileLowPriorityBackground` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_LOW_PRIORITY_BACKGROUND`).
- Added: `pkg nvml, const PowerProfileMaxQ1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MAX_Q_1`).
- Added: `pkg nvml, const PowerProfileMaxQ2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MAX_Q_2`).
- Added: `pkg nvml, const PowerProfileMaxQ3` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MAX_Q_3`).
- Added: `pkg nvml, const PowerProfileMediumThroughputInference` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_MEDIUM_THROUGHPUT_INFERENCE`).
- Added: `pkg nvml, const PowerProfileNetworkBound` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_NETWORK_BOUND`).
- Added: `pkg nvml, const PowerProfileTraining` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_POWER_PROFILE_TRAINING`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsLastHostSerdesFeqAttemptsCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_LAST_HOST_SERDES_FEQ_ATTEMPTS_COUNT`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsLastSuccessfulRecoveryStepAttempts` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_LAST_SUCCESSFUL_RECOVERY_STEP_ATTEMPTS`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsLastSuccessfulRecoveryTime` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_LAST_SUCCESSFUL_RECOVERY_TIME`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTimeInLastHostSerdesFeqRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TIME_IN_LAST_HOST_SERDES_FEQ_RECOVERY`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTotalHostSerdesFeqRecoveryCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TOTAL_HOST_SERDES_FEQ_RECOVERY_COUNT`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTotalHostSerdesFeqSuccessfulRecoveryCount` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TOTAL_HOST_SERDES_FEQ_SUCCESSFUL_RECOVERY_COUNT`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTotalSuccessfulRecoveryTime` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TOTAL_SUCCESSFUL_RECOVERY_TIME`).
- Added: `pkg nvml, const PrmCounterIdPpcntRecoveryCtrsTotalTimeInHostSerdesFeqRecovery` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_PRM_COUNTER_ID_PPCNT_RECOVERY_CTRS_TOTAL_TIME_IN_HOST_SERDES_FEQ_RECOVERY`).
- New variant: `pkg nvml, method (Device) AdaptiveTgpModeInfo() (AdaptiveTgpModeInfoV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetAdaptiveTgpModeInfo_v1`); check `HasDeviceGetAdaptiveTgpModeInfo`.
- New variant: `pkg nvml, method (Device) BankRemapperStatus(*EccBankRemapperStatusV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetBankRemapperStatus_v1`); check `HasDeviceGetBankRemapperStatus`.
- New variant: `pkg nvml, method (Device) GpuFabricInfoV4(*GpuFabricInfoV4) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuFabricInfo_v4`); check `HasDeviceGetGpuFabricInfoV4`.
- New variant: `pkg nvml, method (Device) MemoryLimits(uintptr) (GetMemoryLimitsV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetMemoryLimits_v1`); check `HasDeviceGetMemoryLimits`.
- New variant: `pkg nvml, method (Device) NvLinkTelemetrySamples(uint32, uintptr) (NvlinkTelemetrySamplesV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvLinkTelemetrySamples_v1`); check `HasDeviceGetNvLinkTelemetrySamples`.
- New variant: `pkg nvml, method (Device) PerfMetricsGetSamples() (PerfMetricsSamplesV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDevicePerfMetricsGetSamples_v1`); check `HasDevicePerfMetricsGetSamples`.
- New variant: `pkg nvml, method (Device) SetAdaptiveTgpMode(EnableState) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetAdaptiveTgpMode_v1`); check `HasDeviceSetAdaptiveTgpMode`.
- New variant: `pkg nvml, method (Device) SetMemoryLimits(*SetMemoryLimitsV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetMemoryLimits_v1`); check `HasDeviceSetMemoryLimits`.
- New variant: `pkg nvml, method (Device) SetNvlinkBwModeAsync(uint32, uint32) (NvlinkSetBwModeAsyncV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetNvlinkBwModeAsync_v1`); check `HasDeviceSetNvlinkBwModeAsync`.
- New variant: `pkg nvml, method (EventSet) ContextCount() (EventSetGetContextCountV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextCount_v1`); check `HasEventSetGetContextCount`.
- New variant: `pkg nvml, method (EventSet) ContextData(*EventSetGetContextDataV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextData_v1`); check `HasEventSetGetContextData`.
- New variant: `pkg nvml, method (EventSet) ContextInfo(uint32) (EventSetGetContextInfoV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1`); check `HasEventSetGetContextInfo`.
- New variant: `pkg nvml, method (EventSet) GpuOperationalEventContextLegacyXid(uint32) (EventSetGetGpuOperationalEventContextLegacyXidV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1`); check `HasEventSetGetGpuOperationalEventContextLegacyXid`.
- New variant: `pkg nvml, method (EventSet) RegisterGpuOperationalEvents(*GpuOperationalEventConfigV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetRegisterGpuOperationalEvents_v1`); check `HasEventSetRegisterGpuOperationalEvents`.
- New variant: `pkg nvml, method (EventSet) WaitV3(uint32) (EventSetWaitV3, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3`); check `HasEventSetWaitV3`.
- Added: `pkg nvml, type AdaptiveTgpModeInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAdaptiveTgpModeInfo_v1_t`).
- Added: `pkg nvml, type AdaptiveTgpModeInfoV1 struct, AdjustedLimitMw uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAdaptiveTgpModeInfo_v1_t.adjustedLimitMw`).
- Added: `pkg nvml, type AdaptiveTgpModeInfoV1 struct, AdminOverrideEnabled EnableState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAdaptiveTgpModeInfo_v1_t.adminOverrideEnabled`).
- Added: `pkg nvml, type AdaptiveTgpModeInfoV1 struct, EnablementStatus EnableState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAdaptiveTgpModeInfo_v1_t.enablementStatus`).
- Added: `pkg nvml, type AdaptiveTgpModeInfoV1 struct, FeatureAllowedByAdmin EnableState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAdaptiveTgpModeInfo_v1_t.featureAllowedByAdmin`).
- Added: `pkg nvml, type AdaptiveTgpModeInfoV1 struct, InBandEnableRequest EnableState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlAdaptiveTgpModeInfo_v1_t.inBandEnableRequest`).
- Added: `pkg nvml, type CoreRailMetrics struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoreRailMetrics_t`).
- Added: `pkg nvml, type CoreRailMetrics struct, Rails [2]RailMetrics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlCoreRailMetrics_t.rails`).
- Added: `pkg nvml, type EccBankRemapperHistogramV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperHistogram_v1_t`).
- Added: `pkg nvml, type EccBankRemapperHistogramV1 struct, MaxSpareGroupCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperHistogram_v1_t.maxSpareGroupCount`).
- Added: `pkg nvml, type EccBankRemapperHistogramV1 struct, NoSpareGroupCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperHistogram_v1_t.noSpareGroupCount`).
- Added: `pkg nvml, type EccBankRemapperStatusV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperStatus_v1_t`).
- Added: `pkg nvml, type EccBankRemapperStatusV1 struct, ActiveRemappings uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperStatus_v1_t.activeRemappings`).
- Added: `pkg nvml, type EccBankRemapperStatusV1 struct, BPending uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperStatus_v1_t.bPending`).
- Added: `pkg nvml, type EccBankRemapperStatusV1 struct, Histogram EccBankRemapperHistogramV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperStatus_v1_t.histogram`).
- Added: `pkg nvml, type EccBankRemapperStatusV1 struct, InactiveRemappings uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEccBankRemapperStatus_v1_t.inactiveRemappings`).
- Added: `pkg nvml, type EventDataType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventDataType_t`).
- Added: `pkg nvml, type EventSetGetContextCountV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextCount_v1_t`).
- Added: `pkg nvml, type EventSetGetContextCountV1 struct, Count uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextCount_v1_t.count`).
- Added: `pkg nvml, type EventSetGetContextDataV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextData_v1_t`).
- Added: `pkg nvml, type EventSetGetContextDataV1 struct, Data uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextData_v1_t.data`).
- Added: `pkg nvml, type EventSetGetContextDataV1 struct, DataSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextData_v1_t.dataSize`).
- Added: `pkg nvml, type EventSetGetContextDataV1 struct, Index uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextData_v1_t.index`).
- Added: `pkg nvml, type EventSetGetContextInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1_t`).
- Added: `pkg nvml, type EventSetGetContextInfoV1 struct, DataFormatVersion uint16` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1_t.dataFormatVersion`).
- Added: `pkg nvml, type EventSetGetContextInfoV1 struct, DataSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1_t.dataSize`).
- Added: `pkg nvml, type EventSetGetContextInfoV1 struct, Index uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1_t.index`).
- Added: `pkg nvml, type EventSetGetContextInfoV1 struct, NvmlGpuOperationalEventContextType uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1_t.nvmlGpuOperationalEventContextType`).
- Added: `pkg nvml, type EventSetGetContextInfoV1 struct, SourceEventContextType uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetContextInfo_v1_t.sourceEventContextType`).
- Added: `pkg nvml, type EventSetGetGpuOperationalEventContextLegacyXidV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1_t`).
- Added: `pkg nvml, type EventSetGetGpuOperationalEventContextLegacyXidV1 struct, Index uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1_t.index`).
- Added: `pkg nvml, type EventSetGetGpuOperationalEventContextLegacyXidV1 struct, XidCode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1_t.xidCode`).
- Added: `pkg nvml, type EventSetWaitV3 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t`).
- Added: `pkg nvml, type EventSetWaitV3 struct, Attributes uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.attributes`).
- Added: `pkg nvml, type EventSetWaitV3 struct, CategoryId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.categoryId`).
- Added: `pkg nvml, type EventSetWaitV3 struct, ChipletId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.chipletId`).
- Added: `pkg nvml, type EventSetWaitV3 struct, ComputeInstanceId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.computeInstanceId`).
- Added: `pkg nvml, type EventSetWaitV3 struct, DataType uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.dataType`).
- Added: `pkg nvml, type EventSetWaitV3 struct, EventData uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.eventData`).
- Added: `pkg nvml, type EventSetWaitV3 struct, EventType uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.eventType`).
- Added: `pkg nvml, type EventSetWaitV3 struct, GpuInstanceId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.gpuInstanceId`).
- Added: `pkg nvml, type EventSetWaitV3 struct, GroupAttributes uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.groupAttributes`).
- Added: `pkg nvml, type EventSetWaitV3 struct, GroupCperSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.groupCperSize`).
- Added: `pkg nvml, type EventSetWaitV3 struct, GroupCursor uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.groupCursor`).
- Added: `pkg nvml, type EventSetWaitV3 struct, GroupIndex uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.groupIndex`).
- Added: `pkg nvml, type EventSetWaitV3 struct, GroupSize uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.groupSize`).
- Added: `pkg nvml, type EventSetWaitV3 struct, InstanceId uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.instanceId`).
- Added: `pkg nvml, type EventSetWaitV3 struct, LogLevel uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.logLevel`).
- Added: `pkg nvml, type EventSetWaitV3 struct, ModuleEventCode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.moduleEventCode`).
- Added: `pkg nvml, type EventSetWaitV3 struct, ModuleInstance uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.moduleInstance`).
- Added: `pkg nvml, type EventSetWaitV3 struct, Originator uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.originator`).
- Added: `pkg nvml, type EventSetWaitV3 struct, Scope uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.scope`).
- Added: `pkg nvml, type EventSetWaitV3 struct, Severity uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.severity`).
- Added: `pkg nvml, type EventSetWaitV3 struct, SourceModule [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.sourceModule`).
- Added: `pkg nvml, type EventSetWaitV3 struct, TimeoutMs uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.timeoutMs`).
- Added: `pkg nvml, type EventSetWaitV3 struct, TimestampUsec uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.timestampUsec`).
- Added: `pkg nvml, type EventSetWaitV3 struct, TraceId uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.traceId`).
- Added: `pkg nvml, type EventSetWaitV3 struct, Uuid [96]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlEventSetWait_v3_t.uuid`).
- Added: `pkg nvml, type GetMemoryLimitsV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetMemoryLimits_v1_t`).
- Added: `pkg nvml, type GetMemoryLimitsV1 struct, CurrentUsed uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetMemoryLimits_v1_t.currentUsed`).
- Added: `pkg nvml, type GetMemoryLimitsV1 struct, HardLimit uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetMemoryLimits_v1_t.hardLimit`).
- Added: `pkg nvml, type GetMemoryLimitsV1 struct, NameSpace uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetMemoryLimits_v1_t.nameSpace`).
- Added: `pkg nvml, type GetMemoryLimitsV1 struct, SoftLimit uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGetMemoryLimits_v1_t.softLimit`).
- Added: `pkg nvml, type GpuFabricCliqueV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricClique_v1_t`).
- Added: `pkg nvml, type GpuFabricCliqueV1 struct, Id uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricClique_v1_t.id`).
- Added: `pkg nvml, type GpuFabricCliqueV1 struct, Type uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricClique_v1_t.type`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, Cliques [64]GpuFabricCliqueV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.cliques`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, ClusterUuid [16]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.clusterUuid`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, HealthMask uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.healthMask`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, HealthSummary uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.healthSummary`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, NumCliques uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.numCliques`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, State GpuFabricState` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.state`).
- Added: `pkg nvml, type GpuFabricInfoV4 struct, Status Result` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuFabricInfo_v4_t.status`).
- Added: `pkg nvml, type GpuOperationalEventConfigV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuOperationalEventConfig_v1_t`).
- Added: `pkg nvml, type GpuOperationalEventConfigV1 struct, MinLogLevel uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuOperationalEventConfig_v1_t.minLogLevel`).
- Added: `pkg nvml, type GpuOperationalEventConfigV1 struct, MinSeverity uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuOperationalEventConfig_v1_t.minSeverity`).
- Added: `pkg nvml, type GpuOperationalEventConfigV1 struct, Uuid [96]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuOperationalEventConfig_v1_t.uuid`).
- Added: `pkg nvml, type GpuOperationalEventContextType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuOperationalEventContextType_t`).
- Added: `pkg nvml, type GpuOperationalEventLogLevel int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuOperationalEventLogLevel_t`).
- Added: `pkg nvml, type NvlinkSetBwModeAsyncV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwModeAsync_v1_t`).
- Added: `pkg nvml, type NvlinkSetBwModeAsyncV1 struct, AsyncPollTimeoutMs uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwModeAsync_v1_t.asyncPollTimeoutMs`).
- Added: `pkg nvml, type NvlinkSetBwModeAsyncV1 struct, BSetBest uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwModeAsync_v1_t.bSetBest`).
- Added: `pkg nvml, type NvlinkSetBwModeAsyncV1 struct, BwMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetBwModeAsync_v1_t.bwMode`).
- Added: `pkg nvml, type NvlinkTelemetrySampleType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySampleType_t`).
- Added: `pkg nvml, type NvlinkTelemetrySampleV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySample_v1_t`).
- Added: `pkg nvml, type NvlinkTelemetrySampleV1 struct, LinkId uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySample_v1_t.linkId`).
- Added: `pkg nvml, type NvlinkTelemetrySampleV1 struct, NvmlReturn Result` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySample_v1_t.nvmlReturn`).
- Added: `pkg nvml, type NvlinkTelemetrySampleV1 struct, SampleCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySample_v1_t.sampleCount`).
- Added: `pkg nvml, type NvlinkTelemetrySampleV1 struct, SampleType uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySample_v1_t.sampleType`).
- Added: `pkg nvml, type NvlinkTelemetrySampleV1 struct, Samples uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySample_v1_t.samples`).
- Added: `pkg nvml, type NvlinkTelemetrySamplesV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySamples_v1_t`).
- Added: `pkg nvml, type NvlinkTelemetrySamplesV1 struct, TelemetryCount uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySamples_v1_t.telemetryCount`).
- Added: `pkg nvml, type NvlinkTelemetrySamplesV1 struct, TelemetrySamples uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkTelemetrySamples_v1_t.telemetrySamples`).
- Added: `pkg nvml, type ObservedMetrics struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t`).
- Added: `pkg nvml, type ObservedMetrics struct, BValid uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t.bValid`).
- Added: `pkg nvml, type ObservedMetrics struct, CoreRail CoreRailMetrics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t.coreRail`).
- Added: `pkg nvml, type ObservedMetrics struct, FbRail RailMetrics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t.fbRail`).
- Added: `pkg nvml, type ObservedMetrics struct, InitialDramclkEst [3]PwrModelMetricsDlppm1xDramclkEstimates` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t.initialDramclkEst`).
- Added: `pkg nvml, type ObservedMetrics struct, PerfMetrics PwrModelMetricsDlppm1xPerf` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t.perfMetrics`).
- Added: `pkg nvml, type ObservedMetrics struct, TgpPwrTuple PmgrPwrTuple` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlObservedMetrics_t.tgpPwrTuple`).
- Added: `pkg nvml, type OperationalEventSeverity int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlOperationalEventSeverity_t`).
- Added: `pkg nvml, type PerfMetricControllerSample struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricControllerSample_t`).
- Added: `pkg nvml, type PerfMetricControllerSample struct, ControllerType uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricControllerSample_t.controllerType`).
- Added: `pkg nvml, type PerfMetricControllerSample struct, Data [276]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricControllerSample_t.data`).
- Added: `pkg nvml, type PerfMetricsDlppc2xSample struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsDlppc2xSample_t`).
- Added: `pkg nvml, type PerfMetricsDlppc2xSample struct, ObservedMetrics ObservedMetrics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsDlppc2xSample_t.observedMetrics`).
- Added: `pkg nvml, type PerfMetricsPfpp1xSample struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsPfpp1xSample_t`).
- Added: `pkg nvml, type PerfMetricsPfpp1xSample struct, EstimatedMetrics PwrModelMetricsPfpp1x` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsPfpp1xSample_t.estimatedMetrics`).
- Added: `pkg nvml, type PerfMetricsSample struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsSample_t`).
- Added: `pkg nvml, type PerfMetricsSample struct, ControllerData [4]PerfMetricControllerSample` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsSample_t.controllerData`).
- Added: `pkg nvml, type PerfMetricsSample struct, NumControllerData uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsSample_t.numControllerData`).
- Added: `pkg nvml, type PerfMetricsSamplesV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsSamples_v1_t`).
- Added: `pkg nvml, type PerfMetricsSamplesV1 struct, NumSamples uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsSamples_v1_t.numSamples`).
- Added: `pkg nvml, type PerfMetricsSamplesV1 struct, Samples [13]PerfMetricsSample` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPerfMetricsSamples_v1_t.samples`).
- Added: `pkg nvml, type PmgrPwrTuple struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPmgrPwrTuple_t`).
- Added: `pkg nvml, type PmgrPwrTuple struct, PwrmW uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPmgrPwrTuple_t.pwrmW`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1x struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1x_t`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1x struct, BValid uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1x_t.bValid`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1x struct, CoreRail CoreRailMetrics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1x_t.coreRail`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1x struct, FbRail RailMetrics` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1x_t.fbRail`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1x struct, PerfMetrics PwrModelMetricsDlppm1xPerf` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1x_t.perfMetrics`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1x struct, TgpPwrTuple PmgrPwrTuple` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1x_t.tgpPwrTuple`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1xDramclkEstimates struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1xDramclkEstimates_t`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1xDramclkEstimates struct, EstimatedMetrics [8]PwrModelMetricsDlppm1x` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1xDramclkEstimates_t.estimatedMetrics`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1xDramclkEstimates struct, NumEstimatedMetrics uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1xDramclkEstimates_t.numEstimatedMetrics`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1xPerf struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1xPerf_t`).
- Added: `pkg nvml, type PwrModelMetricsDlppm1xPerf struct, Perfms uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsDlppm1xPerf_t.perfms`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct, BValid uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t.bValid`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct, EstimatedMetrics [32]PwrModelMetricsSamplePfpp1x` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t.estimatedMetrics`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct, FmaxAtVmaxPoint PwrModelOperatingPointPfpp1x` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t.fmaxAtVmaxPoint`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct, MaxPerfPerWattPoint PwrModelOperatingPointPfpp1x` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t.maxPerfPerWattPoint`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct, NumVfPoints uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t.numVfPoints`).
- Added: `pkg nvml, type PwrModelMetricsPfpp1x struct, TgpHeadroommW uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsPfpp1x_t.tgpHeadroommW`).
- Added: `pkg nvml, type PwrModelMetricsSamplePfpp1x struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsSamplePfpp1x_t`).
- Added: `pkg nvml, type PwrModelMetricsSamplePfpp1x struct, EstTgpPwrmW uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsSamplePfpp1x_t.estTgpPwrmW`).
- Added: `pkg nvml, type PwrModelMetricsSamplePfpp1x struct, FreqkHz [16]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelMetricsSamplePfpp1x_t.freqkHz`).
- Added: `pkg nvml, type PwrModelOperatingPointPfpp1x struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelOperatingPointPfpp1x_t`).
- Added: `pkg nvml, type PwrModelOperatingPointPfpp1x struct, FreqkHz uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelOperatingPointPfpp1x_t.freqkHz`).
- Added: `pkg nvml, type PwrModelOperatingPointPfpp1x struct, PwrmW uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlPwrModelOperatingPointPfpp1x_t.pwrmW`).
- Added: `pkg nvml, type RailMetrics struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRailMetrics_t`).
- Added: `pkg nvml, type RailMetrics struct, FreqkHz uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRailMetrics_t.freqkHz`).
- Added: `pkg nvml, type RailMetrics struct, UtilPct uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlRailMetrics_t.utilPct`).
- Added: `pkg nvml, type SetMemoryLimitsV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSetMemoryLimits_v1_t`).
- Added: `pkg nvml, type SetMemoryLimitsV1 struct, HardLimit uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSetMemoryLimits_v1_t.hardLimit`).
- Added: `pkg nvml, type SetMemoryLimitsV1 struct, NameSpace uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSetMemoryLimits_v1_t.nameSpace`).
- Added: `pkg nvml, type SetMemoryLimitsV1 struct, SoftLimit uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSetMemoryLimits_v1_t.softLimit`).

### nvrtc

Component version: `13.4.59`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `fe5de48fa0eb8aaf3f72cb2a86f913c727bf684f9d59072d359285dde32de783`.

- Added: `pkg nvrtc, option --Wconversion` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--Wconversion`).
- Added: `pkg nvrtc, option --ffinite-math-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--ffinite-math-only`).
- Added: `pkg nvrtc, option --fmax-errors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--fmax-errors`).
- Added: `pkg nvrtc, option --fno-signed-zeros` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--fno-signed-zeros`).
- Added: `pkg nvrtc, option --utf-8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--utf-8`).
- Added: `pkg nvrtc, option --warning-as-error=conversion` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:--warning-as-error=conversion`).
- Added: `pkg nvrtc, option -Wconversion` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-Wconversion`).
- Added: `pkg nvrtc, option -Werror=conversion` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`value:-Werror=conversion`).
- Added: `pkg nvrtc, option -ffinite-math-only` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-ffinite-math-only`).
- Added: `pkg nvrtc, option -fmax-errors` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-fmax-errors`).
- Added: `pkg nvrtc, option -fno-signed-zeros` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-fno-signed-zeros`).
- Added: `pkg nvrtc, option -utf-8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-utf-8`).

### nvvm

Component version: `13.4.59`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `8966b24692ef664b77a3d3411a0c82b4960a2d6a179e0281dac0752c5c1518c7`.

No recorded API changes.

### sanitizer

Component version: `13.4.57`. Source profile: `profiles/linux-x86_64/cuda-13.4.1/redistrib.json`; archive SHA256 `443465d4dcb77f45a2eb2c9adf2d1e0d7b4d0966ce84acf6d89b4c555bd55f5b`.

No recorded API changes.

## CUDA 13.5

### cufft

Component version: `12.5.0.14`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `a1d046fc32fec7c2484baad25b22252b0fff770cd698968bd826da51c22a0a01`.

No recorded API changes.

### cufile

Component version: `1.20.0.107`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `7451c8fab65b9760634fd8ea218ff8818aa5e41017eea728d6f64756fdee6766`.

- Added: `pkg cufile, const PanfsSupported` [Go targets: linux-amd64,linux-arm64] (`CU_FILE_PANFS_SUPPORTED`).

### cupti

Component version: `13.5.25`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `a2a197edf12ec2761314eaaca85f927f6b0f42f709bfbce6203b992edf9f8d0a`.

No recorded API changes.

### curand

Component version: `10.4.5.25`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `b58397cff0012cf2d143fca148aa7a58831b758cfaf2d4433f35cf267ea9b19b`.

No recorded API changes.

### cusparse

Component version: `12.9.4.2`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `bc90a058028deb92f5c22f60d68a82bb6bb6ecff7bdb480591c99fe81d4cef2c`.

- Added: `pkg cusparse, const General` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_GENERAL`).
- Added: `pkg cusparse, const Hermitian` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_HERMITIAN`).
- Added: `pkg cusparse, const ParamAlg` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_PARAM_ALG`).
- Added: `pkg cusparse, const ParamBuffer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_PARAM_BUFFER`).
- Added: `pkg cusparse, const ParamOp` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_PARAM_OP`).
- Added: `pkg cusparse, const SpmatConvertAlgDefault` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMAT_CONVERT_ALG_DEFAULT`).
- Added: `pkg cusparse, const SpmatStorage` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMAT_STORAGE`).
- Added: `pkg cusparse, const SpmatSymmetryType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPMAT_SYMMETRY_TYPE`).
- Added: `pkg cusparse, const SpsvALG1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPSV_ALG1`).
- Added: `pkg cusparse, const SpsvALG2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SPSV_ALG2`).
- Added: `pkg cusparse, const StoreFull` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_STORE_FULL`).
- Added: `pkg cusparse, const StoreLower` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_STORE_LOWER`).
- Added: `pkg cusparse, const StoreUpper` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_STORE_UPPER`).
- Added: `pkg cusparse, const Symmetric` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUSPARSE_SYMMETRIC`).
- Added: `pkg cusparse, type ApiParam int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseApiParam_t`).
- Added: `pkg cusparse, type SpMVDescr uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMVDescr_t`).
- Added: `pkg cusparse, type SpMatConvertAlg int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatConvertAlg_t`).
- Added: `pkg cusparse, type SpMatConvertDescr uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatConvertDescr_t`).
- Added: `pkg cusparse, type SpMatPointers struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatPointers_t`).
- Added: `pkg cusparse, type SpMatPointers struct, Data [8]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatPointers_t.data`).
- Added: `pkg cusparse, type SpMatPointers struct, Format Format` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatPointers_t.format`).
- Added: `pkg cusparse, type SpMatSizes struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatSizes_t`).
- Added: `pkg cusparse, type SpMatSizes struct, Data [8]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatSizes_t.data`).
- Added: `pkg cusparse, type SpMatSizes struct, Format Format` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatSizes_t.format`).
- Added: `pkg cusparse, type SpMatStorage int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSpMatStorage_t`).
- Added: `pkg cusparse, type SymmetryType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cusparseSymmetryType_t`).

### driver

CUDA 13.5 (driver r620).

Component version: `13.5.37`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `26ca1b8963ce1b73e0e77113c711730545cacaaee7233c0526477d96d4c621fe`.

- Added: `pkg driver, const CoredumpSkipTensorMemory` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_COREDUMP_SKIP_TENSOR_MEMORY`).
- Added: `pkg driver, const DevAttrTensorMapLargeTensorMinSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_TENSOR_MIN_SIZE`).
- Added: `pkg driver, const DevAttrVulkanCigStreamsSupported` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEVICE_ATTRIBUTE_VULKAN_CIG_STREAMS_SUPPORTED`).
- Added: `pkg driver, const DevSmResourceGroupLocalityDomainSupplementalSms` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS`).
- Added: `pkg driver, const FabricCopyOperandTypeLogicalEndpoint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_FABRIC_COPY_OPERAND_TYPE_LOGICAL_ENDPOINT`).
- Added: `pkg driver, const FabricCopyOperandTypePointer` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_FABRIC_COPY_OPERAND_TYPE_POINTER`).
- Added: `pkg driver, const GraphDebugDotFlagsFabricCpyBatchNodeParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_DEBUG_DOT_FLAGS_FABRIC_CPY_BATCH_NODE_PARAMS`).
- Added: `pkg driver, const GraphDebugDotFlagsMemcpyBatchNodeParams` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_DEBUG_DOT_FLAGS_MEMCPY_BATCH_NODE_PARAMS`).
- Added: `pkg driver, const GraphNodeTypeExternalEngine` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_NODE_TYPE_EXTERNAL_ENGINE`).
- Added: `pkg driver, const GraphNodeTypeFabricCpyBatch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH`).
- Added: `pkg driver, const GraphNodeTypeMemcpyBatch` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH`).
- Added: `pkg driver, const StreamCigDataTypeVulkanCommandBufferHandleNv` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`STREAM_CIG_DATA_TYPE_VULKAN_COMMAND_BUFFER_HANDLE_NV`).
- Added: `pkg driver, const TensorMapAllocClassAuto` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_ALLOC_CLASS_AUTO`).
- Added: `pkg driver, const TensorMapAllocClassLarge` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_ALLOC_CLASS_LARGE`).
- Added: `pkg driver, const TensorMapAllocClassSmall` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CU_TENSOR_MAP_ALLOC_CLASS_SMALL`).
- Added: `pkg driver, func TensorMapSetAllocationClass(*TensorMap, TensorMapAllocClass, *TensorMapAllocClass) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuTensorMapSetAllocationClass`); check `HasTensorMapSetAllocationClass`.
- Added: `pkg driver, method (Stream) FabricCpyBatchAsync(uint, *FabricCopyBatchOp, uint64) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`cuFabricCpyBatchAsync`); check `HasFabricCpyBatchAsync`.
- Added: `pkg driver, type FabricCopyBatchOp struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_COPY_BATCH_OP_v1`).
- Added: `pkg driver, type FabricCopyBatchOp struct, Dst FabricCpyOperand` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_COPY_BATCH_OP_v1.dst`).
- Added: `pkg driver, type FabricCopyBatchOp struct, Flags uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_COPY_BATCH_OP_v1.flags`).
- Added: `pkg driver, type FabricCopyBatchOp struct, Size uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_COPY_BATCH_OP_v1.size`).
- Added: `pkg driver, type FabricCopyBatchOp struct, Src FabricCpyOperand` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_COPY_BATCH_OP_v1.src`).
- Added: `pkg driver, type FabricCpyBatchNodeParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1`).
- Added: `pkg driver, type FabricCpyBatchNodeParams struct, AnonymousUnion [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1.anonymousUnion`).
- Added: `pkg driver, type FabricCpyBatchNodeParams struct, Flags uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1.flags`).
- Added: `pkg driver, type FabricCpyBatchNodeParams struct, NumOps uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1.numOps`).
- Added: `pkg driver, type FabricCpyBatchNodeParams struct, OpList uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_FABRIC_CPY_BATCH_NODE_PARAMS_V1.opList`).
- Added: `pkg driver, type FabricCpyOperand struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUfabricCpyOperand`).
- Added: `pkg driver, type FabricCpyOperand struct, Op [2]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUfabricCpyOperand.op`).
- Added: `pkg driver, type FabricCpyOperand struct, Type FabricCpyOperandType` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUfabricCpyOperand.type`).
- Added: `pkg driver, type FabricCpyOperandType int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUfabricCpyOperandType`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, AnonymousUnion [1]uint64` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.anonymousUnion`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, Attrs uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.attrs`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, AttrsIdxs uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.attrsIdxs`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, Count uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.count`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, Dsts uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.dsts`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, NumAttrs uint` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.numAttrs`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, Sizes uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.sizes`).
- Added: `pkg driver, type MemcpyBatchNodeParams struct, Srcs uintptr` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUDA_MEMCPY_BATCH_NODE_PARAMS_V1.srcs`).
- Added: `pkg driver, type TensorMapAllocClass int32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`CUtensorMapAllocClass`).

### nvfatbin

Component version: `13.5.37`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `01fd609d8c55b8dc61dec3e658c423d0cc32a36b3d58f5baf981886bbdac85e0`.

No recorded API changes.

### nvjitlink

Component version: `13.5.37`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `0b864b178368f295f01d80a4744013833fe0a6beeb67e5390dcda1070dd91cdf`.

No recorded API changes.

### nvml

CUDA 13.5 (driver r620).

Component version: `13.5.37`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `ee538298c74e566b5bdcc1f5960adb1ef4735d7619f14b365740866543a62260`.

- Added: `pkg nvml, const CcSystemCpuCapsAmdSevTio` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_CPU_CAPS_AMD_SEV_TIO`).
- Added: `pkg nvml, const CcSystemCpuCapsArmCca` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_CPU_CAPS_ARM_CCA`).
- Added: `pkg nvml, const CcSystemCpuCapsIntelTdxConnect` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_CPU_CAPS_INTEL_TDX_CONNECT`).
- Added: `pkg nvml, const CcSystemFeatureBmsaiEnabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_FEATURE_BMSAI_ENABLED`).
- Added: `pkg nvml, const CcSystemGpusCcBmsaiCapable` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_GPUS_CC_BMSAI_CAPABLE`).
- Added: `pkg nvml, const CcSystemTdispStateDisabled` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_TDISP_STATE_DISABLED`).
- Added: `pkg nvml, const CcSystemTdispStateNotReady` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_TDISP_STATE_NOT_READY`).
- Added: `pkg nvml, const CcSystemTdispStateReady` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_CC_SYSTEM_TDISP_STATE_READY`).
- Added: `pkg nvml, const DeviceVgpuCapUvmStun` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_DEVICE_VGPU_CAP_UVM_STUN`).
- Added: `pkg nvml, const FieldDevGpuTemp` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_DEV_GPU_TEMP`).
- Added: `pkg nvml, const FieldPwrSmoothingLimitedTime` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_FI_PWR_SMOOTHING_LIMITED_TIME`).
- Added: `pkg nvml, const NvlinkMaxRemapTableEntriesV2` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_MAX_REMAP_TABLE_ENTRIES_V2`).
- Added: `pkg nvml, const NvlinkNvleAes256GcmKeySizeBytes` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_NVLE_AES_256_GCM_KEY_SIZE_BYTES`).
- Added: `pkg nvml, const NvlinkNvlePrivateInfoSize` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_NVLE_PRIVATE_INFO_SIZE`).
- Added: `pkg nvml, const NvlinkRemapTableEntriesChunk` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`NVML_NVLINK_REMAP_TABLE_ENTRIES_CHUNK`).
- New variant: `pkg nvml, func SystemGetConfComputeSettingsV2(*SystemConfComputeSettingsV2) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemGetConfComputeSettings_v2`); check `HasSystemGetConfComputeSettingsV2`.
- New variant: `pkg nvml, method (Device) GpuUptime(*GpuUptimeV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetGpuUptime_v1`); check `HasDeviceGetGpuUptime`.
- New variant: `pkg nvml, method (Device) LockNvlinkRemapTable() (NvlinkLockRemapTableV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceLockNvlinkRemapTable_v1`); check `HasDeviceLockNvlinkRemapTable`.
- New variant: `pkg nvml, method (Device) NvLinkInfoV3() (NvLinkInfoV3, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvLinkInfo_v3`); check `HasDeviceGetNvLinkInfoV3`.
- New variant: `pkg nvml, method (Device) NvlinkNvlePrivateInfo() (NvlinkNvlePrivateInfoV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvlinkNvlePrivateInfo_v1`); check `HasDeviceGetNvlinkNvlePrivateInfo`.
- New variant: `pkg nvml, method (Device) NvlinkRemapTableInfo() (NvlinkGetRemapTableInfoV1, error)` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceGetNvlinkRemapTableInfo_v1`); check `HasDeviceGetNvlinkRemapTableInfo`.
- New variant: `pkg nvml, method (Device) SetNvlinkNvleReady(*NvlinkSetNvleReadyV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetNvlinkNvleReady_v1`); check `HasDeviceSetNvlinkNvleReady`.
- New variant: `pkg nvml, method (Device) SetupNvlinkNvleEncryptionKey(*NvlinkSetupNvleEncryptionKeyV1) error` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlDeviceSetupNvlinkNvleEncryptionKey_v1`); check `HasDeviceSetupNvlinkNvleEncryptionKey`.
- Added: `pkg nvml, type GpuUptimeV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuUptime_v1_t`).
- Added: `pkg nvml, type GpuUptimeV1 struct, Uptime uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlGpuUptime_v1_t.uptime`).
- Added: `pkg nvml, type NvLinkInfoV3 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v3_t`).
- Added: `pkg nvml, type NvLinkInfoV3 struct, FirmwareInfo NvlinkFirmwareInfo` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v3_t.firmwareInfo`).
- Added: `pkg nvml, type NvLinkInfoV3 struct, IsNvleEnabled uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v3_t.isNvleEnabled`).
- Added: `pkg nvml, type NvLinkInfoV3 struct, IsNvleReady uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvLinkInfo_v3_t.isNvleReady`).
- Added: `pkg nvml, type NvlinkGetRemapTableInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetRemapTableInfo_v1_t`).
- Added: `pkg nvml, type NvlinkGetRemapTableInfoV1 struct, Alid uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetRemapTableInfo_v1_t.alid`).
- Added: `pkg nvml, type NvlinkGetRemapTableInfoV1 struct, FlaRemapTabAddr [4096]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetRemapTableInfo_v1_t.flaRemapTabAddr`).
- Added: `pkg nvml, type NvlinkGetRemapTableInfoV1 struct, GpaRemapTabAddr [4096]uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetRemapTableInfo_v1_t.gpaRemapTabAddr`).
- Added: `pkg nvml, type NvlinkGetRemapTableInfoV1 struct, RemapTabSize uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkGetRemapTableInfo_v1_t.remapTabSize`).
- Added: `pkg nvml, type NvlinkLockRemapTableV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkLockRemapTable_v1_t`).
- Added: `pkg nvml, type NvlinkLockRemapTableV1 struct, BRemapTableLockDisabled uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkLockRemapTable_v1_t.bRemapTableLockDisabled`).
- Added: `pkg nvml, type NvlinkLockRemapTableV1 struct, BRemapTableLocked uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkLockRemapTable_v1_t.bRemapTableLocked`).
- Added: `pkg nvml, type NvlinkNvlePrivateInfoV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkNvlePrivateInfo_v1_t`).
- Added: `pkg nvml, type NvlinkNvlePrivateInfoV1 struct, Data [256]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkNvlePrivateInfo_v1_t.data`).
- Added: `pkg nvml, type NvlinkNvlePrivateInfoV1 struct, Size uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkNvlePrivateInfo_v1_t.size`).
- Added: `pkg nvml, type NvlinkSetNvleReadyV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetNvleReady_v1_t`).
- Added: `pkg nvml, type NvlinkSetNvleReadyV1 struct, BNvleReady uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetNvleReady_v1_t.bNvleReady`).
- Added: `pkg nvml, type NvlinkSetupNvleEncryptionKeyV1 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetupNvleEncryptionKey_v1_t`).
- Added: `pkg nvml, type NvlinkSetupNvleEncryptionKeyV1 struct, LocalGpuAlid uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetupNvleEncryptionKey_v1_t.localGpuAlid`).
- Added: `pkg nvml, type NvlinkSetupNvleEncryptionKeyV1 struct, LocalGpuNvlePrivateInfo NvlinkNvlePrivateInfoV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetupNvleEncryptionKey_v1_t.localGpuNvlePrivateInfo`).
- Added: `pkg nvml, type NvlinkSetupNvleEncryptionKeyV1 struct, NvleKey [32]uint8` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetupNvleEncryptionKey_v1_t.nvleKey`).
- Added: `pkg nvml, type NvlinkSetupNvleEncryptionKeyV1 struct, RemoteGpuAlid uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetupNvleEncryptionKey_v1_t.remoteGpuAlid`).
- Added: `pkg nvml, type NvlinkSetupNvleEncryptionKeyV1 struct, RemoteGpuNvlePrivateInfo NvlinkNvlePrivateInfoV1` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlNvlinkSetupNvleEncryptionKey_v1_t.remoteGpuNvlePrivateInfo`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct, CcFeature uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t.ccFeature`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct, DevToolsMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t.devToolsMode`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct, Environment uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t.environment`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct, MultiGpuMode uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t.multiGpuMode`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct, TdispState uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t.tdispState`).
- Added: `pkg nvml, type SystemConfComputeSettingsV2 struct, Version uint32` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`nvmlSystemConfComputeSettings_v2_t.version`).

### nvrtc

Component version: `13.5.37`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `aa4df05e6d97304a1443af87690f20a7a38b0fef4169d34cf30c860ba5ee28fa`.

- Added: `pkg nvrtc, option --tile-preview` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:--tile-preview`).
- Added: `pkg nvrtc, option -tile-preview` [Go targets: darwin-arm64,linux-amd64,linux-arm64] (`option:-tile-preview`).

### nvvm

Component version: `13.5.37`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `8dd4866e387f0ce2259e8dcc91bebdbb59f84c6d4505b3bba46ae91b9a11dd16`.

No recorded API changes.

### sanitizer

Component version: `13.5.25`. Source profile: `profiles/linux-x86_64/cuda-13.5.0/redistrib.json`; archive SHA256 `483451f82bc238002cd569f8595305d3fc023cd9d36398d033a40edb96b5bcbf`.

No recorded API changes.

## Undated or incomplete history

- cublas: unavailable — approved v0.1.0 historical chronology deferral
- cublaslt: unavailable — approved v0.1.0 historical chronology deferral
- cublasmp: unavailable — approved v0.1.0 historical chronology deferral
- cudensitymat: unavailable — approved v0.1.0 historical chronology deferral
- cudnn: unavailable — approved v0.1.0 historical chronology deferral
- cudss: unavailable — approved v0.1.0 historical chronology deferral
- cupti: incomplete — existing floor/history binding inputs; release chronology and SDK availability completeness are not qualified
- cupti: since date unknown for `pkg cupti, const ActivityAttrCount`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrDeviceBufferForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrDeviceBufferPoolLimit`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrDeviceBufferPreAllocateValue`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrDeviceBufferSizeCdp`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrDeviceBufferSizeDeviceGraphs`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrDeviceBufferSize`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableAllSyncRecords`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableAllocationSourceTracking`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableCigMode`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableCudaEventDeviceTimestamps`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableDeviceGraphTrace`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableHes`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableKernelLatencyTimestamps`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableKernelLaunchAttributes`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrEnableMultiSubscriberGraphTrace`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrHesBufferSize`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrMemAllocationTypeHostPinned`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrMultipleSubscriberState`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrPerThreadActivityBuffer`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrProfilingSemaphorePoolLimit`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrProfilingSemaphorePoolSize`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrProfilingSemaphorePreAllocateValue`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrThreadIdType`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrTimestampCallback`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrUserDefinedRecords`.
- cupti: since date unknown for `pkg cupti, const ActivityAttrZeroedOutActivityBuffer`.
- cupti: since date unknown for `pkg cupti, const ActivityComputeApiCudaMps`.
- cupti: since date unknown for `pkg cupti, const ActivityComputeApiCuda`.
- cupti: since date unknown for `pkg cupti, const ActivityComputeApiForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityComputeApiUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentCooling`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentCount`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentPower`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentSpeed`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentTemperature`.
- cupti: since date unknown for `pkg cupti, const ActivityEnvironmentUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagDeviceAttributeCudevice`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagDeviceConcurrentKernels`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagFlushForced`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagGlobalAccessKindCached`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagGlobalAccessKindLoad`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagGlobalAccessKindSizeMask`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagInstructionClassMask`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagInstructionValueInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerColorArgb`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerColorNone`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerEnd`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerInstantaneous`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerStart`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerSyncAcquireFailed`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerSyncAcquireSuccess`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerSyncAcquire`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMarkerSyncRelease`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMemcpyAsync`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMemsetAsync`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMetricOverflowed`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagMetricValueInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagNone`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagSharedAccessKindLoad`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagSharedAccessKindSizeMask`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagThrashingInCpu`.
- cupti: since date unknown for `pkg cupti, const ActivityFlagThrottlingInCpu`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassBarrier`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassBitConversion`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassConstant`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassControlFlow`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassFp16`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassFp32`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassFp64`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassGeneric`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassGlobalAtomic`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassGlobal`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassInteger`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassInterThreadCommunication`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassLocal`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassMiscellaneous`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassSharedAtomic`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassShared`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassSurfaceAtomic`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassSurface`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassTexture`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassUniform`.
- cupti: since date unknown for `pkg cupti, const ActivityInstructionClassUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityJitEntryInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityJitEntryNvvmIrToPtx`.
- cupti: since date unknown for `pkg cupti, const ActivityJitEntryPtxToCubin`.
- cupti: since date unknown for `pkg cupti, const ActivityJitEntryTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityJitOperationCacheLoad`.
- cupti: since date unknown for `pkg cupti, const ActivityJitOperationCacheStore`.
- cupti: since date unknown for `pkg cupti, const ActivityJitOperationCompile`.
- cupti: since date unknown for `pkg cupti, const ActivityJitOperationInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityJitOperationTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityKindBranch`.
- cupti: since date unknown for `pkg cupti, const ActivityKindCdpKernel`.
- cupti: since date unknown for `pkg cupti, const ActivityKindComputeEngineCtxSwitch`.
- cupti: since date unknown for `pkg cupti, const ActivityKindConcurrentKernel`.
- cupti: since date unknown for `pkg cupti, const ActivityKindConfidentialComputeRotation`.
- cupti: since date unknown for `pkg cupti, const ActivityKindContext`.
- cupti: since date unknown for `pkg cupti, const ActivityKindCount`.
- cupti: since date unknown for `pkg cupti, const ActivityKindCudaEvent`.
- cupti: since date unknown for `pkg cupti, const ActivityKindDeviceAttribute`.
- cupti: since date unknown for `pkg cupti, const ActivityKindDeviceGraphTrace`.
- cupti: since date unknown for `pkg cupti, const ActivityKindDevice`.
- cupti: since date unknown for `pkg cupti, const ActivityKindDriver`.
- cupti: since date unknown for `pkg cupti, const ActivityKindEnvironment`.
- cupti: since date unknown for `pkg cupti, const ActivityKindEventInstance`.
- cupti: since date unknown for `pkg cupti, const ActivityKindEvent`.
- cupti: since date unknown for `pkg cupti, const ActivityKindExternalCorrelation`.
- cupti: since date unknown for `pkg cupti, const ActivityKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityKindFunction`.
- cupti: since date unknown for `pkg cupti, const ActivityKindGlobalAccess`.
- cupti: since date unknown for `pkg cupti, const ActivityKindGraphHostNode`.
- cupti: since date unknown for `pkg cupti, const ActivityKindGraphTrace`.
- cupti: since date unknown for `pkg cupti, const ActivityKindGreenContext`.
- cupti: since date unknown for `pkg cupti, const ActivityKindHostLaunch`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInstantaneousEventInstance`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInstantaneousEvent`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInstantaneousMetricInstance`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInstantaneousMetric`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInstructionCorrelation`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInstructionExecution`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInternalLaunchApi`.
- cupti: since date unknown for `pkg cupti, const ActivityKindInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityKindJit`.
- cupti: since date unknown for `pkg cupti, const ActivityKindKernel`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMarkerData`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMarker`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemDecompress`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemcpy2`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemcpy`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemory2`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemoryPool`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemory`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMemset`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMetricInstance`.
- cupti: since date unknown for `pkg cupti, const ActivityKindMetric`.
- cupti: since date unknown for `pkg cupti, const ActivityKindModule`.
- cupti: since date unknown for `pkg cupti, const ActivityKindName`.
- cupti: since date unknown for `pkg cupti, const ActivityKindNvlink`.
- cupti: since date unknown for `pkg cupti, const ActivityKindOpenaccData`.
- cupti: since date unknown for `pkg cupti, const ActivityKindOpenaccLaunch`.
- cupti: since date unknown for `pkg cupti, const ActivityKindOpenaccOther`.
- cupti: since date unknown for `pkg cupti, const ActivityKindOpenmp`.
- cupti: since date unknown for `pkg cupti, const ActivityKindOverhead`.
- cupti: since date unknown for `pkg cupti, const ActivityKindPcSamplingRecordInfo`.
- cupti: since date unknown for `pkg cupti, const ActivityKindPcSampling`.
- cupti: since date unknown for `pkg cupti, const ActivityKindPcie`.
- cupti: since date unknown for `pkg cupti, const ActivityKindPreemption`.
- cupti: since date unknown for `pkg cupti, const ActivityKindRuntime`.
- cupti: since date unknown for `pkg cupti, const ActivityKindSharedAccess`.
- cupti: since date unknown for `pkg cupti, const ActivityKindSourceLocator`.
- cupti: since date unknown for `pkg cupti, const ActivityKindStream`.
- cupti: since date unknown for `pkg cupti, const ActivityKindSynchronization`.
- cupti: since date unknown for `pkg cupti, const ActivityKindUnifiedMemoryCounter`.
- cupti: since date unknown for `pkg cupti, const ActivityLaunchTypeCblCommandlist`.
- cupti: since date unknown for `pkg cupti, const ActivityLaunchTypeCooperativeMultiDevice`.
- cupti: since date unknown for `pkg cupti, const ActivityLaunchTypeCooperativeSingleDevice`.
- cupti: since date unknown for `pkg cupti, const ActivityLaunchTypeRegular`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindAtoa`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindAtod`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindAtoh`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindDtoa`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindDtod`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindDtoh`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindHtoa`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindHtod`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindHtoh`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindPtop`.
- cupti: since date unknown for `pkg cupti, const ActivityMemcpyKindUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindArray`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindDeviceStatic`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindDevice`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindManagedStatic`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindManaged`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindPageable`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindPinned`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryKindUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryOperationTypeAllocation`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryOperationTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryOperationTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryOperationTypeRelease`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolOperationTypeCreated`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolOperationTypeDestroyed`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolOperationTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolOperationTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolOperationTypeTrimmed`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolTypeImported`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityMemoryPoolTypeLocal`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectContext`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectDevice`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectProcess`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectStream`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectThread`.
- cupti: since date unknown for `pkg cupti, const ActivityObjectUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadActivityBufferRequest`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadCommandBufferFull`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadCuptiBufferFlush`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadCuptiInstrumentation`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadCuptiResource`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadDriverCompiler`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadLazyFunctionLoading`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadRuntimeTriggeredModuleLoading`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityOverheadUvmActivityInit`.
- cupti: since date unknown for `pkg cupti, const ActivityPartitionedGlobalCacheConfigForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityPartitionedGlobalCacheConfigNotSupported`.
- cupti: since date unknown for `pkg cupti, const ActivityPartitionedGlobalCacheConfigOff`.
- cupti: since date unknown for `pkg cupti, const ActivityPartitionedGlobalCacheConfigOn`.
- cupti: since date unknown for `pkg cupti, const ActivityPartitionedGlobalCacheConfigUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodHigh`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodLow`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodMax`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodMid`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingPeriodMin`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallConstantMemoryDependency`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallExecDependency`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallInstFetch`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallInvalid`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallMemoryDependency`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallMemoryThrottle`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallNone`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallNotSelected`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallOther`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallPipeBusy`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallSleeping`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallSync`.
- cupti: since date unknown for `pkg cupti, const ActivityPcSamplingStallTexture`.
- cupti: since date unknown for `pkg cupti, const ActivityPreemptionKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityPreemptionKindRestore`.
- cupti: since date unknown for `pkg cupti, const ActivityPreemptionKindSave`.
- cupti: since date unknown for `pkg cupti, const ActivityPreemptionKindUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityStreamCreateFlagDefault`.
- cupti: since date unknown for `pkg cupti, const ActivityStreamCreateFlagForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityStreamCreateFlagNonBlocking`.
- cupti: since date unknown for `pkg cupti, const ActivityStreamCreateFlagNull`.
- cupti: since date unknown for `pkg cupti, const ActivityStreamCreateFlagUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityStreamCreateMask`.
- cupti: since date unknown for `pkg cupti, const ActivitySynchronizationTypeContextSynchronize`.
- cupti: since date unknown for `pkg cupti, const ActivitySynchronizationTypeEventSynchronize`.
- cupti: since date unknown for `pkg cupti, const ActivitySynchronizationTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivitySynchronizationTypeStreamSynchronize`.
- cupti: since date unknown for `pkg cupti, const ActivitySynchronizationTypeStreamWaitEvent`.
- cupti: since date unknown for `pkg cupti, const ActivitySynchronizationTypeUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityThreadIdTypeDefault`.
- cupti: since date unknown for `pkg cupti, const ActivityThreadIdTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityThreadIdTypeSize`.
- cupti: since date unknown for `pkg cupti, const ActivityThreadIdTypeSystem`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryAccessTypeAtomic`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryAccessTypePrefetch`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryAccessTypeRead`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryAccessTypeUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryAccessTypeWrite`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindBytesTransferDtod`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindBytesTransferDtoh`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindBytesTransferHtod`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindCount`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindCpuPageFaultCount`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindGpuPageFault`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindRemoteMap`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindThrashing`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindThrottling`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterKindUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterScopeCount`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterScopeForceInt`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterScopeProcessAllDevices`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterScopeProcessSingleDevice`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryCounterScopeUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryMigrationCauseAccessCounters`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryMigrationCauseCoherence`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryMigrationCauseEviction`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryMigrationCausePrefetch`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryMigrationCauseUnknown`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryMigrationCauseUser`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryRemoteMapCauseCoherence`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryRemoteMapCauseEviction`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryRemoteMapCauseOutOfMemory`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryRemoteMapCausePolicy`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryRemoteMapCauseThrashing`.
- cupti: since date unknown for `pkg cupti, const ActivityUnifiedMemoryRemoteMapCauseUnknown`.
- cupti: since date unknown for `pkg cupti, const ApiCbsiteForceInt`.
- cupti: since date unknown for `pkg cupti, const ApiEnter`.
- cupti: since date unknown for `pkg cupti, const ApiExit`.
- cupti: since date unknown for `pkg cupti, const ApiFieldCbid`.
- cupti: since date unknown for `pkg cupti, const ApiFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const ApiFieldEnd`.
- cupti: since date unknown for `pkg cupti, const ApiFieldKind`.
- cupti: since date unknown for `pkg cupti, const ApiFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const ApiFieldReturnValue`.
- cupti: since date unknown for `pkg cupti, const ApiFieldStart`.
- cupti: since date unknown for `pkg cupti, const ApiFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const ApplicationReplay`.
- cupti: since date unknown for `pkg cupti, const AutoRange`.
- cupti: since date unknown for `pkg cupti, const CacheControlModeAll`.
- cupti: since date unknown for `pkg cupti, const CacheControlModeForceInt`.
- cupti: since date unknown for `pkg cupti, const CacheControlModeL2`.
- cupti: since date unknown for `pkg cupti, const CacheControlModeNone`.
- cupti: since date unknown for `pkg cupti, const CbDomainDriverApi`.
- cupti: since date unknown for `pkg cupti, const CbDomainForceInt`.
- cupti: since date unknown for `pkg cupti, const CbDomainInvalid`.
- cupti: since date unknown for `pkg cupti, const CbDomainNvtx`.
- cupti: since date unknown for `pkg cupti, const CbDomainResource`.
- cupti: since date unknown for `pkg cupti, const CbDomainRuntimeApi`.
- cupti: since date unknown for `pkg cupti, const CbDomainSize`.
- cupti: since date unknown for `pkg cupti, const CbDomainState`.
- cupti: since date unknown for `pkg cupti, const CbDomainSynchronize`.
- cupti: since date unknown for `pkg cupti, const CbidResourceContextCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceContextDestroyStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceCuInitFinished`.
- cupti: since date unknown for `pkg cupti, const CbidResourceForceInt`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphCloned`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphDestroyStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphNodeSetParams`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphNodeUpdated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphexecCreateStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphexecCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphexecDestroyStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphnodeCloned`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphnodeCreateStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphnodeCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphnodeDependencyCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphnodeDependencyDestroyStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceGraphnodeDestroyStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceInvalid`.
- cupti: since date unknown for `pkg cupti, const CbidResourceLogicalEndpointCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceLogicalEndpointDestroyed`.
- cupti: since date unknown for `pkg cupti, const CbidResourceModuleLoaded`.
- cupti: since date unknown for `pkg cupti, const CbidResourceModuleProfiled`.
- cupti: since date unknown for `pkg cupti, const CbidResourceModuleUnloadStarting`.
- cupti: since date unknown for `pkg cupti, const CbidResourceSize`.
- cupti: since date unknown for `pkg cupti, const CbidResourceStreamAttributeChanged`.
- cupti: since date unknown for `pkg cupti, const CbidResourceStreamCreated`.
- cupti: since date unknown for `pkg cupti, const CbidResourceStreamDestroyStarting`.
- cupti: since date unknown for `pkg cupti, const CbidStateError`.
- cupti: since date unknown for `pkg cupti, const CbidStateFatalError`.
- cupti: since date unknown for `pkg cupti, const CbidStateForceInt`.
- cupti: since date unknown for `pkg cupti, const CbidStateInvalid`.
- cupti: since date unknown for `pkg cupti, const CbidStateSize`.
- cupti: since date unknown for `pkg cupti, const CbidStateWarning`.
- cupti: since date unknown for `pkg cupti, const CbidSynchronizeContextSynchronized`.
- cupti: since date unknown for `pkg cupti, const CbidSynchronizeForceInt`.
- cupti: since date unknown for `pkg cupti, const CbidSynchronizeInvalid`.
- cupti: since date unknown for `pkg cupti, const CbidSynchronizeSize`.
- cupti: since date unknown for `pkg cupti, const CbidSynchronizeStreamSynchronized`.
- cupti: since date unknown for `pkg cupti, const ChannelTypeAsyncMemcpy`.
- cupti: since date unknown for `pkg cupti, const ChannelTypeCompute`.
- cupti: since date unknown for `pkg cupti, const ChannelTypeDecomp`.
- cupti: since date unknown for `pkg cupti, const ChannelTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ChannelTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const CheckpointOptNone`.
- cupti: since date unknown for `pkg cupti, const CheckpointOptTransfer`.
- cupti: since date unknown for `pkg cupti, const ClockControlModeBase`.
- cupti: since date unknown for `pkg cupti, const ClockControlModeBoost`.
- cupti: since date unknown for `pkg cupti, const ClockControlModeForceInt`.
- cupti: since date unknown for `pkg cupti, const ClockControlStatusBoostDisabled`.
- cupti: since date unknown for `pkg cupti, const ClockControlStatusBoostEnabled`.
- cupti: since date unknown for `pkg cupti, const ClockControlStatusForceInt`.
- cupti: since date unknown for `pkg cupti, const ClockControlStatusLockedToFloor`.
- cupti: since date unknown for `pkg cupti, const ClockControlStatusLocked`.
- cupti: since date unknown for `pkg cupti, const ClockControlStatusUnlocked`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonForceInt`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonGpuIdle`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonHwSlowdown`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonNone`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonSwPowerCap`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonUnknown`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonUnsupported`.
- cupti: since date unknown for `pkg cupti, const ClocksThrottleReasonUserDefinedClocks`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchFieldContextId`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchFieldKind`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchFieldOperationType`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchFieldTimestamp`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchOperationCount`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchOperationEnd`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchOperationInvalid`.
- cupti: since date unknown for `pkg cupti, const ComputeEngineCtxSwitchOperationStart`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeEventTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeInvalidRotationEvent`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeKeyRotationChannelBlocked`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeKeyRotationChannelDrained`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeKeyRotationChannelUnblocked`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldChannelId`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldChannelType`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldContextId`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldEventType`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldKind`.
- cupti: since date unknown for `pkg cupti, const ConfidentialComputeRotationFieldTimestamp`.
- cupti: since date unknown for `pkg cupti, const ContextCigModeCigFallback`.
- cupti: since date unknown for `pkg cupti, const ContextCigModeCig`.
- cupti: since date unknown for `pkg cupti, const ContextCigModeForceInt`.
- cupti: since date unknown for `pkg cupti, const ContextCigModeNone`.
- cupti: since date unknown for `pkg cupti, const ContextFieldCigMode`.
- cupti: since date unknown for `pkg cupti, const ContextFieldComputeApiKind`.
- cupti: since date unknown for `pkg cupti, const ContextFieldContextId`.
- cupti: since date unknown for `pkg cupti, const ContextFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const ContextFieldIsGreenContext`.
- cupti: since date unknown for `pkg cupti, const ContextFieldKind`.
- cupti: since date unknown for `pkg cupti, const ContextFieldNullStreamId`.
- cupti: since date unknown for `pkg cupti, const ContextFieldNumMultiprocessors`.
- cupti: since date unknown for `pkg cupti, const ContextFieldParentContextId`.
- cupti: since date unknown for `pkg cupti, const ContextFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldContextId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldCudaEventSyncId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldDeviceTimestamp`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldEventId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldKind`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldSourceGraphId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldSourceGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const CudaEventFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const DevTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const DevTypeGpu`.
- cupti: since date unknown for `pkg cupti, const DevTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const DevTypeNpu`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrDeviceClassGeforce`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrDeviceClassQuadro`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrDeviceClassTegra`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrDeviceClassTesla`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrDeviceClass`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrFlopDpPerCycle`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrFlopHpPerCycle`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrFlopSpPerCycle`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrForceInt`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrGlobalMemoryBandwidth`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrGpuCpuNvlinkBw`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrInstructionPerCycle`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrInstructionThroughputSinglePrecision`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxEventDomainId`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxEventId`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxFrameBuffers`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxL2Units`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxSharedMemoryCacheConfigPreferEqual`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxSharedMemoryCacheConfigPreferL1`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrMaxSharedMemoryCacheConfigPreferShared`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrNvlinkPresent`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrNvswitchPresent`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrPcieGen`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrPcieLinkRate`.
- cupti: since date unknown for `pkg cupti, const DeviceAttrPcieLinkWidth`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldComputeCapabilityMajor`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldComputeCapabilityMinor`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldComputeInstanceId`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldConstantMemorySize`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldCoreClockRate`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldEccEnabled`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldFlags`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldGlobalMemoryBandwidth`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldGlobalMemorySize`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldGpuInstanceId`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldId`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldIsCudaVisible`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldIsMigEnabled`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldIsNumaNode`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldKind`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldL2CacheSize`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxBlockDimX`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxBlockDimY`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxBlockDimZ`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxBlocksPerMultiprocessor`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxGridDimX`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxGridDimY`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxGridDimZ`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxIpc`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxRegistersPerBlock`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxRegistersPerMultiprocessor`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxSharedMemoryPerBlock`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxSharedMemoryPerMultiprocessor`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxThreadsPerBlock`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMaxWarpsPerMultiprocessor`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldMigUuid`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldName`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldNumMemcpyEngines`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldNumMultiprocessors`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldNumThreadsPerWarp`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldNumTpcs`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldNumaId`.
- cupti: since date unknown for `pkg cupti, const DeviceFieldUuid`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphLaunchModeFireAndForgetAsSibling`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphLaunchModeFireAndForget`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphLaunchModeInvalid`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphLaunchModeTail`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldContextId`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldDeviceLaunchMode`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldEnd`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldKind`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldLauncherGraphId`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldStart`.
- cupti: since date unknown for `pkg cupti, const DeviceGraphTraceFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const DeviceVirtualizationModeForceInt`.
- cupti: since date unknown for `pkg cupti, const DeviceVirtualizationModeNone`.
- cupti: since date unknown for `pkg cupti, const DeviceVirtualizationModePassThrough`.
- cupti: since date unknown for `pkg cupti, const DeviceVirtualizationModeVirtualGpu`.
- cupti: since date unknown for `pkg cupti, const EnvironmentFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const EnvironmentFieldEnvironmentKindData`.
- cupti: since date unknown for `pkg cupti, const EnvironmentFieldEnvironmentKind`.
- cupti: since date unknown for `pkg cupti, const EnvironmentFieldKind`.
- cupti: since date unknown for `pkg cupti, const EnvironmentFieldTimestamp`.
- cupti: since date unknown for `pkg cupti, const ErrApiNotImplemented`.
- cupti: since date unknown for `pkg cupti, const ErrCdpTracingNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrCmpDeviceNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrConfidentialComputingNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrCudaCompilerNotCompatible`.
- cupti: since date unknown for `pkg cupti, const ErrDisabled`.
- cupti: since date unknown for `pkg cupti, const ErrForceInt`.
- cupti: since date unknown for `pkg cupti, const ErrHardwareBusy`.
- cupti: since date unknown for `pkg cupti, const ErrHardware`.
- cupti: since date unknown for `pkg cupti, const ErrHesTraceNotSupportedOnMps`.
- cupti: since date unknown for `pkg cupti, const ErrInsufficientPrivileges`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidChipName`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidContext`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidDevice`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidEventDomainId`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidEventId`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidEventName`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidEventValue`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidHandle`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidKind`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidMetricId`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidMetricName`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidMetricValue`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidModule`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidOperation`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidParameter`.
- cupti: since date unknown for `pkg cupti, const ErrInvalidStream`.
- cupti: since date unknown for `pkg cupti, const ErrLegacyProfilerNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrMaxLimitReached`.
- cupti: since date unknown for `pkg cupti, const ErrMigDeviceNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrMultipleSubscribersNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrNotCompatible`.
- cupti: since date unknown for `pkg cupti, const ErrNotInitialized`.
- cupti: since date unknown for `pkg cupti, const ErrNotReady`.
- cupti: since date unknown for `pkg cupti, const ErrNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrOldProfilerApiInitialized`.
- cupti: since date unknown for `pkg cupti, const ErrOpenaccUndefinedRoutine`.
- cupti: since date unknown for `pkg cupti, const ErrOutOfMemory`.
- cupti: since date unknown for `pkg cupti, const ErrParameterSizeNotSufficient`.
- cupti: since date unknown for `pkg cupti, const ErrQueueEmpty`.
- cupti: since date unknown for `pkg cupti, const ErrSliDeviceNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrUmProfilingNotSupportedOnDevice`.
- cupti: since date unknown for `pkg cupti, const ErrUmProfilingNotSupportedOnNonP2PDevices`.
- cupti: since date unknown for `pkg cupti, const ErrUmProfilingNotSupportedWithMps`.
- cupti: since date unknown for `pkg cupti, const ErrUmProfilingNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrUnknown`.
- cupti: since date unknown for `pkg cupti, const ErrVirtualizedDeviceInsufficientPrivileges`.
- cupti: since date unknown for `pkg cupti, const ErrVirtualizedDeviceNotSupported`.
- cupti: since date unknown for `pkg cupti, const ErrWslDeviceNotSupported`.
- cupti: since date unknown for `pkg cupti, const EventAttrCategory`.
- cupti: since date unknown for `pkg cupti, const EventAttrForceInt`.
- cupti: since date unknown for `pkg cupti, const EventAttrLongDescription`.
- cupti: since date unknown for `pkg cupti, const EventAttrName`.
- cupti: since date unknown for `pkg cupti, const EventAttrProfilingScope`.
- cupti: since date unknown for `pkg cupti, const EventAttrShortDescription`.
- cupti: since date unknown for `pkg cupti, const EventCategoryCache`.
- cupti: since date unknown for `pkg cupti, const EventCategoryForceInt`.
- cupti: since date unknown for `pkg cupti, const EventCategoryInstruction`.
- cupti: since date unknown for `pkg cupti, const EventCategoryMemory`.
- cupti: since date unknown for `pkg cupti, const EventCategoryProfileTrigger`.
- cupti: since date unknown for `pkg cupti, const EventCategorySystem`.
- cupti: since date unknown for `pkg cupti, const EventCollectionMethodForceInt`.
- cupti: since date unknown for `pkg cupti, const EventCollectionMethodInstrumented`.
- cupti: since date unknown for `pkg cupti, const EventCollectionMethodNvlinkTc`.
- cupti: since date unknown for `pkg cupti, const EventCollectionMethodPm`.
- cupti: since date unknown for `pkg cupti, const EventCollectionMethodSm`.
- cupti: since date unknown for `pkg cupti, const EventCollectionModeContinuous`.
- cupti: since date unknown for `pkg cupti, const EventCollectionModeForceInt`.
- cupti: since date unknown for `pkg cupti, const EventCollectionModeKernel`.
- cupti: since date unknown for `pkg cupti, const EventDomainAttrCollectionMethod`.
- cupti: since date unknown for `pkg cupti, const EventDomainAttrForceInt`.
- cupti: since date unknown for `pkg cupti, const EventDomainAttrInstanceCount`.
- cupti: since date unknown for `pkg cupti, const EventDomainAttrName`.
- cupti: since date unknown for `pkg cupti, const EventDomainAttrTotalInstanceCount`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrEventDomainId`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrEvents`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrForceInt`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrInstanceCount`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrNumEvents`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrProfileAllDomainInstances`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrProfilingScope`.
- cupti: since date unknown for `pkg cupti, const EventGroupAttrUserData`.
- cupti: since date unknown for `pkg cupti, const EventProfilingScopeBoth`.
- cupti: since date unknown for `pkg cupti, const EventProfilingScopeContext`.
- cupti: since date unknown for `pkg cupti, const EventProfilingScopeDevice`.
- cupti: since date unknown for `pkg cupti, const EventProfilingScopeForceInt`.
- cupti: since date unknown for `pkg cupti, const EventReadFlagForceInt`.
- cupti: since date unknown for `pkg cupti, const EventReadFlagNone`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationFieldExternalId`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationFieldExternalKind`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationFieldKind`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindCustom0`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindCustom1`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindCustom2`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindForceInt`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindInvalid`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindOpenacc`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindSize`.
- cupti: since date unknown for `pkg cupti, const ExternalCorrelationKindUnknown`.
- cupti: since date unknown for `pkg cupti, const FuncExecutionModelForceInt`.
- cupti: since date unknown for `pkg cupti, const FuncExecutionModelHybrid`.
- cupti: since date unknown for `pkg cupti, const FuncExecutionModelSimt`.
- cupti: since date unknown for `pkg cupti, const FuncExecutionModelSize`.
- cupti: since date unknown for `pkg cupti, const FuncExecutionModelTile`.
- cupti: since date unknown for `pkg cupti, const FuncExecutionModelUnknown`.
- cupti: since date unknown for `pkg cupti, const FuncShmemLimitDefault`.
- cupti: since date unknown for `pkg cupti, const FuncShmemLimitForceInt`.
- cupti: since date unknown for `pkg cupti, const FuncShmemLimitOptin`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldContextId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldEnd`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldKind`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldStart`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const GraphHostNodeFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldContextId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldEndContextId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldEndDeviceId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldEnd`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldKind`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldStart`.
- cupti: since date unknown for `pkg cupti, const GraphTraceFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldContextId`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldKind`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldLogicalTpcMaskSize`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldLogicalTpcMask`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldNumMultiprocessors`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldNumTpcs`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldParentContextId`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldWorkqueueChannelCount`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldWorkqueueChannelIds`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldWorkqueueConcurrencyLimit`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldWorkqueueResourceId`.
- cupti: since date unknown for `pkg cupti, const GreenContextFieldWorkqueueSharingScope`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldContextId`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldEnd`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldKind`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldStart`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const HostLaunchFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const JitFieldCachePath`.
- cupti: since date unknown for `pkg cupti, const JitFieldCacheSize`.
- cupti: since date unknown for `pkg cupti, const JitFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const JitFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const JitFieldEnd`.
- cupti: since date unknown for `pkg cupti, const JitFieldEntryType`.
- cupti: since date unknown for `pkg cupti, const JitFieldKind`.
- cupti: since date unknown for `pkg cupti, const JitFieldOperationCorrelationId`.
- cupti: since date unknown for `pkg cupti, const JitFieldOperationType`.
- cupti: since date unknown for `pkg cupti, const JitFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const JitFieldStart`.
- cupti: since date unknown for `pkg cupti, const JitFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldAccessPolicyWindow`.
- cupti: since date unknown for `pkg cupti, const KernelFieldBlockX`.
- cupti: since date unknown for `pkg cupti, const KernelFieldBlockY`.
- cupti: since date unknown for `pkg cupti, const KernelFieldBlockZ`.
- cupti: since date unknown for `pkg cupti, const KernelFieldCacheConfigExecuted`.
- cupti: since date unknown for `pkg cupti, const KernelFieldCacheConfigRequested`.
- cupti: since date unknown for `pkg cupti, const KernelFieldChannelId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldChannelType`.
- cupti: since date unknown for `pkg cupti, const KernelFieldClusterSchedulingPolicy`.
- cupti: since date unknown for `pkg cupti, const KernelFieldClusterX`.
- cupti: since date unknown for `pkg cupti, const KernelFieldClusterY`.
- cupti: since date unknown for `pkg cupti, const KernelFieldClusterZ`.
- cupti: since date unknown for `pkg cupti, const KernelFieldCompleted`.
- cupti: since date unknown for `pkg cupti, const KernelFieldContextId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldDynamicSharedMemory`.
- cupti: since date unknown for `pkg cupti, const KernelFieldEnd`.
- cupti: since date unknown for `pkg cupti, const KernelFieldExecutionModel`.
- cupti: since date unknown for `pkg cupti, const KernelFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldGridId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldGridX`.
- cupti: since date unknown for `pkg cupti, const KernelFieldGridY`.
- cupti: since date unknown for `pkg cupti, const KernelFieldGridZ`.
- cupti: since date unknown for `pkg cupti, const KernelFieldIsDeviceLaunched`.
- cupti: since date unknown for `pkg cupti, const KernelFieldIsSharedMemoryCarveoutRequested`.
- cupti: since date unknown for `pkg cupti, const KernelFieldKind`.
- cupti: since date unknown for `pkg cupti, const KernelFieldLaunchPriority`.
- cupti: since date unknown for `pkg cupti, const KernelFieldLaunchType`.
- cupti: since date unknown for `pkg cupti, const KernelFieldLocalMemoryPerThread`.
- cupti: since date unknown for `pkg cupti, const KernelFieldLocalMemoryTotal`.
- cupti: since date unknown for `pkg cupti, const KernelFieldMaxActiveClusters`.
- cupti: since date unknown for `pkg cupti, const KernelFieldMaxPotentialClusterSize`.
- cupti: since date unknown for `pkg cupti, const KernelFieldName`.
- cupti: since date unknown for `pkg cupti, const KernelFieldPartitionedGlobalCacheExecuted`.
- cupti: since date unknown for `pkg cupti, const KernelFieldPartitionedGlobalCacheRequested`.
- cupti: since date unknown for `pkg cupti, const KernelFieldQueued`.
- cupti: since date unknown for `pkg cupti, const KernelFieldRegistersPerThread`.
- cupti: since date unknown for `pkg cupti, const KernelFieldSharedMemoryCarveoutRequested`.
- cupti: since date unknown for `pkg cupti, const KernelFieldSharedMemoryConfig`.
- cupti: since date unknown for `pkg cupti, const KernelFieldSharedMemoryExecuted`.
- cupti: since date unknown for `pkg cupti, const KernelFieldShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, const KernelFieldSourceGraphId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldSourceGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldStart`.
- cupti: since date unknown for `pkg cupti, const KernelFieldStaticSharedMemory`.
- cupti: since date unknown for `pkg cupti, const KernelFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const KernelFieldSubmitted`.
- cupti: since date unknown for `pkg cupti, const KernelReplay`.
- cupti: since date unknown for `pkg cupti, const LinkFlagForceInt`.
- cupti: since date unknown for `pkg cupti, const LinkFlagInvalid`.
- cupti: since date unknown for `pkg cupti, const LinkFlagPeerAccess`.
- cupti: since date unknown for `pkg cupti, const LinkFlagPeerAtomics`.
- cupti: since date unknown for `pkg cupti, const LinkFlagSysmemAccess`.
- cupti: since date unknown for `pkg cupti, const LinkFlagSysmemAtomics`.
- cupti: since date unknown for `pkg cupti, const LogicalEndpointTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const LogicalEndpointTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const LogicalEndpointTypeMulticast`.
- cupti: since date unknown for `pkg cupti, const LogicalEndpointTypeUnicast`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldCategory`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldColor`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldCuptiDomainId`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldFlags`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldId`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldKind`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldPayloadKind`.
- cupti: since date unknown for `pkg cupti, const MarkerDataFieldPayload`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldDomain`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldFlags`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldId`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldKind`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldName`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const MarkerFieldTimestamp`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldChannelId`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldChannelType`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldContextId`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldEnd`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldKind`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldNumberOfOperations`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldSourceBytes`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldStart`.
- cupti: since date unknown for `pkg cupti, const MemDecompressFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldBytes`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldChannelId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldChannelType`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldContextId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldCopyKind`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldDstContextId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldDstDeviceId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldDstKind`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldEnd`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldFlags`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldGraphId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldKind`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldSrcContextId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldSrcDeviceId`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldSrcKind`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldStart`.
- cupti: since date unknown for `pkg cupti, const Memcpy2FieldStreamId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldBytes`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldChannelId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldChannelType`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldContextId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldCopyCount`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldCopyKind`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldDstKind`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldEnd`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldFlags`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldIsDeviceLaunched`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldKind`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldSourceGraphId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldSourceGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldSrcKind`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldStart`.
- cupti: since date unknown for `pkg cupti, const MemcpyFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldAddress`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldBytes`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldContextId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldIsAsync`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldKind`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldMemoryKind`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldOperationType`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldPoolAddress`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldPoolProcessId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldPoolReleaseThreshold`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldPoolSize`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldPoolType`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldPoolUtilizedSize`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldSource`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const MemoryFieldTimestamp`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldAddress`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldIsManagedPool`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldKind`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldMinBytesToKeep`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldOperationType`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldPoolType`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldReleaseThreshold`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldSize`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldTimestamp`.
- cupti: since date unknown for `pkg cupti, const MemoryPoolFieldUtilizedSize`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldBytes`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldChannelId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldChannelType`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldContextId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldDeviceId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldEnd`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldFlags`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldGraphId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldIsDeviceLaunched`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldKind`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldMemoryKind`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldSourceGraphId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldSourceGraphNodeId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldStart`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const MemsetFieldValue`.
- cupti: since date unknown for `pkg cupti, const MetricAttrCategory`.
- cupti: since date unknown for `pkg cupti, const MetricAttrEvaluationMode`.
- cupti: since date unknown for `pkg cupti, const MetricAttrForceInt`.
- cupti: since date unknown for `pkg cupti, const MetricAttrLongDescription`.
- cupti: since date unknown for `pkg cupti, const MetricAttrName`.
- cupti: since date unknown for `pkg cupti, const MetricAttrShortDescription`.
- cupti: since date unknown for `pkg cupti, const MetricAttrValueKind`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryCache`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryForceInt`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryInstruction`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryMemory`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryMultiprocessor`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryNvlink`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryPcie`.
- cupti: since date unknown for `pkg cupti, const MetricCategoryTexture`.
- cupti: since date unknown for `pkg cupti, const MetricCollectionScopeContext`.
- cupti: since date unknown for `pkg cupti, const MetricCollectionScopeDevice`.
- cupti: since date unknown for `pkg cupti, const MetricCollectionScopeInvalid`.
- cupti: since date unknown for `pkg cupti, const MetricEvaluationModeAggregate`.
- cupti: since date unknown for `pkg cupti, const MetricEvaluationModeForceInt`.
- cupti: since date unknown for `pkg cupti, const MetricEvaluationModePerInstance`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyClockRate`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyDeviceClassGeforce`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyDeviceClassQuadro`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyDeviceClassTegra`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyDeviceClassTesla`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyEccEnabled`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyFlopDpPerCycle`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyFlopHpPerCycle`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyFlopSpPerCycle`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyFrameBufferCount`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyGlobalMemoryBandwidth`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyGpuCpuNvlinkBandwidth`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyKernelGpuTime`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyL2Units`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyMultiprocessorCount`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyPcieGen`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyPcieLinkRate`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyPcieLinkWidth`.
- cupti: since date unknown for `pkg cupti, const MetricPropertyWarpsPerMultiprocessor`.
- cupti: since date unknown for `pkg cupti, const MetricTypeCount`.
- cupti: since date unknown for `pkg cupti, const MetricTypeCounter`.
- cupti: since date unknown for `pkg cupti, const MetricTypeRatio`.
- cupti: since date unknown for `pkg cupti, const MetricTypeThroughput`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindDouble`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindForceInt`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindInt64`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindNvtxExtendedPayload`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindPercent`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindThroughput`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindUint64`.
- cupti: since date unknown for `pkg cupti, const MetricValueKindUtilizationLevel`.
- cupti: since date unknown for `pkg cupti, const MetricValueUtilizationForceInt`.
- cupti: since date unknown for `pkg cupti, const MetricValueUtilizationHigh`.
- cupti: since date unknown for `pkg cupti, const MetricValueUtilizationIdle`.
- cupti: since date unknown for `pkg cupti, const MetricValueUtilizationLow`.
- cupti: since date unknown for `pkg cupti, const MetricValueUtilizationMax`.
- cupti: since date unknown for `pkg cupti, const MetricValueUtilizationMid`.
- cupti: since date unknown for `pkg cupti, const NameFieldKind`.
- cupti: since date unknown for `pkg cupti, const NameFieldName`.
- cupti: since date unknown for `pkg cupti, const NameFieldObjectId`.
- cupti: since date unknown for `pkg cupti, const NameFieldObjectKind`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldBandwidth`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldFlag`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldIdDEV0`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldIdDEV1`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldKind`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldNvlinkVersion`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldNvswitchConnected`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldPhysicalNvlinkCount`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldPortDEV0`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldPortDEV1`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldTypeDEV0`.
- cupti: since date unknown for `pkg cupti, const NvlinkFieldTypeDEV1`.
- cupti: since date unknown for `pkg cupti, const NvtxExtPayloadTypeEnum`.
- cupti: since date unknown for `pkg cupti, const NvtxExtPayloadTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const NvtxExtPayloadTypeSchema`.
- cupti: since date unknown for `pkg cupti, const NvtxExtPayloadTypeUnknown`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindAtomic`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindData`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindDeclare`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindEnterData`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindExitData`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindForceInt`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindHostData`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindInit`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindKernels`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindLoop`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindParallel`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindRoutine`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindRuntimeApi`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindSet`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindShutdown`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindUnknown`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindUpdate`.
- cupti: since date unknown for `pkg cupti, const OpenaccConstructKindWait`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldAsyncMap`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldAsync`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldBytes`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldCuContextId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldCuDeviceId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldCuProcessId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldCuStreamId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldCuThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldDeviceNumber`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldDevicePtr`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldDeviceType`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldEndLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldEnd`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldEventKind`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldExternalId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldFuncEndLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldFuncLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldFuncName`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldHostPtr`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldImplicit`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldKind`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldParentConstruct`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldSrcFile`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldStart`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldVarName`.
- cupti: since date unknown for `pkg cupti, const OpenaccDataFieldVersion`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindAlloc`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindComputeConstruct`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindCreate`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindDelete`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindDeviceInit`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindDeviceShutdown`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindEnqueueDownload`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindEnqueueLaunch`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindEnqueueUpload`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindEnterData`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindExitData`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindForceInt`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindFree`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindImplicitWait`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindInvalid`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindRuntimeShutdown`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindUpdate`.
- cupti: since date unknown for `pkg cupti, const OpenaccEventKindWait`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldAsyncMap`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldAsync`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldCuContextId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldCuDeviceId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldCuProcessId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldCuStreamId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldCuThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldDeviceNumber`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldDeviceType`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldEndLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldEnd`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldEventKind`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldExternalId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldFuncEndLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldFuncLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldFuncName`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldImplicit`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldKernelName`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldKind`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldNumGangs`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldNumWorkers`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldParentConstruct`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldSrcFile`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldStart`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldVectorLength`.
- cupti: since date unknown for `pkg cupti, const OpenaccLaunchFieldVersion`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldAsyncMap`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldAsync`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldCuContextId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldCuDeviceId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldCuProcessId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldCuStreamId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldCuThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldDeviceNumber`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldDeviceType`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldEndLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldEnd`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldEventKind`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldExternalId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldFuncEndLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldFuncLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldFuncName`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldImplicit`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldKind`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldLineNo`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldParentConstruct`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldSrcFile`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldStart`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenaccOtherFieldVersion`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindForceInt`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindIdle`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindInvalid`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindParallel`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindTask`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindThread`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindWaitBarrier`.
- cupti: since date unknown for `pkg cupti, const OpenmpEventKindWaitTaskwait`.
- cupti: since date unknown for `pkg cupti, const OpenmpFieldCuProcessId`.
- cupti: since date unknown for `pkg cupti, const OpenmpFieldCuThreadId`.
- cupti: since date unknown for `pkg cupti, const OpenmpFieldEnd`.
- cupti: since date unknown for `pkg cupti, const OpenmpFieldEventKind`.
- cupti: since date unknown for `pkg cupti, const OpenmpFieldKind`.
- cupti: since date unknown for `pkg cupti, const OpenmpFieldStart`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldEnd`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldKind`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldOverheadData`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldOverheadKind`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldStart`.
- cupti: since date unknown for `pkg cupti, const OverheadFieldThreadId`.
- cupti: since date unknown for `pkg cupti, const PcSamplingCollectionModeContinuous`.
- cupti: since date unknown for `pkg cupti, const PcSamplingCollectionModeInvalid`.
- cupti: since date unknown for `pkg cupti, const PcSamplingCollectionModeKernelSerialized`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeCollectionMode`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeEnableStartStopControl`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeHardwareBufferSize`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeInvalid`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeOutputDataFormat`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeSamplingDataBuffer`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeSamplingPeriod`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeScratchBufferSize`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeStallReason`.
- cupti: since date unknown for `pkg cupti, const PcSamplingConfigurationAttrTypeWorkerThreadPeriodicSleepSpan`.
- cupti: since date unknown for `pkg cupti, const PcSamplingOutputDataFormatInvalid`.
- cupti: since date unknown for `pkg cupti, const PcSamplingOutputDataFormatParsed`.
- cupti: since date unknown for `pkg cupti, const PcieDeviceTypeBridge`.
- cupti: since date unknown for `pkg cupti, const PcieDeviceTypeForceInt`.
- cupti: since date unknown for `pkg cupti, const PcieDeviceTypeGpu`.
- cupti: since date unknown for `pkg cupti, const PcieFieldAttr`.
- cupti: since date unknown for `pkg cupti, const PcieFieldDomain`.
- cupti: since date unknown for `pkg cupti, const PcieFieldId`.
- cupti: since date unknown for `pkg cupti, const PcieFieldKind`.
- cupti: since date unknown for `pkg cupti, const PcieFieldLinkRate`.
- cupti: since date unknown for `pkg cupti, const PcieFieldLinkWidth`.
- cupti: since date unknown for `pkg cupti, const PcieFieldPcieGeneration`.
- cupti: since date unknown for `pkg cupti, const PcieFieldType`.
- cupti: since date unknown for `pkg cupti, const PcieFieldUpstreamBus`.
- cupti: since date unknown for `pkg cupti, const PcieGenForceInt`.
- cupti: since date unknown for `pkg cupti, const PcieGenGEN1`.
- cupti: since date unknown for `pkg cupti, const PcieGenGEN2`.
- cupti: since date unknown for `pkg cupti, const PcieGenGEN3`.
- cupti: since date unknown for `pkg cupti, const PcieGenGEN4`.
- cupti: since date unknown for `pkg cupti, const PcieGenGEN5`.
- cupti: since date unknown for `pkg cupti, const PcieGenGEN6`.
- cupti: since date unknown for `pkg cupti, const PmSamplingDecodeStopReasonCount`.
- cupti: since date unknown for `pkg cupti, const PmSamplingDecodeStopReasonCounterDataFull`.
- cupti: since date unknown for `pkg cupti, const PmSamplingDecodeStopReasonEndOfRecords`.
- cupti: since date unknown for `pkg cupti, const PmSamplingDecodeStopReasonOther`.
- cupti: since date unknown for `pkg cupti, const PmSamplingHardwareBufferAppendModeKeepLatest`.
- cupti: since date unknown for `pkg cupti, const PmSamplingHardwareBufferAppendModeKeepOldest`.
- cupti: since date unknown for `pkg cupti, const PmSamplingTriggerModeCount`.
- cupti: since date unknown for `pkg cupti, const PmSamplingTriggerModeGpuSysclkInterval`.
- cupti: since date unknown for `pkg cupti, const PmSamplingTriggerModeGpuTimeInterval`.
- cupti: since date unknown for `pkg cupti, const ProfilerConfigurationDisabled`.
- cupti: since date unknown for `pkg cupti, const ProfilerConfigurationLimitedSupport`.
- cupti: since date unknown for `pkg cupti, const ProfilerConfigurationSupported`.
- cupti: since date unknown for `pkg cupti, const ProfilerConfigurationUnknown`.
- cupti: since date unknown for `pkg cupti, const ProfilerConfigurationUnsupported`.
- cupti: since date unknown for `pkg cupti, const ProfilerPcSampling`.
- cupti: since date unknown for `pkg cupti, const ProfilerPmSampling`.
- cupti: since date unknown for `pkg cupti, const ProfilerRangeProfiling`.
- cupti: since date unknown for `pkg cupti, const ProfilerSassMetrics`.
- cupti: since date unknown for `pkg cupti, const ProfilerTypePmSampling`.
- cupti: since date unknown for `pkg cupti, const ProfilerTypeProfilerInvalid`.
- cupti: since date unknown for `pkg cupti, const ProfilerTypeRangeProfiler`.
- cupti: since date unknown for `pkg cupti, const ProfilerUnknown`.
- cupti: since date unknown for `pkg cupti, const RangeCount`.
- cupti: since date unknown for `pkg cupti, const RangeInvalid`.
- cupti: since date unknown for `pkg cupti, const ReplayCount`.
- cupti: since date unknown for `pkg cupti, const ReplayInvalid`.
- cupti: since date unknown for `pkg cupti, const SassMetricsOutputGranularityGpu`.
- cupti: since date unknown for `pkg cupti, const SassMetricsOutputGranularityInvalid`.
- cupti: since date unknown for `pkg cupti, const SassMetricsOutputGranularitySm`.
- cupti: since date unknown for `pkg cupti, const SassMetricsOutputGranularitySmsp`.
- cupti: since date unknown for `pkg cupti, const StreamFieldContextId`.
- cupti: since date unknown for `pkg cupti, const StreamFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const StreamFieldFlag`.
- cupti: since date unknown for `pkg cupti, const StreamFieldKind`.
- cupti: since date unknown for `pkg cupti, const StreamFieldPriority`.
- cupti: since date unknown for `pkg cupti, const StreamFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const Success`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldContextId`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldCorrelationId`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldCudaEventId`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldCudaEventSyncId`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldEnd`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldKind`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldReturnValue`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldStart`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const SynchronizationFieldType`.
- cupti: since date unknown for `pkg cupti, const UserRange`.
- cupti: since date unknown for `pkg cupti, const UserReplay`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldAddress`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldCounterKind`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldDstId`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldEnd`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldFlags`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldKind`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldProcessId`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldProcessors`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldSrcId`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldStart`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldStreamId`.
- cupti: since date unknown for `pkg cupti, const UvmCounterFieldValue`.
- cupti: since date unknown for `pkg cupti, func ActivityConfigurePCSampling(driver.Context, *ActivityPCSamplingConfig) error`.
- cupti: since date unknown for `pkg cupti, func ActivityConfigureUnifiedMemoryCounter(*ActivityUnifiedMemoryCounterConfig, uint32) error`.
- cupti: since date unknown for `pkg cupti, func ActivityDisable(ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityDisableContext(driver.Context, ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityDisableV1(ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnable(ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableAllSyncRecords(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableAllocationSource(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableAndDump(ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableAndDumpV1(ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableContext(driver.Context, ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableCudaEventDeviceTimestamps(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableDeviceGraph(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableDriverApi(uint32, uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableDriverApiV1(uint32, uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableHWTrace(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableLatencyTimestamps(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableLaunchAttributes(uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableRuntimeApi(uint32, uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableRuntimeApiV1(uint32, uint8) error`.
- cupti: since date unknown for `pkg cupti, func ActivityEnableV1(ActivityKind) error`.
- cupti: since date unknown for `pkg cupti, func ActivityFlush(driver.Context, uint32, uint32) error`.
- cupti: since date unknown for `pkg cupti, func ActivityFlushAll(uint32) error`.
- cupti: since date unknown for `pkg cupti, func ActivityFlushPeriod(uint32) error`.
- cupti: since date unknown for `pkg cupti, func ActivityGetAttribute(ActivityAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func ActivityGetAttributeV1(ActivityAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func ActivityGetNextRecord(*uint8, uint, **Activity) error`.
- cupti: since date unknown for `pkg cupti, func ActivityGetNextRecordV1(*uint8, uint, **Activity) error`.
- cupti: since date unknown for `pkg cupti, func ActivityGetNumDroppedRecords(driver.Context, uint32) (uint, error)`.
- cupti: since date unknown for `pkg cupti, func ActivityGetNumDroppedRecordsV1(driver.Context, uint32) (uint, error)`.
- cupti: since date unknown for `pkg cupti, func ActivityGetStructSize(ActivityKind, uint32) (uint, error)`.
- cupti: since date unknown for `pkg cupti, func ActivityPopExternalCorrelationId(ExternalCorrelationKind) (uint64, error)`.
- cupti: since date unknown for `pkg cupti, func ActivityPopExternalCorrelationIdV1(ExternalCorrelationKind) (uint64, error)`.
- cupti: since date unknown for `pkg cupti, func ActivityPushExternalCorrelationId(ExternalCorrelationKind, uint64) error`.
- cupti: since date unknown for `pkg cupti, func ActivityPushExternalCorrelationIdV1(ExternalCorrelationKind, uint64) error`.
- cupti: since date unknown for `pkg cupti, func ActivityRegisterCallbacks(uintptr, uintptr) error`.
- cupti: since date unknown for `pkg cupti, func ActivityRegisterCallbacksV1(uintptr, uintptr) error`.
- cupti: since date unknown for `pkg cupti, func ActivityRegisterTimestampCallback(uintptr) error`.
- cupti: since date unknown for `pkg cupti, func ActivitySetAttribute(ActivityAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func ActivitySetAttributeV1(ActivityAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func CheckpointFree(*Checkpoint) error`.
- cupti: since date unknown for `pkg cupti, func CheckpointRestore(*Checkpoint) error`.
- cupti: since date unknown for `pkg cupti, func CheckpointSave(*Checkpoint) error`.
- cupti: since date unknown for `pkg cupti, func ClockControlGetStatus(driver.Context, *ClockControlStatus) error`.
- cupti: since date unknown for `pkg cupti, func ClockControlLock(driver.Context, ClockControlMode) error`.
- cupti: since date unknown for `pkg cupti, func ClockControlUnlock() error`.
- cupti: since date unknown for `pkg cupti, func ComputeCapabilitySupported(int32, int32) (int32, error)`.
- cupti: since date unknown for `pkg cupti, func DeviceEnumEventDomains(Device, *uint, *uint32) error`.
- cupti: since date unknown for `pkg cupti, func DeviceEnumMetrics(Device, *uint, *uint32) error`.
- cupti: since date unknown for `pkg cupti, func DeviceGetAttribute(Device, DeviceAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func DeviceGetChipName(*DeviceGetChipNameParams) error`.
- cupti: since date unknown for `pkg cupti, func DeviceGetEventDomainAttribute(Device, uint32, EventDomainAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func DeviceGetNumEventDomains(Device) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func DeviceGetNumMetrics(Device) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func DeviceSupported(Device) (int32, error)`.
- cupti: since date unknown for `pkg cupti, func DeviceVirtualizationMode(Device, *VirtualizationMode) error`.
- cupti: since date unknown for `pkg cupti, func DisableKernelReplayMode(driver.Context) error`.
- cupti: since date unknown for `pkg cupti, func EnableKernelReplayMode(driver.Context) error`.
- cupti: since date unknown for `pkg cupti, func EnumEventDomains(*uint, *uint32) error`.
- cupti: since date unknown for `pkg cupti, func EnumMetrics(*uint, *uint32) error`.
- cupti: since date unknown for `pkg cupti, func EventDomainEnumEvents(uint32, *uint, *uint32) error`.
- cupti: since date unknown for `pkg cupti, func EventDomainGetAttribute(uint32, EventDomainAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func EventDomainGetNumEvents(uint32) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func EventGetAttribute(uint32, EventAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func EventGetIdFromName(Device, string) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func EventGroupSetDisable(*EventGroupSet) error`.
- cupti: since date unknown for `pkg cupti, func EventGroupSetEnable(*EventGroupSet) error`.
- cupti: since date unknown for `pkg cupti, func EventGroupSetsCreate(driver.Context, uint, *uint32) (*EventGroupSets, error)`.
- cupti: since date unknown for `pkg cupti, func EventGroupSetsDestroy(*EventGroupSets) error`.
- cupti: since date unknown for `pkg cupti, func Finalize() error`.
- cupti: since date unknown for `pkg cupti, func GetAutoBoostState(driver.Context, *ActivityAutoBoostState) error`.
- cupti: since date unknown for `pkg cupti, func GetCallbackName(CallbackDomain, uint32) (string, error)`.
- cupti: since date unknown for `pkg cupti, func GetContextId(driver.Context) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetCubinCrc(*GetCubinCrcParams) error`.
- cupti: since date unknown for `pkg cupti, func GetCudaEventId(driver.Event) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetDeviceId(driver.Context) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetGraphExecId(GraphExec) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetGraphId(Graph) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetGraphNodeId(GraphNode) (uint64, error)`.
- cupti: since date unknown for `pkg cupti, func GetLastError() error`.
- cupti: since date unknown for `pkg cupti, func GetNumEventDomains() (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetNumMetrics() (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetSassToSourceCorrelation(*GetSassToSourceCorrelationParams) error`.
- cupti: since date unknown for `pkg cupti, func GetStreamId(driver.Context, driver.Stream) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetStreamIdEx(driver.Context, driver.Stream, uint8) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func GetThreadIdType(*ActivityThreadIdType) error`.
- cupti: since date unknown for `pkg cupti, func GetTimestamp() (uint64, error)`.
- cupti: since date unknown for `pkg cupti, func GetTimestampV1() (uint64, error)`.
- cupti: since date unknown for `pkg cupti, func GetVersion() (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func IsTracingSessionRunning() (uint8, error)`.
- cupti: since date unknown for `pkg cupti, func KernelReplaySubscribeUpdate(uintptr, uintptr) error`.
- cupti: since date unknown for `pkg cupti, func MetricCreateEventGroupSets(driver.Context, uint, *uint32) (*EventGroupSets, error)`.
- cupti: since date unknown for `pkg cupti, func MetricEnumEvents(uint32, *uint, *uint32) error`.
- cupti: since date unknown for `pkg cupti, func MetricEnumProperties(uint32, *uint, *MetricPropertyID) error`.
- cupti: since date unknown for `pkg cupti, func MetricGetAttribute(uint32, MetricAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, func MetricGetIdFromName(Device, string) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func MetricGetNumEvents(uint32) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func MetricGetNumProperties(uint32) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, func MetricGetRequiredEventGroupSets(driver.Context, uint32) (*EventGroupSets, error)`.
- cupti: since date unknown for `pkg cupti, func MetricGetValue(Device, uint32, []uint32, []uint64, uint64) ([1]uint64, error)`.
- cupti: since date unknown for `pkg cupti, func MetricGetValue2(uint32, []uint32, []uint64, []MetricPropertyID, []uint64) ([1]uint64, error)`.
- cupti: since date unknown for `pkg cupti, func NewEventGroup(driver.Context, uint32) (EventGroup, error)`.
- cupti: since date unknown for `pkg cupti, func PCSamplingDisable(*PCSamplingDisableParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingEnable(*PCSamplingEnableParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingGetConfigurationAttribute(*PCSamplingConfigurationInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingGetData(*PCSamplingGetDataParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingGetNumStallReasons(*PCSamplingGetNumStallReasonsParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingGetStallReasons(*PCSamplingGetStallReasonsParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingSetConfigurationAttribute(*PCSamplingConfigurationInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingStart(*PCSamplingStartParams) error`.
- cupti: since date unknown for `pkg cupti, func PCSamplingStop(*PCSamplingStopParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingCounterDataGetSampleInfo(*PmSamplingCounterDataGetSampleInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingCounterDataImageInitialize(*PmSamplingCounterDataImageInitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingDecodeData(*PmSamplingDecodeDataParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingDisable(*PmSamplingDisableParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingEnable(*PmSamplingEnableParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingGetCounterAvailability(*PmSamplingGetCounterAvailabilityParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingGetCounterDataInfo(*PmSamplingGetCounterDataInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingGetCounterDataSize(*PmSamplingGetCounterDataSizeParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingSetConfig(*PmSamplingSetConfigParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingStart(*PmSamplingStartParams) error`.
- cupti: since date unknown for `pkg cupti, func PmSamplingStop(*PmSamplingStopParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerBeginPass(*ProfilerBeginPassParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerBeginSession(*ProfilerBeginSessionParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerCounterDataImageCalculateScratchBufferSize(*ProfilerCounterDataImageCalculateScratchBufferSizeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerCounterDataImageCalculateSize(*ProfilerCounterDataImageCalculateSizeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerCounterDataImageInitialize(*ProfilerCounterDataImageInitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerCounterDataImageInitializeScratchBuffer(*ProfilerCounterDataImageInitializeScratchBufferParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerDeInitialize(*ProfilerDeInitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerDeviceSupported(*ProfilerDeviceSupportedParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerDisableProfiling(*ProfilerDisableProfilingParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerEnableProfiling(*ProfilerEnableProfilingParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerEndPass(*ProfilerEndPassParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerEndSession(*ProfilerEndSessionParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerFlushCounterData(*ProfilerFlushCounterDataParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerGetCounterAvailability(*ProfilerGetCounterAvailabilityParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostConfigAddMetrics(*ProfilerHostConfigAddMetricsParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostDeinitialize(*ProfilerHostDeinitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostEvaluateToGpuValues(*ProfilerHostEvaluateToGpuValuesParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetBaseMetrics(*ProfilerHostGetBaseMetricsParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetConfigImage(*ProfilerHostGetConfigImageParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetConfigImageSize(*ProfilerHostGetConfigImageSizeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetMaxNumHardwareMetricsPerPass(*ProfilerHostGetMaxNumHardwareMetricsPerPassParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetMetricProperties(*ProfilerHostGetMetricPropertiesParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetMetricsInSinglePassSet(*ProfilerHostGetMetricsInSinglePassSetParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetNumOfPasses(*ProfilerHostGetNumOfPassesParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetRangeName(*ProfilerHostGetRangeNameParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetSinglePassSets(*ProfilerHostGetSinglePassSetsParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetSubMetrics(*ProfilerHostGetSubMetricsParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostGetSupportedChips(*ProfilerHostGetSupportedChipsParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostInitialize(*ProfilerHostInitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerHostSetDevicePartitionInfo(*ProfilerHostSetDevicePartitionInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerInitialize(*ProfilerInitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerIsPassCollected(*ProfilerIsPassCollectedParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerPopRange(*ProfilerPopRangeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerPushRange(*ProfilerPushRangeParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerSetConfig(*ProfilerSetConfigParams) error`.
- cupti: since date unknown for `pkg cupti, func ProfilerUnsetConfig(*ProfilerUnsetConfigParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerCounterDataGetRangeInfo(*RangeProfilerCounterDataGetRangeInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerCounterDataImageInitialize(*RangeProfilerCounterDataImageInitializeParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerDecodeData(*RangeProfilerDecodeDataParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerDisable(*RangeProfilerDisableParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerEnable(*RangeProfilerEnableParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerGetCounterDataInfo(*RangeProfilerGetCounterDataInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerGetCounterDataSize(*RangeProfilerGetCounterDataSizeParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerGetDevicePartitionInfo(*RangeProfilerGetDevicePartitionInfoParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerPopRange(*RangeProfilerPopRangeParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerPushRange(*RangeProfilerPushRangeParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerSetConfig(*RangeProfilerSetConfigParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerStart(*RangeProfilerStartParams) error`.
- cupti: since date unknown for `pkg cupti, func RangeProfilerStop(*RangeProfilerStopParams) error`.
- cupti: since date unknown for `pkg cupti, func RegisterComputeCrcCallback(uintptr) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsDisable(*SassMetricsDisableParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsEnable(*SassMetricsEnableParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsFlushData(*SassMetricsFlushDataParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsGetDataProperties(*SassMetricsGetDataPropertiesParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsGetMetrics(*SassMetricsGetMetricsParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsGetNumOfMetrics(*SassMetricsGetNumOfMetricsParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsGetProperties(*SassMetricsGetPropertiesParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsSetConfig(*SassMetricsSetConfigParams) error`.
- cupti: since date unknown for `pkg cupti, func SassMetricsUnsetConfig(*SassMetricsUnsetConfigParams) error`.
- cupti: since date unknown for `pkg cupti, func SetEventCollectionMode(driver.Context, EventCollectionMode) error`.
- cupti: since date unknown for `pkg cupti, func SetThreadIdType(ActivityThreadIdType) error`.
- cupti: since date unknown for `pkg cupti, func Subscribe(uintptr, uintptr) (Subscriber, error)`.
- cupti: since date unknown for `pkg cupti, func SubscribeV1(uintptr, uintptr) (Subscriber, error)`.
- cupti: since date unknown for `pkg cupti, func SubscribeV2(uintptr, uintptr, *SubscriberParams) (Subscriber, error)`.
- cupti: since date unknown for `pkg cupti, func SupportedDomains() (uint, uintptr, error)`.
- cupti: since date unknown for `pkg cupti, method (*EventGroup) Close() error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) AddEvent(uint32) error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) Attribute(EventGroupAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) Disable() error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) Enable() error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) ReadAllEvents(ReadEventFlags, []uint64, []uint32) (int, error)`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) ReadEvent(ReadEventFlags, uint32, *uint, *uint64) error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) RemoveAllEvents() error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) RemoveEvent(uint32) error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) ResetAllEvents() error`.
- cupti: since date unknown for `pkg cupti, method (EventGroup) SetAttribute(EventGroupAttribute, uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityDisableV2(ActivityKind, *ActivityConfig) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityEnableAndDumpV2(ActivityKind, *ActivityConfig) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityEnableDriverApiV2(uint32, uint8) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityEnableRuntimeApiV2(uint32, uint8) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityEnableV2(ActivityKind, *ActivityConfig) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityGetAttributeV2(ActivityAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityGetEnabledKinds(*ActivityKind, *uint32) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityGetNextRecordV2(*uint8, uint, **Activity) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityGetNumDroppedRecordsV2(driver.Context, uint32) (uint, error)`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityPopExternalCorrelationIdV2(ExternalCorrelationKind) (uint64, error)`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityPushExternalCorrelationIdV2(ExternalCorrelationKind, uint64) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivityRegisterCallbacksV2(uintptr, uintptr) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) ActivitySetAttributeV2(ActivityAttribute, *uint, unsafe.Pointer) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) CallbackState(CallbackDomain, uint32) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) EnableAllDomains(uint32) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) EnableCallback(uint32, CallbackDomain, uint32) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) EnableDomain(uint32, CallbackDomain) error`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) EnabledCallbacks(CallbackDomain, *uint32, *uint32) (uint32, error)`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) TimestampV2() (uint64, error)`.
- cupti: since date unknown for `pkg cupti, method (Subscriber) Unsubscribe() error`.
- cupti: since date unknown for `pkg cupti, type Activity struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type Activity struct`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, Cbid uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, ReturnValue uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAPI struct`.
- cupti: since date unknown for `pkg cupti, type ActivityApiCbidOptions struct, Enable uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityApiCbidOptions struct, NumCbids uint`.
- cupti: since date unknown for `pkg cupti, type ActivityApiCbidOptions struct, PCbids uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityApiCbidOptions struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityApiCbidOptions struct`.
- cupti: since date unknown for `pkg cupti, type ActivityApiFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityApiOptions struct, PCbidOptions uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityApiOptions struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityApiOptions struct`.
- cupti: since date unknown for `pkg cupti, type ActivityAttribute int32`.
- cupti: since date unknown for `pkg cupti, type ActivityAutoBoostState struct, Enabled uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAutoBoostState struct, Pid uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityAutoBoostState struct`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, Diverged uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch struct`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, Diverged uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityBranch2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, ParentGridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCdpKernel struct`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeApiKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitch struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitch struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitch struct, OperationType ComputeEngineCtxSwitchOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitch struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitch struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitch struct`.
- cupti: since date unknown for `pkg cupti, type ActivityComputeEngineCtxSwitchFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, ChannelId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, EventType ConfidentialComputeRotationEventType`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotation struct`.
- cupti: since date unknown for `pkg cupti, type ActivityConfidentialComputeRotationFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityConfig struct, FieldSelection ActivityFieldSelection`.
- cupti: since date unknown for `pkg cupti, type ActivityConfig struct, PKindOptions uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityConfig struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityConfig struct`.
- cupti: since date unknown for `pkg cupti, type ActivityContext struct, ComputeApiKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityContext struct, NullStreamId uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext struct`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, ComputeApiKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, IsGreenContext uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, NullStreamId uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, NumMultiprocessors uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct, ParentContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, CigMode ContextCigMode`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, ComputeApiKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, IsGreenContext uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, NullStreamId uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, NumMultiprocessors uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, Padding2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct, ParentContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, CigMode ContextCigMode`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, ComputeApiKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, IsGreenContext uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, NullStreamId uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, NumMultiprocessors uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, Padding2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, ParentContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct, ProcessId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityContext4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityContextFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct, EventId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent struct`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, CudaEventSyncId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, DeviceTimestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, EventId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, Pad2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, CudaEventSyncId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, DeviceTimestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, EventId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, Pad2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, SourceGraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, SourceGraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEvent3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityCudaEventFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, ComputeCapabilityMajor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, ComputeCapabilityMinor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, ConstantMemorySize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, CoreClockRate uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, GlobalMemoryBandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, GlobalMemorySize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, L2CacheSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, MaxBlocksPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, MaxIPC uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, MaxRegistersPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, MaxSharedMemoryPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, MaxThreadsPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, MaxWarpsPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, NumMemcpyEngines uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, NumMultiprocessors uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, NumThreadsPerWarp uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, ComputeCapabilityMajor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, ComputeCapabilityMinor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, ConstantMemorySize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, CoreClockRate uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, EccEnabled uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, GlobalMemoryBandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, GlobalMemorySize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, L2CacheSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxBlocksPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxIPC uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxRegistersPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxRegistersPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxSharedMemoryPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxSharedMemoryPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxThreadsPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, MaxWarpsPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, NumMemcpyEngines uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, NumMultiprocessors uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, NumThreadsPerWarp uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct, Uuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, ComputeCapabilityMajor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, ComputeCapabilityMinor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, ConstantMemorySize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, CoreClockRate uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, EccEnabled uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, GlobalMemoryBandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, GlobalMemorySize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, IsCudaVisible uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, L2CacheSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxBlocksPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxIPC uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxRegistersPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxRegistersPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxSharedMemoryPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxSharedMemoryPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxThreadsPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, MaxWarpsPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, NumMemcpyEngines uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, NumMultiprocessors uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, NumThreadsPerWarp uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, Reserved [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct, Uuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, ComputeCapabilityMajor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, ComputeCapabilityMinor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, ComputeInstanceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, ConstantMemorySize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, CoreClockRate uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, EccEnabled uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, GlobalMemoryBandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, GlobalMemorySize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, GpuInstanceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, IsCudaVisible uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, IsMigEnabled uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, L2CacheSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxBlocksPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxIPC uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxRegistersPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxRegistersPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxSharedMemoryPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxSharedMemoryPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxThreadsPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MaxWarpsPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, MigUuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, NumMemcpyEngines uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, NumMultiprocessors uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, NumThreadsPerWarp uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, Reserved [6]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct, Uuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, ComputeCapabilityMajor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, ComputeCapabilityMinor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, ComputeInstanceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, ConstantMemorySize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, CoreClockRate uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, EccEnabled uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, GlobalMemoryBandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, GlobalMemorySize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, GpuInstanceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, IsCudaVisible uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, IsMigEnabled uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, IsNumaNode uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, L2CacheSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxBlocksPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxIPC uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxRegistersPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxRegistersPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxSharedMemoryPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxSharedMemoryPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxThreadsPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MaxWarpsPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, MigUuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, NumMemcpyEngines uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, NumMultiprocessors uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, NumThreadsPerWarp uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, NumaId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, Reserved [6]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct, Uuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice5 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, ComputeCapabilityMajor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, ComputeCapabilityMinor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, ComputeInstanceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, ConstantMemorySize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, CoreClockRate uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, EccEnabled uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, GlobalMemoryBandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, GlobalMemorySize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, GpuInstanceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, IsCudaVisible uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, IsMigEnabled uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, IsNumaNode uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, L2CacheSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxBlocksPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxIPC uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxRegistersPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxRegistersPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxSharedMemoryPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxSharedMemoryPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxThreadsPerBlock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MaxWarpsPerMultiprocessor uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, MigUuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, NumMemcpyEngines uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, NumMultiprocessors uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, NumThreadsPerWarp uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, NumTpcs uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, NumaId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Reserved [6]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Reserved0 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct, Uuid [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityDevice6 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, DeviceLaunchMode uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, LauncherGraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, Reserved uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct, StreamId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTrace struct`.
- cupti: since date unknown for `pkg cupti, type ActivityDeviceGraphTraceFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironment struct, Data [5]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironment struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironment struct, EnvironmentKind ActivityEnvironmentKind`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironment struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironment struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironment struct`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentCoolingData struct, FanSpeed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentCoolingData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentPowerData struct, Power uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentPowerData struct, PowerLimit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentPowerData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentSpeedData struct, ClocksThrottleReasons EnvironmentClocksThrottleReason`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentSpeedData struct, MemoryClock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentSpeedData struct, PcieLinkGen uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentSpeedData struct, PcieLinkWidth uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentSpeedData struct, SmClock uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentSpeedData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentTemperatureData struct, GpuTemperature uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEnvironmentTemperatureData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityEvent struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEvent struct, Domain uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEvent struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEvent struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityEvent struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityEvent struct`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, Domain uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, Instance uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityEventInstance struct`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelation struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelation struct, ExternalId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelation struct, ExternalKind ExternalCorrelationKind`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelation struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelation struct, Reserved uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelation struct`.
- cupti: since date unknown for `pkg cupti, type ActivityExternalCorrelationFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldLayoutEntry struct, Alignment uint`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldLayoutEntry struct, FieldId int32`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldLayoutEntry struct, Offset uint`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldLayoutEntry struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldLayoutEntry struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldLayoutEntry struct`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldSelection struct, NumFields uint`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldSelection struct, PFieldIds uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldSelection struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityFieldSelection struct`.
- cupti: since date unknown for `pkg cupti, type ActivityFlag int32`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, FunctionIndex uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, ModuleId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityFunction struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, L2Transactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, L2Transactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, TheoreticalL2Transactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, L2Transactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, PcOffset uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, TheoreticalL2Transactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGlobalAccess3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNode struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphHostNodeFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, Reserved uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, EndContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, EndDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, Reserved uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTrace2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGraphTraceFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, LogicalTpcMask [32]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, LogicalTpcMaskSize uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, NumMultiprocessors uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, NumTpcs uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct, ParentContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, LogicalTpcMask [32]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, LogicalTpcMaskSize uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, NumMultiprocessors uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, NumTpcs uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, ParentContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, WorkqueueConcurrencyLimit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, WorkqueueResourceId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct, WorkqueueSharingScope uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, LogicalTpcMask [32]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, LogicalTpcMaskSize uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, NumMultiprocessors uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, NumTpcs uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, Padding2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, ParentContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, WorkqueueChannelCount uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, WorkqueueChannelIds [32]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, WorkqueueConcurrencyLimit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, WorkqueueResourceId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct, WorkqueueSharingScope uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContext3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityGreenContextFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunch struct`.
- cupti: since date unknown for `pkg cupti, type ActivityHostLaunchFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct, Reserved uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEvent struct`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, Instance uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, Pad [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousEventInstance struct`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, Pad [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct, Value [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetric struct`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Instance uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Pad [2]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct, Value [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstantaneousMetricInstance struct`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionClass int32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionCorrelation struct`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, NotPredOffThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityInstructionExecution struct`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, CachePath uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, CacheSize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, JitEntryType ActivityJitEntryType`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, JitOperationCorrelationId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, JitOperationType ActivityJitOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit struct`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, CachePath uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, CacheSize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, JitEntryType ActivityJitEntryType`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, JitOperationCorrelationId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, JitOperationType ActivityJitOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityJit2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityJitEntryType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityJitFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityJitOperationType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, CacheConfigExecuted uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, CacheConfigRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, ClusterSchedulingPolicy uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, LocalMemoryTotalV2 uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, MaxActiveClusters uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, MaxPotentialClusterSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Padding3 [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel10 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, ClusterSchedulingPolicy uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, LocalMemoryTotalV2 uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, MaxActiveClusters uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, MaxPotentialClusterSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Padding3 [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Padding4 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Priority int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel11 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, ClusterSchedulingPolicy uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, ExecutionModel uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, LocalMemoryTotalV2 uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, MaxActiveClusters uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, MaxPotentialClusterSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Padding3 [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Padding4 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Padding5 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Priority int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel12 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, ClusterSchedulingPolicy uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, ExecutionModel uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, LocalMemoryTotalV2 uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, MaxActiveClusters uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, MaxPotentialClusterSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Padding3 [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Padding4 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Padding5 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Padding6 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Priority int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, SourceGraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, SourceGraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel13 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel5 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel6 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel7 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, ClusterSchedulingPolicy uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, LocalMemoryTotalV2 uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel8 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, BlockX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, BlockY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, BlockZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, CacheConfig [1]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, ClusterSchedulingPolicy uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Completed uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, DynamicSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, GridX int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, GridY int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, GridZ int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, IsSharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, LaunchType uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, LocalMemoryPerThread uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, LocalMemoryTotal uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, LocalMemoryTotalV2 uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, MaxActiveClusters uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, MaxPotentialClusterSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, PAccessPolicyWindow uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Padding uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, PartitionedGlobalCacheExecuted ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, PartitionedGlobalCacheRequested ActivityPartitionedGlobalCacheConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Queued uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, RegistersPerThread uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, SharedMemoryCarveoutRequested uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, SharedMemoryConfig uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, SharedMemoryExecuted uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, ShmemLimitConfig FuncShmemLimitConfig`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, StaticSharedMemory int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct, Submitted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityKernel9 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityKernelFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityLaunchType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, ObjectId ActivityObjectKindId`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, ObjectKind ActivityObjectKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Domain uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, ObjectId ActivityObjectKindId`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, ObjectKind ActivityObjectKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMarker2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, Category uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, Color uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, Payload [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct, PayloadKind MetricValueKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Category uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Color uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, CuptiDomainId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, Payload [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct, PayloadKind MetricValueKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerData2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerDataFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMarkerFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, NumberOfOperations uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, SourceBytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompress struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemDecompressFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, DstContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, DstDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, SrcContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, SrcDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy2FieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Pad2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy5 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, CopyCount uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Pad2 [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy6 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, CopyCount uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Pad2 [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Pad3 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, RuntimeCorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, SourceGraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, SourceGraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpy7 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, DstContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, DstDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, SrcContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, SrcDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, DstContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, DstDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, SrcContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, SrcDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, CopyKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, DstContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, DstDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, DstKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, SrcContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, SrcDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, SrcKind uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemcpyPtoP4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, AllocPC uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, FreePC uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, MemoryKind ActivityMemoryKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, IsAsync uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, MemoryKind ActivityMemoryKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, MemoryOperationType ActivityMemoryOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, MemoryPoolConfig [4]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, PC uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, Pad1 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, IsAsync uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, MemoryKind ActivityMemoryKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, MemoryOperationType ActivityMemoryOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, MemoryPoolConfig [5]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, PC uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, Pad1 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, IsAsync uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, MemoryKind ActivityMemoryKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, MemoryOperationType ActivityMemoryOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, MemoryPoolConfig [5]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, PC uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Pad1 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Source uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemory4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryOperationType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, MemoryPoolOperationType ActivityMemoryPoolOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, MemoryPoolType ActivityMemoryPoolType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, MinBytesToKeep uint`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, ReleaseThreshold uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, Size uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, MemoryPoolOperationType ActivityMemoryPoolOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, MemoryPoolType ActivityMemoryPoolType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, MinBytesToKeep uint`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, ReleaseThreshold uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, Size uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct, UtilizedSize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, IsManagedPool uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, MemoryPoolOperationType ActivityMemoryPoolOperationType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, MemoryPoolType ActivityMemoryPoolType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, MinBytesToKeep uint`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, Pad2 [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, ReleaseThreshold uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, Size uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct, UtilizedSize uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPool3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPoolFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPoolOperationType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemoryPoolType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Flags uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, MemoryKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct, Value uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Flags uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, MemoryKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct, Value uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Flags uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, MemoryKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Padding uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct, Value uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Flags uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, MemoryKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Pad2 [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct, Value uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, ChannelType ChannelType`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Flags uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, GraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, GraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, IsDeviceLaunched uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, MemoryKind uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Pad2 [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Pad3 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Reserved0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, SourceGraphId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, SourceGraphNodeId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct, Value uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMemset5 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMemsetFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct, Pad [3]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct, Value [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMetric struct`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, Flags uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, Instance uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, Pad [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct, Value [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityMetricInstance struct`.
- cupti: since date unknown for `pkg cupti, type ActivityModule struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityModule struct, Cubin uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityModule struct, CubinSize uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityModule struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityModule struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityModule struct`.
- cupti: since date unknown for `pkg cupti, type ActivityName struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityName struct, Name uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityName struct, ObjectId ActivityObjectKindId`.
- cupti: since date unknown for `pkg cupti, type ActivityName struct, ObjectKind ActivityObjectKind`.
- cupti: since date unknown for `pkg cupti, type ActivityName struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityName struct`.
- cupti: since date unknown for `pkg cupti, type ActivityNameFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, Bandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, Flag uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, IdDev0 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, IdDev1 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, NvlinkVersion uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, PhysicalNvLinkCount uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, PortDev0 [4]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, PortDev1 [4]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, TypeDev0 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct, TypeDev1 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink struct`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, Bandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, Flag uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, IdDev0 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, IdDev1 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, NvlinkVersion uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, PhysicalNvLinkCount uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, PortDev0 [16]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, PortDev1 [16]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, TypeDev0 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct, TypeDev1 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, Bandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, Flag uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, IdDev0 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, IdDev1 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, NvlinkVersion uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, NvswitchConnected uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, Pad [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, PhysicalNvLinkCount uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, PortDev0 [16]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, PortDev1 [16]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, TypeDev0 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct, TypeDev1 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, Bandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, Flag uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, IdDev0 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, IdDev1 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, NvlinkVersion uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, NvswitchConnected uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, Pad [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, PhysicalNvLinkCount uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, PortDev0 [32]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, PortDev1 [32]int8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, TypeDev0 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct, TypeDev1 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink4 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, Bandwidth uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, Flag uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, IdDev0 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, IdDev1 [4]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, NvlinkVersion uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, NvswitchConnected uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, Pad [7]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, PhysicalNvLinkCount uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, PortDev0 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, PortDev1 uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, TypeDev0 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct, TypeDev1 DevType`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLink5 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLinkFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLinkNpu struct, DomainId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLinkNpu struct, Index uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityNvLinkNpu struct`.
- cupti: since date unknown for `pkg cupti, type ActivityObjectKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityObjectKindId struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, Async uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, AsyncMap uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, CuContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, CuDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, CuProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, CuStreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, CuThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, DeviceNumber uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, DeviceType uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, EndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, EventKind OpenAccEventKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, ExternalId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, FuncEndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, FuncLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, FuncName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, Implicit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, LineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, ParentConstruct OpenAccConstructKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, SrcFile uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct, Version uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAcc struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, Async uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, AsyncMap uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, Bytes uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, CuContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, CuDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, CuProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, CuStreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, CuThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, DeviceNumber uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, DevicePtr uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, DeviceType uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, EndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, EventKind OpenAccEventKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, ExternalId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, FuncEndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, FuncLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, FuncName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, HostPtr uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, Implicit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, LineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, ParentConstruct OpenAccConstructKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, SrcFile uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, VarName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct, Version uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccDataFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, Async uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, AsyncMap uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, CuContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, CuDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, CuProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, CuStreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, CuThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, DeviceNumber uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, DeviceType uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, EndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, EventKind OpenAccEventKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, ExternalId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, FuncEndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, FuncLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, FuncName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, Implicit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, KernelName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, LineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, NumGangs uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, NumWorkers uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, ParentConstruct OpenAccConstructKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, SrcFile uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, VectorLength uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct, Version uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunch struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccLaunchFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, Async uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, AsyncMap uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, CuContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, CuDeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, CuProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, CuStreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, CuThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, DeviceNumber uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, DeviceType uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, EndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, EventKind OpenAccEventKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, ExternalId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, FuncEndLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, FuncLineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, FuncName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, Implicit uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, LineNo uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, ParentConstruct OpenAccConstructKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, SrcFile uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct, Version uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOther struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenAccOtherFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, CuProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, CuThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, EventKind OpenMpEventKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, ThreadId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct, Version uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMp struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOpenMpFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct, ObjectId ActivityObjectKindId`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct, ObjectKind ActivityObjectKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct, OverheadKind ActivityOverheadKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, ObjectId ActivityObjectKindId`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, ObjectKind ActivityObjectKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, OverheadKind ActivityOverheadKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, Reserved0 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, ObjectId ActivityObjectKindId`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, ObjectKind ActivityObjectKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, OverheadData uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, OverheadKind ActivityOverheadKind`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, Reserved0 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityOverhead3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOverheadCommandBufferFullData struct, ChannelID uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverheadCommandBufferFullData struct, ChannelType uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverheadCommandBufferFullData struct, CommandBufferLength uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverheadCommandBufferFullData struct`.
- cupti: since date unknown for `pkg cupti, type ActivityOverheadFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityOverheadKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, Samples uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct, StallReason ActivityPCSamplingStallReason`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, LatencySamples uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, Samples uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct, StallReason ActivityPCSamplingStallReason`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, LatencySamples uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, PcOffset uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, Samples uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct, StallReason ActivityPCSamplingStallReason`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSampling3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingConfig struct, SamplingPeriod ActivityPCSamplingPeriod`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingConfig struct, SamplingPeriod2 uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingConfig struct, Size uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingConfig struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingPeriod int32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingRecordInfo struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingRecordInfo struct, DroppedSamples uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingRecordInfo struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingRecordInfo struct, SamplingPeriodInCycles uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingRecordInfo struct, TotalSamples uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingRecordInfo struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPCSamplingStallReason int32`.
- cupti: since date unknown for `pkg cupti, type ActivityPartitionedGlobalCacheConfig int32`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, Attr [36]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, Domain uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, Id [1]uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, LinkRate uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, LinkWidth uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, PcieGeneration uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, Type PcieDeviceType`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct, UpstreamBus uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcie struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieBridgeAttr struct, DeviceId uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieBridgeAttr struct, Pad0 uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieBridgeAttr struct, SecondaryBus uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieBridgeAttr struct, VendorId uint16`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieBridgeAttr struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieGpuAttr struct, PeerDev [32]Device`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieGpuAttr struct, UuidDev [16]uint8`.
- cupti: since date unknown for `pkg cupti, type ActivityPcieGpuAttr struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemption struct, GridId int64`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemption struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemption struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemption struct, PreemptionKind ActivityPreemptionKind`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemption struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemption struct`.
- cupti: since date unknown for `pkg cupti, type ActivityPreemptionKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityRecordLayout struct, NumFields uint`.
- cupti: since date unknown for `pkg cupti, type ActivityRecordLayout struct, PEntries uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivityRecordLayout struct, RecordSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityRecordLayout struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ActivityRecordLayout struct`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, Executed uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, Flags ActivityFlag`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, FunctionId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, SharedTransactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, SourceLocatorId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, TheoreticalSharedTransactions uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct, ThreadsExecuted uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySharedAccess struct`.
- cupti: since date unknown for `pkg cupti, type ActivitySourceLocator struct, FileName uintptr`.
- cupti: since date unknown for `pkg cupti, type ActivitySourceLocator struct, Id uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySourceLocator struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivitySourceLocator struct, LineNumber uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySourceLocator struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySourceLocator struct`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct, Flag ActivityStreamFlag`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct, Priority uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityStream struct`.
- cupti: since date unknown for `pkg cupti, type ActivityStreamFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivityStreamFlag int32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, CudaEventId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct, Type ActivitySynchronizationType`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization struct`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, ContextId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, CudaEventId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, CudaEventSyncId uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, ReturnValue uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct, Type ActivitySynchronizationType`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronization2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronizationFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ActivitySynchronizationType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityThreadIdType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryAccessType int32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, CounterKind ActivityUnifiedMemoryCounterKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, Scope ActivityUnifiedMemoryCounterScope`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, Timestamp uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter struct`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, CounterKind ActivityUnifiedMemoryCounterKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, DstId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, Flags uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, SrcId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter2 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Address uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, CounterKind ActivityUnifiedMemoryCounterKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, DstId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, End uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Flags uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Kind ActivityKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, ProcessId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Processors [5]uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, SrcId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Start uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, StreamId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounter3 struct`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterConfig struct, DeviceId uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterConfig struct, Enable uint32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterConfig struct, Kind ActivityUnifiedMemoryCounterKind`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterConfig struct, Scope ActivityUnifiedMemoryCounterScope`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterConfig struct`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterKind int32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryCounterScope int32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryMigrationCause int32`.
- cupti: since date unknown for `pkg cupti, type ActivityUnifiedMemoryRemoteMapCause int32`.
- cupti: since date unknown for `pkg cupti, type ActivityUvmCounterFieldIds int32`.
- cupti: since date unknown for `pkg cupti, type ApiCallbackSite int32`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackCompleteInfo struct, NumRecordLayouts uint`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackCompleteInfo struct, PpRecordLayouts uintptr`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackCompleteInfo struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackCompleteInfo struct, ThreadId uint64`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackCompleteInfo struct`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackRequestInfo struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type BufferCallbackRequestInfo struct`.
- cupti: since date unknown for `pkg cupti, type BuffersCallbackCompleteFunc func(driver.Context, uint32, uintptr, uint, uint)`.
- cupti: since date unknown for `pkg cupti, type BuffersCallbackCompleteFuncV2 func(uintptr, uint, uint, uintptr)`.
- cupti: since date unknown for `pkg cupti, type BuffersCallbackRequestFunc func(uintptr, uintptr, uintptr)`.
- cupti: since date unknown for `pkg cupti, type BuffersCallbackRequestFuncV2 func(uintptr, uintptr, uintptr, uintptr)`.
- cupti: since date unknown for `pkg cupti, type CacheControlMode int32`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, CallbackSite ApiCallbackSite`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, Context driver.Context`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, ContextUid uint32`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, CorrelationData uintptr`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, FunctionName uintptr`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, FunctionParams uintptr`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, FunctionReturnValue uintptr`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct, SymbolName uintptr`.
- cupti: since date unknown for `pkg cupti, type CallbackData struct`.
- cupti: since date unknown for `pkg cupti, type CallbackDomain int32`.
- cupti: since date unknown for `pkg cupti, type CallbackFunc func(uintptr, CallbackDomain, uint32, uintptr)`.
- cupti: since date unknown for `pkg cupti, type CallbackIdResource int32`.
- cupti: since date unknown for `pkg cupti, type CallbackIdState int32`.
- cupti: since date unknown for `pkg cupti, type CallbackIdSync int32`.
- cupti: since date unknown for `pkg cupti, type ChannelType int32`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, AllowOverwrite uint8`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, Optimizations uint8`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, ReserveDeviceMB uint`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, ReserveHostMB uint`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type Checkpoint struct`.
- cupti: since date unknown for `pkg cupti, type CheckpointOptimizations int32`.
- cupti: since date unknown for `pkg cupti, type ClockControlMode int32`.
- cupti: since date unknown for `pkg cupti, type ClockControlStatus int32`.
- cupti: since date unknown for `pkg cupti, type ComputeCrcCallbackFunc func(uintptr, uint, uintptr)`.
- cupti: since date unknown for `pkg cupti, type ComputeEngineCtxSwitchOperationType int32`.
- cupti: since date unknown for `pkg cupti, type ConfidentialComputeRotationEventType int32`.
- cupti: since date unknown for `pkg cupti, type ContextCigMode int32`.
- cupti: since date unknown for `pkg cupti, type DevType int32`.
- cupti: since date unknown for `pkg cupti, type DeviceAttribute int32`.
- cupti: since date unknown for `pkg cupti, type DeviceAttributeDeviceClass int32`.
- cupti: since date unknown for `pkg cupti, type DeviceGetChipNameParams struct, DeviceIndex uint`.
- cupti: since date unknown for `pkg cupti, type DeviceGetChipNameParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type DeviceGetChipNameParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type DeviceGetChipNameParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type DeviceGetChipNameParams struct`.
- cupti: since date unknown for `pkg cupti, type DeviceGraphLaunchMode int32`.
- cupti: since date unknown for `pkg cupti, type DriverTraceCBID int32`.
- cupti: since date unknown for `pkg cupti, type EnvironmentClocksThrottleReason uint32`.
- cupti: since date unknown for `pkg cupti, type EventAttribute int32`.
- cupti: since date unknown for `pkg cupti, type EventCategory int32`.
- cupti: since date unknown for `pkg cupti, type EventCollectionMethod int32`.
- cupti: since date unknown for `pkg cupti, type EventCollectionMode int32`.
- cupti: since date unknown for `pkg cupti, type EventDomainAttribute int32`.
- cupti: since date unknown for `pkg cupti, type EventGroup uintptr`.
- cupti: since date unknown for `pkg cupti, type EventGroupAttribute int32`.
- cupti: since date unknown for `pkg cupti, type EventGroupSet struct, EventGroups uintptr`.
- cupti: since date unknown for `pkg cupti, type EventGroupSet struct, NumEventGroups uint32`.
- cupti: since date unknown for `pkg cupti, type EventGroupSet struct`.
- cupti: since date unknown for `pkg cupti, type EventGroupSets struct, NumSets uint32`.
- cupti: since date unknown for `pkg cupti, type EventGroupSets struct, Sets uintptr`.
- cupti: since date unknown for `pkg cupti, type EventGroupSets struct`.
- cupti: since date unknown for `pkg cupti, type EventProfilingScope int32`.
- cupti: since date unknown for `pkg cupti, type ExternalCorrelationKind int32`.
- cupti: since date unknown for `pkg cupti, type FuncExecutionModel int32`.
- cupti: since date unknown for `pkg cupti, type FuncShmemLimitConfig int32`.
- cupti: since date unknown for `pkg cupti, type GetCubinCrcParams struct, Cubin uintptr`.
- cupti: since date unknown for `pkg cupti, type GetCubinCrcParams struct, CubinCrc uint64`.
- cupti: since date unknown for `pkg cupti, type GetCubinCrcParams struct, CubinSize uint`.
- cupti: since date unknown for `pkg cupti, type GetCubinCrcParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type GetCubinCrcParams struct`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, Cubin uintptr`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, CubinSize uint`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, DirName uintptr`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, FileName uintptr`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, FunctionName uintptr`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, LineNumber uint32`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, PcOffset uint64`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type GetSassToSourceCorrelationParams struct`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, Dependency GraphNode`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, Graph Graph`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, GraphExec GraphExec`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, Node GraphNode`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, NodeType int32`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, OriginalGraph Graph`.
- cupti: since date unknown for `pkg cupti, type GraphData struct, OriginalNode GraphNode`.
- cupti: since date unknown for `pkg cupti, type GraphData struct`.
- cupti: since date unknown for `pkg cupti, type KernelReplayUpdateFunc func(uintptr, int32, uintptr)`.
- cupti: since date unknown for `pkg cupti, type LinkFlag int32`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointResourceData struct, Flags uint32`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointResourceData struct, LogicalEndpointId uint32`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointResourceData struct, Size uint64`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointResourceData struct, Type LogicalEndpointType`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointResourceData struct, TypeInfo [1]uint32`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointResourceData struct`.
- cupti: since date unknown for `pkg cupti, type LogicalEndpointType int32`.
- cupti: since date unknown for `pkg cupti, type MetricAttribute int32`.
- cupti: since date unknown for `pkg cupti, type MetricCategory int32`.
- cupti: since date unknown for `pkg cupti, type MetricCollectionScope int32`.
- cupti: since date unknown for `pkg cupti, type MetricEvaluationMode int32`.
- cupti: since date unknown for `pkg cupti, type MetricPropertyDeviceClass int32`.
- cupti: since date unknown for `pkg cupti, type MetricPropertyID int32`.
- cupti: since date unknown for `pkg cupti, type MetricType int32`.
- cupti: since date unknown for `pkg cupti, type MetricValue struct`.
- cupti: since date unknown for `pkg cupti, type MetricValueKind int32`.
- cupti: since date unknown for `pkg cupti, type MetricValueUtilizationLevel int32`.
- cupti: since date unknown for `pkg cupti, type ModuleResourceData struct, CubinSize uint`.
- cupti: since date unknown for `pkg cupti, type ModuleResourceData struct, ModuleId uint32`.
- cupti: since date unknown for `pkg cupti, type ModuleResourceData struct, PCubin uintptr`.
- cupti: since date unknown for `pkg cupti, type ModuleResourceData struct`.
- cupti: since date unknown for `pkg cupti, type NvtxData struct, FunctionName uintptr`.
- cupti: since date unknown for `pkg cupti, type NvtxData struct, FunctionParams uintptr`.
- cupti: since date unknown for `pkg cupti, type NvtxData struct, FunctionReturnValue uintptr`.
- cupti: since date unknown for `pkg cupti, type NvtxData struct`.
- cupti: since date unknown for `pkg cupti, type NvtxExtPayloadAttr struct, Attributes uintptr`.
- cupti: since date unknown for `pkg cupti, type NvtxExtPayloadAttr struct, StructSize uint32`.
- cupti: since date unknown for `pkg cupti, type NvtxExtPayloadAttr struct, Type uint32`.
- cupti: since date unknown for `pkg cupti, type NvtxExtPayloadAttr struct`.
- cupti: since date unknown for `pkg cupti, type NvtxExtPayloadType int32`.
- cupti: since date unknown for `pkg cupti, type NvtxTraceCBID int32`.
- cupti: since date unknown for `pkg cupti, type OpenAccConstructKind int32`.
- cupti: since date unknown for `pkg cupti, type OpenAccEventKind int32`.
- cupti: since date unknown for `pkg cupti, type OpenMpEventKind int32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingCollectionMode int32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationAttributeType int32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfo struct, AttributeData [3]uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfo struct, AttributeStatus Result`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfo struct, AttributeType PCSamplingConfigurationAttributeType`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfo struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfoParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfoParams struct, NumAttributes uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfoParams struct, PPCSamplingConfigurationInfo uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfoParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingConfigurationInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, CollectNumPcs uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, DroppedSamples uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, HardwareBufferFull uint8`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, NonUsrKernelsTotalSamples uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, PPcData uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, RangeId uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, RemainingNumPcs uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, TotalNumPcs uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct, TotalSamples uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingData struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingDisableParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingDisableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingDisableParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingDisableParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingEnableParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingEnableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingEnableParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingEnableParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetDataParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetDataParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetDataParams struct, PcSamplingData uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetDataParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetDataParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetNumStallReasonsParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetNumStallReasonsParams struct, NumStallReasons uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetNumStallReasonsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetNumStallReasonsParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetNumStallReasonsParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct, NumStallReasons uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct, StallReasonIndex uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct, StallReasons uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingGetStallReasonsParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingOutputDataFormat int32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, CorrelationId uint32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, CubinCrc uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, FunctionIndex uint32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, FunctionName uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, Pad uint32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, PcOffset uint64`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, StallReason uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct, StallReasonCount uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingPCData struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStallReason struct, PcSamplingStallReasonIndex uint32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStallReason struct, Samples uint32`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStallReason struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStartParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStartParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStartParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStartParams struct`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStopParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStopParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStopParams struct, Size uint`.
- cupti: since date unknown for `pkg cupti, type PCSamplingStopParams struct`.
- cupti: since date unknown for `pkg cupti, type PcieDeviceType int32`.
- cupti: since date unknown for `pkg cupti, type PcieGen int32`.
- cupti: since date unknown for `pkg cupti, type PmSampling uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, EndTimestamp uint64`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, SampleIndex uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, StartTimestamp uint64`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataGetSampleInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataImageInitializeParams struct, CounterDataSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataImageInitializeParams struct, PCounterData uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataImageInitializeParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataImageInitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataImageInitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingCounterDataImageInitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, DecodeStopReason PmSamplingDecodeStopReason`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, Overflow uint8`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeDataParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDecodeStopReason int32`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDisableParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDisableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDisableParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingDisableParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingEnableParams struct, DeviceIndex uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingEnableParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingEnableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingEnableParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingEnableParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterAvailabilityParams struct, CounterAvailabilityImageSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterAvailabilityParams struct, DeviceIndex uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterAvailabilityParams struct, PCounterAvailabilityImage uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterAvailabilityParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterAvailabilityParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterAvailabilityParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, NumCompletedSamples uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, NumPopulatedSamples uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, NumTotalSamples uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, CounterDataSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, MaxSamples uint32`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, NumMetrics uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, PMetricNames uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingGetCounterDataSizeParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingHardwareBufferAppendMode int32`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, ConfigSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, HardwareBufferSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, HwBufferAppendMode PmSamplingHardwareBufferAppendMode`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, PConfig uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, SamplingInterval uint64`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct, TriggerMode PmSamplingTriggerMode`.
- cupti: since date unknown for `pkg cupti, type PmSamplingSetConfigParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStartParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStartParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStartParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStartParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStopParams struct, PPmSamplingObject uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStopParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStopParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type PmSamplingStopParams struct`.
- cupti: since date unknown for `pkg cupti, type PmSamplingTriggerMode int32`.
- cupti: since date unknown for `pkg cupti, type ProfilerApi int32`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginPassParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginPassParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginPassParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginPassParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, BDumpCounterDataInFile uint8`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, CounterDataScratchBufferSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, MaxLaunchesPerPass uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, MaxRangesPerPass uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, PCounterDataFilePath uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, PCounterDataScratchBuffer uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, Range ProfilerRange`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, ReplayMode ProfilerReplayMode`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerBeginSessionParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateScratchBufferSizeParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateScratchBufferSizeParams struct, CounterDataScratchBufferSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateScratchBufferSizeParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateScratchBufferSizeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateScratchBufferSizeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateScratchBufferSizeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateSizeParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateSizeParams struct, POptions uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateSizeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateSizeParams struct, SizeofCounterDataImageOptions uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateSizeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageCalculateSizeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct, POptions uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct, SizeofCounterDataImageOptions uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct, CounterDataScratchBufferSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct, PCounterDataScratchBuffer uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageInitializeScratchBufferParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, CounterDataPrefixSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, MaxNumRangeTreeNodes uint32`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, MaxNumRanges uint32`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, MaxRangeNameLength uint32`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, PCounterDataPrefix uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerCounterDataImageOptions struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeInitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeInitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeInitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, Api ProfilerApi`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, Architecture ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, Cmp ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, ConfidentialCompute ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, CuDevice Device`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, IsSupported ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, Sku ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, Sli ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, VGpu ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct, Wsl ProfilerSupportLevel`.
- cupti: since date unknown for `pkg cupti, type ProfilerDeviceSupportedParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerDisableProfilingParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerDisableProfilingParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerDisableProfilingParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerDisableProfilingParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerEnableProfilingParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerEnableProfilingParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerEnableProfilingParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerEnableProfilingParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct, AllPassesSubmitted uint8`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct, PassIndex uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct, TargetNestingLevel uint16`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndPassParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndSessionParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndSessionParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndSessionParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerEndSessionParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerFlushCounterDataParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerFlushCounterDataParams struct, NumRangesDropped uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerFlushCounterDataParams struct, NumTraceBytesDropped uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerFlushCounterDataParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerFlushCounterDataParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerFlushCounterDataParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct, BAllowDeviceLevelCounters bool`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct, CounterAvailabilityImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct, PCounterAvailabilityImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerGetCounterAvailabilityParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHost uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostConfigAddMetricsParams struct, NumMetrics uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostConfigAddMetricsParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostConfigAddMetricsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostConfigAddMetricsParams struct, PpMetricNames uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostConfigAddMetricsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostConfigAddMetricsParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostDeinitializeParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostDeinitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostDeinitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostDeinitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, NumMetrics uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, PMetricValues uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, PpMetricNames uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, RangeIndex uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostEvaluateToGpuValuesParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct, MetricType MetricType`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct, NumMetrics uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct, PpMetricNames uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetBaseMetricsParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageParams struct, ConfigImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageParams struct, PConfigImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageSizeParams struct, ConfigImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageSizeParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageSizeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageSizeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetConfigImageSizeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct, MaxMetricsPerPass uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct, PCounterAvailabilityImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct, ProfilerType ProfilerType`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMaxNumHardwareMetricsPerPassParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, MetricCollectionScope MetricCollectionScope`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, MetricType MetricType`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, PDescription uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, PDimUnit uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, PHwUnit uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, PMetricName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricPropertiesParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, MetricsBufferSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, NumOfMetricsInSinglePassSet uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, PMetricsBuffer uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, PMetricsIndicesBuffer uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, PSinglePassSetName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetMetricsInSinglePassSetParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetNumOfPassesParams struct, ConfigImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetNumOfPassesParams struct, NumOfPasses uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetNumOfPassesParams struct, PConfigImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetNumOfPassesParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetNumOfPassesParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetNumOfPassesParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, Delimiter uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, PRangeName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, RangeIndex uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetRangeNameParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSinglePassSetsParams struct, NumOfSinglePassSets uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSinglePassSetsParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSinglePassSetsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSinglePassSetsParams struct, PpSinglePassSets uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSinglePassSetsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSinglePassSetsParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, MetricType MetricType`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, NumOfSubmetrics uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, PMetricName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, PpSubMetrics uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSubMetricsParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSupportedChipsParams struct, NumChips uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSupportedChipsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSupportedChipsParams struct, PpChipNames uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSupportedChipsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostGetSupportedChipsParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, PCounterAvailabilityImage uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, PSinglePassMetricSetName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, ProfilerType ProfilerType`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostInitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostSetDevicePartitionInfoParams struct, DevicePartitionInfoSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostSetDevicePartitionInfoParams struct, PDevicePartitionInfo uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostSetDevicePartitionInfoParams struct, PHostObject uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostSetDevicePartitionInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostSetDevicePartitionInfoParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerHostSetDevicePartitionInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerInitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerInitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerInitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, AllPassesCollected uint8`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, NumRangesDropped uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, NumTraceBytesDropped uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, OnePassCollected uint8`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerIsPassCollectedParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerPopRangeParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerPopRangeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerPopRangeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerPopRangeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerPushRangeParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerPushRangeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerPushRangeParams struct, PRangeName uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerPushRangeParams struct, RangeNameLength uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerPushRangeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerPushRangeParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerRange int32`.
- cupti: since date unknown for `pkg cupti, type ProfilerReplayMode int32`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, ConfigSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, MinNestingLevel uint16`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, NumNestingLevels uint16`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, PConfig uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, PassIndex uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct, TargetNestingLevel uint16`.
- cupti: since date unknown for `pkg cupti, type ProfilerSetConfigParams struct`.
- cupti: since date unknown for `pkg cupti, type ProfilerSupportLevel int32`.
- cupti: since date unknown for `pkg cupti, type ProfilerType int32`.
- cupti: since date unknown for `pkg cupti, type ProfilerUnsetConfigParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type ProfilerUnsetConfigParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type ProfilerUnsetConfigParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type ProfilerUnsetConfigParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfiler uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, RangeDelimiter uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, RangeIndex uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, RangeName uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataGetRangeInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataImageInitializeParams struct, CounterDataSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataImageInitializeParams struct, PCounterData uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataImageInitializeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataImageInitializeParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataImageInitializeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerCounterDataImageInitializeParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDecodeDataParams struct, NumOfRangeDropped uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDecodeDataParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDecodeDataParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDecodeDataParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDecodeDataParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDisableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDisableParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDisableParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerDisableParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerEnableParams struct, CacheControlMode CacheControlMode`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerEnableParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerEnableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerEnableParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerEnableParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerEnableParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataInfoParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataInfoParams struct, NumTotalRanges uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataInfoParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataInfoParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, CounterDataSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, MaxNumOfRanges uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, MaxNumRangeTreeNodes uint32`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, NumMetrics uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, PMetricNames uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetCounterDataSizeParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetDevicePartitionInfoParams struct, DevicePartitionInfoSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetDevicePartitionInfoParams struct, PDevicePartitionInfo uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetDevicePartitionInfoParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetDevicePartitionInfoParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetDevicePartitionInfoParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerGetDevicePartitionInfoParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPopRangeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPopRangeParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPopRangeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPopRangeParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPushRangeParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPushRangeParams struct, PRangeName uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPushRangeParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPushRangeParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerPushRangeParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, ConfigSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, CounterDataImageSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, MaxRangesPerPass uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, MinNestingLevel uint16`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, NumNestingLevels uint16`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, PConfig uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, PCounterDataImage uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, PassIndex uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, Range ProfilerRange`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, ReplayMode ProfilerReplayMode`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct, TargetNestingLevel uint16`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerSetConfigParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStartParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStartParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStartParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStartParams struct`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct, IsAllPassSubmitted uint8`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct, PRangeProfilerObject uintptr`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct, PassIndex uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct, TargetNestingLevel uint`.
- cupti: since date unknown for `pkg cupti, type RangeProfilerStopParams struct`.
- cupti: since date unknown for `pkg cupti, type ReadEventFlags int32`.
- cupti: since date unknown for `pkg cupti, type ResourceData struct, Context driver.Context`.
- cupti: since date unknown for `pkg cupti, type ResourceData struct, ResourceDescriptor uintptr`.
- cupti: since date unknown for `pkg cupti, type ResourceData struct, ResourceHandle [1]uint64`.
- cupti: since date unknown for `pkg cupti, type ResourceData struct`.
- cupti: since date unknown for `pkg cupti, type Result int32`.
- cupti: since date unknown for `pkg cupti, type RuntimeTraceCBID int32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsConfig struct, MetricId uint64`.
- cupti: since date unknown for `pkg cupti, type SassMetricsConfig struct, OutputGranularity uint8`.
- cupti: since date unknown for `pkg cupti, type SassMetricsConfig struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, CubinCrc uint32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, FunctionIndex uint32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, FunctionName uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, PInstanceValues uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, PcOffset uint32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsData struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsDisableParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type SassMetricsDisableParams struct, NumOfDroppedRecords uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsDisableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsDisableParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsDisableParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsEnableParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type SassMetricsEnableParams struct, EnableLazyPatching uint8`.
- cupti: since date unknown for `pkg cupti, type SassMetricsEnableParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsEnableParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsEnableParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct, NumOfInstances uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct, NumOfPatchedInstructionRecords uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct, PMetricsData uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsFlushDataParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetDataPropertiesParams struct, Ctx driver.Context`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetDataPropertiesParams struct, NumOfInstances uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetDataPropertiesParams struct, NumOfPatchedInstructionRecords uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetDataPropertiesParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetDataPropertiesParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetDataPropertiesParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetMetricsParams struct, NumOfMetrics uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetMetricsParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetMetricsParams struct, PMetricsList uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetMetricsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetMetricsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetMetricsParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetNumOfMetricsParams struct, NumOfMetrics uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetNumOfMetricsParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetNumOfMetricsParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetNumOfMetricsParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetNumOfMetricsParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetPropertiesParams struct, Metric SassMetricsMetricDetails`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetPropertiesParams struct, PChipName uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetPropertiesParams struct, PMetricName uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetPropertiesParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetPropertiesParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsGetPropertiesParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsInstanceValue struct, MetricId uint64`.
- cupti: since date unknown for `pkg cupti, type SassMetricsInstanceValue struct, Value uint64`.
- cupti: since date unknown for `pkg cupti, type SassMetricsInstanceValue struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsMetricDetails struct, MetricId uint64`.
- cupti: since date unknown for `pkg cupti, type SassMetricsMetricDetails struct, PMetricDescription uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsMetricDetails struct, PMetricName uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsMetricDetails struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsOutputGranularity int32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsSetConfigParams struct, DeviceIndex uint32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsSetConfigParams struct, NumOfMetricConfig uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsSetConfigParams struct, PConfigs uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsSetConfigParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsSetConfigParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsSetConfigParams struct`.
- cupti: since date unknown for `pkg cupti, type SassMetricsUnsetConfigParams struct, DeviceIndex uint32`.
- cupti: since date unknown for `pkg cupti, type SassMetricsUnsetConfigParams struct, PPriv uintptr`.
- cupti: since date unknown for `pkg cupti, type SassMetricsUnsetConfigParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SassMetricsUnsetConfigParams struct`.
- cupti: since date unknown for `pkg cupti, type StateData struct, Notification [2]uint64`.
- cupti: since date unknown for `pkg cupti, type StateData struct`.
- cupti: since date unknown for `pkg cupti, type StreamAttrData struct, Attr int32`.
- cupti: since date unknown for `pkg cupti, type StreamAttrData struct, Stream driver.Stream`.
- cupti: since date unknown for `pkg cupti, type StreamAttrData struct, Value uintptr`.
- cupti: since date unknown for `pkg cupti, type StreamAttrData struct`.
- cupti: since date unknown for `pkg cupti, type Subscriber uintptr`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct, AllowMultipleSubscribers uint8`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct, OldSubscriberName uintptr`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct, OldSubscriberSize uint`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct, Padding [7]uint8`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct, StructSize uint`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct, SubscriberName uintptr`.
- cupti: since date unknown for `pkg cupti, type SubscriberParams struct`.
- cupti: since date unknown for `pkg cupti, type SynchronizeData struct, Context driver.Context`.
- cupti: since date unknown for `pkg cupti, type SynchronizeData struct, Stream driver.Stream`.
- cupti: since date unknown for `pkg cupti, type SynchronizeData struct`.
- cupti: since date unknown for `pkg cupti, type TimestampCallbackFunc func() uint64`.
- cupti: since date unknown for `pkg cupti, type VirtualizationMode int32`.
- cusolver: unavailable — approved v0.1.0 historical chronology deferral
- cusolvermp: unavailable — approved v0.1.0 historical chronology deferral
- cusparse: deprecated date unknown for `pkg cusparse, method (Handle) SpGEMMreuseCompute(Operation, Operation, Scalar, ConstSpMatDescr, ConstSpMatDescr, Scalar, SpMatDescr, DataType, SpGEMMAlg, SpGEMMDescr) error`.
- cusparse: deprecated date unknown for `pkg cusparse, method (Handle) SpGEMMreuseCopy(Operation, Operation, ConstSpMatDescr, ConstSpMatDescr, SpMatDescr, SpGEMMAlg, SpGEMMDescr, *uint, driver.DevicePtr) error`.
- cusparse: deprecated date unknown for `pkg cusparse, method (Handle) SpGEMMreuseNnz(Operation, Operation, ConstSpMatDescr, ConstSpMatDescr, SpMatDescr, SpGEMMAlg, SpGEMMDescr, *uint, driver.DevicePtr, *uint, driver.DevicePtr, *uint, driver.DevicePtr) error`.
- cusparse: deprecated date unknown for `pkg cusparse, method (Handle) SpGEMMreuseWorkEstimation(Operation, Operation, ConstSpMatDescr, ConstSpMatDescr, SpMatDescr, SpGEMMAlg, SpGEMMDescr, *uint, driver.DevicePtr) error`.
- custatevec: unavailable — approved v0.1.0 historical chronology deferral
- cutensor: unavailable — approved v0.1.0 historical chronology deferral
- cutensornet: unavailable — approved v0.1.0 historical chronology deferral
- dcgm: unavailable — approved v0.1.0 historical chronology deferral
- driver: deprecated date unknown for `pkg driver, func CtxAttach(uint32) (Context, error)`.
- driver: deprecated date unknown for `pkg driver, func CtxGetSharedMemConfig() (Sharedconfig, error)`.
- driver: deprecated date unknown for `pkg driver, func CtxSetSharedMemConfig(Sharedconfig) error`.
- driver: deprecated date unknown for `pkg driver, func NewTexRef() (TexRef, error)`.
- driver: deprecated date unknown for `pkg driver, method (*TexRef) Close() error`.
- driver: deprecated date unknown for `pkg driver, method (Context) Detach() error`.
- driver: deprecated date unknown for `pkg driver, method (Function) Launch() error`.
- driver: deprecated date unknown for `pkg driver, method (Function) LaunchGrid(int32, int32) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) LaunchGridAsync(int32, int32, Stream) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) ParamSetSize(uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) ParamSetTexRef(int32, TexRef) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) ParamSetf(int32, float32) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) ParamSeti(int32, uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) ParamSetv(int32, unsafe.Pointer, uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) SetBlockShape(int32, int32, int32) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) SetSharedMemConfig(Sharedconfig) error`.
- driver: deprecated date unknown for `pkg driver, method (Function) SetSharedSize(uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (Module) SurfRef(*uint8) (SurfRef, error)`.
- driver: deprecated date unknown for `pkg driver, method (Module) TexRef(*uint8) (TexRef, error)`.
- driver: deprecated date unknown for `pkg driver, method (SurfRef) Array() (Array, error)`.
- driver: deprecated date unknown for `pkg driver, method (SurfRef) SetArray(Array, uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) Address() (DevicePtr, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) AddressMode(int32) (AddressMode, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) Array() (Array, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) BorderColor() (float32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) FilterMode() (FilterMode, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) Flags() (uint32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) Format() (ArrayFormat, int32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) MaxAnisotropy() (int32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) MipmapFilterMode() (FilterMode, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) MipmapLevelBias() (float32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) MipmapLevelClamp() (float32, float32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) MipmappedArray() (MipmappedArray, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetAddress(DevicePtr, uint) (uint, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetAddress2D(*ArrayDescriptor, DevicePtr, uint) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetAddressMode(int32, AddressMode) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetArray(Array, uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetBorderColor() (float32, error)`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetFilterMode(FilterMode) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetFlags(uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetFormat(ArrayFormat, int32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetMaxAnisotropy(uint32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetMipmapFilterMode(FilterMode) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetMipmapLevelBias(float32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetMipmapLevelClamp(float32, float32) error`.
- driver: deprecated date unknown for `pkg driver, method (TexRef) SetMipmappedArray(MipmappedArray, uint32) error`.
- fabricmanager: unavailable — approved v0.1.0 historical chronology deferral
- gdrcopy: unavailable — approved v0.1.0 historical chronology deferral
- nccl: unavailable — approved v0.1.0 historical chronology deferral
- ncclep: unavailable — approved v0.1.0 historical chronology deferral
- ncclll: unavailable — approved v0.1.0 historical chronology deferral
- ncclm2n: unavailable — approved v0.1.0 historical chronology deferral
- nscq: unavailable — approved v0.1.0 historical chronology deferral
- nvcomp: unavailable — approved v0.1.0 historical chronology deferral
- nvdec: unavailable — approved v0.1.0 historical chronology deferral
- nvenc: unavailable — approved v0.1.0 historical chronology deferral
- nvjitlink: incomplete — existing floor/history binding inputs; release chronology and SDK availability completeness are not qualified
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrArchMismatch`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrFinalize`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrIncompatibleOptions`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrIncorrectInputType`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrInternal`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrInvalidInput`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrLtoNotEnabled`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrMissingArch`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrMissingFatbin`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrNullInput`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrNvvmCompile`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrOutdatedLibrary`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrPtxCompile`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrThreadpool`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrUnrecognizedArch`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrUnrecognizedInput`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrUnrecognizedOption`.
- nvjitlink: since date unknown for `pkg nvjitlink, const ErrUnsupportedArch`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputAny`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputCubin`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputFatbin`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputIndex`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputLibrary`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputLtoir`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputNone`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputObject`.
- nvjitlink: since date unknown for `pkg nvjitlink, const InputPtx`.
- nvjitlink: since date unknown for `pkg nvjitlink, const Success`.
- nvjitlink: since date unknown for `pkg nvjitlink, func Create(...string) (Handle, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, func Version() (uint32, uint32, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (*Handle) Destroy() error`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) AddData(InputType, unsafe.Pointer, uint, string) error`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) AddFile(InputType, string) error`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) Complete() error`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) ErrorLog() (string, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) ErrorLogSize() (uint, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) InfoLog() (string, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) InfoLogSize() (uint, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) LinkedCubin() ([]uint8, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) LinkedCubinSize() (uint, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) LinkedLTOIR(uintptr) error`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) LinkedLTOIRSize() (uint, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) LinkedPtx() ([]uint8, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, method (Handle) LinkedPtxSize() (uint, error)`.
- nvjitlink: since date unknown for `pkg nvjitlink, type Handle uintptr`.
- nvjitlink: since date unknown for `pkg nvjitlink, type InputType int32`.
- nvjitlink: since date unknown for `pkg nvjitlink, type Result int32`.
- nvjpeg2k: unavailable — approved v0.1.0 historical chronology deferral
- nvshmem: unavailable — approved v0.1.0 historical chronology deferral
- sanitizer: incomplete — existing floor/history binding inputs; release chronology and SDK availability completeness are not qualified
- sanitizer: since date unknown for `pkg sanitizer, const ApiCbsiteForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const ApiEnter`.
- sanitizer: since date unknown for `pkg sanitizer, const ApiExit`.
- sanitizer: since date unknown for `pkg sanitizer, const BarrierFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const BarrierFlagIsSynchronizing`.
- sanitizer: since date unknown for `pkg sanitizer, const BarrierFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const BarrierFlagUnalignedAllowed`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopAtomicOpAdd`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopAtomicOpAnd`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopAtomicOpInt`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopAtomicOpOr`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopType32B`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopType64B`.
- sanitizer: since date unknown for `pkg sanitizer, const BatchMemopTypeForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CacheControlForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CacheControlInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CacheControlL1Prefetch`.
- sanitizer: since date unknown for `pkg sanitizer, const CacheControlL2Prefetch`.
- sanitizer: since date unknown for `pkg sanitizer, const CallFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CallFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const CallFlagUnalignedAllowed`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainBatchMemop`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainDriverApi`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainErrorLogging`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainEvents`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainExternalMemory`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainGraphs`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainLaunch`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainMemcpy`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainMemset`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainResource`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainRuntimeApi`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainSynchronize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbDomainUvm`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidBatchMemopAtomicReduction`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidBatchMemopForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidBatchMemopInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidBatchMemopSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidBatchMemopWaitBegin`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidBatchMemopWrite`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidCtxEventSynchronize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidCtxRecordEvent`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidCtxWaitEvent`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidErrorLoggingForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidErrorLoggingInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidErrorLoggingMessageIssued`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidErrorLoggingSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsCreated`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsDestroyed`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsRecord`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsStreamWait`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidEventsSynchronize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidExternalMemoryDestroyed`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidExternalMemoryForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidExternalMemoryImport`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidExternalMemoryInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidExternalMemoryMapped`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidExternalMemorySize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsGraphexecCreated`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsGraphexecCreating`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsGraphexecDestroying`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsLaunchBegin`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsLaunchEnd`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsNodeLaunchBegin`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsNodeLaunchEnd`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGraphsSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGreenCtxRecordEvent`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidGreenCtxWaitEvent`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidLaunchAfterSyscallSetup`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidLaunchBegin`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidLaunchEnd`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidLaunchForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidLaunchInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidLaunchSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyBatchItemEnd`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyBatchItemStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyBatchMultiEntryPushBegin`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyBatchMultiEntryPushEnd`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpySize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemcpyStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemsetForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemsetInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemsetSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidMemsetStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceArrayCreated`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceArrayDestroyed`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceContextCreationFinished`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceContextCreationStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceContextDestroyFinished`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceContextDestroyStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceDeviceMemoryAlloc`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceDeviceMemoryFree`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceFunctionsLazyLoaded`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceFunctionsLazyPatched`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceGreenContextCreationFinished`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceGreenContextDestroyFinished`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceGreenContextDestroyStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceHostMemoryAlloc`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceHostMemoryFree`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceInitFinished`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceLogicalEndpointCreated`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceLogicalEndpointDestroyed`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMemoryAllocAsync`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMemoryFreeAsyncDone`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMemoryFreeAsync`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMempoolCreated`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMempoolDestroying`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMempoolImportPointer`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMempoolPeerAccessDisabling`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceMempoolPeerAccessEnabled`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceModuleLoaded`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceModuleUnloadStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceSize`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceStreamCreated`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceStreamDestroyFinished`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceStreamDestroyStarting`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceVirtualRelease`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidResourceVirtualReserve`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidUvmAttachMem`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidUvmForceItn`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidUvmInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CbidUvmSize`.
- sanitizer: since date unknown for `pkg sanitizer, const ClusterLaunchControlFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const ClusterLaunchControlFlagMulticast`.
- sanitizer: since date unknown for `pkg sanitizer, const ClusterLaunchControlFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierArriveDropNocomplete`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierArriveDrop`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierArriveNocomplete`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierArrive`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierCompleteTx`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierCpAsyncArriveNoInc`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierCpAsyncArrive`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierFlagMulticast`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierFlagUniform`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierFlagUsePopCount`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierInit`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierInvalidate`.
- sanitizer: since date unknown for `pkg sanitizer, const CudaBarrierWait`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrAddressNotInDeviceMemory`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrApiNotImplemented`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrInvalidCallbackId`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrInvalidContext`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrInvalidDevice`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrInvalidDomainId`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrInvalidOperation`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrInvalidParameter`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrMaxLimitReached`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrNotCompatible`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrNotInitialized`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrNotReady`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrNotSupported`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrOutOfMemory`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrParameterSizeNotSufficient`.
- sanitizer: since date unknown for `pkg sanitizer, const ErrUnknown`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagAccessRead`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagAccessWrite`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagCoversSharedCluster`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagCoversSharedCta`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagGenericToAsync`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagScopeCluster`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagScopeCta`.
- sanitizer: since date unknown for `pkg sanitizer, const FenceProxyAsyncFlagSemRelease`.
- sanitizer: since date unknown for `pkg sanitizer, const FunctionLoadedForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const FunctionLoaded`.
- sanitizer: since date unknown for `pkg sanitizer, const FunctionNotLoaded`.
- sanitizer: since date unknown for `pkg sanitizer, const FunctionPartiallyLoaded`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeBatchMemOp`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeConditional`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeEmpty`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeEventRecord`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeExtSemasSignal`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeExtSemasWait`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeExternalEngine`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeFabricCpyBatch`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeGraph`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeHost`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeKernel`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeMemAlloc`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeMemFree`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeMemcpyBatch`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeMemcpy`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeMemset`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeReserved16`.
- sanitizer: since date unknown for `pkg sanitizer, const GraphNodeTypeWaitEvent`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionAsyncReduction`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionAsyncStore`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBarrierRelease`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBarrier`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBlockEnter`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBlockExit`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBulkCopyGlobalToShared`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBulkCopySharedToGlobal`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBulkCopySharedToShared`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBulkReductionSharedToGlobal`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionBulkReductionSharedToShared`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionCacheControl`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionCall`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionClusterBarrierArrive`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionClusterBarrierWaitEntry`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionClusterBarrierWait`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionClusterLaunchControl`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionCudaBarrierAttempt`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionCudaBarrier`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionDeviceAlignedMalloc`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionDeviceResizeShmem`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionDeviceSideFree`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionDeviceSideMalloc`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionFenceProxyAsyncShared`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionGlobalMemoryAccess`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionLocalMemoryAccess`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionMatrixMemoryAccess`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionMemcpyAsyncBarrier`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionMemcpyAsync`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionMemsetShared`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionPipelineCommit`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionPipelineWait`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionRemoteSharedMemoryAccess`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionRet`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionSetSharedMemorySize`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionSharedMemoryAccess`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionShfl`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionSyncwarpRelease`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionSyncwarp`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionTensorCoreBarrier`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionTmaLoad`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionTmaStore`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionWarpgroupFenceRelease`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionWarpgroupFence`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionWarpgroupMmaAsyncRelease`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionWarpgroupMmaAsync`.
- sanitizer: since date unknown for `pkg sanitizer, const InstructionWarpgroupWaitGroup`.
- sanitizer: since date unknown for `pkg sanitizer, const LoadGather4`.
- sanitizer: since date unknown for `pkg sanitizer, const LoadIm2col`.
- sanitizer: since date unknown for `pkg sanitizer, const LoadTiled`.
- sanitizer: since date unknown for `pkg sanitizer, const LoadW128`.
- sanitizer: since date unknown for `pkg sanitizer, const LoadW`.
- sanitizer: since date unknown for `pkg sanitizer, const LogLevelError`.
- sanitizer: since date unknown for `pkg sanitizer, const LogLevelWarning`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointCapabilityCountedOps`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointCapabilityForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointCapabilityNone`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointTypeForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointTypeMulticast`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointTypeUnicast`.
- sanitizer: since date unknown for `pkg sanitizer, const LogicalEndpointTypeUnknown`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionDeviceToDevice`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionDeviceToHost`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionHostToDevice`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionHostToHost`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionSize`.
- sanitizer: since date unknown for `pkg sanitizer, const MemcpyDirectionUnknown`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagAtomicWriteOnly`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagAtomsys`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagPrefetch`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagRead`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagScopeCta`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagScopeGpu`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagScopeSm`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagScopeSys`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryDeviceFlagWrite`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagCgRuntime`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagCnp`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagHostMapped`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagHostPinned`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagManaged`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagModule`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagPeerAtomic`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryFlagPeer`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryPermissionAll`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryPermissionAtomic`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryPermissionForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryPermissionNone`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryPermissionRead`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryPermissionWrite`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryVisibilityForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryVisibilityGlobal`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryVisibilityHost`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryVisibilityInvalid`.
- sanitizer: since date unknown for `pkg sanitizer, const MemoryVisibilityStream`.
- sanitizer: since date unknown for `pkg sanitizer, const PatchError`.
- sanitizer: since date unknown for `pkg sanitizer, const PatchForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const PatchSuccess`.
- sanitizer: since date unknown for `pkg sanitizer, const Success`.
- sanitizer: since date unknown for `pkg sanitizer, const WarpgroupMmaAsyncFlagCommitGroup`.
- sanitizer: since date unknown for `pkg sanitizer, const WarpgroupMmaAsyncFlagForceInt`.
- sanitizer: since date unknown for `pkg sanitizer, const WarpgroupMmaAsyncFlagNone`.
- sanitizer: since date unknown for `pkg sanitizer, func AddPatches(unsafe.Pointer, driver.Context) error`.
- sanitizer: since date unknown for `pkg sanitizer, func AddPatchesFromFile(string, driver.Context) error`.
- sanitizer: since date unknown for `pkg sanitizer, func Alloc(driver.Context, uint) (uintptr, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func AllocHost(driver.Context, uint) (uintptr, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func Free(driver.Context, uintptr) error`.
- sanitizer: since date unknown for `pkg sanitizer, func FreeHost(driver.Context, unsafe.Pointer) error`.
- sanitizer: since date unknown for `pkg sanitizer, func GetCallbackPcAndSize(driver.Context, string) (uint64, uint64, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func GetCudaBarrierCount(Function) (uint32, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func GetFunctionLoadedStatus(Function) (FunctionLoadedStatus, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func GetFunctionPcAndSize(Module, string) (uint64, uint64, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func GetStreamHandle(driver.Context, driver.Stream) (StreamHandle, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func IsInsideRecursiveCallback() (uint32, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func PatchInstructions(InstructionId, Module, string) error`.
- sanitizer: since date unknown for `pkg sanitizer, func PatchModule(Module) error`.
- sanitizer: since date unknown for `pkg sanitizer, func SetCallbackData(Function, uintptr) error`.
- sanitizer: since date unknown for `pkg sanitizer, func Subscribe(uintptr, uintptr) (Subscriber, error)`.
- sanitizer: since date unknown for `pkg sanitizer, func UnpatchModule(Module) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (LaunchHandle) SetCallbackData(Function, StreamHandle, uintptr) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (StreamHandle) MemcpyDeviceToHost(unsafe.Pointer, uintptr, uint) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (StreamHandle) MemcpyHostToDeviceAsync(uintptr, unsafe.Pointer, uint) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (StreamHandle) Memset(uintptr, int32, uint) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (StreamHandle) SetDeviceGraphData(GraphExec, uintptr) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (StreamHandle) Stream() (driver.Stream, error)`.
- sanitizer: since date unknown for `pkg sanitizer, method (StreamHandle) Synchronize() error`.
- sanitizer: since date unknown for `pkg sanitizer, method (Subscriber) CallbackState(CallbackDomain, uint32) (uint32, error)`.
- sanitizer: since date unknown for `pkg sanitizer, method (Subscriber) EnableAllDomains(uint32) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (Subscriber) EnableCallback(uint32, CallbackDomain, uint32) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (Subscriber) EnableDomain(uint32, CallbackDomain) error`.
- sanitizer: since date unknown for `pkg sanitizer, method (Subscriber) Unsubscribe() error`.
- sanitizer: since date unknown for `pkg sanitizer, type ApiCallbackSite int32`.
- sanitizer: since date unknown for `pkg sanitizer, type BarrierFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemcpyItemEndData struct, ApiContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemcpyItemEndData struct, ApiStream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemcpyItemEndData struct, HApiStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemcpyItemEndData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopAtomicOp int32`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, AtomicOperation BatchMemopAtomicOp`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, Type BatchMemopType`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct, Value uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMemopType int32`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMultiEntryPushData struct, ApiContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMultiEntryPushData struct, ApiStream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMultiEntryPushData struct, HApiStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type BatchMultiEntryPushData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type CacheControlInstructionKind int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct, CallbackSite ApiCallbackSite`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct, FunctionName uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct, FunctionParams uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct, FunctionReturnValue uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct, SymbolName uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackDomain int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdBatchMemop int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdErrorLogging int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdEvents int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdExternalMemory int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdGraphs int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdLaunch int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdMemcpy int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdMemset int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdResource int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdSync int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CallbackIdUvm int32`.
- sanitizer: since date unknown for `pkg sanitizer, type ClusterLaunchControlFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CudaBarrierFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type CudaBarrierInstructionKind int32`.
- sanitizer: since date unknown for `pkg sanitizer, type DeviceMemoryFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type DriverAPICBID int32`.
- sanitizer: since date unknown for `pkg sanitizer, type ErrorLoggingData struct, LogLevel LogLevel`.
- sanitizer: since date unknown for `pkg sanitizer, type ErrorLoggingData struct, Message uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type ErrorLoggingData struct, Tid uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ErrorLoggingData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type EventData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type EventData struct, Event driver.Event`.
- sanitizer: since date unknown for `pkg sanitizer, type EventData struct, GreenCtx GreenContext`.
- sanitizer: since date unknown for `pkg sanitizer, type EventData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type EventData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type EventData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ExternalMemoryData struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ExternalMemoryData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ExternalMemoryData struct, Device Device`.
- sanitizer: since date unknown for `pkg sanitizer, type ExternalMemoryData struct, ExtMemory ExternalMemory`.
- sanitizer: since date unknown for `pkg sanitizer, type ExternalMemoryData struct, Size uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ExternalMemoryData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type FenceProxyAsyncFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type FunctionLoadedStatus int32`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphExecData struct, ContainsDeviceGraphLaunches uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphExecData struct, DeviceGraphLaunchesContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphExecData struct, Graph Graph`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphExecData struct, GraphExec GraphExec`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphExecData struct, IsDeviceLaunch uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphExecData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphLaunchData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphLaunchData struct, GraphExec GraphExec`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphLaunchData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphLaunchData struct, IsGraphUpload uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphLaunchData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphLaunchData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct, AnonymousUnion [18]uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct, GraphExec GraphExec`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct, IsGraphUpload uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct, LaunchId uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct, Node GraphNode`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct, NodeType GraphNodeType`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeLaunchData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type GraphNodeType int32`.
- sanitizer: since date unknown for `pkg sanitizer, type InstructionId int32`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, ApiContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, ApiStream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, Device Device`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, Function Function`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, FunctionName uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, GridId uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, HApiStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, HLaunch LaunchHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, Module Module`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, SplitLaunchPart uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type LaunchHandle uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type LoadMode int32`.
- sanitizer: since date unknown for `pkg sanitizer, type LogLevel int32`.
- sanitizer: since date unknown for `pkg sanitizer, type LogicalEndpointCapabilityFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type LogicalEndpointType int32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, ApiContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, ApiStream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, Depth uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, Direction MemcpyDirection`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, DstAddress uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, DstContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, DstPitch uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, DstStream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, HApiStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, HDstStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, HSrcStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, Height uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, IsAsync uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, Size uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, SrcAddress uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, SrcContext driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, SrcPitch uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, SrcStream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct, Width uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type MemcpyDirection int32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemoryVisibility int32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, ElementSize uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Height uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, IsAsync uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Pitch uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Value uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct, Width uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type MemsetData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type PatchResult int32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceArrayData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceArrayData struct, Depth uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceArrayData struct, HArray Array`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceArrayData struct, Height uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceArrayData struct, Width uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceArrayData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceContextData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceContextData struct, Device Device`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceContextData struct, GreenContext GreenContext`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceContextData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceFunctionsLazyLoadedData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceFunctionsLazyLoadedData struct, Functions uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceFunctionsLazyLoadedData struct, Module Module`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceFunctionsLazyLoadedData struct, NumFunctions uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceFunctionsLazyLoadedData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct, AnonymousUnion [1]uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct, Capabilities uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct, LeId uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct, Size uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct, Type uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceLogicalEndpointData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Device Device`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Flags uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, MemoryPool MemoryPool`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Permissions uint32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Size uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, SourceDevice Device`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct, Visibility MemoryVisibility`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryFlags int32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMemoryPermissions int32`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMempoolData struct, Device Device`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMempoolData struct, MemoryPool MemoryPool`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMempoolData struct, PeerDevice Device`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceMempoolData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceModuleData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceModuleData struct, CubinSize uint`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceModuleData struct, Library Library`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceModuleData struct, Module Module`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceModuleData struct, PCubin uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceModuleData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceStreamData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceStreamData struct, GreenContext GreenContext`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceStreamData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceStreamData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceStreamData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceVirtualRange struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceVirtualRange struct, Size uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type ResourceVirtualRange struct`.
- sanitizer: since date unknown for `pkg sanitizer, type Result int32`.
- sanitizer: since date unknown for `pkg sanitizer, type RuntimeAPICBID int32`.
- sanitizer: since date unknown for `pkg sanitizer, type StreamHandle uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type Subscriber uintptr`.
- sanitizer: since date unknown for `pkg sanitizer, type SynchronizeData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type SynchronizeData struct, GreenContext GreenContext`.
- sanitizer: since date unknown for `pkg sanitizer, type SynchronizeData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type SynchronizeData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type SynchronizeData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type UvmData struct, Address uint64`.
- sanitizer: since date unknown for `pkg sanitizer, type UvmData struct, Context driver.Context`.
- sanitizer: since date unknown for `pkg sanitizer, type UvmData struct, HStream StreamHandle`.
- sanitizer: since date unknown for `pkg sanitizer, type UvmData struct, Stream driver.Stream`.
- sanitizer: since date unknown for `pkg sanitizer, type UvmData struct, Visibility MemoryVisibility`.
- sanitizer: since date unknown for `pkg sanitizer, type UvmData struct`.
- sanitizer: since date unknown for `pkg sanitizer, type WarpgroupMMAAsyncFlags int32`.

## History coverage Notes

These source baselines identify the headers used by the recipes. They are not runtime admission floors, API introduction dates or device qualification. Historical chronology is deferred for the packages below.

### cublas

Source baseline: cuBLAS 13.10.0 build 20 (CUBLAS_VER_* in cublas/cublas_api.h, CUDA 13.5 headers).

Note: Per-release API history is deferred. The typed inventory is the exported API generated from the headers listed below; it gives no CUDA release in which an API was introduced, deprecated or removed, and no oldest compatible runtime.

- `cublas/cublas_api.h`: SHA256 `1c98178eae8101e2e8d8d34c9a1c21aa1907d6f51de2e4de12086f34c3ad6c51`.

### cublaslt

Source baseline: cuBLASLt from cuBLAS 13.10.0 build 20 (CUBLAS_VER_* in cublas/cublas_api.h, CUDA 13.5 headers).

Note: Per-release API history is deferred. The typed inventory is the exported API generated from the headers listed below; it gives no CUDA release in which an API was introduced, deprecated or removed, and no oldest compatible runtime.

- `cublas/cublasLt.h`: SHA256 `95268583832b0da6daaa7a7fb2c4d6c560d15e5fe5ea77f3f4ff715125452ab4`.
- `cublas/cublas_api.h`: SHA256 `1c98178eae8101e2e8d8d34c9a1c21aa1907d6f51de2e4de12086f34c3ad6c51`.

### cublasmp

Source baseline: cuBLASMp 0.10.0 (CUBLASMP_VER_* in cublasmp.h; vendor archive 0.10.0.3695).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-cublasmp/headers/cublasmp.h`: SHA256 `024414f9be9a4c2b98c18ea7160a071939882b850209674505f8f51a8a594a7e`.

### cudensitymat

Source baseline: cuDensityMat 0.6.0 (CUDENSITYMAT_* in cudensitymat.h; cuQuantum 26.06.0.17).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-cudensitymat/headers/cudensitymat.h`: SHA256 `50625556ef18505d3a9c427b01491952eeeecbd7440061f1b8d12f6c4885ae59`.

### cudnn

Source baseline: cuDNN 9.20.0 (CUDNN_* in libcudnn/cudnn_version_v9.h; vendor archive 9.20.0.48).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `libcudnn/cudnn_version_v9.h`: SHA256 `8d79398cefba20da6ca84b9b9c3160490373709b4bc940893695a2b7bc2a9528`.
- `libcudnn/cudnn_graph_v9.h`: SHA256 `75a70552a07660d25ad900dd45f180ec557965fd41433be8723bbd4c64337308`.

### cudss

Source baseline: cuDSS 0.8.0 (CUDSS_VERSION_* in cudss.h; vendor archive 0.8.0.10).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-cudss/headers/cudss.h`: SHA256 `d328a3bec10ad702174c61c7701daada7aa78db3bda265b30751ff485de62b50`.

### cusolver

Source baseline: cuSOLVER 12.4.1 build 2 (CUSOLVER_VER_* in cusolver/cusolver_common.h, CUDA 13.5 headers).

Note: Per-release API history is deferred. The typed inventory is the exported API generated from the headers listed below; it gives no CUDA release in which an API was introduced, deprecated or removed, and no oldest compatible runtime.

- `cusolver/cusolverDn.h`: SHA256 `36e07e3f13add9d18bb7e2adaea8d2a871e4c5c113afb994a170517cfde5f344`.
- `cusolver/cusolver_common.h`: SHA256 `ac8a34f028c0def666776b69b7416b01444a944170b885a88ebcb9c36e7c9e76`.

### cusolvermp

Source baseline: cuSOLVERMp 0.9.1 (CUSOLVERMP_VER_* in cusolverMp.h; vendor archive 0.9.1.9318).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-cusolvermp/headers/cusolverMp.h`: SHA256 `a5f235a0a357b018abe65718bb9eb766e14bff2febffcf4ea971d372aa89acaa`.

### custatevec

Source baseline: cuStateVec 1.14.0 (CUSTATEVEC_VER_* in custatevec.h; cuQuantum 26.06.0.17).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-custatevec/headers/cuquantum/custatevec.h`: SHA256 `9e1652e39be74c2af0fc8015d23678362273aecb0a0ef59924dcb6659180c40c`.

### cutensor

Source baseline: cuTENSOR 2.7.0 (CUTENSOR_* in libcutensor/cutensor.h).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `libcutensor/cutensor.h`: SHA256 `edebfe038e91ce0c662a60e85f22e555bb2dec8d662f71f32491a33736cdf62c`.

### cutensornet

Source baseline: cuTensorNet 2.13.0 (CUTENSORNET_* in cutensornet.h; cutensornet-cu13 2.13.0 wheel).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-cutensornet/headers/cuquantum/cutensornet.h`: SHA256 `f70f31595c3c7b44682a7e4bdcd468504615983a4ec628f519cf18f0036a4687`.

### dcgm

Source baseline: DCGM 4.7.0 (datacenter-gpu-manager-4-dev 4.7.0-2 package).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `usr/include/datacenter-gpu-manager-4/dcgm_agent.h`: SHA256 `0a50783e3f87ac7ecfd5f9b0b6690ff74e7eff9b12ea6c3c192c6af8bea58484`.
- `usr/include/datacenter-gpu-manager-4/dcgm_structs.h`: SHA256 `b990e2707e57cbe0ad1480cb7cfa5ce9b3505a20867a79bdf5446de5b6c7b7ec`.

### fabricmanager

Source baseline: Fabric Manager headers from cuda-headers; the release is not recorded.

Note: Per-release API history is deferred. The typed inventory is the exported API generated from the headers listed below; it gives no CUDA release in which an API was introduced, deprecated or removed, and no oldest compatible runtime. The header carries no version macro and its vendor archive was not recorded, so no release is claimed.

- `fabricmanager/nv_fm_agent.h`: SHA256 `782af92a96b8395f4bc28363574900b7aef3b400933197820edce2976e46d049`.

### gdrcopy

Source baseline: GDRCopy 2.6 (GDR_API_*_VERSION in gdrapi.h; NVIDIA/gdrcopy revision 93c606bbcaa10457cbbab93163aa446d902b983d).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-gdrcopy/headers/gdrapi.h`: SHA256 `d10ebb8e963fab356ee2fc9841721743dc948f28d4056e40aae5661c510d9dc8`.

### nccl

Source baseline: NCCL 2.31.2 (NCCL_MAJOR/MINOR/PATCH in pinned/nccl/2.31.2-1/nccl.h).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `pinned/nccl/2.31.2-1/nccl.h`: SHA256 `e80038b44f95d81cad88205e580e2b746bf5946e150697c8a9859a308f097382`.

### ncclep

Source baseline: NCCL EP 0.2.0 (NCCL_EP_* in nccl_ep.h; NVIDIA/nccl-extensions revision 850d97a66ab6882ed0fca3856ce620f0d0ed7f93).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nccl-extensions/headers/nccl_ep/nccl_ep.h`: SHA256 `a9b23b78db72c5973b3ff79be2658f95c000cf31aa759e94599a1b349e09b208`.
- `cmd/gen-nccl-extensions/headers/nccl_ep/ep_enums.h`: SHA256 `8c0ed44272623923a8bc018423ca93fdb9e27cb5da3ca2c345a5ce7c9bfb32fe`.

### ncclll

Source baseline: ll_buffer.h from the low-latency-nccl fork, commit 5357eff325eddf978137de7140195a5568fa8a11; no release.

Note: Per-release API history is deferred. The typed inventory is the exported API generated from the headers listed below; it gives no CUDA release in which an API was introduced, deprecated or removed, and no oldest compatible runtime. The header is an unmerged contribution, not part of any NCCL or nccl-extensions release.

- `cmd/gen-nccl-extensions/headers/nccl_ll/ll_buffer.h`: SHA256 `40d79a8ff5cbd9f48ac067d66459ae6eed2e2ecd9c385005c04126492d0fdbc2`.

### ncclm2n

Source baseline: NCCL M2N 0.2.0 (NCCL_M2N_* in nccl_m2n.h; NVIDIA/nccl-extensions revision 850d97a66ab6882ed0fca3856ce620f0d0ed7f93).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nccl-extensions/headers/nccl_m2n/nccl_m2n.h`: SHA256 `2ea1e425de4a2a4698407341d476771c2049882a624d5ae567a36c119d8c6e58`.

### nscq

Source baseline: NSCQ 2.0.0 (NSCQ_API_VERSION_CODE in nscq.h; NVIDIA/DCGM v4.6.1 revision 64df9f894541e426e416131a9820cae97aa4dd81).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nscq/headers/include/nscq.h`: SHA256 `b6e58883999cae5e5f2887d1051eca3c81cff288b56833842527a993edcd9f55`.
- `cmd/gen-nscq/headers/include/path.h`: SHA256 `49a4c2d187b02ad3ab08df019e14c2da31ccf7b16c9f4ff950e6dbccd69d93a2`.

### nvcomp

Source baseline: nvCOMP 5.3.0 build 16 (NVCOMP_VER_* in nvcomp/version.h; vendor archive 5.3.0.16).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nvcomp/headers/nvcomp.h`: SHA256 `245c6c5e22d88a64ac0d678e75d6aa8cca5b71f37d97aba88a04931bf9610c0d`.
- `cmd/gen-nvcomp/headers/nvcomp/version.h`: SHA256 `f017fbe17b7d72338064cb7d546fca361fb9f73e7a51cd5abe2a99a73ba036a8`.

### nvdec

Source baseline: NVDEC API 13.1 (NVDECAPI_*_VERSION in dynlink_cuviddec.h; nv-codec-headers n13.1.15.0).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nvcodec/headers/dynlink_cuviddec.h`: SHA256 `0d9f490e8699a2e000904275d9e380e7ee9945e5717b95f920358013153c6377`.

### nvenc

Source baseline: NVENC API 13.0 (NVENCAPI_*_VERSION in nvEncodeAPI.h; nv-codec-headers n13.0.19.0).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nvcodec/headers/nvenc-13.0/nvEncodeAPI.h`: SHA256 `4fe4094541ef0f8a13249d97a8692dc5f835a6e9dd42eeadb3e2f7321d54dc7e`.

### nvjpeg2k

Source baseline: nvJPEG2000 0.11.0 build 51 (NVJPEG2K_VER_* in nvjpeg2k_version.h; vendor archive 0.11.0.51).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nvjpeg2k/headers/nvjpeg2k.h`: SHA256 `f83384fe203c45daa35d2b9f8947d25576eacec0b5459cd158dbe67c083d0c2e`.
- `cmd/gen-nvjpeg2k/headers/nvjpeg2k_version.h`: SHA256 `96f571468a18a17ffaacc572286a2e047a5299bdda4ae720e46a3cfaca98b464`.

### nvshmem

Source baseline: NVSHMEM 3.7.2 (NVSHMEM_VENDOR_* in non_abi/nvshmem_version.h; vendor archive 3.7.2).

Note: Per-release API history is deferred. This library is versioned separately from the CUDA toolkit, so CUDA releases do not date its API. The typed inventory is the exported API generated from the header below; it gives no release in which an API was introduced, deprecated or removed, and no oldest compatible library version.

- `cmd/gen-nvshmem/headers/nvshmem_host.h`: SHA256 `17366838d3b1b0c4b56384135898db0993b1fa3040f94bbfbf1d466497c90692`.
- `cmd/gen-nvshmem/headers/non_abi/nvshmem_version.h`: SHA256 `b0258b4177ccbde6748bad4b968eefc659a1e2553ae61be03ebc4cc7540d919f`.

