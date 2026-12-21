// Cudabind generates Go bindings for the kernels of a CUDA C++ source file.
//
// Usage:
//
//	cudabind [flags] file.cu
//
// To inspect a translation unit without generating files, run
//
//	cudabind -list -json file.cu
//
// Each row describes one package declaration in clang traversal order,
// including redeclarations, followed by any requested specializations.
// File names are relative to the package directory. Selected reports
// the effect of -kernels, -globals and -instantiate before Go type
// checks or device compilation. Templates are selected through their
// specialization rows. Omit -json for a text listing.
//
// Cudabind parses the file with libclang in CUDA mode and writes a Go file
// that embeds the source and the headers it includes, compiles them with
// NVRTC when loaded, and has a typed method for each __global__ or
// __tile_global__ function and a getter and setter for each __device__ or
// __constant__ variable.
// It is meant for go:generate, run in the package directory:
//
//	//go:generate go run github.com/tmc/lib/nvidia/x/cmd/cudabind -type vecModule -I shim -std c++20 vec.cu
//
// Generated code names the embedded program relative to the virtual root /
// so that vec.cu appears as /vec.cu in diagnostics and __FILE__.
//
// For a SIMT kernel
//
//	__global__ void step(Env* envs, const float* actions, int n)
//
// the module type gets the method
//
//	func (m *vecModule) step(stream *cuda.Stream, grid, block [3]uint32,
//		envs cuda.Slice[env], actions cuda.Slice[float32], n int32) error
//
// For a CUDA 13.5 TileIR kernel
//
//	__tile_global__ void gemm(const float* a, const float* b, float* c, int n)
//
// the module type gets a grid-only launch method (no SIMT block parameter;
// launches with block = [3]uint32{1, 1, 1} under TileIR grid semantics):
//
//	func (m *tileModule) gemm(stream *cuda.Stream, grid [3]uint32,
//		a cuda.Slice[float32], b cuda.Slice[float32], c cuda.Slice[float32], n int32) error
//
// C types map to Go types as follows. Integer and floating-point types map
// to the Go types of the same size. __half, __nv_bfloat16 and other 16-bit
// floating-point types map to uint16. A pointer parameter is a
// [cuda.Slice] of its element type, void* a Slice[byte] and T** a
// Slice[driver.DevicePtr]; a pointer field is a driver.DevicePtr. A struct
// declared in the package directory maps to a generated Go struct of the
// same layout, named by -prefix and the C name, with fields named in
// CamelCase. A struct from a toolkit header maps by its shape: uint4 to
// [4]uint32, __nv_bfloat162 to [2]uint16, anything else to an array of its
// bytes. Unions and structs with bit-fields also map to arrays of bytes.
// For a union with a named unsigned integer array covering every byte,
// -union Table.words selects that member for the Go struct and ABI checks.
// The caller must use that representation when populating the union.
//
// Kernels and __device__ or __constant__ variables with C++ or internal
// linkage are bound by their NVRTC name expressions.
// Cudabind rejects overloaded kernels. Function templates are skipped with a
// warning unless instantiated explicitly with -instantiate or a
// "// cudabind:instantiate [alias =] tmpl<args...>" directive (or called from
// an extern "C" shim kernel). For a __global__ or __tile_global__ template,
// cudabind checks the concrete specialization with libclang, preserves its
// parameter names and launch contracts, and binds its NVRTC name expression
// under the Go method named by alias. For a __device__ template with void
// return type, cudabind synthesizes an extern "C" __global__ wrapper into the
// compiled translation unit.
//
// The constants of an enum declared in the package directory become Go
// constants, named like structs: with -prefix p, BREAKOUT_STATE_GROUPS is
// pBreakoutStateGroups and geom::Side::LEFT is pGeomSideLeft. Parameters and
// fields of enum type have the Go integer type of its size. Object-like
// macros defined in the package directory that clang evaluates to a number
// become constants too, with the value they have at the end of the file;
// -macros selects which.
//
// Clang supplies the sizes and field offsets. Where Go would place a field
// earlier than C does, as it does after a uint4, which C aligns to 16
// bytes, the Go struct gets explicit padding. The generated file asserts
// every size and offset at compile time, and a generated test compiles the
// source with NVRTC and checks them, and the constants, against the device
// compiler.
//
// # Launch contracts
//
// Generated launch methods check nonempty slice storage and the declared C
// pointee alignment through x/cuda/kernel's alignment rule. They also check
// nonzero geometry, block dimensions, device and kernel thread limits, and
// dynamic plus static shared memory against the device's reported opt-in
// maximum. On SIMT kernels marked with -shared (by name, *, auto detection of
// extern __shared__, or a "// cudabind:shared" comment), launch methods
// automatically raise CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES when
// sharedBytes exceeds the kernel's configured default, caching the configured
// high-water mark per function so repeated launches incur no extra driver calls.
//
// Declare argument relationships in the kernel's immediately preceding comment:
//
//	// copy writes n elements.
//	// cudabind: len(out) >= n
//	// cudabind: grid.x * block.x >= n
//	__global__ void copy(float* out, int n);
//
// A contract compares nonnegative integer expressions with >= or ==. Expressions
// support integer parameters, len(slice), grid.x/y/z, block.x/y/z, sharedBytes,
// integer literals, parentheses, addition and multiplication. Arithmetic is
// checked for overflow. On __tile_global__ kernels, block.x/y/z are rejected
// because TileIR kernels have no user-specified SIMT block dimensions; grid.x/y/z,
// len(slice), and integer parameters remain supported, and launch checks verify
// nonzero grid dimensions, nonempty slice storage, and pointer alignment while
// skipping SIMT block-dimension and thread-limit checks. Missing parameters,
// unsupported expressions and malformed
// declarations fail generation. Limits are 32 contracts, 1024 bytes per expression
// and nesting depth 16. Empty slices are refused even when a count is zero; use a
// caller-side zero-work branch. SetLaunchChecks(false) explicitly disables these
// checks; they are enabled by default. Module and stream lifetime checks remain.
// Distinct contract sets on redeclarations are refused; put the contracts on one
// declaration. A parameter named sharedBytes cannot be used as an integer count
// in a contract because that name denotes the launch's shared-memory byte count.
//
// # ABI witnesses
//
// The generated tests append witness kernels to the same compile helper as the
// bound kernels, using the same source, embedded headers, defines and options.
// Under -output=ptx-tileir (mixed SIMT and TileIR), SIMT ABI witness tests are
// retained using nvrtc.OutputPTXTileIR (--enable-tile). Under pure
// -output=tileir (--tile-only), no SIMT __global__ witness kernels are appended;
// instead the generated test emits compile-time size, offset, alignment, and
// static_assert checks compatible with --tile-only.
// Device readback supplies aggregate sizes, field offsets and widths, declared
// C alignments, and sentinel parameter bytes. Sizes and offsets are compared to
// actual Go values. Alignment is compared to the binding's kernel.Schema
// alignment, not Go allocation alignment: a padded uint4 mirror can have Go
// storage alignment 4 and declared CUDA ABI alignment 16. A slice of that mirror
// still requires a 16-byte-aligned device address.
//
// Records with named field offsets must have standard layout. The default
// witness measures addresses in a trivially default constructible, trivially
// copyable object. With -device-only it uses CCCL offsetof instead. Records
// passed by value or bound as globals must still be trivially copyable.
//
// Sentinel tests exclude record padding, whose value C does not specify.
// The Padding field lists zero-based indices in the Observed and Expected
// arrays that are excluded from comparison. Size words are always checked.
// Opaque
// unions, bit-field records and opaque toolkit mappings passed by value are
// refused; pointers to them
// remain supported. Witnesses are bounded to 64 parameters, 4096 bytes per
// parameter and 16384 output words. The witness establishes ABI agreement only,
// not kernel semantics, device allocation alignment or application correctness.
// An embedded source digest check separately refuses stale generated sources.
// Each sentinel launch first validates layout and parameter widths from its own
// compiled module, so a wider stale C parameter is refused before host marshalling.
// For SIMT modules, Test<Type>CubinVet compiles one physical CUBIN for
// both the Cudavet and SASSDeterminism subtests. They run
// static CUBIN checks (.nv.info parameter ABI, target compatibility, static resource
// limits, register bounds, async-copy waits, shared-memory bounds, and CTA
// barriers) and SASS determinism checks (refusing floating-point global atomics
// unless allowlisted by -allow-fp-atomic or "// cudabind:allow-fp-atomic", and
// refusing grid-size-tainted floating-point reductions).
// Device tests require CUDABIND_NATIVE=1 and an inherited gpu-lock lease. Without
// that opt-in the generated device tests skip before initializing CUDA.
//
// # Provenance
//
// Generated module types expose ModuleHash and Provenance, recording the
// embedded source, projected device input, clang target, include order,
// C++ standard, -D defines, ordered -nvrtc-flag compiler flags, and bound
// kernels and globals under a
// deterministic SHA-256 module digest verified on the host by Test<Type>Provenance.
// This digest describes generation inputs. The native audit also records the
// NVRTC compilation key and the digest of the physical CUBIN.
//
// With -device-only, a preliminary clang parse locates included files and
// CUDA declarations, including attributes supplied by macros. A lexical
// filter removes host code. The generated loader checks the original
// files and blanks the recorded byte ranges, preserving line numbers.
// NVRTC needs the CUDA CCCL headers. The loader forwards common C headers
// to cuda/std and provides std::is_same_v for C++17 type_traits users.
// This supports a subset of the host standard library.
//
// The generated names are unexported when the -type name is. Each binding
// in a package needs its own -type, and its own -prefix if two bindings
// declare C types of the same name.
//
// The flags are:
//
//	-build expr      Go build constraint for bindings and tests (for example, !cgo)
//	-list            list CUDA declarations and requested specializations
//	-json            print the list as a JSON array
//	-type name       Go type of the loaded module (required unless -list)
//	-prefix p        prefix of the Go names of C structs
//	-o file          output file (default file.cu.gen.go)
//	-output format   NVRTC output format: auto, ptx, cubin, tileir, or ptx-tileir (default auto)
//	-tile            enable CUDA 13.5 TileIR compilation; with -output=auto resolves to
//	                 ptx-tileir when any SIMT (__global__) kernel is bound and tileir when
//	                 only __tile_global__ kernels are bound (conflicts with -output=ptx/cubin)
//	-cuptitest       emit a companion <outbase>_cuptitest_test.go with an offline
//	                 SyntheticSession protocol-wiring attribution test and a live GPU
//	                 node-mode CUDA Graph attribution test (DisableGraphNodeTracking: false,
//	                 RequireGraphNodeAttribution: true) plus IKET and golden .pprof hooks
//	-I dir                   include directory, repeatable
//	-D name[=value]          macro definition, repeatable
//	-nvrtc-flag flag         NVRTC compiler flag (such as --use_fast_math), repeatable
//	-nullable kernel.param   allow a null pointer of length zero, repeatable
//	-union Type.member       mirror a union by its full-size unsigned array, repeatable
//	-instantiate [a=]t<args> C++ template specialization to bind, repeatable
//	-std std                 C++ standard, such as c++20
//	-default-device          compile unannotated functions as device functions
//	-device-only             elide host-only includes, functions, records, and globals
//	                         in memory before parse and NVRTC compile while embedding
//	                         verbatim source files
//	-kernels a,b             kernels to bind, or none for only -instantiate (default all)
//	-globals a,b             variables to bind, or none (default all)
//	-macros a,b              macros to bind, or none (default all that are numbers)
//	-shared a,b              kernels taking dynamic shared memory, *, or auto
//	-allow-fp-atomic a,b     kernels allowlisted for SASS floating-point atomics, or *
//	-arch sm_NN              architecture clang parses for (default sm_80)
//	-libclang path           libclang to parse with (default $CUDABIND_LIBCLANG)
//
// The package internal/testvec is a small example of a binding and its use.
//
// Include directories are searched after the toolkit's headers when clang
// parses, so stand-ins for toolkit headers that only NVRTC needs do not
// hide the real ones, and as in-memory headers when NVRTC compiles.
//
// Cudabind needs a libclang whose resource directory has clang's CUDA
// wrapper headers, as a full clang installation does; a libclang package on
// its own may not. CUDA versions newer than the libclang knows are parsed
// as the newest it does, which suffices for declarations. Generation needs
// no GPU and no NVRTC; the generated code needs both.
package main
