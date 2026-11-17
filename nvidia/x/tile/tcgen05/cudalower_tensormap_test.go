package tcgen05

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"os"

	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// tensorMapDriver stands in for the parts of cuda.h and the CUDA runtime
// that tensorMapEncode uses, so that it compiles and runs on the host. The
// tmap_ variables are what the lookup and the encoder answer. The lookup
// hands out the encoder and reports success even when it returns an error
// or a failed query, and the encoder writes its arguments to the map: only
// the checks of eg_tmap_encode_2d stand between a failure and a map.
const tensorMapDriver = `
typedef int CUresult;
constexpr CUresult CUDA_SUCCESS = 0;
typedef unsigned long long cuuint64_t;
typedef unsigned int cuuint32_t;
struct CUtensorMap { cuuint64_t opaque[16]; };
enum CUtensorMapDataType { CU_TENSOR_MAP_DATA_TYPE_UINT8 = 1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 2 };
enum CUtensorMapInterleave { CU_TENSOR_MAP_INTERLEAVE_NONE };
enum CUtensorMapSwizzle { CU_TENSOR_MAP_SWIZZLE_NONE = 1, CU_TENSOR_MAP_SWIZZLE_128B = 2 };
enum CUtensorMapL2promotion { CU_TENSOR_MAP_L2_PROMOTION_NONE = 1, CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 2 };
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE };
enum cudaDriverEntryPointQueryResult { cudaDriverEntryPointSuccess, cudaDriverEntryPointSymbolNotFound };
constexpr unsigned cudaEnableDefault = 0;
constexpr cudaError_t cudaErrorNotSupported = 801;

static cudaError_t tmap_lookup = cudaSuccess;
static cudaDriverEntryPointQueryResult tmap_query = cudaDriverEntryPointSuccess;
static bool tmap_null = false;
static CUresult tmap_result = CUDA_SUCCESS;

static CUresult tmap_encode(CUtensorMap* map, CUtensorMapDataType type, cuuint32_t rank, void* base, const cuuint64_t* dims, const cuuint64_t* strides,
                            const cuuint32_t* box, const cuuint32_t* elem, CUtensorMapInterleave, CUtensorMapSwizzle swizzle,
                            CUtensorMapL2promotion promotion, CUtensorMapFloatOOBfill) {
    if (tmap_result != CUDA_SUCCESS) return tmap_result;
    *map = CUtensorMap{{(cuuint64_t)type, rank, (cuuint64_t)(uintptr_t)base, dims[0], dims[1], strides[0], box[0], box[1], elem[0], elem[1],
                        (cuuint64_t)swizzle, (cuuint64_t)promotion}};
    return CUDA_SUCCESS;
}

static cudaError_t cudaGetDriverEntryPointByVersion(const char* name, void** fn, unsigned version, unsigned flags, cudaDriverEntryPointQueryResult* q) {
    (void)version; (void)flags;
    *fn = tmap_null || std::strcmp(name, "cuTensorMapEncodeTiled") != 0 ? nullptr : (void*)tmap_encode;
    *q = tmap_query;
    return tmap_lookup;
}
`

// tensorMapProbe calls eg_tmap_encode_2d through each failure and then
// twice with success, and records what it returned and encoded.
const tensorMapProbe = `
static bool tmap_is(const CUtensorMap& m, std::initializer_list<cuuint64_t> want) {
    size_t i = 0;
    for (cuuint64_t w : want)
        if (m.opaque[i++] != w) return false;
    return true;
}

static void tmap_probe(uint32_t* status) {
    static unsigned char buf[64];
    const cuuint64_t base = (cuuint64_t)(uintptr_t)buf;
    CUtensorMap m = {};

    tmap_lookup = cudaErrorInvalidConfiguration;
    status[0] = eg_tmap_encode_2d(&m, buf, 1, 512, 32, 512, 256, 32, false, false);
    tmap_lookup = cudaSuccess;

    tmap_query = cudaDriverEntryPointSymbolNotFound;
    status[1] = eg_tmap_encode_2d(&m, buf, 1, 512, 32, 512, 256, 32, false, false);
    tmap_query = cudaDriverEntryPointSuccess;

    tmap_null = true;
    status[2] = eg_tmap_encode_2d(&m, buf, 1, 512, 32, 512, 256, 32, false, false);
    tmap_null = false;

    tmap_result = 1;
    status[3] = eg_tmap_encode_2d(&m, buf, 1, 512, 32, 512, 256, 32, false, false);
    tmap_result = CUDA_SUCCESS;

    status[4] = eg_tmap_encode_2d(&m, buf, 1, 512, 32, 512, 256, 32, false, false);
    status[5] = tmap_is(m, {CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, 512, 32, 512, 256, 32, 1, 1,
                            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE});
    status[6] = eg_tmap_encode_2d(&m, buf, 2, 4096, 16, 8192, 64, 16, true, true);
    status[7] = tmap_is(m, {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, 4096, 16, 8192, 64, 16, 1, 1,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B});
}
`

// TestTensorMapEncode runs the device's tensor map encoder on the host
// against a driver that fails on demand. A failed lookup, a driver without
// the entry point and a refused map must each come back as an error, and
// the encoder with any one of its checks removed must not pass.
func TestTensorMapEncode(t *testing.T) {
	want := []uint32{9, 801, 801, 1, 0, 1, 0, 1}
	probe := func(t *testing.T, encode string) ([]uint32, error) {
		t.Helper()
		p := cudahostemu.Program{
			Source:  "#include <cstring>\n#include <initializer_list>\n" + tensorMapDriver + encode + tensorMapProbe,
			Launch:  "tmap_probe(status)",
			Buffers: []cudahostemu.Buffer{{Name: "status", CType: "uint32_t", Data: make([]byte, 4*len(want))}},
			Flags:   strings.Fields(os.Getenv("EG_EMU_FLAGS")),
		}
		res, err := cudahostemu.Run(t.Context(), t.TempDir(), p)
		if errors.Is(err, cudahostemu.ErrNoCompiler) {
			t.Skip("no host C++ compiler; tensor map encoder not run")
		}
		if err != nil {
			return nil, err
		}
		return bytesU32(res["status"]), nil
	}
	got, err := probe(t, tensorMapEncode)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("probe = %v, want %v", got, want)
	}

	for _, tt := range []struct{ name, old, new string }{
		{"lookup error ignored", "        if (err != cudaSuccess) return err;\n", "        (void)err;\n"},
		{"query result ignored", "q != cudaDriverEntryPointSuccess || !fn", "!fn"},
		{"null entry point called", "q != cudaDriverEntryPointSuccess || !fn", "q != cudaDriverEntryPointSuccess"},
		{"encode result ignored", "    if (r != CUDA_SUCCESS) return cudaErrorInvalidValue;\n", "    (void)r;\n"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mut := strings.Replace(tensorMapEncode, tt.old, tt.new, 1)
			if mut == tensorMapEncode {
				t.Fatalf("mutation site %q not found", tt.old)
			}
			got, err := probe(t, mut)
			if err != nil {
				t.Logf("probe failed: %.200s", err)
				return
			}
			if slices.Equal(got, want) {
				t.Errorf("mutation %q went undetected", tt.name)
			}
		})
	}
}
