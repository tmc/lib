package cupti

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unsafe"

	"github.com/tmc/lib/nvidia/internal/cuptiversion"
)

// pcSamplingTypes maps each struct in cupti_pcsampling.h to its Go type.
var pcSamplingTypes = map[string]reflect.Type{
	"CUpti_PCSamplingStallReason":              reflect.TypeFor[PCSamplingStallReason](),
	"CUpti_PCSamplingPCData":                   reflect.TypeFor[PCSamplingPCData](),
	"CUpti_PCSamplingData":                     reflect.TypeFor[PCSamplingData](),
	"CUpti_PCSamplingConfigurationInfo":        reflect.TypeFor[PCSamplingConfigurationInfo](),
	"CUpti_PCSamplingConfigurationInfoParams":  reflect.TypeFor[PCSamplingConfigurationInfoParams](),
	"CUpti_PCSamplingGetDataParams":            reflect.TypeFor[PCSamplingGetDataParams](),
	"CUpti_PCSamplingEnableParams":             reflect.TypeFor[PCSamplingEnableParams](),
	"CUpti_PCSamplingDisableParams":            reflect.TypeFor[PCSamplingDisableParams](),
	"CUpti_PCSamplingStartParams":              reflect.TypeFor[PCSamplingStartParams](),
	"CUpti_PCSamplingStopParams":               reflect.TypeFor[PCSamplingStopParams](),
	"CUpti_PCSamplingGetNumStallReasonsParams": reflect.TypeFor[PCSamplingGetNumStallReasonsParams](),
	"CUpti_PCSamplingGetStallReasonsParams":    reflect.TypeFor[PCSamplingGetStallReasonsParams](),
	"CUpti_GetSassToSourceCorrelationParams":   reflect.TypeFor[GetSassToSourceCorrelationParams](),
	"CUpti_GetCubinCrcParams":                  reflect.TypeFor[GetCubinCrcParams](),
}

// pcSamplingConsts maps each enumerator and numeric macro in
// cupti_pcsampling.h to its Go constant.
var pcSamplingConsts = map[string]int64{
	"CUPTI_STALL_REASON_STRING_SIZE":                                              StallReasonStringSize,
	"CUPTI_PC_SAMPLING_COLLECTION_MODE_INVALID":                                   int64(PcSamplingCollectionModeInvalid),
	"CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS":                                int64(PcSamplingCollectionModeContinuous),
	"CUPTI_PC_SAMPLING_COLLECTION_MODE_KERNEL_SERIALIZED":                         int64(PcSamplingCollectionModeKernelSerialized),
	"CUPTI_PC_SAMPLING_OUTPUT_DATA_FORMAT_INVALID":                                int64(PcSamplingOutputDataFormatInvalid),
	"CUPTI_PC_SAMPLING_OUTPUT_DATA_FORMAT_PARSED":                                 int64(PcSamplingOutputDataFormatParsed),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_INVALID":                           int64(PcSamplingConfigurationAttrTypeInvalid),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD":                   int64(PcSamplingConfigurationAttrTypeSamplingPeriod),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON":                      int64(PcSamplingConfigurationAttrTypeStallReason),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE":               int64(PcSamplingConfigurationAttrTypeScratchBufferSize),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE":              int64(PcSamplingConfigurationAttrTypeHardwareBufferSize),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE":                   int64(PcSamplingConfigurationAttrTypeCollectionMode),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL":         int64(PcSamplingConfigurationAttrTypeEnableStartStopControl),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_OUTPUT_DATA_FORMAT":                int64(PcSamplingConfigurationAttrTypeOutputDataFormat),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER":              int64(PcSamplingConfigurationAttrTypeSamplingDataBuffer),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_WORKER_THREAD_PERIODIC_SLEEP_SPAN": int64(PcSamplingConfigurationAttrTypeWorkerThreadPeriodicSleepSpan),
	"CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_FORCE_INT":                         int64(PcSamplingConfigurationAttrTypeForceInt),
}

// pcSamplingUnprobed lists the admitted versions with no layout record, and
// why. Every other admitted version needs a record.
var pcSamplingUnprobed = map[uint32]string{
	130200: "no toolkit on the measured hosts reports 130200; it was admitted as the version the bindings were once generated from",
}

// A pcLayoutField is one field line of a layout record.
type pcLayoutField struct {
	name         string
	offset, size uintptr
}

// A pcLayoutRecord is one file written by internal/cmd/cuptilayout.
type pcLayoutRecord struct {
	version uint32
	pointer uintptr
	consts  map[string]int64
	sizes   map[string][2]uintptr // struct name to size, alignment
	fields  map[string][]pcLayoutField
}

func readPCLayoutRecord(path string) (*pcLayoutRecord, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := &pcLayoutRecord{consts: map[string]int64{}, sizes: map[string][2]uintptr{}, fields: map[string][]pcLayoutField{}}
	num := func(s string) (uintptr, error) {
		n, err := strconv.ParseUint(s, 10, 32)
		return uintptr(n), err
	}
	sc := bufio.NewScanner(f)
	for line := 1; sc.Scan(); line++ {
		w := strings.Fields(sc.Text())
		if len(w) == 0 || w[0] == "#" {
			continue
		}
		var err error
		switch {
		case w[0] == "header" || w[0] == "sha256" || w[0] == "path" || w[0] == "cc" || w[0] == "target":
		case w[0] == "pointer" && len(w) == 2:
			r.pointer, err = num(w[1])
		case (w[0] == "const" || w[0] == "enum") && len(w) == 3:
			var v int64
			v, err = strconv.ParseInt(w[2], 10, 64)
			if _, dup := r.consts[w[1]]; dup {
				err = fmt.Errorf("duplicate %s", w[1])
			}
			r.consts[w[1]] = v
		case w[0] == "struct" && len(w) == 4:
			var size, align uintptr
			if size, err = num(w[2]); err == nil {
				align, err = num(w[3])
			}
			r.sizes[w[1]] = [2]uintptr{size, align}
		case w[0] == "field" && len(w) == 5:
			var off, size uintptr
			if off, err = num(w[3]); err == nil {
				size, err = num(w[4])
			}
			r.fields[w[1]] = append(r.fields[w[1]], pcLayoutField{w[2], off, size})
		default:
			err = fmt.Errorf("unrecognized line %q", sc.Text())
		}
		if err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	v, ok := r.consts["CUPTI_API_VERSION"]
	if !ok {
		return nil, fmt.Errorf("%s: no CUPTI_API_VERSION", path)
	}
	delete(r.consts, "CUPTI_API_VERSION")
	r.version = uint32(v)
	return r, nil
}

// check compares the record with the Go types and constants. The record
// lists the header's structs, fields and enumerators, so anything in it that
// has no Go counterpart is a difference too.
func (r *pcLayoutRecord) check() []string {
	var diffs []string
	diff := func(format string, args ...any) { diffs = append(diffs, fmt.Sprintf(format, args...)) }
	if r.pointer != unsafe.Sizeof(uintptr(0)) {
		diff("record pointer size %d, Go %d", r.pointer, unsafe.Sizeof(uintptr(0)))
	}
	for name, want := range pcSamplingConsts {
		if got, ok := r.consts[name]; !ok || got != want {
			diff("%s = %d (present %v), Go constant is %d", name, got, ok, want)
		}
	}
	for name := range r.consts {
		if _, ok := pcSamplingConsts[name]; !ok {
			diff("%s has no Go constant in pcSamplingConsts", name)
		}
	}
	for name := range r.sizes {
		if _, ok := pcSamplingTypes[name]; !ok {
			diff("struct %s has no Go type in pcSamplingTypes", name)
		}
	}
	for name, typ := range pcSamplingTypes {
		size, ok := r.sizes[name]
		if !ok {
			diff("struct %s is not in the record", name)
			continue
		}
		if size[0] != typ.Size() || size[1] != uintptr(typ.Align()) {
			diff("%s: size %d align %d, Go %s has size %d align %d", name, size[0], size[1], typ, typ.Size(), typ.Align())
		}
		top := map[string]pcLayoutField{}
		for _, f := range r.fields[name] {
			if parent, _, nested := strings.Cut(f.name, "."); nested {
				// A member of a union the Go type holds as raw words.
				if p, ok := top[parent]; !ok || f.offset < p.offset || f.offset+f.size > p.offset+p.size {
					diff("%s.%s at %d+%d is outside %s", name, f.name, f.offset, f.size, parent)
				}
				continue
			}
			top[f.name] = f
		}
		for i := range typ.NumField() {
			gf := typ.Field(i)
			if gf.Name == "_" {
				continue
			}
			cname := cFieldName(gf.Name)
			cf, ok := top[cname]
			if !ok {
				diff("%s: Go field %s has no C field %s", name, gf.Name, cname)
				continue
			}
			delete(top, cname)
			if cf.offset != gf.Offset || cf.size != gf.Type.Size() {
				diff("%s.%s at %d+%d, Go %s.%s at %d+%d", name, cname, cf.offset, cf.size, typ, gf.Name, gf.Offset, gf.Type.Size())
			}
		}
		for cname := range top {
			diff("%s.%s has no Go field", name, cname)
		}
	}
	slices.Sort(diffs)
	return diffs
}

// cFieldName returns the C spelling of a generated Go field name: the
// generator only capitalizes the first letter.
func cFieldName(goName string) string {
	r := []rune(goName)
	r[0] = unicode.ToLower(r[0])
	return string(r)
}

func readPCLayoutRecords(t *testing.T) map[uint32]*pcLayoutRecord {
	t.Helper()
	paths, err := filepath.Glob("testdata/pcsamplinglayout/*.txt")
	if err != nil {
		t.Fatal(err)
	}
	records := map[uint32]*pcLayoutRecord{}
	for _, path := range paths {
		r, err := readPCLayoutRecord(path)
		if err != nil {
			t.Fatal(err)
		}
		if want := fmt.Sprintf("%d.txt", r.version); filepath.Base(path) != want {
			t.Errorf("%s records CUPTI_API_VERSION %d, want file name %s", path, r.version, want)
		}
		records[r.version] = r
	}
	return records
}

// TestPCSamplingLayoutRecords checks the Go PC-sampling types against the
// layout the C compiler measured for each admitted CUPTI version.
//
// The records are for aarch64-linux-gnu. The structs hold only fixed-width
// integers, size_t and pointers, so the same numbers hold on every LP64
// target, and the comparison is skipped elsewhere.
func TestPCSamplingLayoutRecords(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) != 8 {
		t.Skip("64-bit layout")
	}
	records := readPCLayoutRecords(t)
	if len(records) == 0 {
		t.Fatal("no layout records")
	}
	for version, r := range records {
		if len(r.sizes) == 0 || len(r.fields) == 0 {
			t.Errorf("record %d measures no structs", version)
		}
		for _, d := range r.check() {
			t.Errorf("CUPTI %d: %s", version, d)
		}
	}
}

// TestPCSamplingAdmittedVersionsHaveRecords ties the version table to the
// records: a version is admitted for PC sampling only with a measured
// layout, and a record for a version the table does not admit is evidence
// nobody is using.
func TestPCSamplingAdmittedVersionsHaveRecords(t *testing.T) {
	records := readPCLayoutRecords(t)
	admitted := cuptiversion.Versions(cuptiversion.PCSamplingQuery)
	for _, v := range cuptiversion.Versions(cuptiversion.PCSampling) {
		if !slices.Contains(admitted, v) {
			t.Errorf("CUPTI %d is admitted for collection but not for queries", v)
		}
	}
	if len(admitted) == 0 {
		t.Fatal("no admitted versions")
	}
	for _, v := range admitted {
		_, probed := records[v]
		reason, exempt := pcSamplingUnprobed[v]
		switch {
		case probed && exempt:
			t.Errorf("CUPTI %d has a layout record and an exemption (%s)", v, reason)
		case !probed && !exempt:
			t.Errorf("CUPTI %d is admitted for PC sampling with no layout record in testdata/pcsamplinglayout", v)
		}
	}
	for v := range records {
		if !slices.Contains(admitted, v) {
			t.Errorf("layout record for CUPTI %d, which the table does not admit", v)
		}
	}
	for v := range pcSamplingUnprobed {
		if !slices.Contains(admitted, v) {
			t.Errorf("exemption for CUPTI %d, which the table does not admit", v)
		}
	}
	if _, ok := records[ApiVersion]; !ok {
		t.Errorf("no layout record for ApiVersion %d, the version these types were generated from", ApiVersion)
	}
	if _, ok := PCSamplingReasonLayoutFor(ApiVersion); !ok {
		t.Errorf("PCSamplingReasonLayoutFor(ApiVersion = %d) refuses the generated version", ApiVersion)
	}
}
