package main

import (
	"reflect"
	"testing"
)

func TestParse(t *testing.T) {
	const src = `
#define CUPTI_STALL_REASON_STRING_SIZE 128
#define CUPTI_NOT_A_NUMBER foo
/* typedef struct { int hidden; } Commented; */
typedef enum {
  CUPTI_A = 0, // first
  CUPTI_B = 0x7fffffff,
} CUpti_Mode;
typedef struct PACKED_ALIGNMENT
{
  size_t size;
  char* functionName;
  CUpti_Reason *stallReason;
} CUpti_PC;
typedef struct
{
  CUptiResult status;
  union
  {
    struct
    {
      uint64_t data[3];
    } invalidData;
    struct
    {
      size_t count;
      uint32_t *pIndex;
    } reasonData;
  } attributeData;
  void *tail;
} CUpti_Info;
typedef struct CUpti_Tagged {
  const void* cubin;
} CUpti_Tagged;
`
	got, err := parse(src)
	if err != nil {
		t.Fatal(err)
	}
	want := []decl{
		{name: "", enum: true, names: []string{"CUPTI_STALL_REASON_STRING_SIZE"}},
		{name: "CUpti_Mode", enum: true, names: []string{"CUPTI_A", "CUPTI_B"}},
		{name: "CUpti_PC", names: []string{"size", "functionName", "stallReason"}},
		{name: "CUpti_Info", names: []string{
			"status", "attributeData",
			"attributeData.invalidData", "attributeData.invalidData.data",
			"attributeData.reasonData", "attributeData.reasonData.count", "attributeData.reasonData.pIndex",
			"tail",
		}},
		{name: "CUpti_Tagged", names: []string{"cubin"}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("parse:\n got %+v\nwant %+v", got, want)
	}
}

func TestParseErrors(t *testing.T) {
	for _, src := range []string{
		"typedef struct { int a; ",
		"typedef struct { int a; };",
		"typedef struct { union { int a; }; } T;",
	} {
		if got, err := parse(src); err == nil {
			t.Errorf("parse(%q) = %+v, want error", src, got)
		}
	}
}
