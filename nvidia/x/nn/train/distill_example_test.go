package train_test

import (
	"context"
	"fmt"
	"strings"

	nntrain "github.com/tmc/lib/nvidia/x/nn/train"
)

func ExampleSparseTeacher() {
	c := nntrain.SparseTeacherConfig{Rows: 1, Vocabulary: 3, Retained: 1, Temperature: 1}
	fmt.Println(nntrain.ValidateSparseTeacher(c, []float32{0, 1, 2}, []int32{1}, []float32{2}, []int32{1}))
	// Output: <nil>
}

func ExampleSparseTeacherConfig_Extents() {
	c := nntrain.SparseTeacherConfig{Rows: 2, Vocabulary: 129, Retained: 16, Temperature: 2}
	e, err := c.Extents()
	fmt.Println(e.Logits, e.Targets, e.Stats, err)
	// Output: 258 32 8 <nil>
}
func ExampleValidateSparseTeacher() {
	c := nntrain.SparseTeacherConfig{Rows: 1, Vocabulary: 3, Retained: 1, Temperature: 1}
	fmt.Println(nntrain.ValidateSparseTeacher(c, []float32{0, 1, 2}, []int32{1}, []float32{2}, []int32{1}))
	// Output: <nil>
}
func ExampleSparseTeacherSchema() {
	schema, err := nntrain.SparseTeacherSchema()
	fmt.Println(len(schema.Params), err)
	// Output: 15 <nil>
}
func ExampleCheckSparseTeacherStatus() {
	fmt.Println(nntrain.CheckSparseTeacherStatus([]int32{0, 0}, 2))
	// Output: <nil>
}
func ExampleCompileSparseTeacherArtifact() {
	_, err := nntrain.CompileSparseTeacherArtifact("compute_121")
	fmt.Println(err != nil)
	// Output: true
}
func ExampleSparseTeacherHeader() {
	h, err := nntrain.SparseTeacherHeader()
	fmt.Println(strings.Contains(h, "block_reduce_sum("), strings.Contains(h, "cuda_fp16.h"), err)
	// Output: true false <nil>
}
func ExampleCompileSparseTeacher() {
	_, err := nntrain.CompileSparseTeacher(nil, nntrain.SparseTeacherConfig{Rows: 1, Vocabulary: 3, Retained: 1, Temperature: 1})
	fmt.Println(err != nil)
	// Output: true
}
func ExampleLoadSparseTeacher() {
	_, err := nntrain.LoadSparseTeacher(nil, nntrain.SparseTeacherConfig{Rows: 1, Vocabulary: 3, Retained: 1, Temperature: 1}, nil)
	fmt.Println(err != nil)
	// Output: true
}
func ExampleSparseTeacher_Execute() {
	var owner nntrain.SparseTeacher
	fmt.Println(owner.Execute(context.Background(), nil, nntrain.SparseTeacherBuffers{}) != nil)
	// Output: true
}
func ExampleSparseTeacher_Close() {
	var owner nntrain.SparseTeacher
	fmt.Println(owner.Close())
	// Output: <nil>
}
func ExampleSparseTeacher_Artifact() {
	var owner nntrain.SparseTeacher
	fmt.Println(owner.Artifact() == nil)
	// Output: true
}
