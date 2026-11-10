package pdcost

import (
	"reflect"
	"testing"
)

func TestEvaluatorMatchesPredict(t *testing.T) {
	model, err := Fit(fixture(), []int{0, 4})
	if err != nil {
		t.Fatal(err)
	}
	e, err := model.Evaluator()
	if err != nil {
		t.Fatal(err)
	}
	var extrapolated int
	for d := 0; d <= 8; d++ {
		for _, p := range []int{0, 8, 20} {
			for _, context := range []int{32, 64, 128, 256} {
				c := Composition{d, p, context}
				want, wantErr := model.Predict(c)
				got, err := e.Predict(c)
				if (err != nil) != (wantErr != nil) || !reflect.DeepEqual(got, want) {
					t.Fatalf("Evaluator.Predict(%v) = %+v, %v; Model.Predict = %+v, %v", c, got, err, want, wantErr)
				}
				if got.Extrapolated {
					extrapolated++
				}
			}
		}
	}
	if extrapolated == 0 {
		t.Fatal("no extrapolated compositions compared")
	}
}

func TestEvaluatorCopiesModel(t *testing.T) {
	model, err := Fit(fixture(), []int{4})
	if err != nil {
		t.Fatal(err)
	}
	e, err := model.Evaluator()
	if err != nil {
		t.Fatal(err)
	}
	c := Composition{2, 8, 64}
	before, err := e.Predict(c)
	if err != nil {
		t.Fatal(err)
	}
	coeff := model.Pieces[0].Ops["gemm"]
	coeff[0] += 10
	model.Pieces[0].Ops["gemm"] = coeff
	model.Pieces[0].HostMS += 10
	after, err := e.Predict(c)
	if err != nil || !reflect.DeepEqual(before, after) {
		t.Fatalf("prediction changed with the model: %+v -> %+v, %v", before, after, err)
	}

	model.Version = 2
	if _, err := model.Evaluator(); err == nil {
		t.Fatal("Evaluator accepted an invalid model")
	}
	if _, err := e.Predict(Composition{}); err == nil {
		t.Fatal("Predict accepted an empty composition")
	}
}

func BenchmarkPredict(b *testing.B) {
	model, err := Fit(fixture(), []int{4})
	if err != nil {
		b.Fatal(err)
	}
	e, err := model.Evaluator()
	if err != nil {
		b.Fatal(err)
	}
	c := Composition{2, 8, 64}
	b.Run("model", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := model.Predict(c); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("evaluator", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := e.Predict(c); err != nil {
				b.Fatal(err)
			}
		}
	})
}
