package lower

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// flowConsts are the constants the bodies of TestEvalFlow share: the
// scalar f32 %one, %two and %lim, and the scalar i32 %i0, %i1 and %n.
func flowConsts(lim float64, n int) string {
	return fmt.Sprintf(`    %%one = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<f32>
    %%two = cuda_tile.constant {value = 2.0} : !cuda_tile.tile<f32>
    %%lim = cuda_tile.constant {value = %.1f} : !cuda_tile.tile<f32>
    %%i0 = cuda_tile.constant {value = 0} : !cuda_tile.tile<i32>
    %%i1 = cuda_tile.constant {value = 1} : !cuda_tile.tile<i32>
    %%n = cuda_tile.constant {value = %d} : !cuda_tile.tile<i32>
`, lim, n)
}

// ifBody is r = x+1 if x pred lim, and x*2 otherwise.
func ifBody(pred string, lim float64) string {
	return flowConsts(lim, 0) + fmt.Sprintf(`    %%c = cuda_tile.cmpf %%x, %%lim, {comparison_predicate = %s, comparison_ordering = ordered} : !cuda_tile.tile<i1>
    %%r = cuda_tile.if %%c : !cuda_tile.tile<f32> {
    ^bb0:
      %%a = cuda_tile.addf %%x, %%one, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %%a
    } {
    ^bb0:
      %%m = cuda_tile.mulf %%x, %%two, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield %%m
    }`, pred)
}

// noElseBody is r = x; an if with no else branch and no results changes
// nothing.
func noElseBody() string {
	return flowConsts(0, 0) + `    %c = cuda_tile.cmpf %x, %lim, {comparison_predicate = greater_than, comparison_ordering = ordered} : !cuda_tile.tile<i1>
    cuda_tile.if %c {
    ^bb0:
      %a = cuda_tile.addf %x, %one, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.yield
    } {
    }
    %r = cuda_tile.addf %x, %x, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>`
}

// whileBody doubles r from x while it is below lim, in at most n
// iterations: a loop that breaks through an if. skip is the terminator of
// an if on r < 2 before the doubling, "yield" for none: continue skips
// the doubling and counts the iteration, and leave breaks with 2, a
// value that is not the one the iteration started with.
func whileBody(lim float64, n int, skip string) string {
	jump := "cuda_tile.yield"
	switch skip {
	case "continue":
		jump = "cuda_tile.continue %j, %acc"
	case "break":
		jump = "cuda_tile.break %i, %acc"
	case "leave":
		jump = "cuda_tile.break %j, %two"
	}
	return flowConsts(lim, n) + fmt.Sprintf(`    %%iN, %%r = cuda_tile.loop %%i0, %%x : () -> (!cuda_tile.tile<i32>, !cuda_tile.tile<f32>) {
    ^bb0(%%i: !cuda_tile.tile<i32>, %%acc: !cuda_tile.tile<f32>):
      %%late = cuda_tile.cmpi %%i, %%n, {comparison_predicate = greater_than_or_equal, signedness = signed} : !cuda_tile.tile<i1>
      %%big = cuda_tile.cmpf %%acc, %%lim, {comparison_predicate = greater_than_or_equal, comparison_ordering = ordered} : !cuda_tile.tile<i1>
      %%done = cuda_tile.ori %%late, %%big : !cuda_tile.tile<i1>
      cuda_tile.if %%done {
      ^bb0:
        cuda_tile.break %%i, %%acc
      } {
      ^bb0:
        cuda_tile.yield
      }
      %%j = cuda_tile.addi %%i, %%i1, {overflow = none} : !cuda_tile.tile<i32>
      %%small = cuda_tile.cmpf %%acc, %%two, {comparison_predicate = less_than, comparison_ordering = ordered} : !cuda_tile.tile<i1>
      cuda_tile.if %%small {
      ^bb0:
        %s
      } {
      ^bb0:
        cuda_tile.yield
      }
      %%d = cuda_tile.mulf %%acc, %%two, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %%j, %%d
    }`, jump)
}

func whileWant(x, lim float64, n int, skip string) float64 {
	acc := x
	for i := 0; i < n && acc < lim; i++ {
		if acc < 2 {
			if skip == "continue" {
				continue
			}
			if skip == "break" {
				break
			}
			if skip == "leave" {
				return 2
			}
		}
		acc *= 2
	}
	return acc
}

// forSkipBody sums x over iv in [0, n), skipping the iterations whose iv
// is below from: a continue inside an if inside a for.
func forSkipBody(n, from int) string {
	return flowConsts(0, n) + fmt.Sprintf(`    %%from = cuda_tile.constant {value = %d} : !cuda_tile.tile<i32>
    %%zero = cuda_tile.constant {value = 0.0} : !cuda_tile.tile<f32>
    %%r = cuda_tile.for %%i0, %%n, %%i1, %%zero : !cuda_tile.tile<f32> {
    ^bb0(%%iv: !cuda_tile.tile<i32>, %%acc: !cuda_tile.tile<f32>):
      %%early = cuda_tile.cmpi %%iv, %%from, {comparison_predicate = less_than, signedness = signed} : !cuda_tile.tile<i1>
      cuda_tile.if %%early {
      ^bb0:
        cuda_tile.continue %%acc
      } {
      ^bb0:
        cuda_tile.yield
      }
      %%a = cuda_tile.addf %%acc, %%x, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
      cuda_tile.continue %%a
    }`, from)
}

// TestEvalFlow interprets if and loop, with break and continue, through
// evalModule against values computed directly in Go. Each mutant must
// also change the output of its base.
func TestEvalFlow(t *testing.T) {
	const x = 1.5
	tests := []struct {
		name string
		body string
		want float64
		base string // the case this one mutates, if any
	}{
		{"if then", ifBody("less_than", 2), x + 1, ""},
		{"if else", ifBody("greater_than", 2), x * 2, "if then"},
		{"if without else", noElseBody(), x + x, ""},
		{"loop", whileBody(20, 10, "yield"), whileWant(x, 20, 10, "yield"), ""},
		{"loop to a count", whileBody(20, 2, "yield"), whileWant(x, 20, 2, "yield"), "loop"},
		{"loop of no iterations", whileBody(1, 10, "yield"), x, "loop"},
		{"loop continue", whileBody(20, 10, "continue"), whileWant(x, 20, 10, "continue"), "loop"},
		{"loop break", whileBody(20, 10, "break"), whileWant(x, 20, 10, "break"), "loop"},
		{"loop break with a value", whileBody(20, 10, "leave"), whileWant(x, 20, 10, "leave"), "loop break"},
		{"for continue", forSkipBody(5, 0), 5 * x, ""},
		{"for continue from 2", forSkipBody(5, 2), 3 * x, "for continue"},
	}
	got := make(map[string]float64)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, err := tileir.ParseString(regionKernel(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			out := []float32{float32(math.NaN())}
			if err := evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{"x": {x}, "out": out}); err != nil {
				t.Fatal(err)
			}
			got[tt.name] = float64(out[0])
			if got[tt.name] != tt.want {
				t.Fatalf("out = %v, want %v", out[0], tt.want)
			}
			if b, ok := got[tt.base]; ok && b == got[tt.name] {
				t.Fatalf("mutant of %q leaves the output at %v", tt.base, b)
			}
		})
	}
}

// returnKernel stores x to out[0] and then, unless x is below lim and
// the kernel returns early, x+1 to out[1]: in an if at the top if depth
// is 0, and inside a loop that would otherwise break if it is 1.
func returnKernel(lim float64, depth int) string {
	early := `    cuda_tile.if %c {
    ^bb0:
      cuda_tile.return
    } {
    ^bb0:
      cuda_tile.yield
    }
`
	if depth == 1 {
		early = `    cuda_tile.loop {
    ^bb0:
      cuda_tile.if %c {
      ^bb0:
        cuda_tile.return
      } {
      ^bb0:
        cuda_tile.yield
      }
      cuda_tile.break
    }
`
	}
	return fmt.Sprintf(`cuda_tile.module @m {
  cuda_tile.entry @k(%%x: %[1]s, %%out: %[2]s) {
    %%t0 = cuda_tile.make_token : %[3]s
%[4]s    %%t1 = cuda_tile.store_ptr_tko %%out, %%x, %%t0, {memory_ordering_semantics = weak} : %[3]s
    %%c = cuda_tile.cmpf %%x, %%lim, {comparison_predicate = less_than, comparison_ordering = ordered} : !cuda_tile.tile<i1>
%[5]s    %%a = cuda_tile.addf %%x, %%one, {rounding_mode = nearest_even} : !cuda_tile.tile<f32>
    %%o1 = cuda_tile.constant {value = 1} : !cuda_tile.tile<i64>
    %%q = cuda_tile.offset %%out, %%o1 : %[2]s
    %%t2 = cuda_tile.store_ptr_tko %%q, %%a, %%t1, {memory_ordering_semantics = weak} : %[3]s
    cuda_tile.return
  }
}
`, scalarF32, scalarPtr, tokenType, flowConsts(lim, 0), early)
}

// TestEvalReturn checks that a return inside an if, and inside an if
// inside a loop, ends the block: what precedes it is stored and what
// follows it is not.
func TestEvalReturn(t *testing.T) {
	const x = 1.5
	for depth := range 2 {
		for _, tt := range []struct {
			lim  float64
			want float32 // out[1]; -1 is what it started as
		}{{1, x + 1}, {2, -1}} {
			t.Run(fmt.Sprintf("depth %d lim %v", depth, tt.lim), func(t *testing.T) {
				mod, err := tileir.ParseString(returnKernel(tt.lim, depth))
				if err != nil {
					t.Fatal(err)
				}
				out := []float32{-1, -1}
				if err := evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{"x": {x}, "out": out}); err != nil {
					t.Fatal(err)
				}
				if out[0] != x || out[1] != tt.want {
					t.Fatalf("out = %v, want [%v %v]", out, x, tt.want)
				}
			})
		}
	}
}

// TestEvalLoopWithoutEnd checks that the interpreter reports a loop that
// reaches no break or return, which Tile IR does not end.
func TestEvalLoopWithoutEnd(t *testing.T) {
	defer func(n int) { maxLoopIterations = n }(maxLoopIterations)
	maxLoopIterations = 1000
	mod, err := tileir.ParseString(regionKernel(`    %r = cuda_tile.loop %x : !cuda_tile.tile<f32> {
    ^bb0(%acc: !cuda_tile.tile<f32>):
      cuda_tile.continue %acc
    }`))
	if err != nil {
		t.Fatal(err)
	}
	err = evalModule(mod, [3]int{1, 1, 1}, map[string][]float32{"x": {1}, "out": {0}})
	if err == nil || !strings.Contains(err.Error(), "loop did not end") {
		t.Fatalf("evalModule = %v, want a loop that did not end", err)
	}
}
