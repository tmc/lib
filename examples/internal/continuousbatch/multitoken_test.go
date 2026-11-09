package continuousbatch

import (
	"context"
	"fmt"
	"reflect"
	"testing"
	"time"
)

type blockBackend struct {
	fakeBackend
	eos bool
}

func (b *blockBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	r := make([]Result, len(states))
	for i := range r {
		r[i] = Result{Tokens: []Token{{ID: 2, StepID: 99}, {ID: 3, StepID: 99}, {ID: 4, StepID: 99}}, Done: b.eos}
	}
	return r
}

func TestVerifiedTokenBlock(t *testing.T) {
	for _, tt := range []struct {
		name  string
		limit int
		eos   bool
		want  []int32
	}{
		{"limit inside block", 3, false, []int32{1, 2, 3}},
		{"eos after block", 9, true, []int32{1, 2, 3, 4}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := &blockBackend{eos: tt.eos}
			s := newTestScheduler(t, b, Config{MaxActive: 1, MaxBatch: 1, TokenBuffer: 16})
			stream, err := s.Submit(context.Background(), Request{ID: "block", Prompt: "x", MaxTokens: tt.limit})
			if err != nil {
				t.Fatal(err)
			}
			var got []int32
			for tok := range stream.Tokens {
				got = append(got, tok.ID)
				if tok.ID > 1 && tok.StepID != 99 {
					t.Fatal("lost verification step metadata")
				}
			}
			if err := <-stream.Done; err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("tokens = %v, want %v", got, tt.want)
			}
		})
	}
}

type asyncBlockBackend struct{ blockBackend }

func (b *asyncBlockBackend) Detokenize(id int32) (string, error) { return fmt.Sprint(id), nil }

func TestVerifiedTokenBlockAsync(t *testing.T) {
	b := &asyncBlockBackend{blockBackend: blockBackend{eos: true}}
	s := newTestScheduler(t, b, Config{MaxActive: 1, MaxBatch: 1, TokenBuffer: 16})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stream, err := s.Submit(ctx, Request{ID: "async-block", Prompt: "x", MaxTokens: 9})
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for tok := range stream.Tokens {
		got = append(got, tok.Text)
		if tok.ID > 1 && tok.StepID != 99 {
			t.Fatal("lost async verification step metadata")
		}
	}
	if err := <-stream.Done; err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []string{"1", "2", "3", "4"}) {
		t.Fatalf("text=%v", got)
	}
}

func ExampleResult() {
	r := Result{Tokens: []Token{{ID: 10}, {ID: 20}}, Done: true}
	for _, tok := range r.Tokens {
		fmt.Println(tok.ID)
	}
	// Output:
	// 10
	// 20
}

type slowVerifiedBlockBackend struct{ blockBackend }

func (b *slowVerifiedBlockBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	time.Sleep(4 * time.Millisecond)
	return b.blockBackend.DecodeBatch(ctx, states)
}
func TestVerifiedBlockAmortizedTPOT(t *testing.T) {
	s := newTestScheduler(t, &slowVerifiedBlockBackend{}, Config{MaxActive: 1, MaxBatch: 1, TokenBuffer: 128})
	r, err := s.Submit(context.Background(), Request{ID: "tpot", Prompt: "x", MaxTokens: 61})
	if err != nil {
		t.Fatal(err)
	}
	for range r.Tokens {
	}
	if err := <-r.Done; err != nil {
		t.Fatal(err)
	}
	summary := s.Summary()
	if len(summary.TPOT) != 20 {
		t.Fatalf("TPOT samples=%d want20steps", len(summary.TPOT))
	}
	if summary.TPOTP50 >= 3*time.Millisecond {
		t.Fatalf("TPOT=%v does not amortize 4ms over 3 tokens", summary.TPOTP50)
	}
	if summary.TPOTP50 < time.Millisecond {
		t.Fatalf("TPOT=%v understates 4ms/3tokens", summary.TPOTP50)
	}
}
