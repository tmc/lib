package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
)

var (
	scoreTextFlag = flag.String("score-text", "", "teacher-force each item of this JSONL file of {\"id\", \"text\"} through the decode step and write its mean token log-probability to -score-out instead of generating")
	scoreOutFlag  = flag.String("score-out", "", "with -score-text, the JSONL file of {\"item\", \"score\", \"n_tokens\"} to write")
)

// A scoreItem is one line of a -score-text file.
type scoreItem struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

// A scoreLine is one line of a -score-out file: the mean log-probability
// the model gives each token of the item's text after the first, given
// the tokens before it, over NTokens tokens.
type scoreLine struct {
	Item    string  `json:"item"`
	Score   float64 `json:"score"`
	NTokens int     `json:"n_tokens"`
}

// readScoreItems reads a -score-text file.
func readScoreItems(path string) ([]scoreItem, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var items []scoreItem
	seen := make(map[string]bool)
	for i, line := range bytes.Split(data, []byte("\n")) {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var it scoreItem
		if err := json.Unmarshal(line, &it); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, i+1, err)
		}
		if it.ID == "" || seen[it.ID] {
			return nil, fmt.Errorf("%s:%d: item id %q is empty or repeated", path, i+1, it.ID)
		}
		seen[it.ID] = true
		items = append(items, it)
	}
	if len(items) == 0 {
		return nil, fmt.Errorf("%s: no items", path)
	}
	return items, nil
}

// meanLogprob runs each token of tokens through step at its position, in
// order, and after each but the last reads the logits it left with read.
// It returns the mean over positions p of the log-softmax, in float64, of
// those logits at tokens[p+1].
func meanLogprob(tokens []int32, step func(tok int32, pos int) error, read func() ([]float32, error)) (float64, error) {
	if len(tokens) < 2 {
		return 0, errors.New("fewer than two tokens to score")
	}
	sum := 0.0
	for pos, tok := range tokens[:len(tokens)-1] {
		if err := step(tok, pos); err != nil {
			return 0, fmt.Errorf("decode step at position %d: %w", pos, err)
		}
		row, err := read()
		if err != nil {
			return 0, fmt.Errorf("read logits at position %d: %w", pos, err)
		}
		next := tokens[pos+1]
		if int(next) >= len(row) {
			return 0, fmt.Errorf("token %d outside the %d logits", next, len(row))
		}
		sum += logSoftmaxAt(row, int(next))
	}
	return sum / float64(len(tokens)-1), nil
}

// logSoftmaxAt returns log softmax(row)[i], accumulated in float64.
func logSoftmaxAt(row []float32, i int) float64 {
	m := math.Inf(-1)
	for _, v := range row {
		m = max(m, float64(v))
	}
	s := 0.0
	for _, v := range row {
		s += math.Exp(float64(v) - m)
	}
	return float64(row[i]) - m - math.Log(s)
}

// writeScores scores every item of the -score-text file through step
// and read and writes the -score-out file.
func writeScores(tok Tokenizer, maxSeq int, step func(tok int32, pos int) error, read func() ([]float32, error)) error {
	items, err := readScoreItems(*scoreTextFlag)
	if err != nil {
		return err
	}
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	for _, it := range items {
		tokens, err := tok.Encode(it.Text)
		if err != nil {
			return fmt.Errorf("item %s: tokenize: %w", it.ID, err)
		}
		if len(tokens) > maxSeq {
			return fmt.Errorf("item %s: %d tokens, more than the %d-token context", it.ID, len(tokens), maxSeq)
		}
		score, err := meanLogprob(tokens, step, read)
		if err != nil {
			return fmt.Errorf("item %s: %w", it.ID, err)
		}
		if err := enc.Encode(scoreLine{it.ID, score, len(tokens) - 1}); err != nil {
			return err
		}
	}
	if err := os.WriteFile(*scoreOutFlag, out.Bytes(), 0o644); err != nil {
		return err
	}
	fmt.Printf("SCORES: %d items to %s\n", len(items), *scoreOutFlag)
	return nil
}
