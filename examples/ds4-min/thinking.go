package main

import (
	"errors"
	"fmt"
	"strconv"
)

const thinkLevelBase ThinkMode = 1000

func parseThinkLevel(text string) (ThinkMode, error) {
	level := 0
	if text == "" {
		return 0, errors.New("think-level needs an integer from 0 to 100")
	}
	for _, c := range text {
		if c < '0' || c > '9' || level > 100 {
			return 0, errors.New("think-level needs an integer from 0 to 100")
		}
		level = level*10 + int(c-'0')
	}
	if level > 100 {
		return 0, errors.New("think-level needs an integer from 0 to 100")
	}
	return thinkLevelBase + ThinkMode(level), nil
}

func (m ThinkMode) level() (int, bool) {
	return int(m - thinkLevelBase), m >= thinkLevelBase && m <= thinkLevelBase+100
}
func (m ThinkMode) enabled() bool {
	n, numeric := m.level()
	return m == ThinkHigh || m == ThinkMax || numeric && n > 0
}
func (m ThinkMode) name() string {
	if n, ok := m.level(); ok {
		return strconv.Itoa(n)
	}
	switch m {
	case ThinkNone:
		return "none"
	case ThinkHigh:
		return "high"
	case ThinkMax:
		return "max"
	}
	return "unknown"
}
func (m ThinkMode) effective(v41 bool, context int) ThinkMode {
	if !v41 && m == ThinkMax && max(context, 0) < maxThinkContext {
		return ThinkHigh
	}
	return m
}

func (t *tokenizer) chatStart(system string, mode ThinkMode) ([]int, error) {
	level, numeric := mode.level()
	if numeric && !t.v41 {
		return nil, errors.New("think-level requires a V4.1 model")
	}
	if !numeric && mode != ThinkNone && mode != ThinkHigh && mode != ThinkMax {
		return nil, errors.New("invalid thinking mode")
	}
	ids := []int{t.bos}
	prefix := ""
	if t.v41 {
		if mode == ThinkHigh {
			level = 75
		}
		if mode == ThinkMax {
			level = 100
		}
		if mode.enabled() {
			ids = append(ids, t.system)
			prefix = fmt.Sprintf("Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", level)
		} else if system != "" {
			ids = append(ids, t.system)
		}
	} else if mode == ThinkMax {
		prefix = maxThinkPrefix
	}
	for _, text := range []string{prefix, system} {
		part, err := t.Encode(text)
		if err != nil {
			return nil, err
		}
		ids = append(ids, part...)
	}
	return ids, nil
}
