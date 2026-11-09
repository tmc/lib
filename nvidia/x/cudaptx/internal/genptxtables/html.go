package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"html"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// mirrorHTML converts the local Sphinx specification into the chapter mirror
// consumed by the table extractor. It never fetches the network.
func mirrorHTML(path, dir string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	version := regexp.MustCompile(`ISA Version\s+(\d+\.\d+)`).FindSubmatch(data)
	if len(version) != 2 {
		return fmt.Errorf("%s: PTX ISA version missing", path)
	}
	text := string(data)
	text = regexp.MustCompile(`(?s)<a[^>]*class="headerlink"[^>]*>.*?</a>`).ReplaceAllString(text, "")
	tags := regexp.MustCompile(`<[^>]+>`)
	plain := func(s string) string { return tags.ReplaceAllString(s, "") }
	var blocks []string
	protect := func(s string) string { blocks = append(blocks, s); return fmt.Sprintf("\x01%d\x02", len(blocks)-1) }
	text = regexp.MustCompile(`(?s)<pre[^>]*>(.*?)</pre>`).ReplaceAllStringFunc(text, func(s string) string {
		body := s[strings.Index(s, ">")+1 : strings.LastIndex(s, "</pre>")]
		return protect("\n```\n" + html.UnescapeString(plain(body)) + "\n```\n")
	})
	text = regexp.MustCompile(`(?s)<code[^>]*>(.*?)</code>`).ReplaceAllStringFunc(text, func(s string) string { return "`" + plain(s) + "`" })
	text = regexp.MustCompile(`(?s)<table\b[^>]*>.*?</table>`).ReplaceAllStringFunc(text, func(s string) string {
		var b strings.Builder
		b.WriteString("\n")
		for _, row := range regexp.MustCompile(`(?s)<tr\b[^>]*>(.*?)</tr>`).FindAllStringSubmatch(s, -1) {
			b.WriteString("|")
			for _, cell := range regexp.MustCompile(`(?s)<t[dh]\b[^>]*>(.*?)</t[dh]>`).FindAllStringSubmatch(row[1], -1) {
				b.WriteString(" " + strings.Join(strings.Fields(plain(cell[1])), " ") + " |")
			}
			b.WriteString("\n")
		}
		caption := regexp.MustCompile(`(?s)<caption[^>]*>(.*?)</caption>`).FindStringSubmatch(s)
		if len(caption) > 1 {
			b.WriteString(strings.Join(strings.Fields(plain(caption[1])), " ") + "\n")
		}
		return protect(html.UnescapeString(b.String()))
	})
	text = regexp.MustCompile(`(?s)<h([1-6])[^>]*>(.*?)</h[1-6]>`).ReplaceAllStringFunc(text, func(s string) string {
		level := int(s[2] - '0')
		return "\n" + strings.Repeat("#", level) + " " + strings.Join(strings.Fields(plain(s)), " ") + "\n"
	})
	text = regexp.MustCompile(`(?s)<(script|style)\b[^>]*>.*?</(script|style)>`).ReplaceAllString(text, "")
	text = regexp.MustCompile(`</?(p|div|section|li|ul|ol|dl|dt|dd|blockquote)\b[^>]*>`).ReplaceAllString(text, "\n")
	text = html.UnescapeString(plain(text))
	for i, block := range blocks {
		text = strings.ReplaceAll(text, fmt.Sprintf("\x01%d\x02", i), block)
	}
	headers := regexp.MustCompile(`(?m)^# (\d+)\. ([^\n]+)$`).FindAllStringSubmatchIndex(text, -1)
	if len(headers) == 0 {
		return fmt.Errorf("%s: chapter headings missing", path)
	}
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	slug := regexp.MustCompile(`[^a-z0-9]+`)
	for i, h := range headers {
		n, _ := strconv.Atoi(text[h[2]:h[3]])
		title := strings.TrimSpace(text[h[4]:h[5]])
		name := fmt.Sprintf("%02d-%s.md", n, strings.Trim(slug.ReplaceAllString(strings.ToLower(title), "-"), "-"))
		end := len(text)
		if i+1 < len(headers) {
			end = headers[i+1][0]
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text[h[0]:end]), 0644); err != nil {
			return err
		}
	}
	sum := sha256.Sum256(data)
	meta, _ := json.MarshalIndent(map[string]string{"version": string(version[1]), "sha256": fmt.Sprintf("%x", sum), "source": "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html"}, "", "  ")
	return os.WriteFile(filepath.Join(dir, "source.json"), meta, 0644)
}

// sourceToolkit reads the matching release-history row instead of guessing
// future toolkit versions from the ISA version's spelling.
func sourceToolkit(dir, version string) (string, error) {
	data, err := os.ReadFile(filepath.Join(dir, "13-release-notes.md"))
	if err != nil {
		return "", err
	}
	row := regexp.MustCompile(`(?m)\|\s*PTX ISA ` + regexp.QuoteMeta(version) + `\s*\|\s*(CUDA [0-9]+\.[0-9]+)`).FindSubmatch(data)
	if len(row) != 2 {
		return "", fmt.Errorf("PTX ISA %s toolkit missing from release history", version)
	}
	return string(row[1]), nil
}
