// SPDX-License-Identifier: Apache-2.0

package template_test

import (
	"fmt"

	"github.com/tmc/lib/lm/template"
)

func Example() {
	msgs := []template.Message{
		{Role: "user", Content: "Hello!"},
	}
	fmt.Print(template.Render(template.FormatChatML, msgs))
	// Output:
	// <|im_start|>user
	// Hello!<|im_end|>
	// <|im_start|>assistant
}
