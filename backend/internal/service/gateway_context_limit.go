package service

import (
	"context"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/tidwall/gjson"
)

const (
	// Fixed token allowances for binary media blocks so base64 payloads never
	// inflate text token estimates.
	estimatedTokensPerImageBlock    = 1600
	estimatedTokensPerDocumentBlock = 2000

	// Legacy Claude Code compaction prompt prefix (in addition to
	// claudeCodeCompactPreamble handled by isClaudeCodeCompactionRequest).
	claudeCodeCompactLegacyPreamble = "Your task is to create a detailed summary of the conversation so far"
)

// validateAnthropicContextLimit enforces the optional gateway-level hard input
// context ceiling (settings.max_context_tokens_limit).
//
// Design properties:
//   - Zero overhead on normal requests: returns immediately when len(body) < limit*2.
//   - Anti-deadlock compaction exemption: Claude Code /compact requests are
//     allowed up to 2x limit so a user hitting the ceiling can always compact
//     their session instead of being forced to /clear.
//   - Media-safe estimation: base64 image/document source.data is never counted
//     as text bytes; fixed per-block token allowances are used instead.
//   - Anthropic-native error prefix ("prompt is too long: ...") so Claude Code
//     recognizes the rejection cleanly.
func (s *GatewayService) validateAnthropicContextLimit(ctx context.Context, body []byte) error {
	if s == nil || s.settingService == nil || len(body) == 0 {
		return nil
	}
	limit := s.settingService.GetMaxContextTokensLimit(ctx)
	return validateAnthropicContextLimitWithCap(body, limit)
}

func validateAnthropicContextLimitWithCap(body []byte, limit int) error {
	if limit <= 0 || len(body) == 0 {
		return nil
	}
	// Fast path: even dense CJK UTF-8 (3 bytes/char ≈ 1.3 tokens -> ~2.3 bytes/token)
	// cannot reach `limit` tokens in fewer than `limit*2` raw JSON bytes.
	if len(body) < limit*2 {
		return nil
	}

	effectiveLimit := limit
	isCompaction := isAnthropicCompactionRequestForLimit(body)
	if isCompaction {
		effectiveLimit = limit * 2
		if len(body) < effectiveLimit*2 {
			return nil
		}
	}

	estimated := estimateAnthropicContextTokens(body)
	if estimated <= effectiveLimit {
		return nil
	}
	return fmt.Errorf(
		"prompt is too long: estimated ~%d tokens exceeds gateway limit of %d tokens. Please run /compact or /clear to reduce context size.",
		estimated,
		limit,
	)
}

func isAnthropicCompactionRequestForLimit(body []byte) bool {
	return claudeLastUserTextHasPrefix(body, claudeCodeCompactPreamble, claudeCodeCompactLegacyPreamble)
}

// estimateAnthropicContextTokens performs a fast, allocation-light structural
// token estimate over Anthropic Messages request bodies (tools + system +
// messages), ignoring base64 media payloads.
func estimateAnthropicContextTokens(body []byte) int {
	total := 0

	if tools := gjson.GetBytes(body, "tools"); tools.IsArray() {
		total += estimateTextTokens(tools.Raw)
	}

	if system := gjson.GetBytes(body, "system"); system.Exists() {
		if system.Type == gjson.String {
			total += estimateTextTokens(system.Str)
		} else if system.IsArray() {
			system.ForEach(func(_, block gjson.Result) bool {
				total += estimateAnthropicBlockTokens(block)
				return true
			})
		}
	}

	if messages := gjson.GetBytes(body, "messages"); messages.IsArray() {
		messages.ForEach(func(_, msg gjson.Result) bool {
			total += 8 // message role/framing overhead
			content := msg.Get("content")
			if content.Type == gjson.String {
				total += estimateTextTokens(content.Str)
			} else if content.IsArray() {
				content.ForEach(func(_, block gjson.Result) bool {
					total += estimateAnthropicBlockTokens(block)
					return true
				})
			}
			return true
		})
	}

	return total
}

func estimateAnthropicBlockTokens(block gjson.Result) int {
	if !block.IsObject() {
		return 0
	}
	switch block.Get("type").String() {
	case "text":
		return estimateTextTokens(block.Get("text").String())
	case "thinking":
		return estimateTextTokens(block.Get("thinking").String())
	case "redacted_thinking":
		return 64
	case "image":
		return estimatedTokensPerImageBlock
	case "document":
		if srcType := block.Get("source.type").String(); srcType == "text" {
			return estimateTextTokens(block.Get("source.data").String())
		}
		return estimatedTokensPerDocumentBlock
	case "tool_use", "server_tool_use":
		return 16 + estimateTextTokens(block.Get("name").String()) + estimateTextTokens(block.Get("input").Raw)
	case "tool_result":
		content := block.Get("content")
		if content.Type == gjson.String {
			return 12 + estimateTextTokens(content.Str)
		}
		if content.IsArray() {
			sum := 12
			content.ForEach(func(_, nested gjson.Result) bool {
				sum += estimateAnthropicBlockTokens(nested)
				return true
			})
			return sum
		}
		return 12
	default:
		if text := block.Get("text"); text.Type == gjson.String {
			return estimateTextTokens(text.Str)
		}
		return 16
	}
}

// estimateTextTokens approximates Claude BPE token counts directly from UTF-8:
// ASCII/code averages ~3.8 bytes/token; non-ASCII (CJK/emoji) averages ~1.3 tokens/rune.
func estimateTextTokens(s string) int {
	if s == "" {
		return 0
	}
	asciiBytes := 0
	nonASCIIRunes := 0
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			asciiBytes++
			i++
			continue
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		nonASCIIRunes++
		i += size
	}
	// asciiBytes / 3.8  ≈  (asciiBytes * 10 + 37) / 38
	// nonASCIIRunes * 1.3  ≈  (nonASCIIRunes * 13 + 9) / 10
	tokens := 0
	if asciiBytes > 0 {
		tokens += (asciiBytes*10 + 37) / 38
	}
	if nonASCIIRunes > 0 {
		tokens += (nonASCIIRunes*13 + 9) / 10
	}
	if tokens == 0 && strings.TrimSpace(s) != "" {
		return 1
	}
	return tokens
}
