package service

import (
	"fmt"
	"strings"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

const anthropicEphemeralCacheControlJSON = `{"type":"ephemeral"}`

// injectAnthropicAPIKeyCacheBreakpointsIfNeeded automatically injects standard
// 5m ephemeral prompt-cache breakpoints for Anthropic API Key accounts when the
// client (e.g., OpenAI Chat Completions / Responses bridges or bare /v1/messages
// callers) has not placed any cache_control markers of its own.
//
// Up to 4 stable breakpoints are added (matching Anthropic's hard limit):
//  1. tools[last non-deferred]
//  2. system[last cacheable block] (upgrading string system to a text block array)
//  3. messages[last] (last cacheable content block)
//  4. messages[2nd-to-last user] when len(messages) >= 3 (rolling multi-turn anchor)
//
// Requests that already carry any cache_control block anywhere are returned
// untouched so client-managed caching strategies are never disrupted.
func injectAnthropicAPIKeyCacheBreakpointsIfNeeded(account *Account, body []byte) []byte {
	if account == nil || account.Platform != PlatformAnthropic || account.Type != AccountTypeAPIKey || len(body) == 0 {
		return body
	}
	if hasAnyAnthropicCacheControl(body) {
		return body
	}

	out := injectEphemeralCacheOnLastTool(body)
	out = injectEphemeralCacheOnSystem(out)
	out = injectEphemeralCacheOnMessages(out)
	return out
}

func hasAnyAnthropicCacheControl(body []byte) bool {
	if gjson.GetBytes(body, "cache_control").Exists() {
		return true
	}

	found := false
	if tools := gjson.GetBytes(body, "tools"); tools.IsArray() {
		tools.ForEach(func(_, tool gjson.Result) bool {
			if tool.Get("cache_control").Exists() {
				found = true
				return false
			}
			return true
		})
		if found {
			return true
		}
	}

	if system := gjson.GetBytes(body, "system"); system.IsArray() {
		system.ForEach(func(_, block gjson.Result) bool {
			if block.Get("cache_control").Exists() {
				found = true
				return false
			}
			return true
		})
		if found {
			return true
		}
	}

	if messages := gjson.GetBytes(body, "messages"); messages.IsArray() {
		messages.ForEach(func(_, msg gjson.Result) bool {
			content := msg.Get("content")
			if !content.IsArray() {
				return true
			}
			content.ForEach(func(_, block gjson.Result) bool {
				if block.Get("cache_control").Exists() {
					found = true
					return false
				}
				return true
			})
			return !found
		})
	}
	return found
}

func injectEphemeralCacheOnLastTool(body []byte) []byte {
	tools := gjson.GetBytes(body, "tools")
	if !tools.IsArray() {
		return body
	}
	idx := 0
	lastIdx := -1
	tools.ForEach(func(_, tool gjson.Result) bool {
		if !isDeferredLoadingTool(tool) {
			lastIdx = idx
		}
		idx++
		return true
	})
	if lastIdx < 0 {
		return body
	}
	if next, err := sjson.SetRawBytes(body, fmt.Sprintf("tools.%d.cache_control", lastIdx), []byte(anthropicEphemeralCacheControlJSON)); err == nil {
		return next
	}
	return body
}

func injectEphemeralCacheOnSystem(body []byte) []byte {
	system := gjson.GetBytes(body, "system")
	if !system.Exists() {
		return body
	}
	if system.Type == gjson.String {
		if strings.TrimSpace(system.Str) == "" {
			return body
		}
		blockRaw := fmt.Sprintf(`[{"type":"text","text":%s,"cache_control":%s}]`, mustJSONString(system.Str), anthropicEphemeralCacheControlJSON)
		if next, err := sjson.SetRawBytes(body, "system", []byte(blockRaw)); err == nil {
			return next
		}
		return body
	}
	if !system.IsArray() {
		return body
	}
	arr := system.Array()
	for i := len(arr) - 1; i >= 0; i-- {
		if !isCacheableAnthropicContentBlock(arr[i]) {
			continue
		}
		if next, err := sjson.SetRawBytes(body, fmt.Sprintf("system.%d.cache_control", i), []byte(anthropicEphemeralCacheControlJSON)); err == nil {
			return next
		}
		return body
	}
	return body
}

func injectEphemeralCacheOnMessages(body []byte) []byte {
	messages := gjson.GetBytes(body, "messages")
	if !messages.IsArray() {
		return body
	}
	arr := messages.Array()
	if len(arr) == 0 {
		return body
	}

	lastIdx := len(arr) - 1
	body = injectEphemeralCacheOnMessage(body, lastIdx, arr[lastIdx])

	if len(arr) >= 3 {
		userCount := 0
		for i := lastIdx; i >= 0; i-- {
			if arr[i].Get("role").String() != "user" {
				continue
			}
			userCount++
			if userCount == 2 {
				if i != lastIdx {
					body = injectEphemeralCacheOnMessage(body, i, arr[i])
				}
				break
			}
		}
	}
	return body
}

func injectEphemeralCacheOnMessage(body []byte, msgIdx int, msg gjson.Result) []byte {
	content := msg.Get("content")
	if content.Type == gjson.String {
		if strings.TrimSpace(content.Str) == "" {
			return body
		}
		blockRaw := fmt.Sprintf(`[{"type":"text","text":%s,"cache_control":%s}]`, mustJSONString(content.Str), anthropicEphemeralCacheControlJSON)
		if next, err := sjson.SetRawBytes(body, fmt.Sprintf("messages.%d.content", msgIdx), []byte(blockRaw)); err == nil {
			return next
		}
		return body
	}
	if !content.IsArray() {
		return body
	}
	blocks := content.Array()
	for i := len(blocks) - 1; i >= 0; i-- {
		if !isCacheableAnthropicContentBlock(blocks[i]) {
			continue
		}
		if next, err := sjson.SetRawBytes(body, fmt.Sprintf("messages.%d.content.%d.cache_control", msgIdx, i), []byte(anthropicEphemeralCacheControlJSON)); err == nil {
			return next
		}
		return body
	}
	return body
}

func isCacheableAnthropicContentBlock(block gjson.Result) bool {
	if !block.IsObject() {
		return false
	}
	typ := block.Get("type").String()
	if typ == "thinking" || typ == "redacted_thinking" {
		return false
	}
	if typ == "text" && strings.TrimSpace(block.Get("text").String()) == "" {
		return false
	}
	return true
}
