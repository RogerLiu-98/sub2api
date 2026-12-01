package service

import (
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestInjectAnthropicAPIKeyCacheBreakpoints_MultiTurnWithToolsAndSystem(t *testing.T) {
	acct := &Account{Platform: PlatformAnthropic, Type: AccountTypeAPIKey}
	body := []byte(`{
		"model": "claude-sonnet-4-6",
		"system": "You are a helpful coding assistant.",
		"tools": [
			{"name": "read_file", "input_schema": {"type": "object"}},
			{"name": "search_code", "input_schema": {"type": "object"}},
			{"name": "deferred_tool", "defer_loading": true, "input_schema": {"type": "object"}}
		],
		"messages": [
			{"role": "user", "content": "turn 1"},
			{"role": "assistant", "content": "reply 1"},
			{"role": "user", "content": "turn 2"},
			{"role": "assistant", "content": "reply 2"},
			{"role": "user", "content": [{"type": "text", "text": "turn 3"}, {"type": "thinking", "thinking": "hmm"}]}
		]
	}`)

	out := injectAnthropicAPIKeyCacheBreakpointsIfNeeded(acct, body)

	// 1. Last non-deferred tool gets cache_control; deferred tool does not.
	require.Equal(t, "ephemeral", gjson.GetBytes(out, "tools.1.cache_control.type").String())
	require.False(t, gjson.GetBytes(out, "tools.2.cache_control").Exists())

	// 2. String system upgraded to text block with cache_control.
	require.Equal(t, "You are a helpful coding assistant.", gjson.GetBytes(out, "system.0.text").String())
	require.Equal(t, "ephemeral", gjson.GetBytes(out, "system.0.cache_control.type").String())

	// 3. Last message skips thinking block and marks preceding text block.
	require.Equal(t, "ephemeral", gjson.GetBytes(out, "messages.4.content.0.cache_control.type").String())
	require.False(t, gjson.GetBytes(out, "messages.4.content.1.cache_control").Exists())

	// 4. 2nd-to-last user message (index 2) gets rolling anchor breakpoint.
	require.Equal(t, "turn 2", gjson.GetBytes(out, "messages.2.content.0.text").String())
	require.Equal(t, "ephemeral", gjson.GetBytes(out, "messages.2.content.0.cache_control.type").String())

	// Total cache_control blocks <= 4 and no ttl field (GA 5m default).
	require.False(t, gjson.GetBytes(out, "system.0.cache_control.ttl").Exists())
}

func TestInjectAnthropicAPIKeyCacheBreakpoints_PreservesClientManagedCache(t *testing.T) {
	acct := &Account{Platform: PlatformAnthropic, Type: AccountTypeAPIKey}
	body := []byte(`{
		"model": "claude-sonnet-4-6",
		"system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
		"messages": [{"role": "user", "content": "hello"}]
	}`)

	out := injectAnthropicAPIKeyCacheBreakpointsIfNeeded(acct, body)
	require.Equal(t, string(body), string(out))
}

func TestInjectAnthropicAPIKeyCacheBreakpoints_SkipsNonAnthropicOrOAuth(t *testing.T) {
	body := []byte(`{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hello"}]}`)

	oauthAcct := &Account{Platform: PlatformAnthropic, Type: AccountTypeOAuth}
	require.Equal(t, string(body), string(injectAnthropicAPIKeyCacheBreakpointsIfNeeded(oauthAcct, body)))

	openaiAcct := &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
	require.Equal(t, string(body), string(injectAnthropicAPIKeyCacheBreakpointsIfNeeded(openaiAcct, body)))
}

func TestInjectAnthropicAPIKeyCacheBreakpoints_Turn2HitsTurn1Prefix(t *testing.T) {
	acct := &Account{Platform: PlatformAnthropic, Type: AccountTypeAPIKey}
	turn2 := []byte(`{
		"model": "claude-sonnet-4-6",
		"messages": [
			{"role": "user", "content": "big document in turn 1"},
			{"role": "assistant", "content": "summary 1"},
			{"role": "user", "content": "follow-up in turn 2"}
		]
	}`)

	out := injectAnthropicAPIKeyCacheBreakpointsIfNeeded(acct, turn2)
	require.Equal(t, "ephemeral", gjson.GetBytes(out, "messages.0.content.0.cache_control.type").String())
	require.Equal(t, "ephemeral", gjson.GetBytes(out, "messages.2.content.0.cache_control.type").String())
}
