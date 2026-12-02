package service

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestValidateAnthropicContextLimit_AllowsNormalAndBlocksOversized(t *testing.T) {
	// Under limit (~1000 tokens vs 5000 limit) -> allowed.
	smallText := strings.Repeat("hello world code ", 200)
	smallBody := []byte(fmt.Sprintf(`{"model":"claude-opus-5-5","messages":[{"role":"user","content":%q}]}`, smallText))
	require.NoError(t, validateAnthropicContextLimitWithCap(smallBody, 5000))

	// Over limit (~8000 tokens vs 5000 limit) -> blocked with "prompt is too long".
	bigText := strings.Repeat("function handleRequest(ctx, req) { return ok; }\n", 650)
	bigBody := []byte(fmt.Sprintf(`{"model":"claude-opus-5-5","messages":[{"role":"user","content":%q}]}`, bigText))
	err := validateAnthropicContextLimitWithCap(bigBody, 5000)
	require.Error(t, err)
	require.Contains(t, err.Error(), "prompt is too long:")
	require.Contains(t, err.Error(), "/compact")
}

func TestValidateAnthropicContextLimit_ExemptsCompactionUpTo2x(t *testing.T) {
	// ~8000 tokens exceeds 5000 normal cap, but is <= 10000 (2x) compaction cap -> allowed!
	bigHistory := strings.Repeat("function handleRequest(ctx, req) { return ok; }\n", 650)
	compactBody := []byte(fmt.Sprintf(
		`{"model":"claude-opus-5-5","messages":[{"role":"user","content":%q},{"role":"assistant","content":"ok"},{"role":"user","content":%q}]}`,
		bigHistory,
		claudeCodeCompactPreamble+"Summarize the conversation.",
	))
	require.NoError(t, validateAnthropicContextLimitWithCap(compactBody, 5000))

	// Legacy compact preamble also exempted up to 2x.
	legacyCompactBody := []byte(fmt.Sprintf(
		`{"model":"claude-opus-5-5","messages":[{"role":"user","content":%q},{"role":"assistant","content":"ok"},{"role":"user","content":%q}]}`,
		bigHistory,
		claudeCodeCompactLegacyPreamble+" so we can continue.",
	))
	require.NoError(t, validateAnthropicContextLimitWithCap(legacyCompactBody, 5000))
}

func TestValidateAnthropicContextLimit_IgnoresBase64ImageBloat(t *testing.T) {
	// A 100KB base64 image in a 5000-token cap must count as ~1600 tokens, NOT 25,000+ tokens.
	fakeBase64 := strings.Repeat("A", 100000)
	imgBody := []byte(fmt.Sprintf(
		`{"model":"claude-opus-5-5","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":%q}},{"type":"text","text":"Describe this screenshot."}]}]}`,
		fakeBase64,
	))
	require.NoError(t, validateAnthropicContextLimitWithCap(imgBody, 5000))
}

func TestValidateAnthropicContextLimit_DisabledWhenZero(t *testing.T) {
	bigText := strings.Repeat("x", 500000)
	bigBody := []byte(fmt.Sprintf(`{"model":"claude-opus-5-5","messages":[{"role":"user","content":%q}]}`, bigText))
	require.NoError(t, validateAnthropicContextLimitWithCap(bigBody, 0))
}
