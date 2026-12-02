package service

import (
	"context"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/stretchr/testify/require"
)

func TestBuildUpstreamRequest_SetsLongStreamHTTP2Profile(t *testing.T) {
	svc := &GatewayService{cfg: &config.Config{}}
	acct := &Account{
		ID:       1,
		Platform: PlatformAnthropic,
		Type:     AccountTypeOAuth,
	}
	body := []byte(`{"model":"claude-sonnet-4-6","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)

	req, _, err := svc.buildUpstreamRequest(context.Background(), nil, acct, body, "tok", "oauth", "claude-sonnet-4-6", true, false)
	require.NoError(t, err)
	require.Equal(t, HTTPUpstreamProfileLongStream, HTTPUpstreamProfileFromContext(req.Context()))

	apiAcct := &Account{
		ID:       2,
		Platform: PlatformAnthropic,
		Type:     AccountTypeAPIKey,
	}
	passReq, _, err := svc.buildUpstreamRequestAnthropicAPIKeyPassthrough(context.Background(), nil, apiAcct, body, "sk-ant-test")
	require.NoError(t, err)
	require.Equal(t, HTTPUpstreamProfileLongStream, HTTPUpstreamProfileFromContext(passReq.Context()))
}
