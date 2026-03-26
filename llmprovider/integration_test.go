package llmprovider

import (
	"os"
	"testing"
)

// Integration tests for MiniMax provider.
// These tests require a valid MINIMAX_API_KEY environment variable.
// Run with: go test -tags=integration -run TestIntegration ./llmprovider/

func TestIntegrationMiniMaxClientCreation(t *testing.T) {
	apiKey := os.Getenv("MINIMAX_API_KEY")
	if apiKey == "" {
		t.Skip("MINIMAX_API_KEY not set, skipping integration test")
	}

	client := NewChatClient(ProviderMiniMax, apiKey)
	if client == nil {
		t.Fatal("expected non-nil MiniMax client")
	}
}

func TestIntegrationProviderSelection(t *testing.T) {
	apiKey := os.Getenv("MINIMAX_API_KEY")
	if apiKey == "" {
		t.Skip("MINIMAX_API_KEY not set, skipping integration test")
	}

	// Test that provider selection works end-to-end
	provider := GetProvider("minimax")
	if !provider.IsMiniMax() {
		t.Fatal("expected MiniMax provider")
	}

	client := NewChatClient(provider.Name, apiKey)
	if client == nil {
		t.Fatal("expected non-nil client")
	}

	// Verify model resolution
	model := provider.GetModelID("MiniMax M2.7")
	if model != "MiniMax-M2.7" {
		t.Errorf("expected model ID %q, got %q", "MiniMax-M2.7", model)
	}

	// Verify temperature clamping
	temp := provider.ClampTemperature(0.0)
	if temp <= 0.0 {
		t.Errorf("MiniMax temperature should be > 0, got %v", temp)
	}
}

func TestIntegrationOpenAIFallback(t *testing.T) {
	// Test that when an unknown provider is specified, OpenAI is used as fallback
	provider := GetProvider("nonexistent")
	if provider.IsMiniMax() {
		t.Fatal("unknown provider should fallback to OpenAI, not MiniMax")
	}
	if provider.Name != ProviderOpenAI {
		t.Errorf("expected OpenAI fallback, got %q", provider.Name)
	}

	// Verify OpenAI provider preserves original behavior
	model := provider.GetModelID("GPT Turbo")
	if model != "gpt-3.5-turbo" {
		t.Errorf("expected GPT-3.5-turbo model, got %q", model)
	}
}
