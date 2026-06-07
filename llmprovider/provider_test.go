package llmprovider

import (
	"testing"

	openai "github.com/sashabaranov/go-openai"
)

func TestGetProvider_OpenAI(t *testing.T) {
	p := GetProvider("openai")
	if p.Name != ProviderOpenAI {
		t.Errorf("expected provider name %q, got %q", ProviderOpenAI, p.Name)
	}
	if p.DefaultModel() != openai.GPT3Dot5Turbo {
		t.Errorf("expected default model %q, got %q", openai.GPT3Dot5Turbo, p.DefaultModel())
	}
}

func TestGetProvider_MiniMax(t *testing.T) {
	p := GetProvider("minimax")
	if p.Name != ProviderMiniMax {
		t.Errorf("expected provider name %q, got %q", ProviderMiniMax, p.Name)
	}
	if p.DefaultModel() != "MiniMax-M3" {
		t.Errorf("expected default model %q, got %q", "MiniMax-M3", p.DefaultModel())
	}
}

func TestGetProvider_CaseInsensitive(t *testing.T) {
	p := GetProvider("MiniMax")
	if p.Name != ProviderMiniMax {
		t.Errorf("expected provider name %q, got %q", ProviderMiniMax, p.Name)
	}
}

func TestGetProvider_Default(t *testing.T) {
	p := GetProvider("unknown")
	if p.Name != ProviderOpenAI {
		t.Errorf("expected default provider %q, got %q", ProviderOpenAI, p.Name)
	}
}

func TestGetModelID_OpenAI(t *testing.T) {
	p := OpenAIProvider()
	tests := []struct {
		displayName string
		expected    string
	}{
		{"GPT Turbo", openai.GPT3Dot5Turbo},
		{"GPT Davinci", openai.GPT3TextDavinci003},
		{"unknown-model", "unknown-model"},
	}
	for _, tt := range tests {
		got := p.GetModelID(tt.displayName)
		if got != tt.expected {
			t.Errorf("GetModelID(%q) = %q, want %q", tt.displayName, got, tt.expected)
		}
	}
}

func TestGetModelID_MiniMax(t *testing.T) {
	p := MiniMaxProvider()
	tests := []struct {
		displayName string
		expected    string
	}{
		{"MiniMax M3", "MiniMax-M3"},
		{"MiniMax M2.7", "MiniMax-M2.7"},
		{"MiniMax M2.7 Highspeed", "MiniMax-M2.7-highspeed"},
		{"custom-model", "custom-model"},
	}
	for _, tt := range tests {
		got := p.GetModelID(tt.displayName)
		if got != tt.expected {
			t.Errorf("GetModelID(%q) = %q, want %q", tt.displayName, got, tt.expected)
		}
	}
}

func TestClampTemperature_OpenAI(t *testing.T) {
	p := OpenAIProvider()
	tests := []struct {
		input    float32
		expected float32
	}{
		{0.0, 0.0},
		{0.7, 0.7},
		{1.5, 1.5},
		{-0.1, -0.1},
	}
	for _, tt := range tests {
		got := p.ClampTemperature(tt.input)
		if got != tt.expected {
			t.Errorf("OpenAI ClampTemperature(%v) = %v, want %v", tt.input, got, tt.expected)
		}
	}
}

func TestClampTemperature_MiniMax(t *testing.T) {
	p := MiniMaxProvider()
	tests := []struct {
		input    float32
		expected float32
	}{
		{0.0, 0.01},
		{-0.5, 0.01},
		{0.01, 0.01},
		{0.7, 0.7},
		{1.0, 1.0},
		{1.5, 1.0},
		{2.0, 1.0},
	}
	for _, tt := range tests {
		got := p.ClampTemperature(tt.input)
		if got != tt.expected {
			t.Errorf("MiniMax ClampTemperature(%v) = %v, want %v", tt.input, got, tt.expected)
		}
	}
}

func TestIsMiniMax(t *testing.T) {
	if OpenAIProvider().IsMiniMax() {
		t.Error("OpenAI provider should not be MiniMax")
	}
	if !MiniMaxProvider().IsMiniMax() {
		t.Error("MiniMax provider should be MiniMax")
	}
}

func TestUsesChatCompletionAPI(t *testing.T) {
	openaiProvider := OpenAIProvider()
	minimaxProvider := MiniMaxProvider()

	// OpenAI: davinci uses Completion API, turbo uses ChatCompletion API
	if openaiProvider.UsesChatCompletionAPI(openai.GPT3TextDavinci003) {
		t.Error("Davinci should use Completion API, not ChatCompletion")
	}
	if !openaiProvider.UsesChatCompletionAPI(openai.GPT3Dot5Turbo) {
		t.Error("GPT-3.5-turbo should use ChatCompletion API")
	}

	// MiniMax: always uses ChatCompletion API
	if !minimaxProvider.UsesChatCompletionAPI("MiniMax-M3") {
		t.Error("MiniMax M3 should always use ChatCompletion API")
	}
	if !minimaxProvider.UsesChatCompletionAPI("MiniMax-M2.7") {
		t.Error("MiniMax should always use ChatCompletion API")
	}
	if !minimaxProvider.UsesChatCompletionAPI("MiniMax-M2.7-highspeed") {
		t.Error("MiniMax highspeed should always use ChatCompletion API")
	}
}

func TestStripThinkingTags(t *testing.T) {
	openaiProvider := OpenAIProvider()
	minimaxProvider := MiniMaxProvider()

	tests := []struct {
		name     string
		provider *Provider
		input    string
		expected string
	}{
		{
			name:     "OpenAI does not strip tags",
			provider: openaiProvider,
			input:    "<think>reasoning</think>Hello world",
			expected: "<think>reasoning</think>Hello world",
		},
		{
			name:     "MiniMax strips thinking tags",
			provider: minimaxProvider,
			input:    "<think>Let me think about this...</think>The answer is 42.",
			expected: "The answer is 42.",
		},
		{
			name:     "MiniMax strips multiline thinking tags",
			provider: minimaxProvider,
			input:    "<think>\nStep 1: analyze\nStep 2: conclude\n</think>\nHere is the answer.",
			expected: "Here is the answer.",
		},
		{
			name:     "MiniMax no thinking tags",
			provider: minimaxProvider,
			input:    "Just a normal response",
			expected: "Just a normal response",
		},
		{
			name:     "MiniMax strips multiple thinking blocks",
			provider: minimaxProvider,
			input:    "<think>first</think>Hello <think>second</think>world",
			expected: "Hello world",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.provider.StripThinkingTags(tt.input)
			if got != tt.expected {
				t.Errorf("StripThinkingTags() = %q, want %q", got, tt.expected)
			}
		})
	}
}

func TestNewChatClient_OpenAI(t *testing.T) {
	client := NewChatClient("openai", "test-key")
	if client == nil {
		t.Fatal("expected non-nil client")
	}
}

func TestNewChatClient_MiniMax(t *testing.T) {
	client := NewChatClient("minimax", "test-key")
	if client == nil {
		t.Fatal("expected non-nil client")
	}
}

func TestOpenAIProvider_Models(t *testing.T) {
	p := OpenAIProvider()
	if len(p.Models) != 2 {
		t.Errorf("expected 2 models, got %d", len(p.Models))
	}
	if _, ok := p.Models["GPT Turbo"]; !ok {
		t.Error("missing GPT Turbo model")
	}
	if _, ok := p.Models["GPT Davinci"]; !ok {
		t.Error("missing GPT Davinci model")
	}
}

func TestMiniMaxProvider_Models(t *testing.T) {
	p := MiniMaxProvider()
	if len(p.Models) != 3 {
		t.Errorf("expected 3 models, got %d", len(p.Models))
	}
	if _, ok := p.Models["MiniMax M3"]; !ok {
		t.Error("missing MiniMax M3 model")
	}
	if _, ok := p.Models["MiniMax M2.7"]; !ok {
		t.Error("missing MiniMax M2.7 model")
	}
	if _, ok := p.Models["MiniMax M2.7 Highspeed"]; !ok {
		t.Error("missing MiniMax M2.7 Highspeed model")
	}
}
