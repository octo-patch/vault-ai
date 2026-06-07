package llmprovider

import (
	"regexp"
	"strings"

	openai "github.com/sashabaranov/go-openai"
)

const (
	ProviderOpenAI  = "openai"
	ProviderMiniMax = "minimax"

	MiniMaxBaseURL = "https://api.minimax.io/v1"
)

// Provider holds configuration for an LLM chat completion provider.
type Provider struct {
	Name   string
	Models map[string]string // display name -> API model ID
}

// OpenAIProvider returns the default OpenAI provider configuration.
func OpenAIProvider() *Provider {
	return &Provider{
		Name: ProviderOpenAI,
		Models: map[string]string{
			"GPT Turbo":   openai.GPT3Dot5Turbo,
			"GPT Davinci": openai.GPT3TextDavinci003,
		},
	}
}

// MiniMaxProvider returns the MiniMax provider configuration.
func MiniMaxProvider() *Provider {
	return &Provider{
		Name: ProviderMiniMax,
		Models: map[string]string{
			"MiniMax M3":             "MiniMax-M3",
			"MiniMax M2.7":           "MiniMax-M2.7",
			"MiniMax M2.7 Highspeed": "MiniMax-M2.7-highspeed",
		},
	}
}

// GetProvider returns the provider configuration by name.
func GetProvider(name string) *Provider {
	switch strings.ToLower(name) {
	case ProviderMiniMax:
		return MiniMaxProvider()
	default:
		return OpenAIProvider()
	}
}

// NewChatClient creates an openai.Client configured for this provider.
func NewChatClient(providerName, apiKey string) *openai.Client {
	if strings.ToLower(providerName) == ProviderMiniMax {
		config := openai.DefaultConfig(apiKey)
		config.BaseURL = MiniMaxBaseURL
		return openai.NewClientWithConfig(config)
	}
	return openai.NewClient(apiKey)
}

// DefaultModel returns the default chat model for this provider.
func (p *Provider) DefaultModel() string {
	if p.Name == ProviderMiniMax {
		return "MiniMax-M3"
	}
	return openai.GPT3Dot5Turbo
}

// GetModelID resolves a display name to an API model ID.
// Falls back to the display name itself if not found in the map.
func (p *Provider) GetModelID(displayName string) string {
	if id, ok := p.Models[displayName]; ok {
		return id
	}
	return displayName
}

// ClampTemperature adjusts temperature for provider-specific constraints.
// MiniMax requires temperature in (0.0, 1.0].
func (p *Provider) ClampTemperature(temp float32) float32 {
	if p.Name == ProviderMiniMax {
		if temp <= 0.0 {
			return 0.01
		}
		if temp > 1.0 {
			return 1.0
		}
	}
	return temp
}

// IsMiniMax returns true if this is the MiniMax provider.
func (p *Provider) IsMiniMax() bool {
	return p.Name == ProviderMiniMax
}

// UsesChatCompletionAPI returns true if the model uses the ChatCompletion API
// (as opposed to the legacy Completion API).
func (p *Provider) UsesChatCompletionAPI(model string) bool {
	if p.Name == ProviderMiniMax {
		return true // MiniMax always uses the ChatCompletion API
	}
	return model != openai.GPT3TextDavinci003
}

var thinkTagRegex = regexp.MustCompile(`(?s)<think>.*?</think>\s*`)

// StripThinkingTags removes <think>...</think> tags from MiniMax responses.
// MiniMax M3 / M2.7 models may include thinking tags in their output.
func (p *Provider) StripThinkingTags(response string) string {
	if p.Name == ProviderMiniMax {
		return strings.TrimSpace(thinkTagRegex.ReplaceAllString(response, ""))
	}
	return response
}
