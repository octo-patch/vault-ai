package postapi

import (
	"github.com/pashpashpash/vault/llmprovider"
	"github.com/pashpashpash/vault/vectordb"

	cache "github.com/patrickmn/go-cache"
	openai "github.com/sashabaranov/go-openai"
)

type HandlerContext struct {
	embeddingClient *openai.Client
	chatClient      *openai.Client
	chatProvider    *llmprovider.Provider
	cache           *cache.Cache
	vectorDB        vectordb.VectorDB
}

func NewHandlerContext(embeddingClient *openai.Client, chatClient *openai.Client,
	chatProvider *llmprovider.Provider, vectorDB vectordb.VectorDB) *HandlerContext {
	return &HandlerContext{
		embeddingClient: embeddingClient,
		chatClient:      chatClient,
		chatProvider:    chatProvider,
		cache:           cache.New(cache.NoExpiration, cache.NoExpiration),
		vectorDB:        vectorDB,
	}
}
