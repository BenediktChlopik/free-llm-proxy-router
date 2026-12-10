package strategy

import (
	"log"
	"sort"
	"strings"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/reliability"
)

// StrategyAdaptive combines reliability, speed, and model tier signals.
// When OpenRouter is available, it builds a models[] array for native fallback.
//
// OpenRouter native fallback: the proxy layer reads the top-N OpenRouter entries
// and includes them in a models[] array, letting OpenRouter handle intra-provider
// fallback automatically.
type StrategyAdaptive struct {
	Tracker *reliability.Tracker
	// OpenRouterNativeFallbackN is how many free models to include in models[] array.
	OpenRouterNativeFallbackN int
}

func (s *StrategyAdaptive) Name() string { return "adaptive" }

func (s *StrategyAdaptive) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: StrategyAdaptive.Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	successRate := successRates(s.Tracker)
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: StrategyAdaptive.Rank: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := s.adaptiveScore(e, successRate(e.ProviderID), enriched)
		log.Printf("debug: StrategyAdaptive.Rank: entry %d provider=%s model=%s score=%.4f", i, e.ProviderID, e.ModelID, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: StrategyAdaptive.Rank: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	log.Printf("debug: StrategyAdaptive.Rank: ranked %d candidates after sorting", len(ranked))
	return ranked
}

// OpenRouterModels returns the top-N OpenRouter free models for native fallback.
// The proxy uses these in a models[] array so OpenRouter handles intra-provider routing.
func (s *StrategyAdaptive) OpenRouterModels(entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []string {
	n := s.OpenRouterNativeFallbackN
	if n <= 0 {
		n = 5
	}
	ranked := s.Rank(Request{}, entries, enriched)
	var out []string
	for _, r := range ranked {
		if strings.ToLower(r.ProviderID) == "openrouter" {
			out = append(out, r.ModelID)
			if len(out) >= n {
				break
			}
		}
	}
	return out
}

func (s *StrategyAdaptive) adaptiveScore(e catalog.CatalogEntry, successRate float64, enriched *models.EnrichedCatalog) float64 {
	log.Printf("debug: StrategyAdaptive.adaptiveScore: provider=%s model=%s successRate=%.4f", e.ProviderID, e.ModelID, successRate)
	// Reliability component (0.0 - 1.0, inverted: 0 = perfect)
	reliability := 1.0 - successRate

	// Speed component (lower = faster provider)
	speedScore, ok := providerSpeedScore[e.ProviderID]
	if !ok {
		speedScore = 7.0
		log.Printf("debug: StrategyAdaptive.adaptiveScore: unknown provider %s, speedScore=7.0", e.ProviderID)
	}

	// Parameter size (prefer balanced models 14-79B by default)
	params := e.ParamScale()
	tierName := models.ClassifyTier(params)
	var tierScore float64
	switch tierName {
	case models.TierBalanced:
		tierScore = 1.0
	case models.TierSmall:
		tierScore = 1.5
	case models.TierPerformance:
		tierScore = 2.0
	case models.TierTiny:
		tierScore = 2.5
	default:
		tierScore = 1.0
		log.Printf("debug: StrategyAdaptive.adaptiveScore: unknown tier %s", tierName)
	}

	log.Printf("debug: StrategyAdaptive.adaptiveScore: reliability=%.4f speedScore=%.1f tierScore=%.1f tier=%s", reliability, speedScore, tierScore, tierName)

	// Weighted combination
	result := reliability*3.0 + speedScore*0.5 + tierScore*1.0
	log.Printf("debug: StrategyAdaptive.adaptiveScore: final score=%.4f", result)
	return result
}
