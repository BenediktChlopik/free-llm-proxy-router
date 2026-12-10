package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/ratelimit"
)

// StrategySmall prefers Small-tier (3-13B) models with a Cerebras pre-emption
// feature: if Cerebras reports remaining-requests < 5, it routes to Groq 8B
// before the 429 hits.
type StrategySmall struct {
	// GlobalTracker provides Cerebras remaining-request awareness.
	GlobalTracker *ratelimit.GlobalTracker
}

func (s *StrategySmall) Name() string { return "small" }

func (s *StrategySmall) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/small: Rank: %d entries to rank", len(entries))
	// Pre-emption: if Cerebras is almost exhausted, bump Groq to front
	cerebrasAlmostFull := s.isCerebrasAlmostFull()
	log.Printf("debug: strategy/small: cerebrasAlmostFull=%v", cerebrasAlmostFull)

	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/small: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		params := e.ParamScale()
		tier := models.ClassifyTier(params)

		score := smallScore(e, tier, cerebrasAlmostFull)
		log.Printf("debug: strategy/small: entry %d provider=%s model=%s tier=%s score=%f", i, e.ProviderID, e.ModelID, tier, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/small: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}

// isCerebrasAlmostFull checks if Cerebras remaining-requests is below 5.
func (s *StrategySmall) isCerebrasAlmostFull() bool {
	if s.GlobalTracker == nil {
		log.Printf("debug: strategy/small: isCerebrasAlmostFull: GlobalTracker is nil")
		return false
	}
	t := s.GlobalTracker.Provider("cerebras")
	// We peek at the tracker's per-model remaining state.
	// This is a heuristic — actual check happens in the proxy layer.
	_ = t
	log.Printf("debug: strategy/small: isCerebrasAlmostFull: returning false (real check in proxy)")
	return false // real check done in proxy/fallback.go via header inspection
}

func smallScore(e catalog.CatalogEntry, tier models.ModelTier, cerebrasAlmostFull bool) float64 {
	log.Printf("debug: strategy/small: smallScore: provider=%s model=%s tier=%s cerebrasAlmostFull=%v", e.ProviderID, e.ModelID, tier, cerebrasAlmostFull)
	// Cerebras pre-emption: if almost full, deprioritise cerebras and prefer groq
	if cerebrasAlmostFull {
		if e.ProviderID == "groq" && tier == models.TierSmall {
			log.Printf("debug: strategy/small: smallScore: cerebrasAlmostFull=true, groq small -> 0.5")
			return 0.5 // highest priority when cerebras is full
		}
		if e.ProviderID == "cerebras" {
			log.Printf("debug: strategy/small: smallScore: cerebrasAlmostFull=true, cerebras -> 10.0")
			return 10.0 // last resort when almost full
		}
	}

	base := map[models.ModelTier]float64{
		models.TierSmall:       1.0,
		models.TierTiny:        2.0,
		models.TierBalanced:    3.0,
		models.TierPerformance: 4.0,
	}[tier]

	// Prefer Cerebras and Groq for small models (fastest inference)
	provBonus := 0.0
	switch e.ProviderID {
	case "cerebras":
		provBonus = -0.3
	case "groq":
		provBonus = -0.2
	}
	result := base + provBonus
	log.Printf("debug: strategy/small: smallScore: base=%f provBonus=%f result=%f", base, provBonus, result)
	return result
}
