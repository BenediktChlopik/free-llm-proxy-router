package strategy

import (
	"log"
	"sort"
	"strings"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategySimilar prefers models from the same family as a target model.
// The target family is specified in the config (proxy.similar.model_family).
type StrategySimilar struct {
	// TargetFamily is the family ID to prefer (e.g. "llama-3.1-70b").
	TargetFamily string
}

func (s *StrategySimilar) Name() string { return "similar" }

func (s *StrategySimilar) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/similar: Rank: %d entries to rank, targetFamily=%q", len(entries), s.TargetFamily)
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/similar: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := similarScore(e, s.TargetFamily, enriched)
		log.Printf("debug: strategy/similar: entry %d provider=%s model=%s score=%f", i, e.ProviderID, e.ModelID, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/similar: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}

func similarScore(e catalog.CatalogEntry, targetFamily string, enriched *models.EnrichedCatalog) float64 {
	log.Printf("debug: strategy/similar: similarScore: provider=%s model=%s targetFamily=%q", e.ProviderID, e.ModelID, targetFamily)
	if targetFamily == "" {
		log.Printf("debug: strategy/similar: similarScore: no target family, returning 5.0")
		return 5.0 // no target — neutral rank
	}
	lower := strings.ToLower(targetFamily)

	// Check enriched family
	if enriched != nil {
		log.Printf("debug: strategy/similar: similarScore: enriched catalog available, checking %d models", len(enriched.Models))
		for _, em := range enriched.Models {
			if !strings.EqualFold(em.Family, targetFamily) {
				continue
			}
			for _, inst := range em.Instances {
				if inst.ProviderID == e.ProviderID && inst.ModelID == e.ModelID {
					log.Printf("debug: strategy/similar: similarScore: exact family match -> 1.0")
					return 1.0 // exact family match
				}
			}
		}
	} else {
		log.Printf("debug: strategy/similar: similarScore: enriched catalog is nil")
	}

	// Fallback: substring family match in model ID
	if strings.Contains(strings.ToLower(e.ModelID), lower) {
		log.Printf("debug: strategy/similar: similarScore: substring match -> 1.5")
		return 1.5
	}

	// Detected family match
	detected := models.DetectFamily(e.ModelID)
	log.Printf("debug: strategy/similar: similarScore: detected family=%q", detected)
	if strings.EqualFold(detected, targetFamily) {
		log.Printf("debug: strategy/similar: similarScore: detected family match -> 1.2")
		return 1.2
	}

	log.Printf("debug: strategy/similar: similarScore: no match -> 5.0")
	return 5.0 // no match
}
