package models

import (
	"log"
	"os"
	"strings"

	"gopkg.in/yaml.v3"
)

var loadedCapabilityPatterns []KnownCapabilityPattern

// LoadCapabilities reads capability patterns from a YAML file.
// Call this once at startup before using DetectCapabilities.
func LoadCapabilities(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var patterns []KnownCapabilityPattern
	if err := yaml.Unmarshal(data, &patterns); err != nil {
		return err
	}
	loadedCapabilityPatterns = patterns
	return nil
}

// DetectCapabilities returns all capabilities inferred from a model ID string.
// Matching is based on the YAML patterns; no capabilities are hardcoded here.
func DetectCapabilities(modelID string) []Capability {
	log.Printf("debug: models: DetectCapabilities(%s)", modelID)
	lower := strings.ToLower(modelID)
	seen := map[Capability]bool{}
	var caps []Capability

	for i, pattern := range loadedCapabilityPatterns {
		for _, kw := range pattern.Keywords {
			if strings.Contains(lower, strings.ToLower(kw)) {
				log.Printf("debug: models: DetectCapabilities pattern[%d]: %s contains %s -> %s", i, pattern.Capability, kw, pattern.Capability)
				if !seen[pattern.Capability] {
					seen[pattern.Capability] = true
					caps = append(caps, pattern.Capability)
				}
				break
			}
		}
	}
	log.Printf("debug: models: DetectCapabilities(%s): returning %v", modelID, caps)
	return caps
}
