// Fitted by apps/uncertainty/tinymind_uncertainty.py. Pass to
// QTemporalUncertainty::setCombiner(kUncertaintyWeights, kUncertaintyBias).
// Q12 weights for disagreement, drift, flips, confidence.
#pragma once
#include <cstdint>
static const int32_t kUncertaintyWeights[4] = {-871, -73002, 9144, 153874};
static const int32_t kUncertaintyBias = -156592;
