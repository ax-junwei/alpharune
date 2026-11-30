#pragma once
/// @file determinizer_mode.h
/// How a sampled world draws the opponent's unseen cards (determinizer.h),
/// apart from the sampler so agent headers can name it cheaply.

#include <string>

namespace riftbound {

/// Uniform: from a legal deck around the opponent's legend (the default).
/// Weighted: from the tournament lists of that legend, conditioned on what
/// the observer has seen (agents/deck_prior.h).
enum class DeterminizerMode { Uniform, Weighted };

/// "uniform" / "weighted".
const char* toString(DeterminizerMode mode);

/// A search agent's determinizer: the mode, and for Weighted the tournament
/// lists' region filter (a RegionFilter::parse spec, "ALL" by default).
struct DeterminizerOptions {
    DeterminizerMode mode = DeterminizerMode::Uniform;
    std::string region = "ALL";
};

}  // namespace riftbound
