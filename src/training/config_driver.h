#pragma once
/// @file config_driver.h
/// V3 self-play and AdamW loop driven by a parsed training config.

#include "config/config.h"

namespace riftbound::training {

/// Validates every deck list in the self and opponent pools
/// (DeckValidator::validateOn `legality_date`; 0 = the UTC calendar date,
/// resolveLegalityDate). Returns the date it validated on. Throws
/// std::runtime_error naming each deck that does not load or is illegal,
/// with its errors (a repeated error once, with its count). runConfigTraining
/// calls it with training.legality_date before building the model, so a bad
/// pool fails at startup, not mid-run.
int validateDeckPools(const ::riftbound::config::DeckPools& pools, int legality_date);

/// Runs every iteration in the config. Returns how many iterations finished.
int runConfigTraining(const ::riftbound::config::Config& cfg);

}  // namespace riftbound::training
