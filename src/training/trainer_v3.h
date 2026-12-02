#pragma once
/// @file trainer_v3.h
/// One AdamW step on V3: policy cross-entropy against the search policy
/// target (visits or Gumbel π'), value MSE, optional entropy bonus.
/// With `TrainerConfig::mask_uniform_policy` (S2; on under Gumbel), rows
/// with `ReplaySample::skip_policy` (uniform-target fallback) are left out
/// of the policy loss and the entropy bonus; value MSE still uses every
/// row. With the mask off the loss is the pre-S2 one.
///
/// Visit counts are stored on action ids. The head has one logit per
/// description, so the logit of an action is the logit of its slot
/// (`actionIdSlot`). The softmax is over the decision's legal actions,
/// not over the whole head: illegal descriptions stay out of the loss,
/// and two legal actions that share a slot share a logit.

#include "ml/v3_model.h"
#include "training/replay_buffer.h"
#include "training/trainer_config.h"

#include <torch/torch.h>

#include <memory>
#include <string>
#include <vector>

namespace riftbound::training {

/// One AdamW step. With the mask on, policy and entropy are means over the
/// unmasked (`!skip_policy`) rows; `n_policy_rows` is that count and
/// `masked_fraction` is the skipped fraction of the batch. With the mask
/// off, `n_policy_rows` is the batch size and `masked_fraction` is 0.
struct TrainerStepStats {
    float policy_loss = 0.0f;
    float value_loss = 0.0f;
    float total_loss = 0.0f;
    int n_policy_rows = 0;
    float masked_fraction = 0.0f;
};

class TrainerV3 {
public:
    TrainerV3(::riftbound::ml::V3Model model,
              const TrainerConfig& cfg,
              torch::Device device = torch::kCPU);

    TrainerStepStats step(const std::vector<ReplaySample>& batch);

    void save(const std::string& path);
    void load(const std::string& path);

    ::riftbound::ml::V3Model& model() { return model_; }

    void setEntropyCoef(double c) { cfg_.entropy_coef = c; }
    void setFreezeValueHead(bool freeze) { cfg_.freeze_value_head = freeze; }
    void setMaskUniformPolicy(bool on) { cfg_.mask_uniform_policy = on; }
    bool maskUniformPolicy() const { return cfg_.mask_uniform_policy; }

private:
    ::riftbound::ml::V3Model model_;
    TrainerConfig cfg_;
    torch::Device device_;
    std::unique_ptr<torch::optim::AdamW> optimizer_;
};

}  // namespace riftbound::training
