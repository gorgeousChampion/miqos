#pragma once
// Synthetic data and diagnostics for calibration_probe only.
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace miqos::execution::probe {
struct Quality {
    char prompt_hash[65]{};
    unsigned labels{}, positions[3]{};
    double mean_nll{}, probability[256]{};
};

// Use the installed tokenizer to fill an exact budget. No truncation of
// the question or facts. The separate segments have explicit separators.
template<class Encode>
void retrieval(std::span<int> tokens, unsigned question, unsigned depth, Quality& q, Encode encode) {
    if ((depth != 10 && depth != 50 && depth != 90 && depth != 100) ||
        tokens.size() < 256 || question > tokens.size() / 16)
        throw std::runtime_error("Invalid retrieval protocol.");
    const auto filler = encode(" This shelf stores paper maps. The next box contains old postcards.\n");
    std::vector<int> tail(tokens.begin(), tokens.begin() + question);
    const auto end = tokens.size() - question;
    for (size_t i = 0; i < end; ++i) tokens[i] = filler[i % filler.size()];
    const auto insert = [&](unsigned index, unsigned percent, const char* text) {
        const auto fact = encode(text);
        const auto at = tokens.size() * percent / 100;
        if (at + fact.size() >= end) throw std::runtime_error("Retrieval fact overlaps the question.");
        q.positions[index] = static_cast<unsigned>(at);
        std::copy(fact.begin(), fact.end(), tokens.begin() + at);
    };
    insert(0, depth == 100 ? 10 : depth, "\nThe access code for the amber box is 3719.\n");
    if (depth == 100) {
        insert(1, 50, "\nThe access code for the violet box is 8256.\n");
        insert(2, 90, "\nThe access code for the silver box is 4602.\n");
    }
    std::copy(tail.begin(), tail.end(), tokens.begin() + end);
}

// Replay after timing, teacher-forcing the same prompt suffix even if
// greedy answers diverged. Compress the final distribution into fixed
// token-ID buckets for a bounded, coarse divergence measurement.
template<class Decode, class Logits>
void score(Quality& q, std::span<const int> input, unsigned batch, Decode decode, Logits logits) {
    if (input.size() < 2) throw std::runtime_error("Need at least two prompt tokens.");
    q.labels = static_cast<unsigned>(std::min<size_t>(16, input.size() - 1));
    const auto prefix = input.size() - q.labels;
    for (size_t i = 0; i < prefix; i += batch)
        decode(input.subspan(i, std::min<size_t>(batch, prefix - i)));
    for (size_t i = prefix; i <= input.size(); ++i) {
        const auto values = logits();
        const double peak = *std::max_element(values.begin(), values.end());
        double total = 0;
        for (size_t id = 0; id < values.size(); ++id) {
            const double weight = std::exp(values[id] - peak);
            total += weight;
            if (i == input.size()) q.probability[id % std::size(q.probability)] += weight;
        }
        if (!std::isfinite(total) || total <= 0) throw std::runtime_error("Invalid distribution.");
        if (i == input.size()) {
            for (auto& mass : q.probability) mass /= total;
        } else {
            const auto label = static_cast<size_t>(input[i]);
            if (label >= values.size() || !std::isfinite(values[label]))
                throw std::runtime_error("Invalid teacher-forced label.");
            q.mean_nll += (std::log(total) + peak - values[label]) / q.labels;
            decode(input.subspan(i, 1));
        }
    }
}
} // namespace miqos::execution::probe
