#include "benchmark_stats.h"

#include <algorithm>
#include <cmath>

BenchmarkStats::BenchmarkStats(std::size_t max_samples)
    : max_samples_(std::max<std::size_t>(1, max_samples))
{
    samples_.reserve(std::min<std::size_t>(max_samples_, 100000));
}

void BenchmarkStats::Add(double value)
{
    if (!std::isfinite(value) || value < 0.0) return;
    ++count_;
    total_ += value;
    minimum_ = std::min(minimum_, value);
    maximum_ = std::max(maximum_, value);
    if (samples_.size() < max_samples_) samples_.push_back(value);
}

double BenchmarkStats::Mean() const
{
    return count_ == 0 ? 0.0 : total_ / static_cast<double>(count_);
}

double BenchmarkStats::Minimum() const
{
    return count_ == 0 ? 0.0 : minimum_;
}

double BenchmarkStats::Maximum() const
{
    return count_ == 0 ? 0.0 : maximum_;
}

double BenchmarkStats::Percentile(double fraction) const
{
    if (samples_.empty()) return 0.0;
    fraction = std::max(0.0, std::min(1.0, fraction));
    std::vector<double> sorted(samples_);
    std::sort(sorted.begin(), sorted.end());
    const double position = fraction * static_cast<double>(sorted.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    if (lower == upper) return sorted[lower];
    const double weight = position - static_cast<double>(lower);
    return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
}
