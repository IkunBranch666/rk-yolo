#ifndef MARITIME_YOLO26_BENCHMARK_STATS_H
#define MARITIME_YOLO26_BENCHMARK_STATS_H

#include <cstddef>
#include <limits>
#include <vector>

class BenchmarkStats {
public:
    explicit BenchmarkStats(std::size_t max_samples = 1000000);

    void Add(double value);
    std::size_t Count() const { return count_; }
    double Mean() const;
    double Minimum() const;
    double Maximum() const;
    double Percentile(double fraction) const;
    const std::vector<double>& Samples() const { return samples_; }

private:
    std::size_t max_samples_;
    std::size_t count_ = 0;
    double total_ = 0.0;
    double minimum_ = std::numeric_limits<double>::infinity();
    double maximum_ = 0.0;
    std::vector<double> samples_;
};

#endif
