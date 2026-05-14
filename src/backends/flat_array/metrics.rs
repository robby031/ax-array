#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering;

use super::types::FlatArray;

impl<K, V, S> FlatArray<K, V, S> {
    #[cfg(feature = "metrics")]
    pub fn resize_count(&self) -> u64 {
        self.resize_count.load(Ordering::Relaxed)
    }

    #[cfg(feature = "metrics")]
    pub fn avg_probe(&self) -> f64 {
        let probe_count = self.probe_count.load(Ordering::Relaxed);
        if probe_count == 0 {
            0.0
        } else {
            self.total_probes.load(Ordering::Relaxed) as f64 / probe_count as f64
        }
    }

    #[cfg(feature = "metrics")]
    pub fn max_probe(&self) -> u64 {
        self.max_probe.load(Ordering::Relaxed)
    }

    #[cfg(feature = "metrics")]
    pub fn total_probes(&self) -> u64 {
        self.total_probes.load(Ordering::Relaxed)
    }

    #[cfg(feature = "metrics")]
    pub fn probe_count(&self) -> u64 {
        self.probe_count.load(Ordering::Relaxed)
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstone_count
    }

    #[cfg(feature = "metrics")]
    pub fn p95_probe(&self) -> u64 {
        let total = self.probe_count.load(Ordering::Relaxed);
        self.calculate_percentile(&self.probe_histogram, total, 0.95)
    }

    #[cfg(feature = "metrics")]
    pub fn p99_probe(&self) -> u64 {
        let total = self.probe_count.load(Ordering::Relaxed);
        self.calculate_percentile(&self.probe_histogram, total, 0.99)
    }

    #[cfg(feature = "metrics")]
    pub fn probe_hit_count(&self) -> u64 {
        self.probe_histogram_hit
            .iter()
            .map(|b| b.load(Ordering::Relaxed))
            .sum()
    }

    #[cfg(feature = "metrics")]
    pub fn probe_miss_count(&self) -> u64 {
        self.probe_histogram_miss
            .iter()
            .map(|b| b.load(Ordering::Relaxed))
            .sum()
    }

    #[cfg(feature = "metrics")]
    pub fn p95_probe_hit(&self) -> u64 {
        let total = self.probe_hit_count();
        self.calculate_percentile(&self.probe_histogram_hit, total, 0.95)
    }

    #[cfg(feature = "metrics")]
    pub fn p99_probe_hit(&self) -> u64 {
        let total = self.probe_hit_count();
        self.calculate_percentile(&self.probe_histogram_hit, total, 0.99)
    }

    #[cfg(feature = "metrics")]
    pub fn p95_probe_miss(&self) -> u64 {
        let total = self.probe_miss_count();
        self.calculate_percentile(&self.probe_histogram_miss, total, 0.95)
    }

    #[cfg(feature = "metrics")]
    pub fn p99_probe_miss(&self) -> u64 {
        let total = self.probe_miss_count();
        self.calculate_percentile(&self.probe_histogram_miss, total, 0.99)
    }

    #[cfg(feature = "metrics")]
    pub fn probe_histogram_hit_counts(&self) -> Vec<u64> {
        self.probe_histogram_hit
            .iter()
            .map(|b| b.load(Ordering::Relaxed))
            .collect()
    }

    #[cfg(feature = "metrics")]
    pub fn probe_histogram_miss_counts(&self) -> Vec<u64> {
        self.probe_histogram_miss
            .iter()
            .map(|b| b.load(Ordering::Relaxed))
            .collect()
    }

    #[cfg(feature = "metrics")]
    pub fn memory_usage_bytes(&self) -> usize {
        let (layout, _) = Self::alloc_layout(self.mask + 1);
        layout.size()
    }

    #[cfg(feature = "metrics")]
    pub fn peak_capacity(&self) -> u64 {
        self.peak_capacity.load(Ordering::Relaxed)
    }
}
