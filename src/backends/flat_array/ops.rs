use core::hash::{BuildHasher, Hash, Hasher};

#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering;

use super::types::{DELETED, EMPTY, FlatArray};

impl<K, V, S> Drop for FlatArray<K, V, S> {
    fn drop(&mut self) {
        let cap = self.mask + 1;
        for i in 0..cap {
            let m = unsafe { *self.meta.add(i) };
            if m != EMPTY && m != DELETED {
                unsafe {
                    self.data_drop(i);
                }
            }
        }
        let (layout, _) = Self::alloc_layout(cap);
        // SAFETY: `ptr` came from `alloc_table(cap)` with this exact layout.
        unsafe { alloc::alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout) };
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> FlatArray<K, V, S> {
    pub fn with_hasher(hasher: S) -> Self {
        Self::with_capacity_and_hasher(0, hasher)
    }

    pub fn with_capacity_and_hasher(cap: usize, hasher: S) -> Self {
        Self::with_capacity_and_hasher_and_load_factor(cap, hasher, 0.875)
    }

    pub fn with_capacity_and_hasher_and_load_factor(
        cap: usize,
        hasher: S,
        load_factor: f64,
    ) -> Self {
        let load_factor = load_factor.clamp(0.5, 0.98);
        let cap = if cap == 0 {
            16
        } else {
            ((cap as f64 / load_factor).ceil() as usize)
                .max(16)
                .next_power_of_two()
        };
        let resize_threshold = ((cap as f64) * load_factor) as usize;
        let (ptr, meta) = Self::alloc_table(cap);
        #[cfg(feature = "metrics")]
        let probe_histogram: Vec<core::sync::atomic::AtomicU64> = (0..64)
            .map(|_| core::sync::atomic::AtomicU64::new(0))
            .collect();
        #[cfg(feature = "metrics")]
        let probe_histogram_hit: Vec<core::sync::atomic::AtomicU64> = (0..64)
            .map(|_| core::sync::atomic::AtomicU64::new(0))
            .collect();
        #[cfg(feature = "metrics")]
        let probe_histogram_miss: Vec<core::sync::atomic::AtomicU64> = (0..64)
            .map(|_| core::sync::atomic::AtomicU64::new(0))
            .collect();
        Self {
            ptr,
            meta,
            mask: cap - 1,
            len: 0,
            hasher,
            load_factor,
            resize_threshold,
            #[cfg(feature = "metrics")]
            resize_count: core::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "metrics")]
            total_probes: core::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "metrics")]
            probe_count: core::sync::atomic::AtomicU64::new(0),
            tombstone_count: 0,
            #[cfg(feature = "metrics")]
            max_probe: core::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "metrics")]
            probe_histogram: probe_histogram.into_boxed_slice(),
            #[cfg(feature = "metrics")]
            probe_histogram_hit: probe_histogram_hit.into_boxed_slice(),
            #[cfg(feature = "metrics")]
            probe_histogram_miss: probe_histogram_miss.into_boxed_slice(),
            #[cfg(feature = "metrics")]
            peak_capacity: core::sync::atomic::AtomicU64::new(cap as u64),
        }
    }

    pub(crate) fn make_hash<Q: Hash + ?Sized>(&self, key: &Q) -> u64 {
        let mut state = self.hasher.build_hasher();
        key.hash(&mut state);
        state.finish()
    }

    pub(crate) fn fingerprint(hash: u64) -> u8 {
        ((hash >> 56) & 0x7F) as u8
    }

    pub(crate) fn probe_start(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    #[inline(always)]
    pub(crate) fn set_meta(&mut self, idx: usize, byte: u8) {
        // SAFETY: every caller masks `idx` with `self.mask`, so `idx < cap`.
        unsafe { *self.meta.add(idx) = byte };
    }

    pub fn meta_ptr(&self) -> *const u8 {
        self.meta as *const u8
    }
}
