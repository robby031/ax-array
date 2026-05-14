use core::alloc::Layout;
use core::mem::{self, MaybeUninit};
use core::ptr::NonNull;
#[cfg(feature = "metrics")]
use core::sync::atomic::{AtomicU64, Ordering};

use super::types::{EMPTY, FlatArray, Slot};

/// Stable cache-line prefetch. No-op on unknown platforms.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn prefetch_ptr<T>(p: *const T) {
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn prefetch_ptr<T>(p: *const T) {
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
pub fn prefetch_ptr<T>(_p: *const T) {}

impl<K, V, S> FlatArray<K, V, S> {
    /// Layout of the single backing allocation for `cap` slots, plus the byte
    /// offset at which the meta region starts (`= cap * size_of::<Slot>()`).
    pub(crate) fn alloc_layout(cap: usize) -> (Layout, usize) {
        let slot_size = mem::size_of::<Slot<K, V>>();
        let slot_align = mem::align_of::<Slot<K, V>>().max(1);
        let data_bytes = slot_size
            .checked_mul(cap)
            .expect("FlatArray allocation size overflow");
        // meta is `cap` bytes of u8 (align 1) appended after the data region.
        let total = data_bytes
            .checked_add(cap)
            .expect("FlatArray allocation size overflow");
        let layout = Layout::from_size_align(total, slot_align)
            .expect("FlatArray allocation layout invalid");
        (layout, data_bytes)
    }

    /// Allocate a fresh backing block for `cap` slots. The meta region is
    /// initialized to `EMPTY`; the data region is left uninitialized.
    ///
    /// Returns `(data_base, meta_ptr)`.
    pub(crate) fn alloc_table(cap: usize) -> (NonNull<MaybeUninit<Slot<K, V>>>, *mut u8) {
        let (layout, meta_off) = Self::alloc_layout(cap);
        // SAFETY: `cap >= 16`, so the layout has non-zero size.
        let raw = unsafe { alloc::alloc::alloc(layout) };
        let base = match NonNull::new(raw) {
            Some(p) => p,
            None => alloc::alloc::handle_alloc_error(layout),
        };
        let meta = unsafe { raw.add(meta_off) };
        // SAFETY: `meta` points to `cap` writable bytes within the allocation.
        unsafe { core::ptr::write_bytes(meta, EMPTY, cap) };
        (base.cast(), meta)
    }

    /// Pointer to the data region (slot 0).
    #[inline(always)]
    pub(crate) fn data_ptr(&self) -> *mut MaybeUninit<Slot<K, V>> {
        self.ptr.as_ptr()
    }

    pub unsafe fn data_ref(&self, idx: usize) -> &Slot<K, V> {
        unsafe { (*self.data_ptr().add(idx)).assume_init_ref() }
    }

    pub unsafe fn data_mut(&mut self, idx: usize) -> &mut Slot<K, V> {
        unsafe { (*self.data_ptr().add(idx)).assume_init_mut() }
    }

    pub unsafe fn data_read(&self, idx: usize) -> Slot<K, V> {
        unsafe { (*self.data_ptr().add(idx)).assume_init_read() }
    }

    pub unsafe fn data_write(&mut self, idx: usize, slot: Slot<K, V>) {
        unsafe { (*self.data_ptr().add(idx)).write(slot); }
    }

    pub unsafe fn data_drop(&mut self, idx: usize) {
        unsafe {
            (*self.data_ptr().add(idx)).assume_init_drop();
        }
    }

    #[cfg(feature = "metrics")]
    fn histogram_bucket(probe_len: usize) -> usize {
        if probe_len == 0 {
            0
        } else {
            (64 - (probe_len.leading_zeros() as usize)).min(63)
        }
    }

    #[cfg(feature = "metrics")]
    pub fn record_probe(&self, probe_len: usize) {
        let bucket = Self::histogram_bucket(probe_len);
        self.probe_histogram[bucket].fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(feature = "metrics")]
    pub fn record_probe_hit(&self, probe_len: usize) {
        let bucket = Self::histogram_bucket(probe_len);
        self.probe_histogram_hit[bucket].fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(feature = "metrics")]
    pub fn record_probe_miss(&self, probe_len: usize) {
        let bucket = Self::histogram_bucket(probe_len);
        self.probe_histogram_miss[bucket].fetch_add(1, Ordering::Relaxed);
    }

    /// Records histogram + probe count + total probes in one call.
    /// Intentionally skips max_probe CAS loop — too expensive on hot write path.
    #[cfg(feature = "metrics")]
    #[inline]
    pub fn record_write_metrics(&self, probe_len: usize) {
        self.record_probe(probe_len);
        let probe_len = probe_len as u64;
        self.probe_count.fetch_add(1, Ordering::Relaxed);
        self.total_probes.fetch_add(probe_len, Ordering::Relaxed);
    }

    #[cfg(feature = "metrics")]
    pub fn calculate_percentile(
        &self,
        histogram: &[AtomicU64],
        total: u64,
        percentile: f64,
    ) -> u64 {
        if total == 0 {
            return 0;
        }
        let target = (total as f64 * percentile) as u64;
        let mut cumulative = 0u64;
        for (i, bucket) in histogram.iter().enumerate() {
            let count = bucket.load(Ordering::Relaxed);
            cumulative += count;
            if cumulative >= target {
                if i == 0 {
                    return 1;
                }
                return 1u64 << (i - 1);
            }
        }
        1u64 << 63
    }
}
