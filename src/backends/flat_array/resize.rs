use core::hash::{BuildHasher, Hash};

#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering;

use super::types::{DELETED, EMPTY, FlatArray};

impl<K: Eq + Hash, V, S: BuildHasher> FlatArray<K, V, S> {
    pub fn needs_resize(&self) -> bool {
        self.len >= self.resize_threshold
    }

    /// Allocate a fresh backing block of `new_cap` slots, rehash every live
    /// entry into it, then free the old allocation. Used by both `resize`
    /// (grow) and `compact` (same capacity, drop tombstones).
    fn rehash_into(&mut self, new_cap: usize) {
        let (new_ptr, new_meta) = Self::alloc_table(new_cap);
        let new_data = new_ptr.as_ptr();
        let new_mask = new_cap - 1;
        let old_cap = self.mask + 1;

        for old_idx in 0..old_cap {
            let m = unsafe { *self.meta.add(old_idx) };
            if m != EMPTY && m != DELETED {
                // Move the slot out of the old allocation.
                let slot = unsafe { (*self.data_ptr().add(old_idx)).assume_init_read() };
                let hash = {
                    use core::hash::Hasher;
                    let mut state = self.hasher.build_hasher();
                    slot.key.hash(&mut state);
                    state.finish()
                };
                let fp = Self::fingerprint(hash);
                let mut idx = (hash as usize) & new_mask;
                loop {
                    if unsafe { *new_meta.add(idx) } == EMPTY {
                        unsafe {
                            (*new_data.add(idx)).write(slot);
                            *new_meta.add(idx) = fp;
                        }
                        break;
                    }
                    idx = (idx + 1) & new_mask;
                }
            }
        }

        // Every live slot has been moved out; free the old block as raw bytes.
        let (old_layout, _) = Self::alloc_layout(old_cap);
        let old_base = self.ptr.as_ptr() as *mut u8;

        self.ptr = new_ptr;
        self.meta = new_meta;
        self.mask = new_mask;
        self.resize_threshold = ((new_cap as f64) * self.load_factor) as usize;
        self.tombstone_count = 0;

        // SAFETY: `old_base` came from `alloc_table(old_cap)` with `old_layout`.
        unsafe { alloc::alloc::dealloc(old_base, old_layout) };
    }

    pub fn resize(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        self.rehash_into(new_cap);

        #[cfg(feature = "metrics")]
        {
            self.resize_count.fetch_add(1, Ordering::Relaxed);
            let new_cap_u64 = new_cap as u64;
            let current = self.peak_capacity.load(Ordering::Relaxed);
            if new_cap_u64 > current {
                let _ = self.peak_capacity.compare_exchange(
                    current,
                    new_cap_u64,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
        }
    }

    pub fn compact(&mut self) {
        let cap = self.mask + 1;
        self.rehash_into(cap);
    }
}
