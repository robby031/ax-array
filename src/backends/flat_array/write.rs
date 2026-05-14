use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};
use core::mem;

#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering;
#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering as MetricsOrdering;

#[cfg(feature = "std")]
use crate::simd;

use super::types::{DELETED, EMPTY, FlatArray, Slot};

impl<K: Eq + Hash, V, S: BuildHasher> FlatArray<K, V, S> {
    pub fn clear(&mut self) {
        let cap = self.capacity();
        for i in 0..cap {
            let m = unsafe { *self.meta.add(i) };
            if m != EMPTY && m != DELETED {
                unsafe {
                    self.data_drop(i);
                }
            }
        }
        // SAFETY: `self.meta` points to `cap` writable bytes.
        unsafe { core::ptr::write_bytes(self.meta, EMPTY, cap) };
        self.len = 0;
        self.tombstone_count = 0;
    }

    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = self.make_hash(&key);
        self.insert_with_hash(key, value, hash)
    }

    pub fn insert_with_hash(&mut self, key: K, value: V, hash: u64) -> Option<V> {
        let fp = Self::fingerprint(hash);

        if self.needs_resize() {
            // Issue #10: only check tombstone ratio when resize is imminent.
            // For insert-only workloads this removes the branch from the hot path.
            let tombstones = self.tombstone_count;
            if tombstones > 0 {
                let total = self.len + tombstones;
                if tombstones.wrapping_mul(10) > total.wrapping_mul(3) {
                    self.compact();
                }
            }
            self.resize();
        }

        let cap = self.capacity();
        let start = self.probe_start(hash);
        let mut first_tomb: Option<usize> = None;

        #[cfg(feature = "metrics")]
        let mut probe_len = 0;

        #[cfg(feature = "std")]
        {
            let mut group_idx = start;
            let mut stride = 1usize;
            loop {
                if group_idx + 16 <= cap {
                    let meta_ptr = unsafe { self.meta.add(group_idx) };
                    // Single SIMD load → fp matches + empty mask.
                    // LLVM CSEs the underlying chunk load between the two calls.
                    let fp_mask = unsafe { simd::match_byte(meta_ptr, fp) };
                    let empty_mask = unsafe { simd::match_empty(meta_ptr) };

                    // 1. Check all fp matches for update-in-place.
                    for bit in fp_mask.iter() {
                        let pos = (group_idx + bit) & self.mask;
                        let s = unsafe { self.data_mut(pos) };
                        if s.key == key {
                            let old = mem::replace(&mut s.value, value);
                            #[cfg(feature = "metrics")]
                            self.record_write_metrics(probe_len);
                            return Some(old);
                        }
                    }

                    // 2. If empty in this group → terminate. No duplicate past empty.
                    //    Insert at first_tomb (if recorded earlier) else at first empty.
                    if empty_mask.any() {
                        let empty_bit = empty_mask.lowest_set_bit().unwrap();
                        let empty_pos = (group_idx + empty_bit) & self.mask;
                        let reused_tomb = first_tomb.is_some();
                        let insert_pos = first_tomb.unwrap_or(empty_pos);
                        unsafe { self.data_write(insert_pos, Slot { key, value }); }
                        self.set_meta(insert_pos, fp);
                        self.len += 1;
                        if reused_tomb {
                            self.tombstone_count = self.tombstone_count.saturating_sub(1);
                        }
                        #[cfg(feature = "metrics")]
                        self.record_write_metrics(probe_len);
                        return None;
                    }

                    // 3. No empty in this group. Record first tombstone if we don't have one.
                    if first_tomb.is_none() {
                        let deleted_mask = unsafe { simd::match_deleted(meta_ptr) };
                        if let Some(bit) = deleted_mask.lowest_set_bit() {
                            first_tomb = Some((group_idx + bit) & self.mask);
                        }
                    }
                } else {
                    // Group straddles wrap boundary — scalar scan
                    for offset in 0..16 {
                        let pos = (group_idx + offset) & self.mask;
                        let m = unsafe { *self.meta.add(pos) };
                        if m == fp {
                            let s = unsafe { self.data_mut(pos) };
                            if s.key == key {
                                let old = mem::replace(&mut s.value, value);
                                #[cfg(feature = "metrics")]
                                self.record_write_metrics(probe_len);
                                return Some(old);
                            }
                        }
                        if m == EMPTY {
                            let reused_tomb = first_tomb.is_some();
                            let insert_pos = first_tomb.unwrap_or(pos);
                            unsafe { self.data_write(insert_pos, Slot { key, value }); }
                            self.set_meta(insert_pos, fp);
                            self.len += 1;
                            if reused_tomb {
                                self.tombstone_count = self.tombstone_count.saturating_sub(1);
                            }
                            #[cfg(feature = "metrics")]
                            self.record_write_metrics(probe_len);
                            return None;
                        }
                        if m == DELETED && first_tomb.is_none() {
                            first_tomb = Some(pos);
                        }
                    }
                }

                group_idx = group_idx.wrapping_add(stride.wrapping_mul(16)) & self.mask;
                stride = stride.wrapping_add(1);
                if stride > cap { break; }
            }
        }

        // Scalar fallback (no-std or after SIMD groups exhaust)
        #[cfg(not(feature = "std"))]
        {
            let mut idx = start;
            let mut i = 0;
            loop {
                let m = unsafe { *self.meta.add(idx) };
                if m == EMPTY {
                    let pos = first_tomb.unwrap_or(idx);
                    unsafe { self.data_write(pos, Slot { key, value }); }
                    self.set_meta(pos, fp);
                    self.len += 1;
                    #[cfg(feature = "metrics")]
                    self.record_write_metrics(probe_len);
                    return None;
                }
                if m == DELETED && first_tomb.is_none() {
                    first_tomb = Some(idx);
                }
                if m == fp {
                    let s = unsafe { self.data_mut(idx) };
                    if s.key == key {
                        let old = mem::replace(&mut s.value, value);
                        #[cfg(feature = "metrics")]
                        self.record_write_metrics(probe_len);
                        return Some(old);
                    }
                }
                i += 1;
                if i >= cap {
                    self.resize();
                    cap = self.capacity();
                    start = self.probe_start(hash);
                    i = 0;
                    idx = start;
                    first_tomb = None;
                    #[cfg(feature = "metrics")]
                    {
                        probe_len = 0;
                    }
                    continue;
                }
                idx = (idx + 1) & self.mask;
                #[cfg(feature = "metrics")]
                {
                    probe_len += 1;
                }
            }
        }

        // If we get here with no empty found but have a tombstone, use it
        if let Some(pos) = first_tomb {
            unsafe { self.data_write(pos, Slot { key, value }); }
            self.set_meta(pos, fp);
            self.len += 1;
            self.tombstone_count -= 1;
            return None;
        }

        None
    }

    pub fn remove<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let hash = self.make_hash(key);
        let fp = Self::fingerprint(hash);
        let cap = self.capacity();
        let home = self.probe_start(hash) & self.mask;

        // Fast-path: home bucket only
        let meta_home = unsafe { *self.meta.add(home) };
        if meta_home == fp {
            let s = unsafe { self.data_ref(home) };
            if s.key.borrow() == key {
                self.set_meta(home, DELETED);
                self.len -= 1;
                let slot = unsafe { self.data_read(home) };
                self.tombstone_count += 1;
                return Some(slot.value);
            }
        }
        if meta_home == EMPTY {
            return None;
        }

        // SIMD group scanning with BitMask API + triangular probing
        #[cfg(feature = "std")]
        {
            let mut group_idx = home;
            let mut stride = 1usize;
            loop {
                if group_idx + 16 <= cap {
                    let meta_ptr = unsafe { self.meta.add(group_idx) };
                    let fp_mask = unsafe { simd::match_byte(meta_ptr, fp) };
                    let empty_mask = unsafe { simd::match_empty(meta_ptr) };

                    for bit in fp_mask.iter() {
                        let pos = (group_idx + bit) & self.mask;
                        let s = unsafe { self.data_ref(pos) };
                        if s.key.borrow() == key {
                            self.set_meta(pos, DELETED);
                            self.len -= 1;
                            let slot = unsafe { self.data_read(pos) };
                            self.tombstone_count += 1;
                            return Some(slot.value);
                        }
                    }

                    if empty_mask.any() {
                        return None;
                    }
                } else {
                    // Group straddles wrap boundary — use scalar scan
                    for offset in 0..16 {
                        let pos = (group_idx + offset) & self.mask;
                        let m = unsafe { *self.meta.add(pos) };
                        if m == EMPTY {
                            return None;
                        }
                        if m == fp {
                            let s = unsafe { self.data_ref(pos) };
                            if s.key.borrow() == key {
                                self.set_meta(pos, DELETED);
                                self.len -= 1;
                                let slot = unsafe { self.data_read(pos) };
                                self.tombstone_count += 1;
                                return Some(slot.value);
                            }
                        }
                    }
                }

                group_idx = group_idx.wrapping_add(stride.wrapping_mul(16)) & self.mask;
                stride = stride.wrapping_add(1);
                if stride > cap { break; }
            }
        }

        // Scalar fallback (no-std or after SIMD groups exhaust)
        #[cfg(not(feature = "std"))]
        {
            let mut idx = home;
            let mut i = 0;
            while i < cap {
                i += 1;
                idx = (idx + 1) & self.mask;
                let m = unsafe { *self.meta.add(idx) };
                if m == EMPTY {
                    return None;
                }
                if m == fp {
                    let s = unsafe { self.data_ref(idx) };
                    if s.key.borrow() == key {
                        self.set_meta(idx, DELETED);
                        self.len -= 1;
                        let slot = unsafe { self.data_read(idx) };
                        self.tombstone_count += 1;
                        return Some(slot.value);
                    }
                }
            }
        }

        None
    }
}
