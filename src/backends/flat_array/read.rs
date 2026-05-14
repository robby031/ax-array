use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};

#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering;
#[cfg(feature = "metrics")]
use core::sync::atomic::Ordering as MetricsOrdering;

use super::iter::{Iter, IterMut};
use super::types::{DELETED, EMPTY, FlatArray};

#[cfg(feature = "std")]
use crate::simd;

impl<K: Eq + Hash, V, S: BuildHasher> FlatArray<K, V, S> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
    {
        let hash = self.make_hash(key);
        self.get_with_hash(key, hash)
    }

    /// Record hit probing metrics.
    #[cfg(feature = "metrics")]
    #[inline(always)]
    fn record_get_hit(&self, probe_len: usize) {
        self.record_probe_hit(probe_len);
        let probe_len = probe_len as u64;
        self.probe_count.fetch_add(1, Ordering::Relaxed);
        self.total_probes.fetch_add(probe_len, Ordering::Relaxed);
        let current = self.max_probe.load(Ordering::Relaxed);
        if probe_len > current {
            let _ = self.max_probe.compare_exchange_weak(
                current,
                probe_len,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    /// Record miss probing metrics.
    #[cfg(feature = "metrics")]
    #[inline(always)]
    fn record_get_miss(&self, probe_len: usize) {
        self.record_probe_miss(probe_len);
        let probe_len = probe_len as u64;
        self.probe_count.fetch_add(1, Ordering::Relaxed);
        self.total_probes.fetch_add(probe_len, Ordering::Relaxed);
        let current = self.max_probe.load(Ordering::Relaxed);
        if probe_len > current {
            let _ = self.max_probe.compare_exchange_weak(
                current,
                probe_len,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    pub fn get_with_hash<Q: Eq + ?Sized>(&self, key: &Q, hash: u64) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
    {
        let fp = Self::fingerprint(hash);
        let cap = self.capacity();
        let home = self.probe_start(hash) & self.mask;

        // Fast-path: home bucket only. `home` is masked, so it is in bounds.
        let m = unsafe { *self.meta.add(home) };
        if m == fp {
            let s = unsafe { self.data_ref(home) };
            if s.key.borrow() == key {
                #[cfg(feature = "metrics")]
                self.record_get_hit(0);
                return Some((&s.key, &s.value));
            }
        }
        if m == EMPTY {
            #[cfg(feature = "metrics")]
            self.record_get_miss(0);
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

                    for bit in fp_mask.iter() {
                        let pos = (group_idx + bit) & self.mask;
                        let s = unsafe { self.data_ref(pos) };
                        if s.key.borrow() == key {
                            #[cfg(feature = "metrics")]
                            self.record_get_hit(stride.wrapping_mul(16));
                            return Some((&s.key, &s.value));
                        }
                    }

                    // Lazy: only scan for the empty terminator once the fp
                    // matches in this group are exhausted.
                    if unsafe { simd::match_empty(meta_ptr) }.any() {
                        #[cfg(feature = "metrics")]
                        self.record_get_miss(stride.wrapping_mul(16));
                        return None;
                    }
                } else {
                    // Group straddles wrap boundary — use scalar scan
                    for offset in 0..16 {
                        let pos = (group_idx + offset) & self.mask;
                        let m = unsafe { *self.meta.add(pos) };
                        if m == EMPTY {
                            #[cfg(feature = "metrics")]
                            self.record_get_miss(stride.wrapping_mul(16));
                            return None;
                        }
                        if m == fp {
                            let s = unsafe { self.data_ref(pos) };
                            if s.key.borrow() == key {
                                #[cfg(feature = "metrics")]
                                self.record_get_hit(stride.wrapping_mul(16));
                                return Some((&s.key, &s.value));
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
                    #[cfg(feature = "metrics")]
                    self.record_get_miss(i);
                    return None;
                }
                if m == fp {
                    let s = unsafe { self.data_ref(idx) };
                    if s.key.borrow() == key {
                        #[cfg(feature = "metrics")]
                        self.record_get_hit(i);
                        return Some((&s.key, &s.value));
                    }
                }
            }
        }

        #[cfg(feature = "metrics")]
        self.record_get_miss(cap);
        None
    }

    pub fn get_mut<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<(&K, &mut V)>
    where
        K: Borrow<Q>,
    {
        let hash = self.make_hash(key);
        let fp = Self::fingerprint(hash);
        let cap = self.capacity();
        let home = self.probe_start(hash) & self.mask;

        // Fast-path: home bucket only. `home` is masked, so it is in bounds.
        let m = unsafe { *self.meta.add(home) };
        if m == fp {
            let s = unsafe { self.data_mut(home) };
            if s.key.borrow() == key {
                unsafe {
                    return Some((&*(&s.key as *const K), &mut *(&mut s.value as *mut V)));
                }
            }
        }
        if m == EMPTY {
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

                    for bit in fp_mask.iter() {
                        let pos = (group_idx + bit) & self.mask;
                        let s = unsafe { self.data_mut(pos) };
                        if s.key.borrow() == key {
                            unsafe {
                                return Some((&*(&s.key as *const K), &mut *(&mut s.value as *mut V)));
                            }
                        }
                    }

                    // Lazy: only scan for the empty terminator once the fp
                    // matches in this group are exhausted.
                    if unsafe { simd::match_empty(meta_ptr) }.any() {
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
                            let s = unsafe { self.data_mut(pos) };
                            if s.key.borrow() == key {
                                unsafe {
                                    return Some((&*(&s.key as *const K), &mut *(&mut s.value as *mut V)));
                                }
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
                    let s = unsafe { self.data_mut(idx) };
                    if s.key.borrow() == key {
                        unsafe {
                            return Some((&*(&s.key as *const K), &mut *(&mut s.value as *mut V)));
                        }
                    }
                }
            }
        }

        None
    }

    pub fn contains_key<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get(key).is_some()
    }

    pub fn get_by_index(&self, idx: usize) -> Option<(&K, &V)> {
        if idx >= self.capacity() {
            return None;
        }
        let m = unsafe { *self.meta.add(idx) };
        if m == EMPTY || m == DELETED {
            return None;
        }
        let s = unsafe { self.data_ref(idx) };
        Some((&s.key, &s.value))
    }

    pub fn iter(&self) -> Iter<'_, K, V> {
        let cap = self.mask + 1;
        Iter {
            // SAFETY: meta/data regions each hold `cap` initialized-as-bytes
            // elements within the single backing allocation.
            meta: unsafe { core::slice::from_raw_parts(self.meta, cap) },
            data: unsafe { core::slice::from_raw_parts(self.data_ptr(), cap) },
            mask: self.mask,
            idx: 0,
        }
    }

    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        let cap = self.mask + 1;
        IterMut {
            meta: unsafe { core::slice::from_raw_parts(self.meta, cap) },
            data: unsafe { core::slice::from_raw_parts_mut(self.data_ptr(), cap) },
            mask: self.mask,
            idx: 0,
        }
    }
}
