use core::mem::MaybeUninit;

use super::types::{EMPTY, DELETED, Slot};

/// Metadata-scanning iterator.
pub struct Iter<'a, K, V> {
    pub meta: &'a [u8],
    pub data: &'a [MaybeUninit<Slot<K, V>>],
    pub mask: usize,
    pub idx: usize,
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        while self.idx <= self.mask {
            let m = self.meta[self.idx];
            if m != EMPTY && m != DELETED {
                let s = unsafe { self.data[self.idx].assume_init_ref() };
                self.idx += 1;
                return Some((&s.key, &s.value));
            }
            self.idx += 1;
        }
        None
    }
}

/// Metadata-scanning mutable iterator.
pub struct IterMut<'a, K, V> {
    pub meta: &'a [u8],
    pub data: &'a mut [MaybeUninit<Slot<K, V>>],
    pub mask: usize,
    pub idx: usize,
}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);
    fn next(&mut self) -> Option<Self::Item> {
        while self.idx <= self.mask {
            let m = self.meta[self.idx];
            if m != EMPTY && m != DELETED {
                let s = unsafe { self.data[self.idx].assume_init_mut() };
                self.idx += 1;
                unsafe {
                    return Some((&*(&s.key as *const K), &mut *(&mut s.value as *mut V)));
                }
            }
            self.idx += 1;
        }
        None
    }
}
