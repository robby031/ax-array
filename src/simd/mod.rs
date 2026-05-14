pub(crate) mod arm;
pub(crate) mod x86;

use crate::backends::flat_array::{DELETED, EMPTY};

const GROUP_WIDTH: usize = 16;

/// Bit mask representing which lanes in a 16-byte SIMD group match.
/// Bit i is set if lane i matched the predicate.
#[derive(Copy, Clone)]
pub struct BitMask(u16);

impl BitMask {
    #[inline(always)]
    pub fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    pub fn iter(self) -> BitMaskIter {
        BitMaskIter(self.0)
    }

    #[inline(always)]
    pub fn lowest_set_bit(self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            Some(self.0.trailing_zeros() as usize)
        }
    }
}

pub struct BitMaskIter(u16);

impl Iterator for BitMaskIter {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            let bit = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1; // clear lowest set bit
            Some(bit)
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch: compile-time target selection, zero runtime branch.
// ---------------------------------------------------------------------------

/// Return a bitmask of lanes equal to `fp`.
#[inline(always)]
pub(crate) unsafe fn match_byte(meta: *const u8, fp: u8) -> BitMask {
    unsafe {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            return arm::neon_match_byte(meta, fp);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            return x86::sse2_match_byte(meta, fp);
        }
        #[allow(unreachable_code)]
        scalar_match_byte(meta, fp)
    }
}

/// Return a bitmask of lanes equal to `EMPTY`.
#[inline(always)]
pub(crate) unsafe fn match_empty(meta: *const u8) -> BitMask {
    unsafe {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            return arm::neon_match_empty(meta);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            return x86::sse2_match_empty(meta);
        }
        #[allow(unreachable_code)]
        scalar_match_empty(meta)
    }
}

/// Return a bitmask of lanes equal to `EMPTY` or `DELETED`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn match_empty_or_deleted(meta: *const u8) -> BitMask {
    unsafe {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            return arm::neon_match_empty_or_deleted(meta);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            return x86::sse2_match_empty_or_deleted(meta);
        }
        #[allow(unreachable_code)]
        scalar_match_empty_or_deleted(meta)
    }
}

/// Return a bitmask of lanes equal to `DELETED`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn match_deleted(meta: *const u8) -> BitMask {
    unsafe {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            return arm::neon_match_deleted(meta);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            return x86::sse2_match_deleted(meta);
        }
        #[allow(unreachable_code)]
        scalar_match_deleted(meta)
    }
}

// ---------------------------------------------------------------------------
// Scalar fallbacks
// ---------------------------------------------------------------------------

fn scalar_match_byte(meta: *const u8, fp: u8) -> BitMask {
    let mut mask = 0u16;
    for i in 0..GROUP_WIDTH {
        unsafe {
            if *meta.add(i) == fp {
                mask |= 1 << i;
            }
        }
    }
    BitMask(mask)
}

fn scalar_match_empty(meta: *const u8) -> BitMask {
    let mut mask = 0u16;
    for i in 0..GROUP_WIDTH {
        unsafe {
            if *meta.add(i) == EMPTY {
                mask |= 1 << i;
            }
        }
    }
    BitMask(mask)
}

#[allow(dead_code)]
fn scalar_match_empty_or_deleted(meta: *const u8) -> BitMask {
    let mut mask = 0u16;
    for i in 0..GROUP_WIDTH {
        unsafe {
            let m = *meta.add(i);
            if m == EMPTY || m == DELETED {
                mask |= 1 << i;
            }
        }
    }
    BitMask(mask)
}

#[allow(dead_code)]
fn scalar_match_deleted(meta: *const u8) -> BitMask {
    let mut mask = 0u16;
    for i in 0..GROUP_WIDTH {
        unsafe {
            if *meta.add(i) == DELETED {
                mask |= 1 << i;
            }
        }
    }
    BitMask(mask)
}

// ---------------------------------------------------------------------------
// Bench helpers (still present for any internal benchmarks)
// ---------------------------------------------------------------------------

#[doc(hidden)]
pub unsafe fn bench_match_byte(meta: *const u8, fp: u8) -> BitMask {
    unsafe { match_byte(meta, fp) }
}

#[doc(hidden)]
pub fn bench_scalar_match_byte(meta: *const u8, fp: u8) -> BitMask {
    scalar_match_byte(meta, fp)
}
