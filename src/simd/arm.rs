#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

use super::BitMask;
use crate::backends::flat_array::{DELETED, EMPTY};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn neon_match_byte(meta: *const u8, fp: u8) -> BitMask {
    unsafe {
        let v_fp = vdupq_n_u8(fp);
        let chunk = vld1q_u8(meta);
        let eq = vceqq_u8(chunk, v_fp);
        BitMask(neon_movemask(eq))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn neon_match_empty(meta: *const u8) -> BitMask {
    unsafe {
        let v_empty = vdupq_n_u8(EMPTY);
        let chunk = vld1q_u8(meta);
        let eq = vceqq_u8(chunk, v_empty);
        BitMask(neon_movemask(eq))
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn neon_match_empty_or_deleted(meta: *const u8) -> BitMask {
    unsafe {
        let v_empty = vdupq_n_u8(EMPTY);
        let v_deleted = vdupq_n_u8(DELETED);
        let chunk = vld1q_u8(meta);
        let eq_empty = vceqq_u8(chunk, v_empty);
        let eq_deleted = vceqq_u8(chunk, v_deleted);
        let combined = vorrq_u8(eq_empty, eq_deleted);
        BitMask(neon_movemask(combined))
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn neon_match_deleted(meta: *const u8) -> BitMask {
    unsafe {
        let v_deleted = vdupq_n_u8(DELETED);
        let chunk = vld1q_u8(meta);
        let eq = vceqq_u8(chunk, v_deleted);
        BitMask(neon_movemask(eq))
    }
}

/// Extract a 16-bit bitmask from a NEON equality vector.
/// Each lane of `eq` is 0x00 (miss) or 0xFF (match).
/// Bit i of the result is 1 iff lane i matched.
///
/// Implementation: multiply each lane by its bit-position weight, then
/// horizontal-add the low and high halves. ~5 NEON ops, fully pipelined.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_movemask(eq: uint8x16_t) -> u16 {
    unsafe {
        const WEIGHTS: [u8; 16] = [
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
        ];
        let weights = vld1q_u8(WEIGHTS.as_ptr());
        let weighted = vandq_u8(eq, weights);
        let low = vaddv_u8(vget_low_u8(weighted)) as u16;
        let high = vaddv_u8(vget_high_u8(weighted)) as u16;
        low | (high << 8)
    }
}

// Fallback stubs for non-aarch64 targets
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub(crate) unsafe fn neon_match_byte(_meta: *const u8, _fp: u8) -> BitMask {
    unreachable!()
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub(crate) unsafe fn neon_match_empty(_meta: *const u8) -> BitMask {
    unreachable!()
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub(crate) unsafe fn neon_match_empty_or_deleted(_meta: *const u8) -> BitMask {
    unreachable!()
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
pub(crate) unsafe fn neon_match_deleted(_meta: *const u8) -> BitMask {
    unreachable!()
}
