#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::BitMask;

#[cfg(target_arch = "x86_64")]
use crate::backends::flat_array::{DELETED, EMPTY};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn sse2_match_byte(meta: *const u8, fp: u8) -> BitMask {
    let v_fp = _mm_set1_epi8(fp as i8);
    let chunk = _mm_loadu_si128(meta as *const __m128i);
    let eq = _mm_cmpeq_epi8(chunk, v_fp);
    BitMask(_mm_movemask_epi8(eq) as u16)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn sse2_match_empty(meta: *const u8) -> BitMask {
    let v_empty = _mm_set1_epi8(EMPTY as i8);
    let chunk = _mm_loadu_si128(meta as *const __m128i);
    let eq = _mm_cmpeq_epi8(chunk, v_empty);
    BitMask(_mm_movemask_epi8(eq) as u16)
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn sse2_match_empty_or_deleted(meta: *const u8) -> BitMask {
    let v_empty = _mm_set1_epi8(EMPTY as i8);
    let v_deleted = _mm_set1_epi8(DELETED as i8);
    let chunk = _mm_loadu_si128(meta as *const __m128i);
    let eq_empty = _mm_cmpeq_epi8(chunk, v_empty);
    let eq_deleted = _mm_cmpeq_epi8(chunk, v_deleted);
    let combined = _mm_or_si128(eq_empty, eq_deleted);
    BitMask(_mm_movemask_epi8(combined) as u16)
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn sse2_match_deleted(meta: *const u8) -> BitMask {
    let v_deleted = _mm_set1_epi8(DELETED as i8);
    let chunk = _mm_loadu_si128(meta as *const __m128i);
    let eq = _mm_cmpeq_epi8(chunk, v_deleted);
    BitMask(_mm_movemask_epi8(eq) as u16)
}

// Fallback stubs for non-x86_64 targets
#[cfg(not(target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) unsafe fn sse2_match_byte(_meta: *const u8, _fp: u8) -> BitMask {
    unreachable!()
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) unsafe fn sse2_match_empty(_meta: *const u8) -> BitMask {
    unreachable!()
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) unsafe fn sse2_match_empty_or_deleted(_meta: *const u8) -> BitMask {
    unreachable!()
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) unsafe fn sse2_match_deleted(_meta: *const u8) -> BitMask {
    unreachable!()
}
