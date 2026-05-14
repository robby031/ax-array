//! Standalone flat open-addressing table engine.
//!
//! This crate provides `FlatArray<K, V, S>` — the primitive that maps
//! `K -> V` via SIMD group probing over a contiguous metadata array, with
//! mirror-sentinel byte duplication so groups of 16 can be loaded at any
//! offset without wrap-around handling.
//!
//! It is intentionally low-level. Higher-level ergonomics (Entry API,
//! HashSet, std-parity) live in `ax-hashmap`. Concurrent sharding lives
//! in `axhash-dashmap`.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub use axhash_core::{AxBuildHasher, AxHasher};

pub mod backends;
#[cfg(feature = "std")]
pub mod simd;

pub use backends::flat_array::{DELETED, EMPTY, FlatArray, Iter, IterMut, Slot};
