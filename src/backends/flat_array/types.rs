use core::mem::MaybeUninit;
use core::ptr::NonNull;
#[cfg(feature = "metrics")]
use core::sync::atomic::AtomicU64;

pub const EMPTY: u8 = 0xFF;
pub const DELETED: u8 = 0x80;

pub struct Slot<K, V> {
    pub key: K,
    pub value: V,
}

/// Flat open-addressing table.
///
/// The data slots and the metadata bytes share a **single backing
/// allocation** with layout `[data: cap × MaybeUninit<Slot>][meta: cap × u8]`.
/// Keeping them contiguous improves TLB locality and lets the hardware
/// prefetcher correlate the control-byte scan with the slot it points at.
pub struct FlatArray<K, V, S> {
    /// Base of the single backing allocation; also the data-region pointer.
    pub(crate) ptr: NonNull<MaybeUninit<Slot<K, V>>>,
    /// Cached pointer to the meta region (`ptr` byte-offset by `cap * size_of::<Slot>()`).
    pub(crate) meta: *mut u8,
    pub(crate) mask: usize,
    pub(crate) len: usize,
    pub(crate) hasher: S,
    pub(crate) load_factor: f64,
    pub(crate) resize_threshold: usize,
    #[cfg(feature = "metrics")]
    pub resize_count: AtomicU64,
    #[cfg(feature = "metrics")]
    pub total_probes: AtomicU64,
    #[cfg(feature = "metrics")]
    pub probe_count: AtomicU64,
    pub(crate) tombstone_count: usize,
    #[cfg(feature = "metrics")]
    pub max_probe: AtomicU64,
    #[cfg(feature = "metrics")]
    pub probe_histogram: Box<[AtomicU64]>,
    #[cfg(feature = "metrics")]
    pub probe_histogram_hit: Box<[AtomicU64]>,
    #[cfg(feature = "metrics")]
    pub probe_histogram_miss: Box<[AtomicU64]>,
    #[cfg(feature = "metrics")]
    pub peak_capacity: AtomicU64,
}

// SAFETY: the backing allocation is uniquely owned by the `FlatArray`. The
// raw pointers behave exactly like the `Box<[..]>` fields they replaced, so
// the auto-trait bounds are the same: send/sync iff the contents are.
unsafe impl<K: Send, V: Send, S: Send> Send for FlatArray<K, V, S> {}
unsafe impl<K: Sync, V: Sync, S: Sync> Sync for FlatArray<K, V, S> {}
