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

pub struct FlatArray<K, V, S> {
    pub(crate) ptr: NonNull<MaybeUninit<Slot<K, V>>>,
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

// SAFETY threads.
unsafe impl<K: Send, V: Send, S: Send> Send for FlatArray<K, V, S> {}
unsafe impl<K: Sync, V: Sync, S: Sync> Sync for FlatArray<K, V, S> {}
