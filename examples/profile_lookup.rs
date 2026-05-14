//! Profile lookup-hit path — isolate hash cost vs probe cost vs cache.
//! Run: cargo run --release --features metrics --example profile_lookup

use ax_array::{AxBuildHasher, FlatArray};
use std::hash::{BuildHasher, Hash, Hasher};
use std::hint::black_box;
use std::time::Instant;

const SEED: u64 = 0xdeadbeef_c0ffee00;

fn random_keys(n: usize) -> Vec<u64> {
    let mut rng = ax_rnd::rng(SEED);
    (0..n).map(|_| rng.next_u64()).collect()
}

fn bench<F: FnMut()>(label: &str, iters: u32, mut f: F) {
    // warmup
    for _ in 0..3 {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let el = t0.elapsed();
    println!(
        "{:<32} {:>10?} total   {:>7.2} ns/op",
        label,
        el,
        el.as_nanos() as f64 / iters as f64
    );
}

fn main() {
    let size = 100_000;
    let keys = random_keys(size);
    let iters = 200u32;

    // Build ax-array
    let mut ax = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
    for i in 0..size {
        ax.insert(keys[i], i as u64);
    }
    // Build hashbrown
    let mut hb: hashbrown::HashMap<u64, u64, AxBuildHasher> =
        hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
    for i in 0..size {
        hb.insert(keys[i], i as u64);
    }

    let build = AxBuildHasher::default();

    println!("=== Lookup-hit breakdown (size={}, {} iters) ===\n", size, iters);

    // 1. Hash-only cost
    bench("hash only (axhash)", iters, || {
        for &k in &keys {
            let mut h = build.build_hasher();
            k.hash(&mut h);
            black_box(h.finish());
        }
    });

    // 2. ax-array full lookup
    bench("ax-array get()", iters, || {
        for &k in &keys {
            black_box(ax.get(&k));
        }
    });

    // 3. ax-array get_with_hash (skip internal hash dispatch)
    bench("ax-array get_with_hash()", iters, || {
        for &k in &keys {
            let mut h = build.build_hasher();
            k.hash(&mut h);
            let hash = h.finish();
            black_box(ax.get_with_hash(&k, hash));
        }
    });

    // 4. hashbrown full lookup
    bench("hashbrown get()", iters, || {
        for &k in &keys {
            black_box(hb.get(&k));
        }
    });

    // 5. sequential keys lookup (cache-friendly order) vs random order
    let mut shuffled = keys.clone();
    let mut rng = ax_rnd::rng(0x9999);
    for i in (1..shuffled.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        shuffled.swap(i, j);
    }
    bench("ax-array get() shuffled order", iters, || {
        for &k in &shuffled {
            black_box(ax.get(&k));
        }
    });
    bench("hashbrown get() shuffled order", iters, || {
        for &k in &shuffled {
            black_box(hb.get(&k));
        }
    });

    println!();
    println!("--- ax-array layout ---");
    println!("capacity        : {}", ax.capacity());
    #[cfg(feature = "metrics")]
    {
        println!("memory_usage    : {} bytes", ax.memory_usage_bytes());
        // reset+remeasure probe stats over a clean lookup pass
        for &k in &keys {
            black_box(ax.get(&k));
        }
        println!("avg_probe       : {:.3}", ax.avg_probe());
        println!("max_probe       : {}", ax.max_probe());
        println!("p95_probe_hit   : {}", ax.p95_probe_hit());
        println!("p99_probe_hit   : {}", ax.p99_probe_hit());
        let hist = ax.probe_histogram_hit_counts();
        println!("hit histogram (bucket=2^(i-1)):");
        for (i, &c) in hist.iter().enumerate() {
            if c > 0 {
                let lo = if i == 0 { 0 } else { 1u64 << (i - 1) };
                println!("  >= {:>5} : {}", lo, c);
            }
        }
    }
}
