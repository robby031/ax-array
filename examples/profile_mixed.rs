//! Profile mixed workload — isolate per-op cost.
//! Run: cargo run --release --features metrics --example profile_mixed

use ax_array::{AxBuildHasher, FlatArray};
use std::hint::black_box;
use std::time::{Duration, Instant};

const SEED: u64 = 0xdeadbeef_c0ffee00;

fn random_keys(n: usize) -> Vec<u64> {
    let mut rng = ax_rnd::rng(SEED);
    (0..n).map(|_| rng.next_u64()).collect()
}

fn main() {
    let size = 100_000;
    let keys = random_keys(size);

    // ============ Phase 1: mixed end-to-end (matches bench) ============
    let t0 = Instant::now();
    let mut table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
    let build_time = t0.elapsed();

    let mut insert_time = Duration::ZERO;
    let mut get_time = Duration::ZERO;
    let mut remove_time = Duration::ZERO;
    let mut insert_count = 0u64;
    let mut get_count = 0u64;
    let mut remove_count = 0u64;

    let t_total = Instant::now();
    for i in 0..size {
        let t = Instant::now();
        table.insert(keys[i], i as u64);
        insert_time += t.elapsed();
        insert_count += 1;

        if i % 3 == 0 {
            let t = Instant::now();
            black_box(table.get(&keys[i]));
            get_time += t.elapsed();
            get_count += 1;
        }
        if i % 5 == 0 && i > 0 {
            let t = Instant::now();
            black_box(table.remove(&keys[i - 1]));
            remove_time += t.elapsed();
            remove_count += 1;
        }
    }
    let total = t_total.elapsed();

    println!("=== Mixed workload (size={}) ===", size);
    println!("Build           : {:?}", build_time);
    println!("Total ops       : {:?}", total);
    println!();
    println!("Insert  {:>6} ops  {:>10?}  avg {:?}", insert_count, insert_time, insert_time / insert_count as u32);
    println!("Get     {:>6} ops  {:>10?}  avg {:?}", get_count, get_time, get_time / get_count as u32);
    println!("Remove  {:>6} ops  {:>10?}  avg {:?}", remove_count, remove_time, remove_time / remove_count as u32);
    println!();

    let accounted = insert_time + get_time + remove_time;
    println!("Accounted       : {:?}", accounted);
    println!("Unaccounted     : {:?}  ({} ns/iter overhead from Instant calls?)",
        total.saturating_sub(accounted),
        total.saturating_sub(accounted).as_nanos() / (insert_count + get_count + remove_count) as u128);
    println!();

    println!("--- Final state ---");
    println!("len             : {}", table.len());
    println!("capacity        : {}", table.capacity());
    println!("tombstones      : {}", table.tombstone_count());
    #[cfg(feature = "metrics")]
    println!("resize_count    : {}", table.resize_count());
    println!();

    // ============ Phase 2: pure insert at SAME final state, no remove ============
    // Compare against pure-insert profile to see if remove is the slow op.
    println!("=== Pure insert (no removes, same key set) ===");
    let t0 = Instant::now();
    let mut table2 = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
    for i in 0..size {
        table2.insert(keys[i], i as u64);
    }
    let pure_insert = t0.elapsed();
    println!("100k pure inserts: {:?}  ({:.2} ns/op)", pure_insert, pure_insert.as_nanos() as f64 / size as f64);
    println!("len={}, cap={}, tombstones={}", table2.len(), table2.capacity(), table2.tombstone_count());
    drop(table2);

    // ============ Phase 3: just remove a populated table ============
    println!();
    println!("=== Pure remove (populated table, then remove 20k) ===");
    let mut table3 = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
    for i in 0..size {
        table3.insert(keys[i], i as u64);
    }
    let t0 = Instant::now();
    for i in (0..size).step_by(5) {
        if i > 0 {
            black_box(table3.remove(&keys[i - 1]));
        }
    }
    let pure_remove = t0.elapsed();
    println!("20k removes      : {:?}  ({:.2} ns/op)", pure_remove, pure_remove.as_nanos() as f64 / 20_000.0);

    // ============ Phase 4: correctness cross-check vs std::HashMap ============
    // Exercises the insert-with-tombstones path heavily: random interleaved
    // insert / remove / re-insert, then verify every key matches std behaviour.
    println!();
    println!("=== Correctness cross-check vs std::HashMap ===");
    use std::collections::HashMap;
    let mut reference: HashMap<u64, u64> = HashMap::new();
    let mut ax = FlatArray::with_capacity_and_hasher(0, AxBuildHasher::default());
    let mut rng = ax_rnd::rng(0x1234_5678);

    for _ in 0..500_000 {
        let k = keys[(rng.next_u64() as usize) % keys.len()];
        match rng.next_u64() % 3 {
            0 => {
                let v = rng.next_u64();
                assert_eq!(
                    ax.insert(k, v),
                    reference.insert(k, v),
                    "insert return mismatch for key {k}"
                );
            }
            1 => {
                assert_eq!(
                    ax.remove(&k),
                    reference.remove(&k),
                    "remove return mismatch for key {k}"
                );
            }
            _ => {
                let got = ax.get(&k).map(|(_, v)| *v);
                let want = reference.get(&k).copied();
                assert_eq!(got, want, "get mismatch for key {k}");
            }
        }
    }
    assert_eq!(ax.len(), reference.len(), "final len mismatch");
    for (&k, &v) in reference.iter() {
        assert_eq!(ax.get(&k).map(|(_, v)| *v), Some(v), "final state missing key {k}");
    }
    println!("OK — 500k random ops + full state match ({} live keys)", reference.len());
}
