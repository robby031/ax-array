use ax_array::{AxBuildHasher, FlatArray};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

// Fixed seed for reproducible random keys across runs.
const SEED: u64 = 0xdeadbeef_c0ffee00;

fn random_keys(n: usize) -> Vec<u64> {
    let mut rng = ax_rnd::rng(SEED);
    (0..n).map(|_| rng.next_u64()).collect()
}

fn bench_insert_sequential(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_insert_sequential");
    for size in [1_000, 10_000, 100_000] {
        group.bench_with_input(BenchmarkId::new("ax_array", size), &size, |b, &size| {
            b.iter(|| {
                let mut table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
                for i in 0u64..size as u64 {
                    table.insert(i, i);
                }
                black_box(table);
            });
        });

        group.bench_with_input(BenchmarkId::new("hashbrown", size), &size, |b, &size| {
            b.iter(|| {
                let mut table =
                    hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
                for i in 0u64..size as u64 {
                    table.insert(i, i);
                }
                black_box(table);
            });
        });
    }
    group.finish();
}

fn bench_insert_random(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_insert_random");
    for size in [1_000, 10_000, 100_000] {
        let keys = random_keys(size);
        group.bench_with_input(BenchmarkId::new("ax_array", size), &size, |b, &size| {
            b.iter(|| {
                let mut table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
                for i in 0..size {
                    table.insert(keys[i], i as u64);
                }
                black_box(table);
            });
        });

        group.bench_with_input(BenchmarkId::new("hashbrown", size), &size, |b, &size| {
            b.iter(|| {
                let mut table =
                    hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
                for i in 0..size {
                    table.insert(keys[i], i as u64);
                }
                black_box(table);
            });
        });
    }
    group.finish();
}

fn bench_lookup_hit(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_lookup_hit");
    for size in [1_000, 10_000, 100_000] {
        let keys = random_keys(size);
        let mut ax_table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
        let mut hb_table =
            hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
        for i in 0..size {
            ax_table.insert(keys[i], i as u64);
            hb_table.insert(keys[i], i as u64);
        }

        group.bench_with_input(BenchmarkId::new("ax_array", size), &size, |b, _| {
            b.iter(|| {
                for i in 0..size {
                    black_box(ax_table.get(&keys[i]));
                }
            });
        });

        group.bench_with_input(BenchmarkId::new("hashbrown", size), &size, |b, _| {
            b.iter(|| {
                for i in 0..size {
                    black_box(hb_table.get(&keys[i]));
                }
            });
        });
    }
    group.finish();
}

fn bench_lookup_miss(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_lookup_miss");
    for size in [1_000, 10_000, 100_000] {
        let keys = random_keys(size);
        let miss_keys: Vec<u64> = keys.iter().map(|k| k.wrapping_add(1)).collect();
        let mut ax_table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
        let mut hb_table =
            hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
        for i in 0..size {
            ax_table.insert(keys[i], i as u64);
            hb_table.insert(keys[i], i as u64);
        }

        group.bench_with_input(BenchmarkId::new("ax_array", size), &size, |b, _| {
            b.iter(|| {
                for i in 0..size {
                    black_box(ax_table.get(&miss_keys[i]));
                }
            });
        });

        group.bench_with_input(BenchmarkId::new("hashbrown", size), &size, |b, _| {
            b.iter(|| {
                for i in 0..size {
                    black_box(hb_table.get(&miss_keys[i]));
                }
            });
        });
    }
    group.finish();
}

fn bench_remove(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_remove");
    for size in [1_000, 10_000, 100_000] {
        let keys = random_keys(size);

        group.bench_with_input(BenchmarkId::new("ax_array", size), &size, |b, &size| {
            b.iter(|| {
                let mut table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
                for i in 0..size {
                    table.insert(keys[i], i as u64);
                }
                for i in 0..size {
                    black_box(table.remove(&keys[i]));
                }
            });
        });

        group.bench_with_input(BenchmarkId::new("hashbrown", size), &size, |b, &size| {
            b.iter(|| {
                let mut table =
                    hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
                for i in 0..size {
                    table.insert(keys[i], i as u64);
                }
                for i in 0..size {
                    black_box(table.remove(&keys[i]));
                }
            });
        });
    }
    group.finish();
}

fn bench_mixed(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_mixed");
    let size = 100_000;
    let keys = random_keys(size);

    group.bench_function("ax_array", |b| {
        b.iter(|| {
            let mut table = FlatArray::with_capacity_and_hasher(size, AxBuildHasher::default());
            for i in 0..size {
                table.insert(keys[i], i as u64);
                if i % 3 == 0 {
                    black_box(table.get(&keys[i]));
                }
                if i % 5 == 0 && i > 0 {
                    black_box(table.remove(&keys[i - 1]));
                }
            }
        });
    });

    group.bench_function("hashbrown", |b| {
        b.iter(|| {
            let mut table =
                hashbrown::HashMap::with_capacity_and_hasher(size, AxBuildHasher::default());
            for i in 0..size {
                table.insert(keys[i], i as u64);
                if i % 3 == 0 {
                    black_box(table.get(&keys[i]));
                }
                if i % 5 == 0 && i > 0 {
                    black_box(table.remove(&keys[i - 1]));
                }
            }
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_insert_sequential,
    bench_insert_random,
    bench_lookup_hit,
    bench_lookup_miss,
    bench_remove,
    bench_mixed
);
criterion_main!(benches);
