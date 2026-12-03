//! A small, deterministic pseudo-random number generator.
//!
//! RANSAC needs to sample subsets at random.  the original implementation seeds `std::mt19937_64`
//! from `std::random_device`, which makes the whole correlation run
//! irreproducible: two invocations on the same data give slightly different
//! displacement fields, and a failure cannot be reproduced to be debugged.
//!
//! This module replaces that with SplitMix64 driven by an explicit seed.  Two
//! properties matter here:
//!
//! * **Determinism.**  The same seed always yields the same stream, so results
//!   are reproducible across runs, machines and thread counts.
//! * **Order independence.**  Each POI derives its own seed from its location,
//!   so the outcome does not depend on which worker thread happened to pick it
//!   up.  That is what lets [`crate::feature`]'s parallel and serial paths
//!   produce bit-identical results.
//!
//! SplitMix64 is a *statistical* generator, not a cryptographic one.  It is
//! used here purely to shuffle indices, which is exactly its design envelope.

/// A seeded SplitMix64 stream.
#[derive(Debug, Clone)]
pub(crate) struct Rng {
    state: u64,
}

impl Rng {
    /// Start a stream from `seed`.
    #[inline]
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    /// Restart the stream from a new seed.
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.state = seed;
    }

    /// Derive a well-mixed seed from a position, so that two POIs at different
    /// locations get independent streams while the same POI always gets the
    /// same one.
    ///
    /// Quantising to 1/1024 px keeps nearby POIs from sharing a stream without
    /// making the seed sensitive to the last bits of a float.
    pub fn seed_from_position(base: u64, coords: &[f32]) -> u64 {
        let mut h = base ^ (coords.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for &c in coords {
            let q = (c * 1024.0) as i64 as u64;
            h = (h ^ q).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 29;
        }
        // One SplitMix64 step so that `0` and `1` do not produce adjacent
        // streams for the first output.
        h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = h;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Next 64-bit output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n`, without modulo bias.
    ///
    /// Rejection sampling: values in the ragged tail above the largest multiple
    /// of `n` are discarded, so every residue is equally likely.  The expected
    /// number of draws is below 2 for any `n`.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0, "below(0) has no valid answer");
        let n = n as u64;
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let r = self.next_u64();
            if r < zone {
                return (r % n) as usize;
            }
        }
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed seed must always give the same stream.
    #[test]
    fn the_stream_is_reproducible() {
        let a: Vec<u64> = (0..8).map(|_| Rng::new(42).next_u64()).collect();
        // Re-seeding each time must not advance the stream.
        assert!(a.iter().all(|&v| v == a[0]));

        let mut r1 = Rng::new(7);
        let mut r2 = Rng::new(7);
        for _ in 0..64 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }

        let mut r3 = Rng::new(8);
        let mut r4 = Rng::new(7);
        assert_ne!(r3.next_u64(), r4.next_u64(), "different seeds, same output");
    }

    /// `below` must stay in range and cover it roughly uniformly.
    #[test]
    fn below_is_in_range_and_spread_out() {
        let mut r = Rng::new(1234);
        let n = 7;
        let mut counts = [0usize; 7];
        for _ in 0..7000 {
            let v = r.below(n);
            assert!(v < n);
            counts[v] += 1;
        }
        // 1000 expected per bucket; a generous band keeps this from flaking
        // while still catching a stuck or badly biased generator.
        for (i, &c) in counts.iter().enumerate() {
            assert!((800..1200).contains(&c), "bucket {i} got {c}");
        }
    }

    /// A shuffle must be a permutation -- no element lost or duplicated.
    #[test]
    fn shuffle_is_a_permutation() {
        let mut r = Rng::new(99);
        let mut v: Vec<usize> = (0..32).collect();
        r.shuffle(&mut v);
        let mut sorted = v.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..32).collect::<Vec<_>>());
        assert_ne!(v, sorted, "a 32-element shuffle should not be the identity");
    }

    /// Two different positions must give different streams, and the same
    /// position must always give the same one.
    #[test]
    fn position_seeds_are_stable_and_distinct() {
        let s1 = Rng::seed_from_position(0, &[10.0, 20.0]);
        let s2 = Rng::seed_from_position(0, &[10.0, 20.0]);
        let s3 = Rng::seed_from_position(0, &[10.0, 21.0]);
        let s4 = Rng::seed_from_position(1, &[10.0, 20.0]);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
        assert_ne!(s1, s4);

        // Adjacent positions must not produce correlated first draws.
        let mut a = Rng::new(s1);
        let mut b = Rng::new(s3);
        let mut same = 0;
        for _ in 0..64 {
            if a.next_u64() == b.next_u64() {
                same += 1;
            }
        }
        assert_eq!(same, 0);
    }

    /// A zero-length shuffle and a single-element shuffle must be no-ops.
    #[test]
    fn degenerate_shuffles_are_safe() {
        let mut r = Rng::new(1);
        let mut empty: [usize; 0] = [];
        r.shuffle(&mut empty);
        let mut one = [5usize];
        r.shuffle(&mut one);
        assert_eq!(one, [5]);
    }
}
