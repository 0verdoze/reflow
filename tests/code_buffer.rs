//! Unicorn's translated-code buffer must not fill up when the same function is called again and
//! again with pages invalidated in between (it grew without bound: hundreds of MB). Measured
//! as the process's resident memory (Linux), in one test so nothing else runs meanwhile.
#![cfg(target_os = "linux")]
mod common;
use common::*;

use memflow::prelude::v1::Address;
use reflow::oven::DEFAULT_TCG_BUFFER_SIZE;

/// Resident memory (MB).
fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").expect("statm");
    let pages: f64 = s.split_whitespace().nth(1).and_then(|v| v.parse().ok()).expect("resident pages");
    pages * 4096.0 / 1048576.0
}

/// How much resident memory grows over `calls` probes, `between` running after each.
fn growth(calls: usize, mut between: impl FnMut(&mut reflow::prelude::v1::Oven<FakeMem>)) -> f64 {
    let mut oven = cmp_oven(5);
    let s = sphere(5);
    for _ in 0..100 {
        assert!(probe(&mut oven, SHAPE, &s).unwrap());
        between(&mut oven);
    }
    let start = rss_mb();
    for _ in 0..calls {
        assert!(probe(&mut oven, SHAPE, &s).unwrap());
        between(&mut oven);
    }
    rss_mb() - start
}

#[test]
fn the_code_buffer_stays_bounded() {
    // data unmapped, code kept: the stop block at the (unmapped) return address used to be
    // built again every call (~350 bytes each)
    let g = growth(30_000, |o| o.invalidate_keep(Address::from(CODE), PAGE as _).unwrap());
    assert!(g < 4.0, "invalidate_keep: +{g:.1} MB");

    // every page but code
    let g = growth(30_000, |o| o.invalidate_data().unwrap());
    assert!(g < 4.0, "invalidate_data: +{g:.1} MB");

    // everything, code too: translated again every call (~1.4 KB each), within the cap
    let cap = DEFAULT_TCG_BUFFER_SIZE as f64 / 1048576.0;
    let g = growth(60_000, |o| o.invalidate().unwrap());
    assert!(g < cap + 16.0, "invalidate: +{g:.1} MB (cap {cap} MB)");
}
