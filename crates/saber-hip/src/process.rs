//! FN73: the fatal teardown's hard exit.

/// `_exit(code)`: leave NOW without the C runtime's atexit handlers. The HIP runtime registers
/// one, and running it under a live `HipThread` turns any exit into a SIGSEGV (139, 09-18);
/// the fatal teardown (`saber_serve::fatal`) must leave with its own code. Flush what must be
/// read before calling it (stdio buffers are not flushed).
pub fn hard_exit(code: i32) -> ! {
    // SAFETY: `_exit` takes a plain int, never returns and touches no Rust state.
    unsafe { libc::_exit(code) }
}

/// QW4-KV8b: the glibc malloc thresholds a worker process pins at boot (`--fn-malloc fixed`).
/// 32 MiB = glibc's own adaptive ceiling on 64-bit (`DEFAULT_MMAP_THRESHOLD_MAX`).
pub const MALLOC_MMAP_THRESHOLD: usize = 32 << 20;
/// QW4-KV8b: the trim threshold pinned with it (`mallopt` takes an int: ~2 GiB of freed heap
/// top stays mapped before glibc trims it).
pub const MALLOC_TRIM_THRESHOLD: usize = i32::MAX as usize;

/// QW4-KV8b: pin glibc's malloc thresholds (`mallopt(M_MMAP_THRESHOLD)` +
/// `mallopt(M_TRIM_THRESHOLD)`), which also turns off glibc's ADAPTIVE threshold. Without it,
/// whether a multi-MiB host buffer (the drafter round's 4.2 MiB chain-input images, allocated
/// and freed every verify step) is mmapped fresh -- page faults, zeroing, munmap -- or reused
/// from the heap depends on the process's allocation history, which differs by boot (fp8 KV
/// vs bf16) and by rank. Returns whether both calls were accepted.
pub fn malloc_fixed(mmap_threshold: usize, trim_threshold: usize) -> bool {
    let (Ok(m), Ok(t)) = (
        libc::c_int::try_from(mmap_threshold),
        libc::c_int::try_from(trim_threshold),
    ) else {
        return false;
    };
    // SAFETY: mallopt takes two ints and only adjusts the allocator's parameters.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, m) == 1
            && libc::mallopt(libc::M_TRIM_THRESHOLD, t) == 1
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn qw4kv8b_malloc_fixed_is_accepted_and_refuses_what_an_int_cannot_hold() {
        assert!(super::malloc_fixed(
            super::MALLOC_MMAP_THRESHOLD,
            super::MALLOC_TRIM_THRESHOLD
        ));
        // mallopt takes an int: a threshold past it is refused by name, never truncated
        assert!(!super::malloc_fixed(
            usize::MAX,
            super::MALLOC_TRIM_THRESHOLD
        ));
        assert!(!super::malloc_fixed(
            super::MALLOC_MMAP_THRESHOLD,
            usize::MAX
        ));
    }
}
