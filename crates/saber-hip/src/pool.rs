//! Persistent CCD-pinned spin-park CPU worker pool shared across Saber's execution planes.
//!
//! Replaces per-step `std::thread::scope` spawns in PLE gather, embedding dequant, and logits
//! seam picking (`pick2`). Keeping worker threads alive and pinned once at boot eliminates:
//! - per-step `pthread_create` / `pthread_join` and `sched_setaffinity` syscalls,
//! - per-step 512 KiB `thread_local!` page-fault churn (e.g. `pick2`'s `MEMO` table),
//! - nested thread oversubscription across rank CCDs.

use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Spin iterations before a worker parks on its condvar (~100-200 us on modern x86_64).
const SPIN_ITERS: u32 = 4096;

thread_local! {
    /// Identity (`Arc::as_ptr` as `usize`) of the [`CpuPool`] currently executing on this thread,
    /// preventing deadlock if a worker recursively calls `parallel_for` on its own pool.
    static ACTIVE_POOL: Cell<usize> = const { Cell::new(0) };
}

#[repr(align(64))]
struct AlignedU64(AtomicU64);

#[repr(align(64))]
struct AlignedUsize(AtomicUsize);

struct PoolInner {
    /// Total threads participating in a wave (1 caller + `n_threads - 1` workers).
    n_threads: usize,
    /// Monotonic wave generation counter; incremented by caller to release workers.
    gen: AlignedU64,
    /// Number of background workers still executing the active wave.
    pending: AlignedUsize,
    /// Number of background workers currently parked on `park_cv`.
    parked: AlignedUsize,
    /// Shutdown signal.
    stop: AtomicBool,
    /// Set if any background worker panicked during the current wave.
    panicked: AtomicBool,
    /// Erased task callback `fn(*const (), usize)` for the current wave.
    task_fn: AtomicUsize,
    /// Erased pointer to the caller's closure for the current wave.
    task_env: AtomicUsize,
    /// Number of tasks (`0..task_count`) in the current wave.
    task_count: AtomicUsize,
    /// Number of background workers participating in the current wave (`<= n_threads - 1`).
    active_bg: AtomicUsize,
    /// Serializes concurrent external callers into the same pool.
    dispatch_lock: Mutex<()>,
    /// Condvar pair for zero-CPU idle parking after spin expiry.
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

impl PoolInner {
    fn worker_loop(self: Arc<Self>, worker_id: usize, cpus: Option<Vec<usize>>) {
        if let Some(mask) = cpus.as_deref() {
            let _ = crate::affinity::pin_current_thread(mask);
        }
        let self_id = Arc::as_ptr(&self) as usize;
        let mut seen_gen = 0u64;
        loop {
            // Fast spin phase: sub-microsecond wakeup across decode steps and back-to-back waves.
            let mut next_gen = self.gen.0.load(Ordering::Acquire);
            if next_gen == seen_gen {
                let mut spins = 0u32;
                while next_gen == seen_gen && spins < SPIN_ITERS {
                    if self.stop.load(Ordering::Acquire) {
                        return;
                    }
                    std::hint::spin_loop();
                    next_gen = self.gen.0.load(Ordering::Acquire);
                    spins += 1;
                }
            }
            if next_gen == seen_gen {
                // Park cleanly on condvar until a new wave or shutdown arrives.
                // SeqCst Dekker pair with caller's `gen.fetch_add(SeqCst)` + `parked.load(SeqCst)`
                // prevents missed wakeups across all architectures.
                let mut guard = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                self.parked.0.fetch_add(1, Ordering::SeqCst);
                loop {
                    next_gen = self.gen.0.load(Ordering::SeqCst);
                    if next_gen != seen_gen || self.stop.load(Ordering::SeqCst) {
                        break;
                    }
                    guard = self.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                self.parked.0.fetch_sub(1, Ordering::AcqRel);
                drop(guard);
                if next_gen == seen_gen && self.stop.load(Ordering::Acquire) {
                    return;
                }
            }
            seen_gen = next_gen;
            let active_bg = self.active_bg.load(Ordering::Acquire);
            if worker_id <= active_bg {
                let n = self.task_count.load(Ordering::Relaxed);
                let stride = active_bg + 1;
                let fn_ptr = self.task_fn.load(Ordering::Relaxed);
                let env_ptr = self.task_env.load(Ordering::Relaxed) as *const ();
                // SAFETY: `fn_ptr` was cast from `fn(*const (), usize)` matching `env_ptr`, and
                // the caller blocks until `pending` reaches 0 so `env_ptr` stays valid throughout.
                let call: fn(*const (), usize) = unsafe { std::mem::transmute(fn_ptr) };
                let prev = ACTIVE_POOL.with(|c| c.replace(self_id));
                let res = panic::catch_unwind(AssertUnwindSafe(|| {
                    let mut idx = worker_id;
                    while idx < n {
                        call(env_ptr, idx);
                        idx += stride;
                    }
                }));
                ACTIVE_POOL.with(|c| c.set(prev));
                if res.is_err() {
                    self.panicked.store(true, Ordering::Release);
                }
                self.pending.0.fetch_sub(1, Ordering::Release);
            }
        }
    }
}

/// Persistent spin-park CPU worker pool.
///
/// The calling thread always participates as worker `0`, so a pool of `n_threads` spawns
/// `n_threads - 1` persistent background OS threads (pinned once to `cpus` when provided).
pub struct CpuPool {
    inner: Arc<PoolInner>,
    workers: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for CpuPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuPool")
            .field("n_threads", &self.inner.n_threads)
            .finish()
    }
}

impl CpuPool {
    /// Spawn a persistent pool with `n_threads` total concurrency (clamped to `>= 1`), optionally
    /// pinning every background worker once to `cpus` and naming threads `{name}-{id}`.
    pub fn new(n_threads: usize, cpus: Option<&[usize]>, name: &str) -> Self {
        let n_threads = n_threads.max(1);
        let inner = Arc::new(PoolInner {
            n_threads,
            gen: AlignedU64(AtomicU64::new(0)),
            pending: AlignedUsize(AtomicUsize::new(0)),
            parked: AlignedUsize(AtomicUsize::new(0)),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            task_fn: AtomicUsize::new(0),
            task_env: AtomicUsize::new(0),
            task_count: AtomicUsize::new(0),
            active_bg: AtomicUsize::new(0),
            dispatch_lock: Mutex::new(()),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads - 1);
        for id in 1..n_threads {
            let inner = Arc::clone(&inner);
            let mask = cpus.map(|c| c.to_vec());
            let tname = format!("{name}-{id}");
            let h = thread::Builder::new()
                .name(tname)
                .spawn(move || inner.worker_loop(id, mask))
                .expect("CpuPool: failed to spawn worker thread");
            workers.push(h);
        }
        Self { inner, workers }
    }

    /// Build a rank-scoped persistent pool capped to `max_threads` (sizing from `cpus` when given,
    /// otherwise `available_parallelism`), pinned to `cpus` and named `saber-cpu-r{rank}`.
    pub fn for_rank(rank: u32, cpus: Option<&[usize]>, max_threads: usize) -> Arc<Self> {
        let cap = max_threads.max(1);
        let n = cpus.map_or_else(
            || {
                thread::available_parallelism()
                    .map(|p| p.get().clamp(1, cap))
                    .unwrap_or(4.min(cap))
            },
            |c| c.len().clamp(1, cap),
        );
        Arc::new(Self::new(n, cpus, &format!("saber-cpu-r{rank}")))
    }

    /// Total concurrency (caller + background workers).
    pub fn threads(&self) -> usize {
        self.inner.n_threads
    }

    /// Execute `f(i)` for every `i in 0..n` in parallel across the pool, blocking until all
    /// indices complete. Safe against nested calls from inside a worker (runs inline).
    pub fn parallel_for<F>(&self, n: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if n == 0 {
            return;
        }
        let self_id = Arc::as_ptr(&self.inner) as usize;
        let is_reentrant = ACTIVE_POOL.with(|c| c.get() == self_id);
        if n == 1 || self.inner.n_threads <= 1 || is_reentrant {
            for i in 0..n {
                f(i);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(env: *const (), idx: usize) {
            // SAFETY: `env` points to caller's `&F` which outlives the wave.
            let f = unsafe { &*(env as *const F) };
            f(idx);
        }

        let _guard = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let stride = n.min(self.inner.n_threads);
        let active_bg = stride - 1;

        self.inner.panicked.store(false, Ordering::Relaxed);
        self.inner
            .task_fn
            .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
        self.inner
            .task_env
            .store((&f as *const F) as usize, Ordering::Relaxed);
        self.inner.task_count.store(n, Ordering::Relaxed);
        self.inner.active_bg.store(active_bg, Ordering::Relaxed);
        self.inner.pending.0.store(active_bg, Ordering::Release);
        self.inner.gen.0.fetch_add(1, Ordering::SeqCst);

        // Only acquire `park_mu` and wake the condvar if at least one worker actually parked.
        if self.inner.parked.0.load(Ordering::SeqCst) > 0 {
            let _pg = self.inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.park_cv.notify_all();
        }

        // Caller runs worker 0's indices inline.
        let prev = ACTIVE_POOL.with(|c| c.replace(self_id));
        let caller_res = panic::catch_unwind(AssertUnwindSafe(|| {
            let mut idx = 0usize;
            while idx < n {
                f(idx);
                idx += stride;
            }
        }));
        ACTIVE_POOL.with(|c| c.set(prev));

        // Wait for all active background workers before dropping `f` or returning.
        while self.inner.pending.0.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }

        if let Err(payload) = caller_res {
            panic::resume_unwind(payload);
        }
        assert!(
            !self.inner.panicked.load(Ordering::Acquire),
            "CpuPool worker panicked"
        );
    }

    /// Split `slice` into disjoint mutable chunks of at most `chunk_len` elements and invoke
    /// `f(chunk_index, chunk)` in parallel across the pool.
    pub fn parallel_chunks_mut<T, F>(&self, slice: &mut [T], chunk_len: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        if slice.is_empty() {
            return;
        }
        assert!(chunk_len > 0, "parallel_chunks_mut: chunk_len must be > 0");
        let len = slice.len();
        let n_chunks = len.div_ceil(chunk_len);
        if n_chunks <= 1 || self.inner.n_threads <= 1 {
            for (ci, ch) in slice.chunks_mut(chunk_len).enumerate() {
                f(ci, ch);
            }
            return;
        }
        let base_addr = slice.as_mut_ptr() as usize;
        self.parallel_for(n_chunks, |ci| {
            let start = ci * chunk_len;
            let count = (len - start).min(chunk_len);
            // SAFETY: each `ci in 0..n_chunks` maps to a unique, non-overlapping sub-slice
            // `[ci * chunk_len .. min(len, (ci + 1) * chunk_len)]` of `slice`, and `parallel_for`
            // joins all workers before returning.
            let sub = unsafe {
                std::slice::from_raw_parts_mut((base_addr as *mut T).add(start), count)
            };
            f(ci, sub);
        });
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        {
            let _pg = self.inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.park_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    #[test]
    fn parallel_for_covers_every_index_once() {
        let pool = CpuPool::new(4, None, "test-pool");
        let hits: Vec<AtomicU32> = (0..100).map(|_| AtomicU32::new(0)).collect();
        pool.parallel_for(hits.len(), |i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn parallel_chunks_mut_writes_disjoint_slices() {
        let pool = CpuPool::new(4, None, "test-chunks");
        let mut data = vec![0usize; 103];
        pool.parallel_chunks_mut(&mut data, 16, |ci, chunk| {
            for (j, slot) in chunk.iter_mut().enumerate() {
                *slot = ci * 16 + j + 1;
            }
        });
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, i + 1);
        }
    }

    #[test]
    fn nested_parallel_for_does_not_deadlock() {
        let pool = CpuPool::new(4, None, "test-nest");
        let sum = AtomicUsize::new(0);
        pool.parallel_for(8, |i| {
            pool.parallel_for(4, |j| {
                sum.fetch_add(i * 4 + j + 1, Ordering::Relaxed);
            });
        });
        assert_eq!(sum.load(Ordering::Relaxed), (1..=32).sum::<usize>());
    }

    #[test]
    fn workers_wake_cleanly_after_parking() {
        let pool = CpuPool::new(3, None, "test-park");
        thread::sleep(Duration::from_millis(5));
        let mut out = vec![0u32; 30];
        pool.parallel_chunks_mut(&mut out, 10, |ci, ch| {
            ch.fill((ci + 1) as u32);
        });
        assert_eq!(out[0], 1);
        assert_eq!(out[10], 2);
        assert_eq!(out[20], 3);
    }
}
