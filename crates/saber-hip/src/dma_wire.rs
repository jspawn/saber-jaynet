//! DMA-WIRE (2026-11-30): the engine-wide DMA wire for TP2 reduces.
//!
//! A rank's partial travels to the peer on the SDMA copy engines (`hipMemcpyPeerAsync`, the DMA
//! path on ROCm 10.1: 27.3 GB/s a rank both ways on the x8 link, 0-13 % on a co-running kernel
//! where a CU wire costs +72..+320 %; LEDGER INK-SDMA), in ROW SLABS, so the consumer of slab 0
//! runs while slab 1 is still crossing. Every model plugs in the same way: the producer writes its
//! partial into [`DmaWire::send_slot`] (any element type: the wire moves bytes, `row_bytes` a row),
//! the consumer folds `own + peer` itself, slab by slab, reading the peer's rows at the address
//! [`DmaWire::wait_slab`] returns (in its own receive window).
//!
//! The protocol (one call = one exchange; both ranks make the same calls in the same order with
//! the same rows -- a lockstep TP2 reduce). DMA-WIRE2: the wire PULLS -- each rank's copy engine
//! reads the peer's rows over the link into its OWN window, so every data byte a consumer reads was
//! written by its own card's SDMA engine. The pushed form (DMA-WIRE) wrote the peer's window across
//! the link and raised the peer's flag behind the copy, and the flag landed BEFORE the last rows
//! (hold r9: a 300-row chunk's consumer read stale slot rows -- the arm differed from itself run to
//! run; a 50 us device delay after the flag, or a host sync, made it byte-equal; FN114b's law: a
//! flag written after data over the link can land before it).
//!
//! * **Call count `s`** (global, 1, 2, ..): every word compares against it (`>=`, words only grow).
//! * **Two-slot send window and two-slot receive window**, sized at boot (no per-call allocation):
//!   call `s` uses slot `s & 1` of both (FN114d: the slot is chosen by the call's GLOBAL parity,
//!   never by a block index). The producer writes its rows into its send slot
//!   ([`DmaWire::send_slot`]); the peer's copy engine reads them from there.
//! * **Pulled word** (`PULLED`, in the PRODUCER's words): the peer's copy stream writes `s` after
//!   it copied the call's last slab out of our send slot; [`DmaWire::send_slabs`] makes the producer
//!   stream wait `pulled >= s - 2` before anything rewrites that slot (the send slot's ack).
//! * **Ready word** a slab (`READY + k`, in the CONSUMER's words): the producer's stream writes `s`
//!   (CP write after the slab's producer kernels, whose rows were written back past L2 by a
//!   system-scope release); the consumer's copy stream waits it, copies the slab from the peer's
//!   send slot into its receive slot (local writes), then writes its own **flag** (`FLAG + k`,
//!   local) -- the consumer waits the flag on its stream and again in the consumer kernel.
//! * **Ack** (`ACK`, local): the consumer's stream writes `s` once it has queued every read of
//!   receive slot `s & 1`; its copy stream waits `ack >= s - 2` before it pulls into that slot again.
//! * A word written across the link (READY, PULLED) only says the bytes it guards are in place at
//!   their HOME card (written before the word was issued); a late landing delays, never corrupts.
//! * Every word is written by the command processor (`hipStreamWriteValue32`), never a HIP event
//!   on the copy queue (FN72b: an event / AQL packet parked behind SDMA work costs every other
//!   queue's dispatch ~+10 us). The copy stream is a stream on a hardware queue of its own
//!   (FN72's own-queue stream), so its waits never block the step's queue.
//! * **Graph capture: refused.** The wire is EAGER ONLY (prefill is eager today): a call on a
//!   capturing stream fails loudly (the counters advance per call on the host; a replayed graph
//!   would re-use stale values).
//!
//! The host-side bookkeeping is [`WireSeq`] (no card; unit-tested below).

use crate::error::{Error, Result};
use crate::handles::{DeviceAddr, DevicePtr, Stream};
use crate::thread::{HipThread, RawJob};

/// The most slabs a call may have.
pub const DW_KMAX: usize = 8;
/// Every slab copy starts on a multiple of this many bytes and its length is rounded up to one
/// (the source and the slot carry the slack, copied as don't-care bytes): ROCclr splits an
/// unaligned peer copy into SDMA + blit-kernel parts, and the CP flag behind such a copy let the
/// consumer read stale rows (DMA-WIRE r5pf3 / r5pf7: 300- and 777-row chunks moved pfc rows; the
/// SDMA-word variant HUNG on the same copies).
pub const DW_ALIGN: u64 = 4096;
/// Word index of slab `k`'s ready word (local, written by the PEER's producer stream).
pub const DW_READY: u64 = 0;
/// Word index of slab `k`'s flag (local, written by OUR copy stream after the slab's pull).
pub const DW_FLAG: u64 = 8;
/// Word index of the ack (local, written by OUR consumer stream: the receive slot is read).
pub const DW_ACK: u64 = 16;
/// Word index of the pulled word (local, written by the PEER's copy stream after it pulled a
/// call's last slab out of our send slot).
pub const DW_PULLED: u64 = 17;
/// DMA-WIRE2: word index of the consumer's ack ticket (local; the consumer kernel's last workgroup
/// resets it and writes the ack itself, [`DmaWire::ack_ticket`]).
pub const DW_CTR: u64 = 18;
/// Bytes of a wire's word block.
pub const DW_WORD_BYTES: u64 = 128;

/// One call's slab plan: `[r0, r1)` row ranges, in order, covering `0..rows`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlabPlan {
    /// The call count `s` (1, 2, ..).
    pub s: u32,
    /// The slot `s & 1`.
    pub slot: u64,
    /// The slabs' row ranges.
    pub slabs: Vec<(u64, u64)>,
}

/// The cut of `rows` rows into `max(1, rows / slab_rows)` slabs of `slab_rows` (the LAST one takes
/// the remainder, so every slab but the last starts and ends on a `slab_rows` boundary); at most
/// [`DW_KMAX`] slabs, never an empty one.
pub fn cut(rows: u64, slab_rows: u64) -> Result<Vec<(u64, u64)>> {
    if rows == 0 || slab_rows == 0 {
        return Err(Error::Invalid(format!(
            "dma wire: a cut of {rows} rows into {slab_rows}-row slabs"
        )));
    }
    let k = (rows / slab_rows).max(1);
    if k as usize > DW_KMAX {
        return Err(Error::Invalid(format!(
            "dma wire: {rows} rows in {slab_rows}-row slabs = {k} slabs > {DW_KMAX}"
        )));
    }
    Ok((0..k)
        .map(|i| {
            (
                i * slab_rows,
                if i + 1 == k {
                    rows
                } else {
                    (i + 1) * slab_rows
                },
            )
        })
        .collect())
}

/// The host-side state machine of a wire: call counting, slot parity, slab order and the values
/// each word is written / waited at. No card; [`DmaWire`] issues what it returns.
///
/// INK-WAVE: up to `max_open` calls may be open at once (1 by default = the one-call wire; the
/// cross-chunk wavefront sets 2: chunk A's call is still open while chunk B's begins). Two open calls
/// always hold the two slots (consecutive counts); a call whose slot is still held by an open call
/// (`s - 2` open) refuses. Every per-call step acts on the SELECTED call ([`WireSeq::select`]; a
/// begin selects the call it opens).
#[derive(Debug, Clone)]
pub struct WireSeq {
    s: u32,
    open: Vec<(SlabPlan, usize, usize)>,
    cur: u32,
    /// The most calls open at once (1 = the one-call wire, 2 = the wavefront).
    pub max_open: usize,
}

impl Default for WireSeq {
    fn default() -> Self {
        Self {
            s: 0,
            open: Vec::new(),
            cur: 0,
            max_open: 1,
        }
    }
}

impl WireSeq {
    /// Calls begun so far.
    #[must_use]
    pub fn calls(&self) -> u32 {
        self.s
    }

    /// The selected open call's plan, if any.
    #[must_use]
    pub fn open(&self) -> Option<&SlabPlan> {
        self.open.iter().find(|o| o.0.s == self.cur).map(|o| &o.0)
    }

    /// Open calls.
    #[must_use]
    pub fn open_calls(&self) -> usize {
        self.open.len()
    }

    /// INK-WAVE: select open call `s` for the next ready / wait / finish.
    pub fn select(&mut self, s: u32) -> Result<()> {
        if !self.open.iter().any(|o| o.0.s == s) {
            return Err(Error::Invalid(format!("dma wire: call {s} is not open")));
        }
        self.cur = s;
        Ok(())
    }

    fn sel(&mut self, what: &str) -> Result<&mut (SlabPlan, usize, usize)> {
        let c = self.cur;
        self.open
            .iter_mut()
            .find(|o| o.0.s == c)
            .ok_or_else(|| Error::Invalid(format!("dma wire: {what} outside a call")))
    }

    /// Begin call `s + 1` over `rows` rows in `slab_rows`-row slabs (and select it). Refuses past
    /// `max_open` open calls and while call `s - 1` (the same slot) is open.
    pub fn begin(&mut self, rows: u64, slab_rows: u64) -> Result<SlabPlan> {
        let ns = self
            .s
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("dma wire: the call count wrapped (u32)".into()))?;
        if self.open.len() >= self.max_open.max(1) || self.open.iter().any(|o| ns - o.0.s >= 2) {
            let (p, r, w) = &self.open[0];
            return Err(Error::Invalid(format!(
                "dma wire: call {} still open ({r} of {} slabs readied, {w} waited, not finished)",
                p.s,
                p.slabs.len()
            )));
        }
        let slabs = cut(rows, slab_rows)?;
        self.s = ns;
        let plan = SlabPlan {
            s: ns,
            slot: u64::from(ns & 1),
            slabs,
        };
        self.open.push((plan.clone(), 0, 0));
        self.cur = ns;
        Ok(plan)
    }

    /// Slab `k` readied (in order): `(ready value, ack value to wait first (k == 0 only))`.
    pub fn ready(&mut self, k: usize) -> Result<(u32, Option<u32>)> {
        // READY[k], FLAG[k] and PULLED are shared across both slots. A
        // newer call must never advance them past an unpublished older slab.
        if self
            .open
            .iter()
            .any(|(p, r, _)| p.s < self.cur && *r < p.slabs.len())
        {
            return Err(Error::Invalid(
                "dma wire: earlier call still publishing".into(),
            ));
        }
        let (p, r, _) = self.sel("ready")?;
        if k != *r || k >= p.slabs.len() {
            return Err(Error::Invalid(format!(
                "dma wire: call {} readied slab {k}, expected {r} of {}",
                p.s,
                p.slabs.len()
            )));
        }
        *r += 1;
        let ack = (k == 0).then(|| p.s.saturating_sub(2));
        Ok((p.s, ack))
    }

    /// Slab `k` waited (in order): the flag value to wait for.
    pub fn wait(&mut self, k: usize) -> Result<u32> {
        let (p, _, w) = self.sel("wait")?;
        if k != *w || k >= p.slabs.len() {
            return Err(Error::Invalid(format!(
                "dma wire: call {} waited slab {k}, expected {w} of {}",
                p.s,
                p.slabs.len()
            )));
        }
        *w += 1;
        Ok(p.s)
    }

    fn check_ack_order(&self) -> Result<()> {
        if self.open.iter().any(|o| o.0.s < self.cur) {
            return Err(Error::Invalid(
                "dma wire: earlier call still owns ACK".into(),
            ));
        }
        Ok(())
    }

    /// The selected call's consumer queued its last read of the slot: the ack value. Every slab
    /// must be readied and waited. The newest other open call (if any) becomes the selection.
    pub fn finish(&mut self) -> Result<u32> {
        self.check_ack_order()?;
        let (p, r, w) = self.sel("finish")?;
        if *r != p.slabs.len() || *w != p.slabs.len() {
            return Err(Error::Invalid(format!(
                "dma wire: call {} finished with {r} readied / {w} waited of {} slabs",
                p.s,
                p.slabs.len()
            )));
        }
        let s = p.s;
        self.open.retain(|o| o.0.s != s);
        if let Some(o) = self.open.last() {
            self.cur = o.0.s;
        }
        Ok(s)
    }
}

/// Counters of a wire (the boot / end lines).
#[derive(Debug, Default, Clone, Copy)]
pub struct DwStats {
    /// Calls finished.
    pub calls: u64,
    /// Slabs sent.
    pub slabs: u64,
    /// Logical bytes before padding.
    pub payload_bytes: u64,
    /// Bytes sent including alignment padding.
    pub bytes: u64,
}

/// A rank's DMA wire (see the module docs): its copy stream, its two-slot receive window and its
/// word block, and the peer's (connected once at boot).
pub struct DmaWire {
    device: i32,
    peer_device: i32,
    copy: Stream,
    win: DevicePtr,
    out: DevicePtr,
    words: DevicePtr,
    slot_bytes: u64,
    stride: u64,
    peer: Option<(u64, u64)>,
    seq: WireSeq,
    rb: [Option<u64>; 2],
    /// What the wire has moved.
    pub stats: DwStats,
    /// INK-WAVE pricing probe (never served): 0 = the wire; 1 = `nowait` (the consumer's stream skips
    /// its flag waits; the caller passes no flag to its kernel); 2 = `nowire` (1 + no copy at all).
    pub probe: u8,
}

impl std::fmt::Debug for DmaWire {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DmaWire")
            .field("device", &self.device)
            .field("peer_device", &self.peer_device)
            .field("slot_bytes", &self.slot_bytes)
            .field("calls", &self.seq.calls())
            .finish_non_exhaustive()
    }
}

fn addr(a: u64) -> DeviceAddr {
    DeviceAddr::from_raw(a as usize as *mut std::ffi::c_void)
}

fn window_layout(cap: u64) -> Result<(u64, u64)> {
    let stride = cap
        .checked_next_multiple_of(DW_ALIGN)
        .ok_or_else(|| Error::Invalid("dma wire: stride overflow".into()))?;
    // Keep a trailing guard page for diagnostics. It is never part of a slot.
    let bytes = stride
        .checked_mul(2)
        .and_then(|v| v.checked_add(DW_ALIGN))
        .ok_or_else(|| Error::Invalid("dma wire: window overflow".into()))?;
    Ok((stride, bytes))
}

fn check_payload(cap: u64, rows: u64, rb: u64, slab: u64) -> Result<()> {
    if rb == 0
        || rows == 0
        || slab == 0
        || !slab.checked_mul(rb).is_some_and(|v| v % DW_ALIGN == 0)
        || !rows.checked_mul(rb).is_some_and(|n| n <= cap)
    {
        return Err(Error::Invalid(format!(
            "dma wire: invalid {rows} x {rb} B in {cap} B slot, slab {slab}"
        )));
    }
    Ok(())
}

impl DmaWire {
    /// Allocate a wire on `hip`'s device: a two-slot receive window of `slot_bytes` a slot, the
    /// zeroed word block, and a copy stream on a hardware queue of its own (every CU of the device
    /// set: nothing is excluded). Peer access must already be enabled.
    pub fn new(hip: &HipThread, device: i32, peer_device: i32, slot_bytes: u64) -> Result<Self> {
        if slot_bytes == 0 || slot_bytes % 256 != 0 {
            return Err(Error::Invalid(format!(
                "dma wire: a {slot_bytes}-byte slot (a positive multiple of 256)"
            )));
        }
        let cus = hip.device_attribute(
            device,
            crate::device::DeviceAttribute::MultiprocessorCount.id(),
        )?;
        let copy = hip.create_stream_own_queue(u32::try_from(cus.max(1)).unwrap_or(1))?;
        let (stride, allocation) = window_layout(slot_bytes)?;
        let win = hip.malloc(allocation)?;
        let out = hip.malloc(allocation)?;
        if [win.addr(), out.addr()]
            .iter()
            .any(|p| p.as_u64() % DW_ALIGN != 0)
        {
            return Err(Error::Invalid("dma wire: misaligned window".into()));
        }
        let words = hip.malloc(DW_WORD_BYTES)?;
        hip.memset(&words, 0, &copy)?;
        hip.sync_stream(&copy)?;
        Ok(Self {
            device,
            peer_device,
            copy,
            win,
            out,
            words,
            slot_bytes,
            stride,
            peer: None,
            seq: WireSeq::default(),
            rb: [None; 2],
            stats: DwStats::default(),
            probe: 0,
        })
    }

    /// `(send window base, word block base)` of this rank -- what the peer connects to (it pulls
    /// from our send window and writes our READY / PULLED words).
    #[must_use]
    pub fn local(&self) -> (u64, u64) {
        (self.out.addr().as_u64(), self.words.addr().as_u64())
    }

    /// Q27-WAVE2: the word block (the peer of ANOTHER PROCESS imports it by an IPC handle, with the
    /// send window, and connects to the imported addresses).
    #[must_use]
    pub fn word_block(&self) -> &DevicePtr {
        &self.words
    }

    /// Q27-WAVE2: an address this wire returned ([`DmaWire::send_slot`], [`DmaWire::wait_slab`],
    /// [`DmaWire::flag_word`], [`DmaWire::ack_ticket`], [`DmaWire::pulled_word`]) as a typed device
    /// address for a kernarg -- `None` unless it lies inside one of this wire's OWN allocations.
    #[must_use]
    pub fn own_addr(&self, a: u64) -> Option<DeviceAddr> {
        [&self.win, &self.out, &self.words]
            .into_iter()
            .any(|p| {
                let b = p.addr().as_u64();
                a >= b && a < b + p.len()
            })
            .then(|| addr(a))
    }

    /// The receive window (two slots), for tests and diagnostics.
    #[must_use]
    pub fn window(&self) -> &DevicePtr {
        &self.win
    }

    /// The send window (two slots), for tests and diagnostics.
    #[must_use]
    pub fn send_window(&self) -> &DevicePtr {
        &self.out
    }

    /// The slot size in bytes.
    #[must_use]
    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    /// Physical slot spacing, including the final slab's padding.
    #[must_use]
    pub fn stride(&self) -> u64 {
        self.stride
    }

    /// Connect to the peer's `(send window base, word block base)` ([`DmaWire::local`] of the other
    /// rank; same slot size on both ranks, checked by the caller's boot exchange).
    pub fn connect(&mut self, peer_win: u64, peer_words: u64) {
        self.peer = Some((peer_win, peer_words));
    }

    /// The open call's plan (between [`DmaWire::send_slabs`] and [`DmaWire::finish`]).
    #[must_use]
    pub fn open_plan(&self) -> Option<&SlabPlan> {
        self.seq.open()
    }

    /// INK-WAVE: select open call `s` (the next ready / wait / slot / flag / ack / finish act on it).
    pub fn select(&mut self, s: u32) -> Result<()> {
        self.seq.select(s)
    }

    /// INK-WAVE: the most calls open at once (1 = the one-call wire, 2 = the cross-chunk wavefront:
    /// two calls always hold the two slots).
    pub fn set_max_open(&mut self, n: usize) -> Result<()> {
        if !(1..=2).contains(&n) || self.seq.open_calls() > 0 {
            return Err(Error::Invalid(format!(
                "dma wire: max_open {n} (1 or 2, with no call open)"
            )));
        }
        self.seq.max_open = n;
        Ok(())
    }

    /// Calls begun.
    #[must_use]
    pub fn calls(&self) -> u32 {
        self.seq.calls()
    }

    /// Begin a call of `rows` rows of `row_bytes` bytes, cut into `slab_rows`-row slabs
    /// (`slab_rows x row_bytes` a multiple of [`DW_ALIGN`]). `compute` waits until the peer pulled
    /// this send slot's previous call (`pulled >= s - 2`); the producer then writes its rows into
    /// [`DmaWire::send_slot`] (readable up to `rows x row_bytes` rounded up to [`DW_ALIGN`]) and
    /// calls [`DmaWire::ready`] slab by slab once it has QUEUED slab `k`'s producer work on `compute`.
    /// Refuses a capturing `compute` stream (eager only) and a message past the slot.
    pub fn send_slabs(
        &mut self,
        hip: &HipThread,
        compute: &Stream,
        row_bytes: u64,
        rows: u64,
        slab_rows: u64,
    ) -> Result<SlabPlan> {
        if self.peer.is_none() {
            return Err(Error::Invalid("dma wire: not connected".into()));
        }
        check_payload(self.slot_bytes, rows, row_bytes, slab_rows)?;
        if !matches!(self.peer, Some((a,b)) if a != 0 && a % DW_ALIGN == 0 && b != 0 && b % 4 == 0)
        {
            return Err(Error::Invalid("dma wire: invalid peer addresses".into()));
        }
        if hip.stream_is_capturing(compute)? {
            return Err(Error::Invalid(
                "dma wire: a call inside a graph capture (the wire is eager only: its words count \
                 calls on the host)"
                    .into(),
            ));
        }
        let plan = self.seq.begin(rows, slab_rows)?;
        if plan.s > 2 {
            let w = self.words.addr().as_u64();
            hip.run_raw(vec![RawJob::StreamWaitValueGte {
                stream: compute.raw,
                word: addr(w + 4 * DW_PULLED),
                value: plan.s - 2,
                mask: u32::MAX,
            }])?;
        }
        self.rb[plan.slot as usize] = Some(row_bytes);
        Ok(plan)
    }

    /// DMA-WIRE2: the open call's send-slot guard for the producer KERNEL: (pulled word, value) --
    /// the kernel that writes the send slot waits `pulled >= value` itself (the stream wait queued by
    /// [`DmaWire::send_slabs`] alone is not trusted to order it); `None` for the first two calls.
    pub fn pulled_word(&self) -> Result<Option<(u64, u32)>> {
        let plan = self
            .seq
            .open()
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        Ok((plan.s > 2).then(|| (self.words.addr().as_u64() + 4 * DW_PULLED, plan.s - 2)))
    }

    /// DMA-WIRE2: the open call's ack ticket for the LAST consumer kernel: (counter word, ack word,
    /// value) -- its last workgroup writes `ack = value` after every read of the receive slot; then
    /// [`DmaWire::finish`] is called with `kernel_acked`.
    pub fn ack_ticket(&self) -> Result<(u64, u64, u32)> {
        self.seq.check_ack_order()?;
        let plan = self
            .seq
            .open()
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        let w = self.words.addr().as_u64();
        Ok((w + 4 * DW_CTR, w + 4 * DW_ACK, plan.s))
    }

    /// The open call's send slot (row 0): where the producer writes its rows.
    pub fn send_slot(&self) -> Result<u64> {
        let plan = self
            .seq
            .open()
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        Ok(self.out.addr().as_u64() + plan.slot * self.stride)
    }

    /// Slab `k`'s producer work is queued on `compute`: `compute` writes the PEER's ready word; our
    /// copy stream (the consumer side of the same slab, lockstep) waits OUR ready word (the peer's
    /// rows of slab `k` are in its send slot) -- at slab 0 also our ack of this receive slot's
    /// previous use -- pulls the slab into our receive slot and writes our flag; after the last
    /// slab it writes the peer's pulled word.
    pub fn ready(&mut self, hip: &HipThread, compute: &Stream, k: usize) -> Result<()> {
        let (s, ack) = self.seq.ready(k)?;
        let plan = self
            .seq
            .open()
            .cloned()
            .ok_or_else(|| Error::Invalid("dma wire: ready outside a call".into()))?;
        let rb = self.rb[plan.slot as usize]
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        let (pout, pwords) = self
            .peer
            .ok_or_else(|| Error::Invalid("dma wire: not connected".into()))?;
        let last = k + 1 == plan.slabs.len();
        let (r0, r1) = plan.slabs[k];
        let off = plan.slot * self.stride + r0 * rb;
        let payload = (r1 - r0) * rb;
        let bytes = payload.next_multiple_of(DW_ALIGN);
        if r0 * rb + bytes > self.stride {
            return Err(Error::Invalid("dma wire: padded slab crosses slot".into()));
        }
        let w = self.words.addr().as_u64();
        let mut jobs = vec![RawJob::StreamWriteValue32 {
            stream: compute.raw,
            word: addr(pwords + 4 * (DW_READY + k as u64)),
            value: s,
        }];
        if let Some(a) = ack.filter(|&a| a > 0) {
            jobs.push(RawJob::StreamWaitValueGte {
                stream: self.copy.raw,
                word: addr(w + 4 * DW_ACK),
                value: a,
                mask: u32::MAX,
            });
        }
        jobs.extend([
            RawJob::StreamWaitValueGte {
                stream: self.copy.raw,
                word: addr(w + 4 * (DW_READY + k as u64)),
                value: s,
                mask: u32::MAX,
            },
            RawJob::MemcpyPeer {
                dst: addr(self.win.addr().as_u64() + off),
                dst_device: self.device,
                src: addr(pout + off),
                src_device: self.peer_device,
                bytes,
                stream: self.copy.raw,
            },
            RawJob::StreamWriteValue32 {
                stream: self.copy.raw,
                word: addr(w + 4 * (DW_FLAG + k as u64)),
                value: s,
            },
        ]);
        if self.probe >= 2 {
            jobs.retain(|j| !matches!(j, RawJob::MemcpyPeer { .. }));
        }
        if last {
            jobs.push(RawJob::StreamWriteValue32 {
                stream: self.copy.raw,
                word: addr(pwords + 4 * DW_PULLED),
                value: s,
            });
        }
        hip.run_raw(jobs)?;
        self.stats.slabs += 1;
        if self.probe < 2 {
            self.stats.payload_bytes += payload;
            self.stats.bytes += bytes;
        }
        Ok(())
    }

    /// `compute` waits until the peer's slab `k` of the open call has landed in our window;
    /// returns the local address of the slab's FIRST row (row `r0` of the slot).
    pub fn wait_slab(&mut self, hip: &HipThread, compute: &Stream, k: usize) -> Result<u64> {
        let s = self.seq.wait(k)?;
        let plan = self
            .seq
            .open()
            .ok_or_else(|| Error::Invalid("dma wire: wait outside a call".into()))?;
        let rb = self.rb[plan.slot as usize]
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        let w = self.words.addr().as_u64();
        if self.probe == 0 {
            hip.run_raw(vec![RawJob::StreamWaitValueGte {
                stream: compute.raw,
                word: addr(w + 4 * (DW_FLAG + k as u64)),
                value: s,
                mask: u32::MAX,
            }])?;
        }
        Ok(self.win.addr().as_u64() + plan.slot * self.stride + plan.slabs[k].0 * rb)
    }

    /// DMA-WIRE2: slab `k`'s flag word (local address) and the value the open call's consumer waits
    /// for -- the consumer kernel spins on it itself (system scope) before it reads the slab: the
    /// stream wait alone did not order a consumer's reads after the landed slab (hold r9).
    pub fn flag_word(&self, k: usize) -> Result<(u64, u32)> {
        let plan = self
            .seq
            .open()
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        if k >= plan.slabs.len() {
            return Err(Error::Invalid(format!("dma wire: no slab {k}")));
        }
        Ok((
            self.words.addr().as_u64() + 4 * (DW_FLAG + k as u64),
            plan.s,
        ))
    }

    /// The local window address of the open call's slot (row 0).
    pub fn slot_addr(&self) -> Result<u64> {
        let plan = self
            .seq
            .open()
            .ok_or_else(|| Error::Invalid("dma wire: no open call".into()))?;
        Ok(self.win.addr().as_u64() + plan.slot * self.stride)
    }

    /// The consumer queued its last read of the receive slot: `compute` writes our ack (our copy
    /// stream may pull into this slot again two calls later). Closes the call. (The send slot's
    /// reuse waits the peer's pulled word at [`DmaWire::send_slabs`].)
    /// `kernel_acked`: the last consumer kernel wrote the ack itself ([`DmaWire::ack_ticket`]).
    pub fn finish(&mut self, hip: &HipThread, compute: &Stream, kernel_acked: bool) -> Result<()> {
        let s = self.seq.finish()?;
        if !kernel_acked {
            let w = self.words.addr().as_u64();
            hip.run_raw(vec![RawJob::StreamWriteValue32 {
                stream: compute.raw,
                word: addr(w + 4 * DW_ACK),
                value: s,
            }])?;
        }
        self.rb[(s & 1) as usize] = None;
        self.stats.calls += 1;
        Ok(())
    }

    /// Drain the copy stream (teardown / tests).
    pub fn sync(&self, hip: &HipThread) -> Result<()> {
        hip.sync_stream(&self.copy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_wire_cut_covers_the_rows_in_order() {
        assert_eq!(cut(2048, 1024).unwrap(), vec![(0, 1024), (1024, 2048)]);
        assert_eq!(cut(1001, 512).unwrap(), vec![(0, 1001)]);
        assert_eq!(cut(1024, 512).unwrap(), vec![(0, 512), (512, 1024)]);
        assert_eq!(cut(7, 2).unwrap(), vec![(0, 2), (2, 4), (4, 7)]);
        assert_eq!(cut(300, 128).unwrap(), vec![(0, 128), (128, 300)]);
        assert_eq!(cut(5, 9).unwrap(), vec![(0, 5)]);
        assert!(cut(0, 4).is_err());
        assert!(cut(4, 0).is_err());
        assert!(cut(9, 1).is_err(), "9 slabs > DW_KMAX");
    }

    #[test]
    fn dma_wire_slot_is_the_global_parity_and_the_ack_trails_two_calls() {
        let mut q = WireSeq::default();
        let mut acks = Vec::new();
        let mut slots = Vec::new();
        for c in 1..=6u32 {
            // the rows differ call to call; the slot never does but by parity
            let p = q.begin(128 + u64::from(c), 64).unwrap();
            assert_eq!(p.s, c);
            slots.push(p.slot);
            let (v, a) = q.ready(0).unwrap();
            assert_eq!(v, c);
            acks.push(a.unwrap());
            let (v1, a1) = q.ready(1).unwrap();
            assert_eq!((v1, a1), (c, None), "only slab 0 waits the ack");
            assert_eq!(q.wait(0).unwrap(), c);
            assert_eq!(q.wait(1).unwrap(), c);
            assert_eq!(q.finish().unwrap(), c);
        }
        assert_eq!(slots, vec![1, 0, 1, 0, 1, 0]);
        // call s writes slot s & 1 after the reader acked call s - 2 (the slot's previous use)
        assert_eq!(acks, vec![0, 0, 1, 2, 3, 4]);
    }

    #[test]
    fn dma_wire_refuses_out_of_order_and_unfinished_calls() {
        let mut q = WireSeq::default();
        assert!(q.ready(0).is_err(), "ready outside a call");
        assert!(q.finish().is_err(), "finish outside a call");
        q.begin(256, 128).unwrap();
        assert!(q.ready(1).is_err(), "slab 1 before slab 0");
        assert!(
            q.begin(256, 128).is_err(),
            "a second call while one is open"
        );
        q.ready(0).unwrap();
        assert!(q.wait(1).is_err(), "wait slab 1 before slab 0");
        q.wait(0).unwrap();
        assert!(
            q.finish().is_err(),
            "finish with slab 1 neither readied nor waited"
        );
        q.ready(1).unwrap();
        assert!(q.ready(2).is_err(), "a slab past the plan");
        assert!(q.finish().is_err(), "finish with slab 1 not waited");
        q.wait(1).unwrap();
        assert_eq!(q.finish().unwrap(), 1);
        assert_eq!(q.calls(), 1);
        assert!(q.open().is_none());
    }

    #[test]
    fn inkwave_two_open_calls_hold_the_two_slots_and_finish_in_any_order() {
        let mut q = WireSeq::default();
        q.begin(256, 128).unwrap();
        assert!(
            q.begin(256, 128).is_err(),
            "the one-call wire refuses a second open call"
        );
        q.ready(0).unwrap();
        q.ready(1).unwrap();
        q.wait(0).unwrap();
        q.wait(1).unwrap();
        q.finish().unwrap();
        let mut q = WireSeq {
            max_open: 2,
            ..WireSeq::default()
        };
        // chunk A's call 1 (slot 1), chunk B's call 2 (slot 0) open together
        let a = q.begin(2048, 1024).unwrap();
        q.ready(0).unwrap();
        q.ready(1).unwrap();
        let b = q.begin(2048, 1024).unwrap();
        assert_eq!((a.slot, b.slot), (1, 0));
        assert_eq!(q.open().unwrap().s, 2, "a begin selects its call");
        q.ready(0).unwrap();
        assert!(
            q.begin(512, 256).is_err(),
            "call 3 = call 1's slot, still open"
        );
        q.select(1).unwrap();
        assert!(q.ready(0).is_err(), "call 1's slabs are readied");
        q.wait(0).unwrap();
        q.wait(1).unwrap();
        assert_eq!(q.finish().unwrap(), 1);
        assert_eq!(
            q.open().unwrap().s,
            2,
            "the other open call is selected after a finish"
        );
        let c = q.begin(512, 256).unwrap();
        assert_eq!(c.slot, 1);
        assert!(
            q.begin(512, 256).is_err(),
            "two calls open: call 4 waits for call 2"
        );
        q.select(2).unwrap();
        q.ready(1).unwrap();
        q.wait(0).unwrap();
        q.wait(1).unwrap();
        assert_eq!(q.finish().unwrap(), 2);
        assert!(q.select(2).is_err());
        q.select(3).unwrap();
        assert_eq!(
            q.ready(0).unwrap(),
            (3, Some(1)),
            "call 3 waits call 1's ack"
        );
    }

    #[test]
    fn dma_wire_waits_may_precede_readies() {
        // the consumer's wait on the PEER's slab 0 is independent of our own readies
        let mut q = WireSeq::default();
        q.begin(400, 128).unwrap();
        assert_eq!(q.wait(0).unwrap(), 1);
        q.ready(0).unwrap();
        q.ready(1).unwrap();
        q.ready(2).unwrap();
        q.wait(1).unwrap();
        q.wait(2).unwrap();
        q.finish().unwrap();
    }

    #[test]
    fn padded_slots_never_overlap() {
        assert_eq!(window_layout(4352).unwrap(), (8192, 20480));
        assert!(check_payload(4352, 17, 256, 16).is_ok());
        assert!(check_payload(4096, 17, 256, 16).is_err());
        assert!(check_payload(4096, 1, 0, 16).is_err());
        assert!(check_payload(4096, u64::MAX, 256, 16).is_err());
        assert!(window_layout(u64::MAX).is_err());
        assert!(window_layout(1 << 63).is_err());
    }

    #[test]
    fn later_call_cannot_publish_or_ack_first() {
        let mut q = WireSeq {
            max_open: 2,
            ..Default::default()
        };
        q.begin(256, 128).unwrap();
        q.begin(256, 128).unwrap();
        assert!(q.ready(0).is_err());
        q.select(1).unwrap();
        for k in 0..2 {
            q.ready(k).unwrap();
            q.wait(k).unwrap();
        }
        q.select(2).unwrap();
        for k in 0..2 {
            q.ready(k).unwrap();
            q.wait(k).unwrap();
        }
        assert!(q.finish().is_err());
        q.select(1).unwrap();
        assert_eq!(q.finish().unwrap(), 1);
        assert_eq!(q.finish().unwrap(), 2);
        q.s = u32::MAX;
        assert!(q.begin(1, 1).is_err());
    }
}
