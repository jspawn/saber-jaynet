//! FN182: the b1 CONFIDENCE STOP (`--fn-conf-stop on`, an ARM, OFF by default; FN172 lever #2 P1).
//!
//! At bucket 1 (one running sequence) under the issue-ahead step (`--fn-device-step next`), the
//! drafter round after a verify no longer runs its whole chain as one issue: the verify step issues
//! passes 1..[`PRE_PASSES`] behind it (they run while the host walks the verify rows), each pass's
//! int2-tail candidate scores are read back (one async copy of the rank's K bf16 scores, its event),
//! and at the commit both ranks reduce them to the merged candidate TOP MASS `p` (each rank's top-1
//! score and log-sum-exp over its candidates, swapped over the pair: 8 bytes a pass; the math is
//! FN154's conf arm's, so FN175's capture calibrates it), map it through the position's isotonic
//! table ([`super::cstop_cal::CAL`], fit by `tools/capture/fn182/fit_cal.py` on FN175's coupled
//! served capture) and multiply the running product. The round stops at the first pass `j` whose
//! product is under `theta`: the drafts kept are `1..j-1` (at least one), the next verify's width
//! follows (`d + 1`), no further pass is issued. A pass is issued only after the previous pass's
//! read (the synchronous form FN172 / FN175 priced as `late`: rounds = d + 1); the LAST pass of
//! the cap is never waited on (it is verified whatever its confidence: the replay prices that
//! +0..0.5 pt better than waiting, and the commit then returns while it runs).
//!
//! Exact by construction: only drafter-side values decide, both ranks decide from the same
//! rank-ordered bytes, and the verify runs FN24's width-1 class, so the committed stream (ids,
//! logprobs, the seeded draws keyed by position) is depth-invariant (FN92's byte law). Only b1
//! uses it; every other bucket, a round not issued ahead, or a commit that resolves its round
//! another way runs the full chain (counted: `full`).

use super::cstop_cal::CAL;

/// `--fn-conf-stop` when absent: OFF (an arm; the user decides a flip).
pub const DEFAULT_FN_CONF_STOP: bool = false;
/// `--fn-conf-stop-theta` when absent: FN175's best for the top-mass feature (b1 `late` +6.0 %
/// served-calibrated at 0.30 and 0.38).
pub const DEFAULT_FN_CONF_STOP_THETA: f64 = 0.38;
/// The width table the arm boots with when `--fn-mtp-table` is absent: AUTO_TABLE with the b1 cap
/// at 4 drafts (width 5, FN175's capture table at b1); the other buckets keep AUTO_TABLE's.
pub const CONF_STOP_TABLE: &str = "1:5,2:3,4:3,8:3";
/// Passes the verify step issues behind itself before the first confidence read (the host is
/// walking the verify rows meanwhile).
pub const PRE_PASSES: u32 = 2;
/// The widest chain the arm drives (the verify cap's drafts).
pub const MAX_PASSES: u32 = 4;
/// Bytes a pass's read-back slot holds (K bf16 scores; K <= 256 checked at boot).
pub const SLOT_BYTES: usize = 512;

/// The flag pair, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfStop {
    pub on: bool,
    pub theta: f64,
}

impl ConfStop {
    /// `--fn-conf-stop off|on` + `--fn-conf-stop-theta`.
    ///
    /// # Errors
    /// An unknown value, or a theta outside (0, 1).
    pub fn from_flags(v: Option<&str>, theta: Option<f64>) -> anyhow::Result<ConfStop> {
        let on = match v {
            None => DEFAULT_FN_CONF_STOP,
            Some("off") => false,
            Some("on") => true,
            Some(x) => anyhow::bail!("--fn-conf-stop {x}: expected off | on"),
        };
        let theta = theta.unwrap_or(DEFAULT_FN_CONF_STOP_THETA);
        anyhow::ensure!(
            theta.is_finite() && theta > 0.0 && theta < 1.0,
            "--fn-conf-stop-theta {theta}: expected 0 < theta < 1"
        );
        anyhow::ensure!(
            on || v.is_some() || theta == DEFAULT_FN_CONF_STOP_THETA,
            "--fn-conf-stop-theta needs --fn-conf-stop on"
        );
        Ok(ConfStop { on, theta })
    }
}

/// The calibrated acceptance of draft `pos` (0-based) at top mass `p` (FN154's predictor law: the
/// first block whose upper bound is >= p, clipped to the last; a NaN reads as the first block).
#[must_use]
pub fn q(pos: usize, p: f32) -> f64 {
    let t = CAL[pos.min(CAL.len() - 1)];
    let i = t.partition_point(|&(x, _)| x < p).min(t.len() - 1);
    f64::from(t[i].1)
}

/// One rank's summary of a pass's candidate scores: (top-1 score, log-sum-exp) -- FN154's
/// `conf_pass` arithmetic (f64 sum, the log-sum-exp rounded to f32).
#[must_use]
pub fn local(sc: &[f32]) -> (f32, f32) {
    let m1 = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = sc.iter().map(|&v| f64::from(v - m1).exp()).sum();
    (m1, (f64::from(m1) + z.ln()) as f32)
}

/// The pair's merged top mass from both ranks' summaries -- symmetric in its arguments bit for bit
/// (max / abs / one f64 sum), so each rank computes the same `p` from (mine, theirs).
#[must_use]
pub fn merge(a: (f32, f32), b: (f32, f32)) -> f32 {
    let (la, lb) = (f64::from(a.1), f64::from(b.1));
    let lse = la.max(lb) + (-(la - lb).abs()).exp().ln_1p();
    (f64::from(a.0.max(b.0)) - lse).exp() as f32
}

/// The 8-byte frame a rank sends (top-1, lse) and its reader.
#[must_use]
pub fn frame(s: (f32, f32)) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&s.0.to_le_bytes());
    b[4..].copy_from_slice(&s.1.to_le_bytes());
    b
}

/// # Errors
/// A frame of another size.
pub fn unframe(b: &[u8]) -> anyhow::Result<(f32, f32)> {
    anyhow::ensure!(b.len() == 8, "FN182: a {}-byte confidence frame", b.len());
    Ok((
        f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
    ))
}

/// A round's outcome: the drafts kept and the passes issued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Round {
    pub depth: u32,
    pub issued: u32,
    pub stopped: bool,
}

/// One step the control law asks of its rank: read pass j's merged top mass (1-based; waits for
/// the pass's read-back), or issue pass j (the answer is ignored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Read(u32),
    Issue(u32),
}

/// The round's control law over a chain of `cap` passes with `pre` already issued. A pass is
/// issued only once the previous pass's product cleared `theta`; pass `cap`'s confidence is never
/// read. Causal by construction: `read(j)` is called only after pass j was issued.
///
/// # Errors
/// What `op` returns.
pub fn drive(
    cap: u32,
    pre: u32,
    theta: f64,
    mut op: impl FnMut(Op) -> anyhow::Result<f32>,
) -> anyhow::Result<Round> {
    let mut issued = pre.clamp(1, cap.max(1));
    let mut cum = 1.0f64;
    for j in 1..cap {
        let p = op(Op::Read(j))?;
        cum *= q(j as usize - 1, p);
        if cum < theta {
            return Ok(Round {
                depth: (j - 1).max(1),
                issued,
                stopped: true,
            });
        }
        if issued < j + 1 {
            op(Op::Issue(j + 1))?;
            issued = j + 1;
        }
    }
    Ok(Round {
        depth: cap,
        issued,
        stopped: false,
    })
}

/// The arm's counters (rank 0's end line `fncstop182 rank0:`).
#[derive(Debug, Default, Clone)]
pub struct Counts {
    /// Rounds the law drove, rounds that ran the whole chain another way (not b1, not issued
    /// ahead, a void / redo round, a commit not left pending).
    pub driven: u64,
    pub full: u64,
    /// Driven rounds by the depth kept (index = drafts, 1..=4), stopped vs reaching the cap.
    pub depth: [u64; 5],
    pub stopped: u64,
    /// Passes issued by driven rounds; passes a full chain would have run.
    pub passes: u64,
    pub passes_full: u64,
    /// Confidence reads: count, host ms waiting for the pass's event, ms in the pair's swap.
    pub reads: u64,
    pub wait_ms: f64,
    pub xchg_ms: f64,
    /// Next-step widths the leader clamped to the depth.
    pub clamped: u64,
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mean = |x: f64, n: u64| x / n.max(1) as f64;
        let kept: u64 = (1..5).map(|d| d as u64 * self.depth[d]).sum();
        write!(
            f,
            "{} rounds driven ({} stopped, depth 1/2/3/4 = {}/{}/{}/{}, mean {:.3} drafts), {} \
             rounds full (another path); passes {} of {} a full chain would run; {} reads: wait \
             {:.1} us, swap {:.1} us each; {} next widths clamped to the depth",
            self.driven,
            self.stopped,
            self.depth[1],
            self.depth[2],
            self.depth[3],
            self.depth[4],
            mean(kept as f64, self.driven),
            self.full,
            self.passes,
            self.passes_full,
            self.reads,
            1e3 * mean(self.wait_ms, self.reads),
            1e3 * mean(self.xchg_ms, self.reads),
            self.clamped
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fn182_flags_default_off_and_theta_needs_the_arm() {
        let d = ConfStop::from_flags(None, None).unwrap();
        assert!(!d.on && (d.theta - DEFAULT_FN_CONF_STOP_THETA).abs() < 1e-12);
        assert!(ConfStop::from_flags(Some("on"), Some(0.3)).unwrap().on);
        assert!(ConfStop::from_flags(Some("maybe"), None).is_err());
        assert!(ConfStop::from_flags(Some("on"), Some(1.0)).is_err());
        assert!(ConfStop::from_flags(Some("on"), Some(0.0)).is_err());
        assert!(ConfStop::from_flags(None, Some(0.3)).is_err());
        assert!(!ConfStop::from_flags(Some("off"), Some(0.3)).unwrap().on);
    }

    #[test]
    fn fn182_the_calibration_is_monotone_and_read_by_the_pav_law() {
        for (j, t) in CAL.iter().enumerate() {
            assert!(!t.is_empty());
            for w in t.windows(2) {
                assert!(w[0].0 < w[1].0 && w[0].1 <= w[1].1, "position {j}: {w:?}");
            }
            // a value at a block's upper bound reads that block; just above reads the next
            for (i, &(x, v)) in t.iter().enumerate() {
                assert_eq!(q(j, x), f64::from(v));
                if i + 1 < t.len() {
                    assert_eq!(q(j, f32::from_bits(x.to_bits() + 1)), f64::from(t[i + 1].1));
                }
            }
            assert_eq!(q(j, 2.0), f64::from(t[t.len() - 1].1));
            assert_eq!(q(j, -1.0), f64::from(t[0].1));
            assert_eq!(q(j, f32::NAN), f64::from(t[0].1));
        }
        assert_eq!(q(9, 0.5), q(3, 0.5));
    }

    #[test]
    fn fn182_both_ranks_merge_the_same_top_mass() {
        let a: Vec<f32> = (0..80).map(|i| 20.0 - 0.37 * i as f32).collect();
        let b: Vec<f32> = (0..80).map(|i| 19.5 - 0.11 * (i * i % 17) as f32).collect();
        let (sa, sb) = (local(&a), local(&b));
        let p0 = merge(sa, sb);
        let p1 = merge(unframe(&frame(sb)).unwrap(), unframe(&frame(sa)).unwrap());
        assert_eq!(p0.to_bits(), p1.to_bits());
        // the top mass of the union, by the direct sum
        let all: Vec<f64> = a.iter().chain(&b).map(|&v| f64::from(v)).collect();
        let m = all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = all.iter().map(|v| (v - m).exp()).sum();
        assert!((f64::from(p0) - 1.0 / z).abs() < 1e-5);
        assert!(unframe(&[0u8; 7]).is_err());
    }

    /// A trace of per-pass top masses for one round, pass 1 first.
    fn run(ps: &[f32], cap: u32, pre: u32, theta: f64) -> (Round, Vec<u32>, Vec<u32>) {
        let (mut reads, mut issues) = (Vec::new(), Vec::new());
        let mut issued = pre.min(cap);
        let r = drive(cap, pre, theta, |o| match o {
            Op::Read(j) => {
                assert!(j <= issued, "read pass {j} before it was issued ({issued})");
                reads.push(j);
                Ok(ps[j as usize - 1])
            }
            Op::Issue(j) => {
                assert_eq!(j, issued + 1, "passes issue in order");
                issued = j;
                issues.push(j);
                Ok(0.0)
            }
        })
        .unwrap();
        assert_eq!(r.issued, issued);
        (r, reads, issues)
    }

    #[test]
    fn fn182_the_round_law_stops_causally_and_never_reads_the_last_pass() {
        // every pass confident: the cap, passes 3 and 4 issued, pass 4 never read
        let (r, reads, issues) = run(&[1.0; 4], 4, 2, 0.38);
        assert_eq!(
            r,
            Round {
                depth: 4,
                issued: 4,
                stopped: false
            }
        );
        assert_eq!(reads, vec![1, 2, 3]);
        assert_eq!(issues, vec![3, 4]);
        // pass 1 hopeless: one draft kept (the floor), nothing issued past the pre passes
        let (r, reads, issues) = run(&[0.0, 1.0, 1.0, 1.0], 4, 2, 0.38);
        assert_eq!((r.depth, r.issued, r.stopped), (1, 2, true));
        assert_eq!((reads, issues), (vec![1], vec![]));
        // pass 3 under the bar: drafts 1..2, pass 4 never issued
        let (r, _, issues) = run(&[1.0, 1.0, 0.0, 1.0], 4, 2, 0.38);
        assert_eq!((r.depth, r.issued), (2, 3));
        assert_eq!(issues, vec![3]);
        // one pre pass: each later pass after the previous read
        let (r, reads, issues) = run(&[1.0, 1.0, 1.0, 1.0], 4, 1, 0.38);
        assert_eq!((r.depth, reads, issues), (4, vec![1, 2, 3], vec![2, 3, 4]));
        // the running product decides, not one pass: two middling passes stop at the second
        let mid = CAL[0]
            .iter()
            .find(|b| (0.55..0.7).contains(&b.1))
            .map(|b| b.0)
            .unwrap();
        let (q1, q2) = (q(0, mid), q(1, mid));
        let th = q1 * q2 * 1.01;
        assert!(th < q1 && th < 1.0);
        let (r, _, _) = run(&[mid, mid, 1.0, 1.0], 4, 2, th);
        assert_eq!((r.depth, r.stopped), (1, true));
        // NEGATIVE CONTROL: a law that reads a pass before issuing it is caught by the harness
        // (an issuer that drops its passes: the next read finds its pass never issued)
        let caught = std::panic::catch_unwind(|| {
            let issued = std::cell::Cell::new(1u32);
            let _ = drive(4, 1, 0.38, |o| match o {
                Op::Read(j) => {
                    assert!(j <= issued.get(), "read pass {j} before it was issued");
                    Ok(1.0)
                }
                Op::Issue(_) => Ok(0.0),
            });
        });
        assert!(caught.is_err());
    }

    /// FN92's host byte law, for the stop: under the width-1 class the committed stream is the
    /// target's draws, so ANY per-step depth sequence commits the same tokens -- only how many a
    /// step commits moves. Simulated over a fixed target stream and a drafter that is right with
    /// some pattern; the stop's depths vs the cap's commit the same prefix at every length.
    #[test]
    fn fn182_any_depth_sequence_commits_the_target_stream() {
        let target: Vec<u32> = (0..400u32).map(|i| (i * 7919) % 101).collect();
        let draft_ok = |pos: usize| pos % 5 != 3; // the drafter's j-th guess is right unless pos%5==3
        let commit = |depths: &mut dyn FnMut(usize) -> usize| -> Vec<u32> {
            let mut out = Vec::new();
            while out.len() < target.len() {
                let pos = out.len();
                let d = depths(pos);
                // drafts pos+1..pos+d; the walk accepts the matching prefix, then the target's row
                let mut a = 0;
                while a < d && pos + a + 1 < target.len() && draft_ok(pos + a + 1) {
                    a += 1;
                }
                for k in 0..=a {
                    if pos + k < target.len() {
                        out.push(target[pos + k]);
                    }
                }
            }
            out
        };
        let full = commit(&mut |_| 4);
        let mut step = 0usize;
        let stop = commit(&mut |pos| {
            step += 1;
            1 + (pos * 31 + step) % 4
        });
        assert_eq!(full, stop);
        assert_eq!(full, target);
    }
}
