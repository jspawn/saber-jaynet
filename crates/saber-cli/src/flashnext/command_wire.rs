//! A fresh pair of endpoints defines one session. No endpoint is reused on restart.
//! Each response certifies that the previous host apply returned successfully.
//! Acknowledgment does not imply completion of queued GPU work.
use super::serve::{self, Cmd};
use anyhow::{ensure, Context, Result};
use saber_exec::IpcExchange;
use saber_hip::shmline::ShmLine;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

// The thread spawning the follower stays alive through teardown.
#[cfg(target_os = "linux")]
pub(super) fn bind_to_leader(cmd: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    let parent = std::process::id();
    // SAFETY: only direct OS calls between fork and exec. Check for
    // parent death before registration as well as after it.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() as u32 != parent {
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}

#[derive(Default)]
pub(super) struct Commands {
    seq: u64,
    scratch: Vec<u8>,
    progress: Arc<AtomicU64>,
    latency: [u64; 32],
    bytes: u64,
    fallback: u64,
}

impl Commands {
    // Heartbeats advance this even while idle. A blocked HIP thread cannot
    // suppress the watchdog. Dropping the rank ends monitoring.
    pub fn monitor(&self, rank: u32) -> Result<()> {
        let progress = Arc::downgrade(&self.progress);
        std::thread::Builder::new()
            .name(format!("fn-progress-{rank}"))
            .spawn(move || {
                let mut last = 0;
                let mut since = Instant::now();
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let Some(p) = progress.upgrade() else { return };
                    let seq = p.load(Ordering::Relaxed);
                    if seq != last {
                        since = Instant::now();
                        last = seq;
                    } else if since.elapsed() >= Duration::from_secs(300) {
                        saber_serve::fatal::set(
                            rank,
                            format!("no command progress for 300s after {seq}"),
                        );
                        return;
                    }
                }
            })?;
        Ok(())
    }

    fn advance(&mut self) {
        self.seq += 1;
        self.progress.store(self.seq, Ordering::Relaxed);
    }

    pub fn send(
        &mut self,
        peer: &dyn IpcExchange,
        line: Option<&mut ShmLine>,
        cmd: &Cmd,
    ) -> Result<()> {
        let start = Instant::now();
        let next = self
            .seq
            .checked_add(1)
            .context("command sequence exhausted")?;
        let frame = &mut self.scratch;
        frame.clear();
        frame.reserve(128);
        frame.extend_from_slice(&next.to_le_bytes());
        serde_json::to_writer(&mut *frame, cmd)?;
        self.bytes += frame.len() as u64;
        let ack = match line {
            Some(l) if frame.len() <= l.cap() => {
                l.exchange_var(frame, false).map_err(anyhow::Error::msg)?
            }
            Some(l) => {
                self.fallback += 1;
                let a = l.exchange_var(&[], false).map_err(anyhow::Error::msg)?;
                let b = peer.xchg_bytes("fn.cmd", frame)?;
                ensure!(a == b, "command {next}: fallback acknowledgments disagree");
                b
            }
            None if peer.is_in_process() => peer.xchg_owned("fn.cmd", std::mem::take(frame))?,
            None => peer.xchg_bytes("fn.cmd", frame)?,
        };
        ensure!(
            ack == self.seq.to_le_bytes(),
            "command {next}: invalid prior apply acknowledgment"
        );
        self.advance();
        let bucket = start.elapsed().as_nanos().max(1).ilog2().min(31);
        self.latency[bucket as usize] += 1;
        if matches!(cmd, Cmd::Stop) {
            peer.rendezvous("fn.cmd.drained")?;
            println!(
                "fncmd calls={} bytes={} fallback={} encode_exchange_log2_ns={:?}",
                self.seq, self.bytes, self.fallback, self.latency
            );
        }
        Ok(())
    }

    pub fn receive(&self, peer: &dyn IpcExchange, line: Option<&mut ShmLine>) -> Result<Cmd> {
        let ack = self.seq.to_le_bytes();
        let frame = if let Some(l) = line {
            let b = l.exchange_var(&ack, true).map_err(anyhow::Error::msg)?;
            if b.is_empty() {
                peer.xchg_bytes("fn.cmd", &ack)?
            } else {
                b
            }
        } else {
            peer.xchg_owned("fn.cmd", ack.to_vec())?
        };
        let next = self
            .seq
            .checked_add(1)
            .context("command sequence exhausted")?;
        ensure!(
            frame.get(..8) == Some(next.to_le_bytes().as_slice()),
            "expected command {next}"
        );
        serve::dec(&frame[8..])
    }

    pub fn applied(&mut self) {
        self.advance();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use saber_exec::peer::ThreadPairExchange;

    #[test]
    fn command_threshold_and_drain() {
        let size = 8 + serve::enc(&Cmd::Noop).unwrap().len();
        for cap in [0, size - 1, size, size + 1] {
            let (a, b) = ThreadPairExchange::pair_with_timeout(Duration::from_secs(2));
            let path =
                std::env::temp_dir().join(format!("fncmd-test-{}-{cap}", std::process::id()));
            let mut left =
                (cap > 0).then(|| ShmLine::create(&path, cap, Duration::from_secs(2)).unwrap());
            let mut right =
                (cap > 0).then(|| ShmLine::open(&path, cap, Duration::from_secs(2)).unwrap());
            let t = std::thread::spawn(move || {
                let mut follower = Commands::default();
                for _ in 0..64 {
                    assert_eq!(follower.receive(&b, right.as_mut()).unwrap(), Cmd::Noop);
                    follower.applied();
                }
                assert_eq!(follower.receive(&b, right.as_mut()).unwrap(), Cmd::Stop);
                b.rendezvous("fn.cmd.drained").unwrap();
            });
            let mut leader = Commands::default();
            for _ in 0..64 {
                leader.send(&a, left.as_mut(), &Cmd::Noop).unwrap();
            }
            leader.send(&a, left.as_mut(), &Cmd::Stop).unwrap();
            assert_eq!(leader.fallback, if cap == size - 1 { 65 } else { 0 });
            t.join().unwrap();
            if let Some(l) = left {
                l.unlink().unwrap();
            }
        }
    }

    #[test]
    fn missing_apply_is_detected_on_next_exchange() {
        let (a, b) = ThreadPairExchange::pair();
        let t = std::thread::spawn(move || {
            let follower = Commands::default();
            follower.receive(&b, None).unwrap();
            assert!(follower.receive(&b, None).is_err());
        });
        let mut leader = Commands::default();
        leader.send(&a, None, &Cmd::Noop).unwrap();
        assert!(leader
            .send(&a, None, &Cmd::Noop)
            .unwrap_err()
            .to_string()
            .contains("acknowledgment"));
        t.join().unwrap();
    }

    #[test]
    fn peer_loss_after_receipt_fails_drain() {
        let (a, b) = ThreadPairExchange::pair();
        let t = std::thread::spawn(move || {
            Commands::default().receive(&b, None).unwrap();
        });
        assert!(Commands::default().send(&a, None, &Cmd::Stop).is_err());
        t.join().unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn follower_exits_when_spawning_thread_dies() {
        use std::os::unix::process::ExitStatusExt;
        let mut child = std::thread::spawn(|| {
            let mut cmd = std::process::Command::new("sleep");
            bind_to_leader(&mut cmd);
            cmd.arg("3").spawn().unwrap()
        })
        .join()
        .unwrap();
        assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
    }

    #[test]
    #[ignore = "manual host latency measurement"]
    fn command_latency() {
        const N: usize = 20000;
        let (a, b) = ThreadPairExchange::pair_unbounded();
        let t = std::thread::spawn(move || {
            let mut follower = Commands::default();
            for _ in 0..N {
                assert_eq!(follower.receive(&b, None).unwrap(), Cmd::Noop);
                follower.applied();
            }
        });
        let mut leader = Commands::default();
        let mut ns = Vec::with_capacity(N);
        for _ in 0..N {
            let start = Instant::now();
            leader.send(&a, None, &Cmd::Noop).unwrap();
            ns.push(start.elapsed().as_nanos());
        }
        t.join().unwrap();
        ns.sort_unstable();
        println!(
            "thread Noop N={N} p50={} p99={} p99.9={} ns",
            ns[N / 2],
            ns[N * 99 / 100],
            ns[N * 999 / 1000]
        );
    }
}
