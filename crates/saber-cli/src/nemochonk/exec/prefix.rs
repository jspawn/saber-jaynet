//! Per-engine, per-rank prompt checkpoints. Only rank zero owns the token
//! index. No checkpoint survives a model, drafter or execution plan change.
use super::*;
use std::sync::atomic::Ordering;

#[derive(Default)]
struct Key {
    capacity: usize,
    tokens: Vec<u32>,
    pending: bool,
}

fn tiers(ctx: usize, chunk: usize) -> Vec<Key> {
    let mut keys = Vec::new();
    let mut prev = 0;
    for limit in [256, 1024, 2048, 4096, 8192, 32768] {
        let capacity = limit.min(ctx.saturating_sub(2)) / chunk * chunk;
        if capacity > prev {
            keys.push(Key {
                capacity,
                ..Default::default()
            });
            prev = capacity;
        }
    }
    keys
}

#[derive(Default)]
pub(super) struct Cache {
    keys: Vec<Key>,
    slabs: Vec<DevicePtr>,
    positions: Vec<usize>,
}

fn parts<'a>(
    model: &'a RankModel,
    df: Option<&'a NemoChonkDflash2>,
    pos: usize,
) -> Vec<(&'a DevicePtr, u64)> {
    let mut parts = Vec::new();
    for layer in &model.layers {
        match &layer.mixer {
            MixerWeights::Gdp(g) => {
                for buf in [&g.q_conv_state, &g.k_conv_state, &g.v_conv_state, &g.state] {
                    parts.push((buf, buf.len()));
                }
            }
            MixerWeights::Dsa(d) => {
                for buf in [&d.k_cache, &d.v_cache, &d.k_idx_cache] {
                    parts.push((buf, buf.len() / model.max_ctx as u64 * pos as u64));
                }
            }
        }
    }
    if let Some(df) = df {
        for buf in df.prefix_buffers() {
            parts.push((buf, buf.len()));
        }
    }
    parts
}

impl Cache {
    pub(super) fn init(
        hip: &HipThread,
        model: &RankModel,
        df: Option<&NemoChonkDflash2>,
        ep: &EpAllReduce,
        enabled: bool,
    ) -> anyhow::Result<Self> {
        let mut cache = Self::default();
        if enabled {
            let alloc = || -> anyhow::Result<Self> {
                let keys = tiers(model.max_ctx, model.max_chunk);
                let sizes: Vec<u64> = keys
                    .iter()
                    .map(|k| parts(model, df, k.capacity).iter().map(|p| p.1).sum())
                    .collect();
                let total = sizes.iter().sum::<u64>();
                ensure!(
                    hip.mem_info()?.0 >= total + (512 << 20),
                    "insufficient VRAM for {total} bytes plus reserve"
                );
                let slabs = sizes
                    .into_iter()
                    .map(|n| hip.malloc(n))
                    .collect::<Result<Vec<_>, _>>()?;
                eprintln!(
                    "nemochonk rank {}: prefix cache {} slots, {} MiB",
                    model.rank,
                    keys.len(),
                    total >> 20
                );
                Ok(Self {
                    positions: vec![0; keys.len()],
                    keys,
                    slabs,
                })
            };
            match alloc() {
                Ok(c) => cache = c,
                Err(err) => {
                    eprintln!("nemochonk: disabling prefix cache on all ranks: {err:#}");
                    ep.cache_disabled.store(true, Ordering::Release);
                }
            }
        }
        ep.barrier.wait(ep.world_size, Duration::from_secs(300))?;
        if ep.cache_disabled.load(Ordering::Acquire) {
            return Ok(Self::default());
        }
        Ok(cache)
    }

    pub(super) fn lookup(&self, tokens: &[u32]) -> Option<(usize, usize)> {
        self.keys
            .iter()
            .enumerate()
            .rev()
            .find(|(_, k)| {
                !k.pending
                    && !k.tokens.is_empty()
                    && k.tokens.len() < tokens.len()
                    && tokens.starts_with(&k.tokens)
            })
            .map(|(i, k)| (i, k.tokens.len()))
    }

    // Keep the original chunk boundaries and recompute the final chunk for logits.
    fn target(&self, pos: usize, len: usize, chunk: usize) -> Option<usize> {
        if pos == 0 || pos >= len || pos % chunk != 0 {
            return None;
        }
        self.keys
            .iter()
            .position(|k| pos <= k.capacity && (pos == k.capacity || len - pos <= chunk))
    }

    fn stage(&mut self, i: usize, tokens: &[u32]) {
        let k = &mut self.keys[i];
        k.pending = true;
        k.tokens.clear();
        k.tokens.extend_from_slice(tokens);
    }

    pub(super) fn finish(&mut self, success: bool) {
        for k in &mut self.keys {
            if k.pending && !success {
                k.tokens.clear();
            }
            k.pending = false;
        }
    }

    pub(super) fn copy(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        model: &RankModel,
        ep: &EpAllReduce,
        mut df: Option<&mut NemoChonkDflash2>,
        slot: usize,
        pos: usize,
        restore: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            pos > 0 && pos <= self.keys[slot].capacity,
            "invalid checkpoint size"
        );
        if restore {
            ensure!(self.positions[slot] == pos, "rank checkpoint mismatch");
        } else if let Some(d) = df.as_ref() {
            ensure!(d.ctx_len == pos, "drafter checkpoint mismatch");
        }
        let slab = &self.slabs[slot];
        let mut offset = 0;
        let mut jobs = Vec::new();
        for (buf, bytes) in parts(model, df.as_deref(), pos) {
            let (dst, dst_offset, src, src_offset) = if restore {
                (buf, 0, slab, offset)
            } else {
                (slab, offset, buf, 0)
            };
            jobs.push(Job::MemcpyD2d {
                dst,
                dst_offset,
                src,
                src_offset,
                bytes,
                stream,
            });
            offset += bytes;
        }
        ensure!(offset <= slab.len(), "checkpoint exceeds allocation");
        hip.run_batch(&jobs)?;
        hip.sync_stream(stream)?;
        ep.barrier.wait(ep.world_size, Duration::from_secs(60))?;
        self.positions[slot] = pos;
        if let Some(d) = df.as_mut() {
            d.ctx_len = pos;
        }
        Ok(())
    }

    pub(super) fn transfer(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        model: &RankModel,
        ep: &EpAllReduce,
        df: Option<&mut NemoChonkDflash2>,
        workers: &[mpsc::Sender<WorkerCmd>],
        tokens: &[u32],
        pos: usize,
        hit: Option<usize>,
    ) -> anyhow::Result<()> {
        let restore = hit.is_some();
        let Some(slot) = hit.or_else(|| self.target(pos, tokens.len(), model.max_chunk)) else {
            return Ok(());
        };
        if !restore {
            self.stage(slot, &tokens[..pos]);
        }
        for tx in workers {
            tx.send(WorkerCmd::Prefix { slot, pos, restore })
                .map_err(|_| anyhow::anyhow!("rank lost during prefix transfer"))?;
        }
        self.copy(hip, stream, model, ep, df, slot, pos, restore)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_boundary_and_longest_compatible_prefix() {
        let mut c = Cache {
            keys: tiers(4096, 64),
            ..Default::default()
        };
        let mut tokens = vec![1; 1024];
        assert_eq!(c.target(1024, 1024, 64), None);
        assert_eq!(c.target(960, 1024, 64), Some(1));
        c.stage(0, &tokens[..256]);
        c.stage(1, &tokens[..960]);
        assert_eq!(c.lookup(&tokens), None);
        c.finish(true);
        assert_eq!(c.lookup(&tokens), Some((1, 960)));
        assert_eq!(c.lookup(&tokens[..960]), Some((0, 256)));
        tokens[900] = 2;
        assert_eq!(c.lookup(&tokens), Some((0, 256)));
        tokens[0] = 2;
        assert_eq!(c.lookup(&tokens), None);
        c.stage(0, &tokens[..128]);
        c.finish(false);
        assert_eq!(c.lookup(&tokens), None);
        assert_eq!(c.lookup(&vec![1; 1024]), Some((1, 960)));
        assert_eq!(c.lookup(&vec![1; 300]), None);
    }
    #[test]
    fn bounded_slots() {
        assert!(tiers(65, 64).is_empty());
        assert_eq!(
            tiers(513, 64)
                .iter()
                .map(|k| k.capacity)
                .collect::<Vec<_>>(),
            [256, 448]
        );
        assert_eq!(tiers(131072, 64).last().unwrap().capacity, 32768);
    }
}
