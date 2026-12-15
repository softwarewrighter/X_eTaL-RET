//! Where Qwen2.5-14B's sampling time goes on Metal in bf16: a prompt of
//! the coding prompts' length prefilled in chunks, then decode steps for
//! batches of 1 and 10 rows, each timed with the device synchronized.
//!   cargo run --release -p ret-capture --features metal --example decode_timing [PROMPT_TOKENS]
use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Device};
use ret_capture::hub;
use ret_capture::qwen2::{PREFILL_CHUNK, Qwen2};

fn main() -> Result<()> {
    let len: usize = std::env::args().nth(1).map_or(Ok(4677), |s| s.parse())?;
    let dev = Device::new_metal(0)?;
    let dir = hub::snapshot_at(
        "Qwen/Qwen2.5-14B-Instruct",
        "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    )?;
    let m = Qwen2::load_full(&dir, &dev, DType::BF16)?;
    let prompt: Vec<u32> = (0..len as u32).map(|i| 1000 + i % 5000).collect();
    let mut one = m.cache();
    let t = Instant::now();
    m.prefill(&prompt, &mut one, PREFILL_CHUNK)?;
    println!("prefill {len} tokens: {:.1} s", t.elapsed().as_secs_f64());
    for n in [1usize, 10] {
        let mut cache = one.repeat(n)?;
        for s in 0..4 {
            let t = Instant::now();
            let y = m.forward(&vec![vec![1234u32]; n], &mut cache)?;
            let _ = y.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
            println!("batch {n}, step {s}: {:.3} s", t.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
