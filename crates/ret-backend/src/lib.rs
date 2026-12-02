//! Device selection for X_eTaL-RET's native tools.
//!
//! The tensor backend is Candle (docs/gpu-backends.md says why). Tier B
//! runs on the CPU (always, and in f64 for parity with Tier A) and on a
//! GPU when the crate is built with a GPU feature (`metal` here) and one
//! is present.

use candle_core::Device;

/// The devices a program may ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// The CPU, always available.
    Cpu,
    /// The Apple GPU through Metal; an error where it is absent.
    Metal,
    /// The GPU when one is available, else the CPU.
    Best,
}

/// The device for `want`, or an error naming what is missing.
pub fn device(want: Want) -> anyhow::Result<Device> {
    match want {
        Want::Cpu => Ok(Device::Cpu),
        Want::Metal => metal(),
        Want::Best => Ok(metal().unwrap_or(Device::Cpu)),
    }
}

#[cfg(feature = "metal")]
fn metal() -> anyhow::Result<Device> {
    Device::new_metal(0).map_err(|e| anyhow::anyhow!("no Metal device: {e}"))
}

#[cfg(not(feature = "metal"))]
fn metal() -> anyhow::Result<Device> {
    anyhow::bail!("this build has no Metal support (build with --features metal)")
}

/// A short description of a device, for logs and reports.
pub fn describe(d: &Device) -> String {
    match d {
        Device::Cpu => "cpu".to_string(),
        Device::Metal(_) => "metal".to_string(),
        Device::Cuda(_) => "cuda".to_string(),
    }
}

/// Bytes the device's allocator holds (Metal's `currentAllocatedSize`,
/// Candle's buffer pool included), and the working set Metal recommends;
/// `None` on the CPU.
pub fn memory(d: &Device) -> Option<(usize, usize)> {
    metal_memory(d)
}

#[cfg(feature = "metal")]
fn metal_memory(d: &Device) -> Option<(usize, usize)> {
    let m = d.as_metal_device().ok()?.device();
    Some((
        m.current_allocated_size(),
        m.recommended_max_working_set_size(),
    ))
}

#[cfg(not(feature = "metal"))]
fn metal_memory(_: &Device) -> Option<(usize, usize)> {
    None
}
