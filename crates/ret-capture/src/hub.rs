//! Finding a model's files in the local Hugging Face cache (filled by
//! the reference environment, `just reference-fixtures`, or by
//! `huggingface-cli download`). Nothing here downloads.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The cache's root: `$HF_HUB_CACHE`, `$HF_HOME/hub`, or
/// `~/.cache/huggingface/hub`.
pub fn cache_root() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("HF_HOME") {
        return Path::new(&p).join("hub");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    Path::new(&home).join(".cache/huggingface/hub")
}

/// A cached model's snapshot directory and revision, e.g. for
/// `EleutherAI/pythia-160m`.
pub fn snapshot(model: &str) -> Result<(PathBuf, String)> {
    let dir = cache_root().join(format!("models--{}", model.replace('/', "--")));
    let rev = std::fs::read_to_string(dir.join("refs/main")).with_context(|| {
        format!(
            "{model} is not in the Hugging Face cache at {} (run `just reference-fixtures` once)",
            dir.display()
        )
    })?;
    let rev = rev.trim().to_string();
    Ok((dir.join("snapshots").join(&rev), rev))
}

/// A cached model's snapshot directory at a given revision (a commit
/// downloaded by revision need not be `refs/main`).
pub fn snapshot_at(model: &str, revision: &str) -> Result<PathBuf> {
    let dir = cache_root()
        .join(format!("models--{}", model.replace('/', "--")))
        .join("snapshots")
        .join(revision);
    if !dir.join("config.json").exists() {
        anyhow::bail!(
            "{model} at {revision} is not in the Hugging Face cache at {}",
            dir.display()
        );
    }
    Ok(dir)
}
