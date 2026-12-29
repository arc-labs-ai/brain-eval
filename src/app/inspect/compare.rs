use std::io::{self, Write};

use crate::run::RunFolder;

pub fn show(
    candidate: &RunFolder,
    baseline: &RunFolder,
    allow_drift: bool,
    out: &mut impl Write,
) -> io::Result<()> {
    if candidate.identity().suite() != baseline.identity().suite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "comparison requires the same suite",
        ));
    }
    let drift = candidate.identity().profile_hash() != baseline.identity().profile_hash();
    if drift && !allow_drift {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "profile SHA-256 differs; use --allow-profile-drift to compare anyway",
        ));
    }
    if !candidate.identity().same_dataset(baseline.identity()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "comparison requires the same dataset bytes",
        ));
    }
    let candidate_state = candidate.snapshot()?;
    let baseline_state = baseline.snapshot()?;
    if drift {
        writeln!(out, "Profile drift explicitly allowed")?;
    }
    for (folder, snapshot) in [(baseline, baseline_state), (candidate, candidate_state)] {
        let score = snapshot
            .accuracy()
            .map_or_else(|| "—".into(), |score| format!("{:.2}%", score * 100.0));
        writeln!(
            out,
            "{}  {}  {score}",
            folder.identity().id(),
            snapshot.phase()
        )?;
    }
    Ok(())
}
