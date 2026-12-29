use std::io::{self, Write};
use std::path::Path;

use crate::run::RunFolder;

pub fn list(root: &Path, suite: Option<&str>, out: &mut impl Write) -> io::Result<()> {
    writeln!(out, "RUN ID\tSUITE\tPHASE\tACCURACY\tBRAIN\tEVAL\tSDK")?;
    RunFolder::visit(root, suite, |folder| {
        let identity = folder.identity();
        let snapshot = folder.snapshot()?;
        let (brain, eval, sdk) = identity.builds().commits();
        let accuracy = snapshot
            .accuracy()
            .map_or_else(|| "—".into(), |score| format!("{:.2}%", score * 100.0));
        writeln!(
            out,
            "{}\t{}\t{}\t{accuracy}\t{brain}\t{eval}\t{sdk}",
            identity.id(),
            identity.suite(),
            snapshot.phase()
        )
    })
}
