use std::io::{self, Write};

use crate::run::RunFolder;

pub fn show(folder: &RunFolder, out: &mut impl Write) -> io::Result<()> {
    let snapshot = folder.snapshot()?;
    writeln!(
        out,
        "{}  {}",
        folder.identity().id(),
        folder.identity().suite()
    )?;
    writeln!(out, "{}", snapshot.render())
}
