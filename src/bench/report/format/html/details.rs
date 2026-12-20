//! Exhaustive, offline evidence embedded in the shareable HTML report.

use std::io::{self, Write};

use crate::bench::report::run_report::RunReport;

mod conversation;
mod graph;
mod markup;
mod methodology;
mod reads;
mod summary;
mod timing;
mod writes;

use methodology::write_methodology;
use reads::write_reads;
use summary::{write_raw_json, write_summary_evidence};
use writes::write_writes;

/// Stream the lossless run artifact as navigable, escaped JSON sections.
pub fn write<W: Write>(report: &RunReport, destination: &mut W) -> io::Result<()> {
    destination.write_all(
        b"<section class=\"panel audit-evidence\" id=\"run-evidence\">\
           <h2>Detailed run evidence</h2>\
           <p class=\"note\">This offline report embeds the complete structured run record, \
           including its schema version. \
           Expand a section and use your browser's search to inspect every question, retrieved \
           memory, write lifecycle, trace, and provenance value. The standalone \
           <code>.run.json</code> artifact contains the same records.</p>\
           <nav aria-label=\"Run evidence sections\"><ul>\
           <li><a href=\"#audit-run\">Method and provenance</a></li>\
           <li><a href=\"#audit-write\">Writes and lifecycles</a></li>\
           <li><a href=\"#audit-read\">Questions and retrieval</a></li>\
           <li><a href=\"#audit-metrics\">Metrics</a></li>\
           <li><a href=\"#audit-competitors\">Competitors</a></li>\
           <li><a href=\"#audit-raw-json\">Complete raw JSON</a></li>\
           </ul></nav>",
    )?;
    write_methodology(report, destination)?;
    write_writes(report, destination)?;
    write_reads(report, destination)?;
    write_summary_evidence(report, destination)?;
    write_raw_json(report, destination)?;
    destination.write_all(b"</section>")
}

#[cfg(test)]
mod tests;
