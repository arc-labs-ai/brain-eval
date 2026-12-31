//! Captured memory-graph rows: entities, statements and relations.

use std::io::{self, Write};

use super::markup::text;
use crate::report::run_report::MemoryGraph;

pub fn write_graph<W: Write>(out: &mut W, title: &str, graph: &MemoryGraph) -> io::Result<()> {
    out.write_all(b"<details><summary>")?;
    text(out, title)?;
    write!(
        out,
        " · {} entities, {} statements, {} relations</summary>",
        graph.entities.len(),
        graph.statements.len(),
        graph.relations.len()
    )?;
    if graph.is_empty() {
        out.write_all(
            b"<p>Graph captured; it contains zero entities, statements, and relations.</p>",
        )?;
    }
    write_graph_rows(out, graph)?;
    out.write_all(b"</details>")
}

pub fn write_graph_rows<W: Write>(out: &mut W, graph: &MemoryGraph) -> io::Result<()> {
    for entity in &graph.entities {
        out.write_all(b"<p>Entity: ")?;
        text(out, &entity.name)?;
        out.write_all(b" - type ")?;
        text(out, &entity.type_qname)?;
        out.write_all(b"</p>")?;
    }
    for statement in &graph.statements {
        out.write_all(b"<p>Statement: ")?;
        text(out, &statement.subject)?;
        out.write_all(b" --")?;
        text(out, &statement.predicate)?;
        out.write_all(b" -> ")?;
        text(out, &statement.object)?;
        match statement.confidence {
            Some(confidence) => write!(out, " (confidence {confidence:.4})</p>")?,
            None => out.write_all(b"</p>")?,
        }
    }
    for relation in &graph.relations {
        out.write_all(b"<p>Relation: ")?;
        text(out, &relation.subject)?;
        out.write_all(b" --")?;
        text(out, &relation.predicate)?;
        out.write_all(b" -> ")?;
        text(out, &relation.object)?;
        out.write_all(b"</p>")?;
    }
    Ok(())
}
