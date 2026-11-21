//! Caller settings a repeated run refuses rather than silently overriding.

use crate::bench::config::{RepeatScope, RunConfig};
use crate::bench::core::benchmark::EvalError;

/// Refuse caller settings the stability branch would silently discard.
///
/// Above `repetitions = 1`, `run` takes the stability branch, which rebuilds
/// the config for each sub-run. Under [`RepeatScope::Full`] that branch MUST
/// own both space knobs: it re-ingests per repetition, so a read-only
/// manifest contradicts the scope outright, and N ingests pointed at one
/// `persist_spaces` path would overwrite it N times. Overriding a caller
/// setting quietly is how a run asked to SKIP ingest ingests anyway.
///
/// Measured cost of not having this: a `persist_spaces` run wrote its
/// manifest somewhere else, the next run re-ingested a corpus meant to be
/// reused, and an ingest left at the default 3 repetitions stored every turn
/// twice — 838 memories for 419 distinct turns. Every number taken off that
/// corpus was unusable. A refusal would have cost one error message.
///
/// That incident was under [`RepeatScope::Read`], where the branch used to
/// null `read_only_spaces` and mint its own manifest path regardless of what
/// the caller asked for. The hazard was real and the refusal was strictly
/// better than the silent override — but the remedy was too wide: under
/// `Read` the branch does not NEED either field, because the whole scope is
/// "one corpus, N reads". It now honours them (see `run`), and the only
/// cheap measurement worth having — point at an already-persisted corpus and
/// read it N times, ingesting nothing — stops being unreachable. The three
/// read-only LoCoMo runs that scored 0.6281 / 0.6482 / 0.6734 had to be
/// produced by invoking the binary three times and diffing the JSON by hand;
/// no stability report covered them.
///
/// So the guard now keys on [`RunConfig::repeat_scope`]: `Read` allows both
/// knobs, `Full` still refuses both, with the message naming which field and
/// how to proceed.
pub(super) fn guard_repetitions(config: &RunConfig) -> Result<(), EvalError> {
    if config.repetitions <= 1 {
        return Ok(());
    }
    // Read scope repeats reads over ONE corpus, which is exactly what both
    // knobs describe. The branch honours them rather than replacing them.
    if config.repeat_scope == RepeatScope::Read {
        return Ok(());
    }
    if let Some(path) = &config.read_only_spaces {
        return Err(EvalError::Pipeline(format!(
            "read_only_spaces ({}) cannot be combined with repetitions = {} under \
             repeat_scope = full: the stability branch runs its own ingest pass per \
             repetition and would discard it. Set BRAIN_EVAL_REPEAT_SCOPE=read to repeat \
             reads over this corpus, or BRAIN_EVAL_REPETITIONS=1 to reuse an existing \
             corpus once.",
            path.display(),
            config.repetitions
        )));
    }
    if let Some(path) = &config.persist_spaces {
        return Err(EvalError::Pipeline(format!(
            "persist_spaces ({}) cannot be combined with repetitions = {} under \
             repeat_scope = full: the branch ingests once per repetition and all {} of them \
             would overwrite this one path. Set BRAIN_EVAL_REPEAT_SCOPE=read so a single \
             ingest writes it, or BRAIN_EVAL_REPETITIONS=1 to control where the manifest \
             lands.",
            path.display(),
            config.repetitions,
            config.repetitions
        )));
    }
    Ok(())
}

#[cfg(test)]
mod repetition_guard_tests {
    use super::*;
    use std::path::PathBuf;

    fn cfg(reps: usize) -> RunConfig {
        let mut c = RunConfig::default_for("127.0.0.1:9090".parse().unwrap());
        c.repetitions = reps;
        c
    }

    #[test]
    fn read_only_spaces_above_one_repetition_is_refused() {
        let mut c = cfg(3);
        c.repeat_scope = RepeatScope::Full;
        c.read_only_spaces = Some(PathBuf::from("/out/spaces.json"));
        let msg = format!("{}", guard_repetitions(&c).unwrap_err());
        assert!(msg.contains("read_only_spaces"), "{msg}");
        assert!(
            msg.contains("BRAIN_EVAL_REPETITIONS=1"),
            "must name the fix: {msg}"
        );
    }

    #[test]
    fn persist_spaces_above_one_repetition_is_refused() {
        let mut c = cfg(3);
        c.repeat_scope = RepeatScope::Full;
        c.persist_spaces = Some(PathBuf::from("/out/spaces.json"));
        let msg = format!("{}", guard_repetitions(&c).unwrap_err());
        assert!(msg.contains("persist_spaces"), "{msg}");
    }

    /// The measurement the guard used to make unreachable: point at an
    /// already-persisted corpus and read it N times, ingesting nothing.
    #[test]
    fn read_scope_allows_reusing_a_corpus_across_repetitions() {
        let mut c = cfg(3);
        c.repeat_scope = RepeatScope::Read;
        c.read_only_spaces = Some(PathBuf::from("/out/spaces.json"));
        assert!(guard_repetitions(&c).is_ok());
    }

    /// Under `Read` the single ingest pass can write the caller's path
    /// instead of one minted behind their back.
    #[test]
    fn read_scope_allows_persisting_to_the_callers_path() {
        let mut c = cfg(3);
        c.repeat_scope = RepeatScope::Read;
        c.persist_spaces = Some(PathBuf::from("/out/spaces.json"));
        assert!(guard_repetitions(&c).is_ok());
    }

    /// `Full` re-ingests per repetition, so a read-only manifest contradicts
    /// the scope outright — and the message has to say which knob to move.
    #[test]
    fn full_scope_still_refuses_a_read_only_manifest() {
        let mut c = cfg(3);
        c.repeat_scope = RepeatScope::Full;
        c.read_only_spaces = Some(PathBuf::from("/out/spaces.json"));
        let msg = format!("{}", guard_repetitions(&c).unwrap_err());
        assert!(msg.contains("read_only_spaces"), "{msg}");
        assert!(msg.contains("BRAIN_EVAL_REPEAT_SCOPE=read"), "{msg}");
    }

    /// `Full` ingests N times; all N would overwrite one manifest path.
    #[test]
    fn full_scope_still_refuses_a_persist_path() {
        let mut c = cfg(3);
        c.repeat_scope = RepeatScope::Full;
        c.persist_spaces = Some(PathBuf::from("/out/spaces.json"));
        let msg = format!("{}", guard_repetitions(&c).unwrap_err());
        assert!(msg.contains("persist_spaces"), "{msg}");
        assert!(msg.contains("BRAIN_EVAL_REPEAT_SCOPE=read"), "{msg}");
    }

    /// The supported combination must still pass.
    #[test]
    fn one_repetition_allows_both_knobs() {
        let mut c = cfg(1);
        c.read_only_spaces = Some(PathBuf::from("/out/a.json"));
        c.persist_spaces = Some(PathBuf::from("/out/b.json"));
        assert!(guard_repetitions(&c).is_ok());
    }

    /// Plain multi-repetition stability runs are untouched.
    #[test]
    fn repetitions_without_either_knob_are_allowed() {
        assert!(guard_repetitions(&cfg(3)).is_ok());
    }
}
