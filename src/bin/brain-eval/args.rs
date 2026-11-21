//! Command-line flag parsing, and resolution of the endpoint from flag,
//! environment, or default. The datasets directory is resolved by
//! [`brain_eval::bench::datasets_dir`], which every entry point shares.

use std::net::SocketAddr;

use crate::DEFAULT_ENDPOINT;

/// Pull `--endpoint HOST:PORT` (or `--endpoint=HOST:PORT`) out of the
/// trailing args. Returns `None` when absent; exits the process is left
/// to the caller — a malformed value is reported and treated as absent
/// so the env/default still applies.
pub(crate) fn parse_endpoint_flag(rest: &[String]) -> Option<SocketAddr> {
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        let raw = if let Some(v) = arg.strip_prefix("--endpoint=") {
            Some(v.to_owned())
        } else if arg == "--endpoint" {
            it.next().cloned()
        } else {
            None
        };
        if let Some(v) = raw {
            match v.parse::<SocketAddr>() {
                Ok(a) => return Some(a),
                Err(e) => {
                    eprintln!("warning: ignoring bad --endpoint '{v}': {e}");
                    return None;
                }
            }
        }
    }
    None
}

/// Pull `--only-conversation ID` (or `--only-conversation=ID`) out of the
/// trailing args. Returns `None` when absent.
pub(crate) fn parse_only_conversation_flag(rest: &[String]) -> Option<String> {
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        if let Some(v) = arg.strip_prefix("--only-conversation=") {
            return Some(v.to_owned());
        } else if arg == "--only-conversation" {
            return it.next().cloned();
        }
    }
    None
}

/// True when a bare boolean flag (e.g. `--verify-memory-list`) is present in
/// the trailing args.
pub(crate) fn parse_bool_flag(rest: &[String], flag: &str) -> bool {
    rest.iter().any(|a| a == flag)
}

/// Resolve the endpoint: explicit `--endpoint` flag, else
/// `BRAIN_EVAL_ENDPOINT`, else the default.
pub(crate) fn resolve_endpoint(override_: Option<SocketAddr>) -> SocketAddr {
    override_
        .or_else(|| {
            std::env::var("BRAIN_EVAL_ENDPOINT")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or_else(|| {
            DEFAULT_ENDPOINT
                .parse()
                .expect("invariant: default endpoint literal parses")
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_and_scale_aliases_both_parse() {
        assert!(parse_bool_flag(&["--full".to_string()], "--full"));
        assert!(parse_bool_flag(&["--scale".to_string()], "--scale"));
    }
}
