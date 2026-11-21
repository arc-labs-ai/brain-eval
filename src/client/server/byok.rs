//! **Development only.** A loopback-peered path into a self-booted
//! container, so the harness can register that namespace's LLM credential.
//!
//! Brain admits a plaintext provider key only over a connection it judges
//! confidential: TLS, mTLS, or a loopback peer. A published Docker port is
//! not a loopback peer — the server sees the bridge gateway's address — so
//! `LLM_CREDENTIAL_PUT` sent to `-p 18080:8080` is refused with `requires a
//! TLS, mTLS or loopback connection`, and every write in the namespace is
//! then refused with `llm_credential.missing`. That is why `--self-boot`
//! could not exercise the stages that need a provider key: with no
//! credential registered, `Extractor` and `Hype` never run.
//!
//! The rule is **satisfied here, not bypassed**. A TCP forwarder runs inside
//! the container and relays to `127.0.0.1:8080`, so the peer Brain sees is
//! genuinely the loopback interface of its own network namespace. The
//! forwarder's listener is published to the host's loopback alone
//! ([`shim_publish_arg`]), so nothing off this machine can reach it. The key
//! therefore crosses one host loopback and one container loopback and no
//! network. A peer that is not loopback still cannot register a credential.
//!
//! What it costs: the key is in cleartext on a loopback hop that the
//! confidentiality rule would otherwise have carried over TLS. Staging and
//! production terminate TLS and need none of this.
//!
//! The same shim, for the compose stack rather than for a throwaway
//! container, is `api.arc-labs.ai/scripts/enable-local-byok.sh`.
//!
//! Off unless [`DockerServerOpts::dev_credential_shim`] is set. No measured
//! gate sets it: every suite builds its options from
//! `..DockerServerOpts::default()`, where it is `false`.
//!
//! [`DockerServerOpts::dev_credential_shim`]: super::DockerServerOpts::dev_credential_shim

use std::net::SocketAddr;

use brain_db_sdk::wire::types::{
    LlmCredentialPutRequest, LlmCredentialVerifyRequest, VerifyOutcome,
};

use crate::client::harness::BrainEvalHarness;

use super::docker::run_docker;
use super::opts::CONTAINER_DATA_PORT;
use super::{ServerError, ServerHandle};

/// Port the forwarder listens on inside the container. Distinct from the
/// data, metrics and admin planes so it can be published on its own.
pub(super) const SHIM_CONTAINER_PORT: u16 = 9093;

/// Environment variable holding the provider key the shim registers.
const ENV_PROVIDER_KEY: &str = "BRAIN__LLM__API_KEY";

/// Handshake attempts allowed while the relay binds its socket, and the wait
/// between them. Twenty quarter-seconds: a relay that is not serving in five
/// seconds is not merely slow, and the boot has already waited out a docker
/// healthcheck by this point.
const SHIM_CONNECT_ATTEMPTS: u32 = 20;
const SHIM_CONNECT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);

/// A fork-per-connection TCP relay, run inside the container by
/// `docker exec` so Brain's peer is its own loopback interface.
///
/// Perl because the brain image is debian-slim and carries no socat, nc or
/// python — measured on `brain:latest`, which has `/usr/bin/perl` and
/// neither of the others. The program rides the `exec` argv rather than
/// being copied in, so teardown has no file to remove: the process dies
/// with the container.
const FORWARDER_PROGRAM: &str = r#"
use strict;
use warnings;
use IO::Socket::INET;
use IO::Select;
my ($lhost, $lport, $rhost, $rport) = @ARGV;
my $srv = IO::Socket::INET->new(
    LocalAddr => $lhost, LocalPort => $lport,
    Listen => 128, ReuseAddr => 1, Proto => 'tcp',
) or die "listen $lhost:$lport: $!\n";
$SIG{CHLD} = 'IGNORE';
while (my $c = $srv->accept) {
    my $pid = fork();
    next if $pid;
    my $u = IO::Socket::INET->new(PeerAddr => $rhost, PeerPort => $rport, Proto => 'tcp');
    unless ($u) { close $c; exit 1; }
    my $sel = IO::Select->new($c, $u);
    OUTER: while (my @ready = $sel->can_read) {
        for my $fh (@ready) {
            my $other = ($fh == $c) ? $u : $c;
            my $buf;
            my $n = sysread($fh, $buf, 65536);
            last OUTER if !defined $n || $n == 0;
            my $off = 0;
            while ($off < $n) {
                my $w = syswrite($other, $buf, $n - $off, $off);
                last OUTER unless defined $w;
                $off += $w;
            }
        }
    }
    close $c; close $u; exit 0;
}
"#;

/// `docker run -p` argument publishing the shim's listener.
///
/// Bound to `127.0.0.1` explicitly, unlike the data, metrics and admin
/// maps: those carry no provider key, this one does. A bare
/// `-p <host>:<container>` binds `0.0.0.0`, which would let any peer that
/// can route to this host register a credential — the thing the
/// confidentiality rule exists to refuse.
pub(super) fn shim_publish_arg(host_port: u16) -> String {
    format!("127.0.0.1:{host_port}:{SHIM_CONTAINER_PORT}")
}

/// `docker` argv that starts the forwarder inside `container`.
///
/// Detached (`-d`): the relay runs for the container's lifetime, and this
/// call must return.
pub(super) fn forwarder_argv(container: &str) -> Vec<String> {
    vec![
        "exec".to_owned(),
        "-d".to_owned(),
        container.to_owned(),
        "perl".to_owned(),
        "-e".to_owned(),
        FORWARDER_PROGRAM.to_owned(),
        "0.0.0.0".to_owned(),
        SHIM_CONTAINER_PORT.to_string(),
        "127.0.0.1".to_owned(),
        CONTAINER_DATA_PORT.to_string(),
    ]
}

/// What an operator is told when the shim engages, every time it does.
///
/// Printed rather than logged: a development-only relaxation of a
/// confidentiality rule should be in the run's output whatever the log
/// filter is set to.
pub(super) fn dev_shim_banner(host_port: u16) -> String {
    format!(
        "brain-eval :: DEVELOPMENT-ONLY credential shim engaged on 127.0.0.1:{host_port}\n  \
         A TCP relay inside the container carries LLM_CREDENTIAL_PUT to Brain's own loopback, \
         because a published Docker port is not a loopback peer and Brain refuses a plaintext \
         provider key over anything else.\n  \
         The key crosses this host's loopback in cleartext. Never a measured run, never staging, \
         never production — those terminate TLS and satisfy the rule outright.\n  \
         The relay dies with the container; a container kept alive keeps it open."
    )
}

impl ServerHandle {
    /// Start the forwarder and register this namespace's LLM credential
    /// through it, so the write pipeline's model-backed stages can run.
    ///
    /// A namespace with no credential has every write refused, so this runs
    /// once per boot, before the handle is returned. With no provider key in
    /// the environment there is nothing to register: that is reported and the
    /// boot continues, leaving the server's own `llm_credential.missing`
    /// refusal as the message a caller gets.
    pub(super) async fn start_dev_credential_shim(
        &self,
        container: &str,
        host_port: u16,
    ) -> Result<(), ServerError> {
        println!("{}", dev_shim_banner(host_port));

        let Some(api_key) = std::env::var(ENV_PROVIDER_KEY)
            .ok()
            .filter(|key| !key.trim().is_empty())
        else {
            println!(
                "  skipped: {ENV_PROVIDER_KEY} is unset, so there is no credential to register. \
                 Every write in namespace '{}' will be refused with llm_credential.missing.",
                self.namespace
            );
            return Ok(());
        };

        let argv = forwarder_argv(container);
        let borrowed: Vec<&str> = argv.iter().map(String::as_str).collect();
        run_docker(&borrowed).await?;

        let endpoint: SocketAddr = format!("127.0.0.1:{host_port}")
            .parse()
            .expect("invariant: literal 127.0.0.1:port is a valid SocketAddr");
        self.register_namespace_credential(endpoint, api_key).await
    }

    /// Register and verify the namespace credential over `endpoint`, which
    /// must be the shim's loopback-published listener.
    async fn register_namespace_credential(
        &self,
        endpoint: SocketAddr,
        api_key: String,
    ) -> Result<(), ServerError> {
        let model = crate::llm::configured_model();
        let provider = crate::llm::provider_for_model(&model)
            .wire_name()
            .to_owned();

        // A credential is namespace-wide, so the space this connection is
        // minted for does not matter — only the namespace the key binds to,
        // which is the handle's own.
        let harness = self.connect_through_shim(endpoint).await?;

        let registered = harness
            .client()
            .put_llm_credential(&LlmCredentialPutRequest {
                provider: provider.clone(),
                model: model.clone(),
                api_key,
                request_id: brain_db_sdk::new_id(),
                act_as: None,
            })
            .await
            .map_err(|error| {
                ServerError::DevCredentialShim(format!(
                    "registering a '{provider}' credential for model '{model}' in namespace '{}' \
                     failed: {error}. The key was not logged.",
                    self.namespace
                ))
            })?;

        let verified = harness
            .client()
            .verify_llm_credential(&LlmCredentialVerifyRequest {
                request_id: brain_db_sdk::new_id(),
                act_as: None,
            })
            .await
            .map_err(|error| {
                ServerError::DevCredentialShim(format!(
                    "verifying the registered credential failed: {error}"
                ))
            });
        let _ = harness.close().await;
        let verified = verified?;

        // `Unreachable` is the provider being unreachable, not the credential
        // being wrong, and the stages will report their own failures — so it
        // is said out loud and the boot continues.
        match verified.outcome {
            VerifyOutcome::Ok => {
                println!(
                    "  registered: provider '{}' model '{}' fingerprint {} in namespace '{}'",
                    registered.provider, registered.model, registered.fingerprint, self.namespace
                );
                Ok(())
            }
            VerifyOutcome::Unreachable => {
                println!(
                    "  registered but unverified: the provider was unreachable ({})",
                    verified.detail.as_deref().unwrap_or("no provider detail")
                );
                Ok(())
            }
            outcome => Err(ServerError::DevCredentialShim(format!(
                "the provider refused the registered credential ({outcome:?}): {}",
                verified.detail.as_deref().unwrap_or("no provider detail")
            ))),
        }
    }

    /// Open a Brain connection through the shim, retrying while the relay is
    /// still coming up.
    ///
    /// `docker exec -d` returns when the relay process is spawned, not when
    /// it has bound its socket, and Docker's host-side port proxy accepts a
    /// connection to an unbound container port and then closes it. So the
    /// first attempt reports `connection closed by peer` for a relay that is
    /// merely a few hundred milliseconds behind. Only the handshake is
    /// retried: a credential registration is never re-sent, because a
    /// provider key must not be put on the wire again after a failure whose
    /// cause is unknown.
    async fn connect_through_shim(
        &self,
        endpoint: SocketAddr,
    ) -> Result<BrainEvalHarness, ServerError> {
        let mut last = String::new();
        for _ in 0..SHIM_CONNECT_ATTEMPTS {
            match BrainEvalHarness::connect_minted(
                &self.key_minter(),
                endpoint,
                brain_db_sdk::new_id(),
            )
            .await
            {
                Ok(harness) => return Ok(harness),
                Err(error) => last = error.to_string(),
            }
            tokio::time::sleep(SHIM_CONNECT_INTERVAL).await;
        }
        Err(ServerError::DevCredentialShim(format!(
            "could not connect through the shim at {endpoint} after {} attempts over {:?}: {last}",
            SHIM_CONNECT_ATTEMPTS,
            SHIM_CONNECT_INTERVAL * SHIM_CONNECT_ATTEMPTS,
        )))
    }
}

#[cfg(test)]
mod dev_credential_shim_tests {
    use super::{
        dev_shim_banner, forwarder_argv, shim_publish_arg, CONTAINER_DATA_PORT, SHIM_CONTAINER_PORT,
    };

    /// The whole honesty of the design is in this one argument. A bare
    /// `-p 19093:9093` binds `0.0.0.0`, which publishes a credential
    /// registration path to every peer that can route to this host — the
    /// case Brain's TLS-or-loopback rule exists to refuse. Nothing else in
    /// the handle checks it, so it is checked here.
    #[test]
    fn the_shim_is_published_to_the_host_loopback_only() {
        let arg = shim_publish_arg(19093);
        assert_eq!(arg, format!("127.0.0.1:19093:{SHIM_CONTAINER_PORT}"));
        assert!(
            arg.starts_with("127.0.0.1:"),
            "the shim must bind the host loopback, not 0.0.0.0: {arg}"
        );
    }

    /// The relay has to reach Brain over the container's own loopback, and
    /// on the port the data plane actually listens on: a relay pointed at
    /// the container's external interface makes the peer non-loopback again
    /// and the registration is refused exactly as before.
    #[test]
    fn the_forwarder_relays_from_container_loopback_to_the_data_plane() {
        let argv = forwarder_argv("brain-eval-server");
        assert_eq!(argv[0], "exec");
        assert_eq!(argv[1], "-d", "the relay must outlive this call");
        assert_eq!(argv[2], "brain-eval-server");
        assert_eq!(argv[3], "perl");
        assert_eq!(argv[4], "-e");
        let tail = &argv[argv.len() - 4..];
        assert_eq!(
            tail,
            [
                "0.0.0.0".to_owned(),
                SHIM_CONTAINER_PORT.to_string(),
                "127.0.0.1".to_owned(),
                CONTAINER_DATA_PORT.to_string(),
            ],
            "the relay must dial 127.0.0.1:{CONTAINER_DATA_PORT} inside the container"
        );
    }

    /// No file is copied into the container, so nothing has to be removed on
    /// teardown — the relay is argv and dies with the container.
    #[test]
    fn the_forwarder_leaves_nothing_to_clean_up() {
        let argv = forwarder_argv("brain-eval-server");
        assert!(
            !argv.iter().any(|a| a.contains("/tmp/")),
            "the relay must not depend on a file inside the container: {argv:?}"
        );
    }

    /// An operator must not be able to mistake this for ordinary plumbing.
    #[test]
    fn the_banner_says_development_only_and_why() {
        let banner = dev_shim_banner(19093);
        assert!(banner.contains("DEVELOPMENT-ONLY"), "{banner}");
        assert!(banner.contains("127.0.0.1:19093"), "{banner}");
        assert!(banner.contains("cleartext"), "{banner}");
        assert!(banner.contains("never production"), "{banner}");
    }
}
