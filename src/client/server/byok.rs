//! Loopback credential relay startup, endpoint validation and readiness bound.

use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

use tokio::time::timeout;

use super::ServerError;

pub const RELAY_PORT: u16 = 18081;
pub const RELAY_TIMEOUT: Duration = Duration::from_secs(10);
pub const LOOPBACK_CONFIDENTIAL_ENV: &str = "BRAIN__SERVER__LOOPBACK_CONFIDENTIAL=true";
pub const RELAY_SCRIPT: &str = r#"
use strict;
use warnings;
use IO::Socket::INET;
use POSIX qw(WNOHANG setsid);

my ($port, $host, $upstream_port) = @ARGV;
my $listener = IO::Socket::INET->new(
    LocalAddr => '0.0.0.0', LocalPort => $port,
    Listen => 16, ReuseAddr => 1, Proto => 'tcp',
) or die "credential relay listen: $!\n";
defined(my $daemon = fork()) or die "credential relay fork: $!\n";
exit 0 if $daemon;
setsid();
open STDIN, '<', '/dev/null';
open STDOUT, '>', '/dev/null';
open STDERR, '>', '/dev/null';
$SIG{PIPE} = 'IGNORE';

sub copy_stream {
    my ($source, $destination) = @_;
    my $buffer;
    while (my $length = sysread($source, $buffer, 16384)) {
        my $offset = 0;
        while ($offset < $length) {
            my $written = syswrite($destination, $buffer, $length - $offset, $offset);
            unless ($written) {
                shutdown($source, 0);
                shutdown($destination, 1);
                return;
            }
            $offset += $written;
        }
    }
    shutdown($destination, 1);
}

my @workers;
while (my $client = $listener->accept) {
    @workers = grep { waitpid($_, WNOHANG) == 0 } @workers;
    next if @workers >= 16;
    my $worker = fork();
    next unless defined $worker;
    if ($worker != 0) {
        push @workers, $worker;
        next;
    }
    close($listener);
    my $upstream = IO::Socket::INET->new(
        PeerAddr => $host, PeerPort => $upstream_port, Proto => 'tcp', Timeout => 1,
    ) or exit 1;
    my $upload = fork();
    exit 1 unless defined $upload;
    if ($upload == 0) {
        copy_stream($client, $upstream);
        exit 0;
    }
    copy_stream($upstream, $client);
    waitpid($upload, 0);
    exit 0;
}
"#;

pub fn parse_relay_endpoint(output: &str) -> Result<SocketAddr, ServerError> {
    output
        .lines()
        .find_map(|line| line.trim().strip_prefix("127.0.0.1:"))
        .and_then(|port| port.parse::<u16>().ok())
        .filter(|&port| port != 0)
        .map(|port| SocketAddr::from(([127, 0, 0, 1], port)))
        .ok_or_else(|| ServerError::RelayNotReady {
            port: 0,
            detail: format!("no valid loopback mapping in docker port output: {output:?}"),
        })
}

pub async fn await_relay(
    exec: impl Future<Output = Result<String, ServerError>>,
    port: u16,
    bound: Duration,
) -> Result<(), ServerError> {
    match timeout(bound, exec).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(ServerError::Docker { detail, .. })) => {
            Err(ServerError::RelayNotReady { port, detail })
        }
        Ok(Err(error)) => Err(error),
        Err(_) => Err(ServerError::RelayNotReady {
            port,
            detail: format!("no listener within {} ms", bound.as_millis()),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docker_port_output_requires_a_valid_ipv4_loopback_mapping() {
        let expected = SocketAddr::from(([127, 0, 0, 1], 29093));
        for output in ["127.0.0.1:29093\n", "[::1]:29092\n127.0.0.1:29093\n"] {
            assert_eq!(
                parse_relay_endpoint(output).expect("relay mapping"),
                expected
            );
        }
        for output in ["", "[::1]:29092\n", "127.0.0.1:garbage\n", "127.0.0.1:0\n"] {
            assert!(matches!(
                parse_relay_endpoint(output),
                Err(ServerError::RelayNotReady { port: 0, detail })
                    if detail.ends_with(&format!("{output:?}"))
            ));
        }
    }

    #[tokio::test]
    async fn relay_exec_times_out_without_readiness() {
        let result = await_relay(std::future::pending(), 29093, Duration::from_millis(100)).await;
        assert!(
            matches!(result, Err(ServerError::RelayNotReady { port: 29093, detail })
                if detail == "no listener within 100 ms")
        );
    }

    #[tokio::test]
    async fn relay_exec_preserves_docker_failure_detail() {
        let exec = std::future::ready(Err(ServerError::Docker {
            context: "exec".to_string(),
            detail: "credential relay listen: Address already in use".to_string(),
        }));
        let result = await_relay(exec, 29093, Duration::from_millis(100)).await;
        assert!(
            matches!(result, Err(ServerError::RelayNotReady { port: 29093, detail })
                if detail.contains("Address already in use"))
        );
    }

    #[tokio::test]
    async fn relay_exec_success_confirms_readiness() {
        let exec = std::future::ready(Ok(String::new()));
        assert!(await_relay(exec, 29093, Duration::from_millis(100))
            .await
            .is_ok());
    }
}
