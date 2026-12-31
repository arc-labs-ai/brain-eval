use super::*;

#[test]
fn an_http_url_accepts_http_and_https_with_a_host() {
    for text in [
        "https://dashboard.example.com",
        "http://127.0.0.1:8080/v1",
        "http://localhost:9091/metrics",
        "http://[::1]:8088",
    ] {
        let url: HttpUrl = text.parse().expect(text);
        assert_eq!(url.as_url().as_str().trim_end_matches('/'), text);
    }
}

#[test]
fn an_http_url_refuses_credentials_query_fragment_port_zero_and_other_schemes() {
    for text in [
        "",
        "example.com",
        "ftp://example.com",
        "file:///etc/passwd",
        "https://",
        "https://user:pw@example.com",
        "https://user@example.com",
        "https://example.com/?token=1",
        "https://example.com/#frag",
        "https://example.com:0",
        "https://exa mple.com",
        "https://example.com\\path",
    ] {
        assert_eq!(text.parse::<HttpUrl>(), Err(HttpUrlError), "{text:?}");
    }
}

#[test]
fn credentials_may_go_only_to_https_or_a_loopback_host() {
    for text in [
        "https://dashboard.example.com",
        "https://10.0.0.5",
        "http://localhost:3002",
        "http://127.0.0.1:8080",
        "http://127.8.9.10",
        "http://[::1]:8080",
    ] {
        let url: HttpUrl = text.parse().expect(text);
        assert!(url.https_or_loopback(), "{text}");
    }
    for text in [
        "http://dashboard.example.com",
        "http://10.0.0.5",
        "http://localhost.example.com",
        "http://127.0.0.1.example.com",
        "http://0.0.0.0:8080",
    ] {
        let url: HttpUrl = text.parse().expect(text);
        assert!(!url.https_or_loopback(), "{text}");
    }
}
