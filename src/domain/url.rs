//! HTTP endpoints the run calls besides Brain's data plane and the model
//! providers: the dashboard gateway, the metrics scrape and Brain's bounds.

use std::fmt;
use std::net::IpAddr;
use std::str::FromStr;

use reqwest::Url;

/// Why an HTTP URL was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("requires an HTTP(S) URL without userinfo, query, or fragment")]
pub struct HttpUrlError;

/// An HTTP(S) URL with a host and without credentials, query, fragment or
/// port zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpUrl(Url);

impl HttpUrl {
    /// The URL.
    #[must_use]
    pub const fn as_url(&self) -> &Url {
        &self.0
    }

    /// Whether the URL is HTTPS, or HTTP to `localhost` or a loopback
    /// address; credentials may be sent only to such a URL.
    #[must_use]
    pub fn https_or_loopback(&self) -> bool {
        https_or_loopback(&self.0)
    }
}

impl FromStr for HttpUrl {
    type Err = HttpUrlError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (_, rest) = text.split_once("://").ok_or(HttpUrlError)?;
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        if authority.is_empty()
            || authority.contains('@')
            || text.contains('\\')
            || text.chars().any(char::is_whitespace)
        {
            return Err(HttpUrlError);
        }
        let url = Url::parse(text).map_err(|_| HttpUrlError)?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.has_host()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.port() == Some(0)
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(HttpUrlError);
        }
        Ok(Self(url))
    }
}

impl fmt::Display for HttpUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.as_str())
    }
}

/// Whether `url` is HTTPS, or HTTP to `localhost` or a loopback address:
/// the only URLs a credential may be sent to.
pub fn https_or_loopback(url: &Url) -> bool {
    url.scheme() == "https"
        || url.host_str().is_some_and(|host| {
            host == "localhost"
                || host
                    .trim_matches(['[', ']'])
                    .parse::<IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        })
}

#[cfg(test)]
mod tests;
