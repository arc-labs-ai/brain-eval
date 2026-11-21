//! Run-to-run spread — the noise band a repeated metric is expected to
//! wander within, and the mean and standard deviation it is built from.

use serde::{Deserialize, Serialize};

/// A run-to-run noise band: the interval a metric is expected to wander within
/// across repeated identical (trunk) runs, absent any real change.
///
/// Built from `k` trunk samples (recommended `k>=5`) as `mean ± z·stddev`,
/// where `z` is the band width in standard deviations (2.0 ≈ 95% for a roughly
/// normal run-to-run distribution). A later run is a regression only when it
/// falls *below* `mean - z·stddev` (see [`regressed`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseBand {
    /// Mean of the trunk samples.
    pub mean: f64,
    /// Sample standard deviation of the trunk samples.
    pub stddev: f64,
    /// Band width in standard deviations.
    pub z: f64,
    /// Number of trunk samples the band was built from.
    pub samples: usize,
}

impl NoiseBand {
    /// Lower edge of the band — the floor a run must stay at or above.
    #[must_use]
    pub fn floor(&self) -> f64 {
        self.mean - self.z * self.stddev
    }

    /// Upper edge of the band.
    #[must_use]
    pub fn ceiling(&self) -> f64 {
        self.mean + self.z * self.stddev
    }
}

/// Build a noise band from repeated trunk samples. `z` is the band half-width
/// in standard deviations (2.0 is the usual choice). Returns `None` for fewer
/// than two samples — a band needs spread, and stddev is undefined for `n<2`.
#[must_use]
pub fn noise_band(trunk_samples: &[f64], z: f64) -> Option<NoiseBand> {
    let n = trunk_samples.len();
    if n < 2 {
        return None;
    }
    let mean = mean(trunk_samples);
    let stddev = sample_stddev(trunk_samples, mean);
    Some(NoiseBand {
        mean,
        stddev,
        z,
        samples: n,
    })
}

/// Is `observed` a regression against the band? True only when it drops below
/// the band's floor — inside the band (or above it) is noise/improvement, not a
/// regression. A zero-width band (all trunk runs identical) degrades to a bare
/// `observed < mean` check, which is the correct strict behaviour there.
#[must_use]
pub fn regressed(band: &NoiseBand, observed: f64) -> bool {
    observed < band.floor()
}

/// Arithmetic mean. Callers guarantee non-empty; an empty slice yields `0.0`
/// rather than a NaN so a downstream comparison degrades safely.
#[must_use]
pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let n = xs.len() as f64;
    xs.iter().sum::<f64>() / n
}

/// Bessel-corrected (n-1) sample standard deviation.
#[must_use]
pub fn sample_stddev(xs: &[f64], mean: f64) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let ss: f64 = xs.iter().map(|x| (x - mean).powi(2)).sum();
    #[allow(clippy::cast_precision_loss)]
    let denom = (xs.len() - 1) as f64;
    (ss / denom).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_band_floor_and_regression() {
        let trunk = [0.90, 0.91, 0.89, 0.92, 0.88];
        let band = noise_band(&trunk, 2.0).expect(">=2 samples");
        assert!((band.mean - 0.90).abs() < 1e-9);
        // A run inside the band is not a regression; one below the floor is.
        assert!(!regressed(&band, band.floor() + 1e-6));
        assert!(regressed(&band, band.floor() - 1e-6));
        assert!(
            !regressed(&band, 0.95),
            "an improvement is never a regression"
        );
    }

    #[test]
    fn noise_band_needs_two_samples() {
        assert!(noise_band(&[0.9], 2.0).is_none());
        assert!(noise_band(&[], 2.0).is_none());
    }

    #[test]
    fn zero_width_band_is_strict() {
        let band = noise_band(&[0.8, 0.8, 0.8], 2.0).expect(">=2");
        assert!((band.stddev).abs() < 1e-12);
        assert!(regressed(&band, 0.8 - 1e-9));
        assert!(!regressed(&band, 0.8));
    }

    #[test]
    fn stddev_matches_hand_computation() {
        let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let m = mean(&xs);
        assert!((m - 5.0).abs() < 1e-9);
        // Bessel-corrected stddev of this classic sample is sqrt(32/7).
        assert!((sample_stddev(&xs, m) - (32.0_f64 / 7.0).sqrt()).abs() < 1e-9);
    }
}
