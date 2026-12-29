//! Raw assembly refuses to overwrite or transplant a finalized measurement.

use super::completeness::TaskCompleteness;

/// The boundary that prevented a raw assembly operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssemblyRefusalReason {
    /// The target already contains finalized series evidence.
    FinalizedTarget,
    /// A donor contains evidence that belongs to another finalized value.
    FinalizedInput,
}

/// A refused operation retains its unchanged original value.
///
/// Only refusals allocate; successful raw assembly moves its value directly.
pub struct AssemblyRefusal<T> {
    original: Box<T>,
    reason: AssemblyRefusalReason,
    rejected_task: Option<Box<TaskCompleteness>>,
}

impl<T> AssemblyRefusal<T> {
    /// Why the operation refused before making any assignment.
    pub const fn reason(&self) -> AssemblyRefusalReason {
        self.reason
    }

    /// Inspect the original value, including its indexed failure evidence.
    pub fn original(&self) -> &T {
        &self.original
    }

    /// Inspect a rejected donor without losing its own indexed series cause.
    pub fn rejected_task(&self) -> Option<&TaskCompleteness> {
        self.rejected_task.as_deref()
    }

    /// Recover both the unchanged target and any rejected task donor.
    pub fn into_parts(self) -> (T, Option<TaskCompleteness>) {
        (*self.original, self.rejected_task.map(|task| *task))
    }

    /// Recover the unchanged original without cloning it.
    pub fn into_original(self) -> T {
        *self.original
    }
}

impl<T> std::fmt::Debug for AssemblyRefusal<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssemblyRefusal")
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

impl<T> std::fmt::Display for AssemblyRefusal<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.reason {
            AssemblyRefusalReason::FinalizedTarget => {
                "raw assembly cannot update a finalized measurement"
            }
            AssemblyRefusalReason::FinalizedInput => {
                "raw assembly cannot transplant finalized evidence"
            }
        })
    }
}

impl<T> std::error::Error for AssemblyRefusal<T> {}

/// Check both boundaries before handing ownership to an assembly operation.
pub fn raw<T>(
    original: T,
    finalized: fn(&T) -> bool,
    finalized_input: bool,
) -> Result<T, AssemblyRefusal<T>> {
    let reason = if finalized(&original) {
        Some(AssemblyRefusalReason::FinalizedTarget)
    } else if finalized_input {
        Some(AssemblyRefusalReason::FinalizedInput)
    } else {
        None
    };
    match reason {
        Some(reason) => Err(AssemblyRefusal {
            original: Box::new(original),
            reason,
            rejected_task: None,
        }),
        None => Ok(original),
    }
}

/// Keep an owned task donor intact when either raw boundary refuses it.
pub fn raw_with_task<T>(
    original: T,
    finalized: fn(&T) -> bool,
    task: TaskCompleteness,
) -> Result<(T, TaskCompleteness), AssemblyRefusal<T>> {
    let reason = if finalized(&original) {
        Some(AssemblyRefusalReason::FinalizedTarget)
    } else if task.repetition_evidence().is_some() {
        Some(AssemblyRefusalReason::FinalizedInput)
    } else {
        None
    };
    match reason {
        Some(reason) => Err(AssemblyRefusal {
            original: Box::new(original),
            reason,
            rejected_task: Some(Box::new(task)),
        }),
        None => Ok((original, task)),
    }
}
