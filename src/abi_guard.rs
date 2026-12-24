// SPDX-License-Identifier: Apache-2.0
// Deterministic PJRT C-ABI struct_size and version handshake guard (OpenXLA PJRT parity).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiGuardError {
    StructSizeTooSmall { expected: usize, actual: usize },
    MajorVersionMismatch { expected: i32, actual: i32 },
    UnsupportedMinorVersion { min_supported: i32, actual: i32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PjrtApiVersion {
    pub major: i32,
    pub minor: i32,
}

/// Validates PJRT C-ABI extension/args struct sizes and API versions fail-closed.
pub fn verify_pjrt_handshake(
    expected_struct_size: usize,
    actual_struct_size: usize,
    host_version: PjrtApiVersion,
    plugin_major: i32,
    plugin_min_minor: i32,
) -> Result<(), AbiGuardError> {
    if actual_struct_size < expected_struct_size {
        return Err(AbiGuardError::StructSizeTooSmall {
            expected: expected_struct_size,
            actual: actual_struct_size,
        });
    }
    if host_version.major != plugin_major {
        return Err(AbiGuardError::MajorVersionMismatch {
            expected: plugin_major,
            actual: host_version.major,
        });
    }
    if host_version.minor < plugin_min_minor {
        return Err(AbiGuardError::UnsupportedMinorVersion {
            min_supported: plugin_min_minor,
            actual: host_version.minor,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handshake_accepts_exact_and_forward_compatible_versions() {
        assert_eq!(
            verify_pjrt_handshake(32, 32, PjrtApiVersion { major: 0, minor: 56 }, 0, 50),
            Ok(())
        );
        // Forward-compatible larger struct_size and newer minor version
        assert_eq!(
            verify_pjrt_handshake(32, 64, PjrtApiVersion { major: 0, minor: 62 }, 0, 50),
            Ok(())
        );
    }

    #[test]
    fn handshake_rejects_small_struct_and_version_mismatches() {
        assert_eq!(
            verify_pjrt_handshake(32, 16, PjrtApiVersion { major: 0, minor: 56 }, 0, 50),
            Err(AbiGuardError::StructSizeTooSmall {
                expected: 32,
                actual: 16,
            })
        );
        assert_eq!(
            verify_pjrt_handshake(32, 32, PjrtApiVersion { major: 1, minor: 56 }, 0, 50),
            Err(AbiGuardError::MajorVersionMismatch {
                expected: 0,
                actual: 1,
            })
        );
        assert_eq!(
            verify_pjrt_handshake(32, 32, PjrtApiVersion { major: 0, minor: 49 }, 0, 50),
            Err(AbiGuardError::UnsupportedMinorVersion {
                min_supported: 50,
                actual: 49,
            })
        );
    }
}
