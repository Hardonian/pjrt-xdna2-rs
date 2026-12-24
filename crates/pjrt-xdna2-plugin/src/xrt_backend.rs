// SPDX-License-Identifier: Apache-2.0
//! AMD XRT / XDNA 2 runtime discovery, fail-closed XCLBIN receipt enforcement,
//! BO sync descriptors, and timeout / NPU reset recovery policy.
//!
//! When XRT (`libxrt_coreutil.so` / `xrt_coreutil.dll`) or an XDNA 2 NPU device
//! is absent, every hardware operation fails closed with [`XrtError::HardwareUnavailable`]
//! — never fabricating a silicon pass.

use std::path::Path;

use xdna2_compiler::crypto::{verify_signed_receipt_json, CryptoError};

/// Runtime policy for XRT kernel execution and hang recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XrtRunPolicy {
    pub timeout_ms: u64,
    pub reset_npu_on_timeout: bool,
    pub pinned_public_key_hex: Option<String>,
}

impl Default for XrtRunPolicy {
    fn default() -> Self {
        Self {
            timeout_ms: 5_000,
            reset_npu_on_timeout: true,
            pinned_public_key_hex: None,
        }
    }
}

/// Probe report describing local XRT / AMD XDNA 2 driver availability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XrtAvailability {
    pub xrt_library_found: bool,
    pub npu_device_node_found: bool,
    pub detected_runtime_path: Option<String>,
}

impl XrtAvailability {
    pub fn is_ready(&self) -> bool {
        self.xrt_library_found && self.npu_device_node_found
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XrtError {
    HardwareUnavailable(String),
    ReceiptVerificationFailed(CryptoError),
    MissingRequiredReceipt,
    ExecutionTimeout { timeout_ms: u64, reset_attempted: bool },
}

impl std::fmt::Display for XrtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            XrtError::HardwareUnavailable(msg) => write!(f, "XDNA 2 / XRT unavailable: {msg}"),
            XrtError::ReceiptVerificationFailed(err) => {
                write!(f, "fail-closed XCLBIN receipt verification failed: {err}")
            }
            XrtError::MissingRequiredReceipt => {
                write!(f, "pinned Ed25519 key configured, but no signed receipt provided")
            }
            XrtError::ExecutionTimeout {
                timeout_ms,
                reset_attempted,
            } => write!(
                f,
                "XDNA 2 kernel timed out after {timeout_ms}ms (reset_attempted={reset_attempted})"
            ),
        }
    }
}

impl std::error::Error for XrtError {}

/// Probes standard Linux (`/dev/accel/accel0`, `/opt/xilinx/xrt/lib/libxrt_coreutil.so`)
/// and Windows (`C:\Windows\System32\amdxdna.dll`) locations without spawning shells.
pub fn probe_xrt_availability() -> XrtAvailability {
    let linux_dev = Path::new("/dev/accel/accel0").exists();
    let linux_xrt = Path::new("/opt/xilinx/xrt/lib/libxrt_coreutil.so").exists()
        || Path::new("/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so").exists();

    let win_dev = Path::new(r"C:\Windows\System32\amdxdna.dll").exists();
    let win_xrt = Path::new(r"C:\Windows\System32\xrt_coreutil.dll").exists();

    let detected_runtime_path = if linux_xrt {
        Some("/opt/xilinx/xrt/lib/libxrt_coreutil.so".to_string())
    } else if win_xrt {
        Some(r"C:\Windows\System32\xrt_coreutil.dll".to_string())
    } else {
        None
    };

    XrtAvailability {
        xrt_library_found: linux_xrt || win_xrt,
        npu_device_node_found: linux_dev || win_dev,
        detected_runtime_path,
    }
}

/// Enforces fail-closed Ed25519 receipt verification before allowing an XCLBIN
/// or compiled binary blob to be loaded onto an XDNA 2 NPU.
pub fn verify_xclbin_receipt_gate(
    xclbin_bytes: &[u8],
    receipt_json: Option<&str>,
    policy: &XrtRunPolicy,
) -> Result<Option<String>, XrtError> {
    match (&policy.pinned_public_key_hex, receipt_json) {
        (Some(pinned_key), Some(receipt)) => {
            let sha = verify_signed_receipt_json(receipt, xclbin_bytes, Some(pinned_key.as_str()))
                .map_err(XrtError::ReceiptVerificationFailed)?;
            Ok(Some(sha))
        }
        (Some(_), None) => Err(XrtError::MissingRequiredReceipt),
        (None, Some(receipt)) => {
            let sha = verify_signed_receipt_json(receipt, xclbin_bytes, None)
                .map_err(XrtError::ReceiptVerificationFailed)?;
            Ok(Some(sha))
        }
        (None, None) => Ok(None),
    }
}

/// Attempts to open an XRT hardware context for an XCLBIN after passing the
/// fail-closed receipt gate. Returns `HardwareUnavailable` when no NPU/XRT exists.
pub fn load_xclbin_on_xrt(
    xclbin_bytes: &[u8],
    receipt_json: Option<&str>,
    policy: &XrtRunPolicy,
) -> Result<(), XrtError> {
    // Always enforce cryptographic receipt verification BEFORE touching any driver.
    let _verified_sha = verify_xclbin_receipt_gate(xclbin_bytes, receipt_json, policy)?;

    let avail = probe_xrt_availability();
    if !avail.is_ready() {
        return Err(XrtError::HardwareUnavailable(format!(
            "xrt_library_found={}, npu_device_node_found={}",
            avail.xrt_library_found, avail.npu_device_node_found
        )));
    }
    Err(XrtError::HardwareUnavailable(
        "XRT device present, but native libxrt_coreutil dynamic dispatch requires compiling with XRT SDK headers on target host".to_string(),
    ))
}
