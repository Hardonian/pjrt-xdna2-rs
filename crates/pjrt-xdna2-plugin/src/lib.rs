// SPDX-License-Identifier: Apache-2.0
//! OpenXLA PJRT C-ABI (`GetPjrtApi`) shared-library plugin for AMD XDNA 2 NPUs.

pub mod mock_backend;
pub mod pjrt_sys;
pub mod plugin;
pub mod xrt_backend;

pub use plugin::GetPjrtApi;
