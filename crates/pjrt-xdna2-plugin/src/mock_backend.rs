// SPDX-License-Identifier: Apache-2.0
//! Deterministic `mock-npu` host execution backend for testing the full PJRT
//! lifecycle without an attached AMD XDNA 2 NPU.

use std::collections::HashMap;

use xdna2_compiler::stablehlo::{DType, StableHloOpKind, TensorType};
use xdna2_compiler::CompiledXdna2Artifact;

/// Host-side tensor buffer used by the deterministic mock backend.
#[derive(Debug, Clone)]
pub struct TensorData {
    pub ty: TensorType,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    InputCountMismatch { expected: usize, actual: usize },
    InputTypeMismatch { index: usize },
    InputByteSizeMismatch { index: usize, expected: usize, actual: usize },
    MissingOperand(String),
    UnsupportedDType(DType),
}

impl std::fmt::Display for ExecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    // Round-to-nearest-even
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn decode_to_f32(data: &TensorData) -> Result<Vec<f32>, ExecError> {
    match data.ty.dtype {
        DType::F32 => Ok(data
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        DType::Bf16 => Ok(data
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        DType::I32 => Ok(data
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f32)
            .collect()),
        DType::I16 => Ok(data
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c) as f32)
            .collect()),
        DType::I8 => Ok(data.bytes.iter().map(|&b| (b as i8) as f32).collect()),
        DType::F16 => Err(ExecError::UnsupportedDType(DType::F16)),
    }
}

fn encode_from_f32(vals: &[f32], dtype: DType) -> Result<Vec<u8>, ExecError> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok(out)
        }
        DType::I32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&(v as i32).to_le_bytes());
            }
            Ok(out)
        }
        DType::I16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&(v as i16).to_le_bytes());
            }
            Ok(out)
        }
        DType::I8 => Ok(vals.iter().map(|&v| (v as i8) as u8).collect()),
        DType::F16 => Err(ExecError::UnsupportedDType(DType::F16)),
    }
}

/// Executes a compiled StableHLO -> XDNA 2 artifact deterministically on host memory.
pub fn execute_mock_npu(
    artifact: &CompiledXdna2Artifact,
    inputs: &[TensorData],
) -> Result<Vec<TensorData>, ExecError> {
    let module = &artifact.module;
    if inputs.len() != module.inputs.len() {
        return Err(ExecError::InputCountMismatch {
            expected: module.inputs.len(),
            actual: inputs.len(),
        });
    }

    let mut env: HashMap<String, TensorData> = HashMap::new();
    for (idx, ((name, expected_ty), given)) in module.inputs.iter().zip(inputs.iter()).enumerate() {
        if &given.ty != expected_ty {
            return Err(ExecError::InputTypeMismatch { index: idx });
        }
        let expected_bytes = expected_ty.byte_size().unwrap_or(0) as usize;
        if given.bytes.len() != expected_bytes {
            return Err(ExecError::InputByteSizeMismatch {
                index: idx,
                expected: expected_bytes,
                actual: given.bytes.len(),
            });
        }
        env.insert(name.clone(), given.clone());
    }

    for sg in &artifact.partitioned.subgraphs {
        for op in &sg.ops {
            let result = match op.kind {
                StableHloOpKind::Add | StableHloOpKind::Multiply => {
                    let a = env
                        .get(&op.operands[0])
                        .ok_or_else(|| ExecError::MissingOperand(op.operands[0].clone()))?;
                    let b = env
                        .get(&op.operands[1])
                        .ok_or_else(|| ExecError::MissingOperand(op.operands[1].clone()))?;
                    let av = decode_to_f32(a)?;
                    let bv = decode_to_f32(b)?;
                    let out: Vec<f32> = av
                        .iter()
                        .zip(bv.iter())
                        .map(|(&x, &y)| {
                            if op.kind == StableHloOpKind::Add {
                                x + y
                            } else {
                                x * y
                            }
                        })
                        .collect();
                    TensorData {
                        ty: op.result_type.clone(),
                        bytes: encode_from_f32(&out, op.result_type.dtype)?,
                    }
                }
                StableHloOpKind::DotGeneral => {
                    let a = env
                        .get(&op.operands[0])
                        .ok_or_else(|| ExecError::MissingOperand(op.operands[0].clone()))?;
                    let b = env
                        .get(&op.operands[1])
                        .ok_or_else(|| ExecError::MissingOperand(op.operands[1].clone()))?;
                    let m = a.ty.shape[0] as usize;
                    let k = a.ty.shape[1] as usize;
                    let n = b.ty.shape[1] as usize;
                    let av = decode_to_f32(a)?;
                    let bv = decode_to_f32(b)?;
                    let mut out = vec![0.0f32; m * n];
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0f32;
                            for p in 0..k {
                                acc += av[i * k + p] * bv[p * n + j];
                            }
                            out[i * n + j] = acc;
                        }
                    }
                    TensorData {
                        ty: op.result_type.clone(),
                        bytes: encode_from_f32(&out, op.result_type.dtype)?,
                    }
                }
                StableHloOpKind::RmsNorm => {
                    let x = env
                        .get(&op.operands[0])
                        .ok_or_else(|| ExecError::MissingOperand(op.operands[0].clone()))?;
                    let w = env
                        .get(&op.operands[1])
                        .ok_or_else(|| ExecError::MissingOperand(op.operands[1].clone()))?;
                    let xv = decode_to_f32(x)?;
                    let wv = decode_to_f32(w)?;
                    let cols = *x.ty.shape.last().unwrap_or(&1) as usize;
                    let rows = xv.len() / cols.max(1);
                    let mut out = vec![0.0f32; xv.len()];
                    let eps = 1e-6f32;
                    for r in 0..rows {
                        let row_slice = &xv[r * cols..(r + 1) * cols];
                        let mean_sq: f32 =
                            row_slice.iter().map(|&v| v * v).sum::<f32>() / (cols as f32);
                        let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
                        for c in 0..cols {
                            out[r * cols + c] = row_slice[c] * inv_rms * wv[c];
                        }
                    }
                    TensorData {
                        ty: op.result_type.clone(),
                        bytes: encode_from_f32(&out, op.result_type.dtype)?,
                    }
                }
            };
            env.insert(op.result_name.clone(), result);
        }
    }

    let mut outputs = Vec::with_capacity(module.outputs.len());
    for (out_name, _) in &module.outputs {
        let data = env
            .get(out_name)
            .ok_or_else(|| ExecError::MissingOperand(out_name.clone()))?;
        outputs.push(data.clone());
    }
    Ok(outputs)
}
