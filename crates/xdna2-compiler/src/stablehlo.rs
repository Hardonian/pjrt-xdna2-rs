// SPDX-License-Identifier: Apache-2.0
//! Pass 1: StableHLO MLIR text/envelope ingestion and fail-closed validation.
//!
//! Supported dtypes: `bf16`, `f16`, `i8`, `i16`, `i32`, `f32`.
//! Supported ops: `stablehlo.add`, `stablehlo.multiply`, `stablehlo.dot_general`,
//! `stablehlo.rms_norm` (custom call / dialect op).
//! Any unsupported op, dynamic dimension (`?`), zero dimension, or shape/dtype
//! mismatch is rejected fail-closed.

use std::fmt;

/// Supported element data types for XDNA 2 AIE2P lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bf16,
    F16,
    I8,
    I16,
    I32,
    F32,
}

impl DType {
    pub const fn byte_width(self) -> u64 {
        match self {
            DType::I8 => 1,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::I32 | DType::F32 => 4,
        }
    }

    pub const fn mlir_name(self) -> &'static str {
        match self {
            DType::Bf16 => "bf16",
            DType::F16 => "f16",
            DType::I8 => "i8",
            DType::I16 => "i16",
            DType::I32 => "i32",
            DType::F32 => "f32",
        }
    }

    pub const fn cpp_type(self) -> &'static str {
        match self {
            DType::Bf16 => "bfloat16",
            DType::F16 => "_Float16",
            DType::I8 => "int8_t",
            DType::I16 => "int16_t",
            DType::I32 => "int32_t",
            DType::F32 => "float",
        }
    }

    pub fn parse(token: &str) -> Result<Self, StableHloError> {
        match token.trim() {
            "bf16" => Ok(DType::Bf16),
            "f16" => Ok(DType::F16),
            "i8" => Ok(DType::I8),
            "i16" => Ok(DType::I16),
            "i32" => Ok(DType::I32),
            "f32" => Ok(DType::F32),
            other => Err(StableHloError::UnsupportedDType(other.to_string())),
        }
    }
}

/// Static ranked tensor type `tensor<d0xd1x...xdtype>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    pub shape: Vec<u64>,
    pub dtype: DType,
}

impl TensorType {
    pub fn num_elements(&self) -> Result<u64, StableHloError> {
        let mut acc: u64 = 1;
        for &d in &self.shape {
            if d == 0 {
                return Err(StableHloError::InvalidShape("zero dimension not allowed".into()));
            }
            acc = acc
                .checked_mul(d)
                .ok_or_else(|| StableHloError::InvalidShape("element count overflow".into()))?;
        }
        Ok(acc)
    }

    pub fn byte_size(&self) -> Result<u64, StableHloError> {
        self.num_elements()?
            .checked_mul(self.dtype.byte_width())
            .ok_or_else(|| StableHloError::InvalidShape("byte size overflow".into()))
    }
}

/// Supported StableHLO operator kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StableHloOpKind {
    Add,
    Multiply,
    DotGeneral,
    RmsNorm,
}

impl StableHloOpKind {
    pub const fn op_name(self) -> &'static str {
        match self {
            StableHloOpKind::Add => "stablehlo.add",
            StableHloOpKind::Multiply => "stablehlo.multiply",
            StableHloOpKind::DotGeneral => "stablehlo.dot_general",
            StableHloOpKind::RmsNorm => "stablehlo.rms_norm",
        }
    }
}

/// Single SSA operation in a parsed StableHLO module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StableHloOp {
    pub result_name: String,
    pub kind: StableHloOpKind,
    pub operands: Vec<String>,
    pub result_type: TensorType,
}

/// Parsed and validated StableHLO function module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StableHloModule {
    pub name: String,
    pub inputs: Vec<(String, TensorType)>,
    pub ops: Vec<StableHloOp>,
    pub outputs: Vec<(String, TensorType)>,
}

/// Fail-closed parsing and validation errors for Pass 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StableHloError {
    EmptyProgram,
    InvalidUtf8,
    MissingFunctionHeader,
    UnsupportedOp(String),
    UnsupportedDType(String),
    InvalidShape(String),
    SyntaxError(String),
    DuplicateSsa(String),
    UnknownOperand(String),
    TypeMismatch(String),
}

impl fmt::Display for StableHloError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StableHloError::EmptyProgram => write!(f, "empty StableHLO program"),
            StableHloError::InvalidUtf8 => write!(f, "StableHLO payload is not valid UTF-8"),
            StableHloError::MissingFunctionHeader => {
                write!(f, "missing `func.func @main(...)` header")
            }
            StableHloError::UnsupportedOp(op) => write!(f, "unsupported StableHLO op: {op}"),
            StableHloError::UnsupportedDType(dt) => write!(f, "unsupported dtype: {dt}"),
            StableHloError::InvalidShape(msg) => write!(f, "invalid tensor shape: {msg}"),
            StableHloError::SyntaxError(msg) => write!(f, "StableHLO syntax error: {msg}"),
            StableHloError::DuplicateSsa(ssa) => write!(f, "duplicate SSA definition: {ssa}"),
            StableHloError::UnknownOperand(op) => write!(f, "undefined SSA operand: {op}"),
            StableHloError::TypeMismatch(msg) => write!(f, "type/shape mismatch: {msg}"),
        }
    }
}

impl std::error::Error for StableHloError {}

/// Parses `tensor<16x32xbf16>` into [`TensorType`].
pub fn parse_tensor_type(raw: &str) -> Result<TensorType, StableHloError> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix("tensor<")
        .and_then(|s| s.strip_suffix('>'))
        .ok_or_else(|| StableHloError::InvalidShape(format!("expected tensor<...>, got {trimmed}")))?;

    let parts: Vec<&str> = inner.split('x').collect();
    if parts.len() < 2 {
        return Err(StableHloError::InvalidShape(format!(
            "scalar or malformed tensor type not supported: {trimmed}"
        )));
    }
    let dtype = DType::parse(parts[parts.len() - 1])?;
    let mut shape = Vec::with_capacity(parts.len() - 1);
    for dim_str in &parts[..parts.len() - 1] {
        let d_str = dim_str.trim();
        if d_str == "?" {
            return Err(StableHloError::InvalidShape(
                "dynamic dimensions `?` are not permitted on static XDNA 2 SRAM schedules".into(),
            ));
        }
        let dim = d_str
            .parse::<u64>()
            .map_err(|_| StableHloError::InvalidShape(format!("invalid dim `{d_str}`")))?;
        if dim == 0 {
            return Err(StableHloError::InvalidShape("zero dimension not allowed".into()));
        }
        shape.push(dim);
    }
    let ty = TensorType { shape, dtype };
    // Validate overflow eagerly
    let _ = ty.byte_size()?;
    Ok(ty)
}

/// Parses and validates a StableHLO MLIR module.
///
/// Accepts canonical text StableHLO modules such as:
/// ```text
/// module @add_kernel {
///   func.func @main(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>) {
///     %0 = stablehlo.add %arg0, %arg1 : tensor<64xf32>
///     return %0 : tensor<64xf32>
///   }
/// }
/// ```
pub fn parse_stablehlo(program_bytes: &[u8]) -> Result<StableHloModule, StableHloError> {
    if program_bytes.is_empty() {
        return Err(StableHloError::EmptyProgram);
    }
    let text = std::str::from_utf8(program_bytes).map_err(|_| StableHloError::InvalidUtf8)?;
    let mut module_name = "main_module".to_string();
    let mut inputs: Vec<(String, TensorType)> = Vec::new();
    let mut ops: Vec<StableHloOp> = Vec::new();
    let mut outputs: Vec<(String, TensorType)> = Vec::new();
    let mut declared_returns: Option<Vec<TensorType>> = None;
    let mut env: Vec<(String, TensorType)> = Vec::new();
    let mut saw_func = false;
    let mut saw_return = false;

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line == "{" || line == "}" {
            continue;
        }
        if let Some(rest) = line.strip_prefix("module") {
            if let Some(at_pos) = rest.find('@') {
                let name_part = &rest[at_pos + 1..];
                let name = name_part
                    .split(|c: char| c.is_whitespace() || c == '{')
                    .next()
                    .unwrap_or("main_module");
                if !name.is_empty() {
                    module_name = name.to_string();
                }
            }
            continue;
        }
        if line.starts_with("func.func") {
            if saw_func {
                return Err(StableHloError::SyntaxError(
                    "multiple func.func headers are not supported".into(),
                ));
            }
            saw_func = true;
            let open = line
                .find('(')
                .ok_or_else(|| StableHloError::SyntaxError("missing `(` in func.func".into()))?;
            let close = line[open..]
                .find(')')
                .map(|i| open + i)
                .ok_or_else(|| StableHloError::SyntaxError("missing `)` in func.func".into()))?;
            let args_str = line[open + 1..close].trim();
            if !args_str.is_empty() {
                for arg in args_str.split(',') {
                    let (name, ty_str) = arg.split_once(':').ok_or_else(|| {
                        StableHloError::SyntaxError(format!("malformed arg: {arg}"))
                    })?;
                    let ssa = name.trim();
                    if !is_valid_ssa_name(ssa) {
                        return Err(StableHloError::SyntaxError(format!(
                            "invalid SSA argument name: {ssa}"
                        )));
                    }
                    if env.iter().any(|(k, _)| k == ssa) {
                        return Err(StableHloError::DuplicateSsa(ssa.to_string()));
                    }
                    let ty = parse_tensor_type(ty_str)?;
                    inputs.push((ssa.to_string(), ty.clone()));
                    env.push((ssa.to_string(), ty));
                }
            }
            let after_args = line[close + 1..].trim();
            if let Some(ret_sig) = after_args.strip_prefix("->") {
                let sig_body = ret_sig.trim().trim_end_matches('{').trim();
                let inner = sig_body
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .unwrap_or(sig_body)
                    .trim();
                if !inner.is_empty() {
                    let mut sig_types = Vec::new();
                    for ty_token in inner.split(',') {
                        sig_types.push(parse_tensor_type(ty_token)?);
                    }
                    declared_returns = Some(sig_types);
                }
            }
            continue;
        }
        if let Some(ret_rest) = line.strip_prefix("return ") {
            if saw_return {
                return Err(StableHloError::SyntaxError(
                    "multiple return statements in function".into(),
                ));
            }
            saw_return = true;
            let (vals_part, types_part) = ret_rest
                .split_once(':')
                .ok_or_else(|| StableHloError::SyntaxError("return missing `:` type".into()))?;
            let val_names: Vec<&str> = vals_part.split(',').map(str::trim).collect();
            let type_strs: Vec<&str> = types_part.split(',').map(str::trim).collect();
            if val_names.len() != type_strs.len() {
                return Err(StableHloError::SyntaxError(
                    "return value count does not match type count".into(),
                ));
            }
            for (v, t) in val_names.into_iter().zip(type_strs) {
                let declared_ty = parse_tensor_type(t)?;
                let found_ty = lookup_ssa(&env, v)?;
                if *found_ty != declared_ty {
                    return Err(StableHloError::TypeMismatch(format!(
                        "return {v} has type {found_ty:?} but declared {declared_ty:?}"
                    )));
                }
                outputs.push((v.to_string(), declared_ty));
            }
            if let Some(ref sig_types) = declared_returns {
                if sig_types.len() != outputs.len()
                    || sig_types
                        .iter()
                        .zip(outputs.iter())
                        .any(|(sig_ty, (_, out_ty))| sig_ty != out_ty)
                {
                    return Err(StableHloError::TypeMismatch(
                        "return types do not match func.func signature".into(),
                    ));
                }
            }
            continue;
        }
        if line.starts_with('%') {
            let (lhs, rhs) = line
                .split_once('=')
                .ok_or_else(|| StableHloError::SyntaxError(format!("expected `=` in {line}")))?;
            let result_ssa = lhs.trim();
            if !is_valid_ssa_name(result_ssa) {
                return Err(StableHloError::SyntaxError(format!(
                    "invalid SSA result name: {result_ssa}"
                )));
            }
            if env.iter().any(|(k, _)| k == result_ssa) {
                return Err(StableHloError::DuplicateSsa(result_ssa.to_string()));
            }
            let result_name = result_ssa.to_string();
            let (op_and_args, ty_str) = rhs
                .rsplit_once(':')
                .ok_or_else(|| StableHloError::SyntaxError(format!("missing `:` type in {line}")))?;
            let result_type = parse_tensor_type(ty_str)?;

            let mut split_iter = op_and_args.trim().splitn(2, char::is_whitespace);
            let op_token = split_iter.next().unwrap_or("").trim();
            let operands_str = split_iter.next().unwrap_or("").trim();

            let kind = match op_token {
                "stablehlo.add" => StableHloOpKind::Add,
                "stablehlo.multiply" => StableHloOpKind::Multiply,
                "stablehlo.dot_general" => StableHloOpKind::DotGeneral,
                "stablehlo.rms_norm" | "xdna2.rms_norm" => StableHloOpKind::RmsNorm,
                other => return Err(StableHloError::UnsupportedOp(other.to_string())),
            };

            let operands: Vec<String> = operands_str
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();

            validate_op_semantics(kind, &operands, &result_type, &env)?;
            env.push((result_name.clone(), result_type.clone()));
            ops.push(StableHloOp {
                result_name,
                kind,
                operands,
                result_type,
            });
            continue;
        }
        return Err(StableHloError::SyntaxError(format!("unrecognized line: {line}")));
    }

    if !saw_func {
        return Err(StableHloError::MissingFunctionHeader);
    }
    if outputs.is_empty() {
        return Err(StableHloError::SyntaxError("function has no return statement".into()));
    }

    Ok(StableHloModule {
        name: module_name,
        inputs,
        ops,
        outputs,
    })
}

fn is_valid_ssa_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('%') else {
        return false;
    };
    !rest.is_empty()
        && rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn is_valid_dot_result_dtype(input: DType, output: DType) -> bool {
    input == output
        || matches!(
            (input, output),
            (DType::Bf16 | DType::F16, DType::F32) | (DType::I8 | DType::I16, DType::I32)
        )
}

fn lookup_ssa<'a>(
    env: &'a [(String, TensorType)],
    name: &str,
) -> Result<&'a TensorType, StableHloError> {
    env.iter()
        .find(|(k, _)| k == name)
        .map(|(_, ty)| ty)
        .ok_or_else(|| StableHloError::UnknownOperand(name.to_string()))
}

fn validate_op_semantics(
    kind: StableHloOpKind,
    operands: &[String],
    result_type: &TensorType,
    env: &[(String, TensorType)],
) -> Result<(), StableHloError> {
    match kind {
        StableHloOpKind::Add | StableHloOpKind::Multiply => {
            if operands.len() != 2 {
                return Err(StableHloError::SyntaxError(format!(
                    "{} expects 2 operands, got {}",
                    kind.op_name(),
                    operands.len()
                )));
            }
            let lhs = lookup_ssa(env, &operands[0])?;
            let rhs = lookup_ssa(env, &operands[1])?;
            if lhs != rhs || lhs != result_type {
                return Err(StableHloError::TypeMismatch(format!(
                    "{} requires matching operand/result types",
                    kind.op_name()
                )));
            }
        }
        StableHloOpKind::DotGeneral => {
            if operands.len() != 2 {
                return Err(StableHloError::SyntaxError(
                    "stablehlo.dot_general expects 2 operands".into(),
                ));
            }
            let lhs = lookup_ssa(env, &operands[0])?;
            let rhs = lookup_ssa(env, &operands[1])?;
            if lhs.shape.len() != 2 || rhs.shape.len() != 2 || result_type.shape.len() != 2 {
                return Err(StableHloError::InvalidShape(
                    "stablehlo.dot_general requires rank-2 matrices [M,K] x [K,N] -> [M,N]".into(),
                ));
            }
            if lhs.shape[1] != rhs.shape[0]
                || result_type.shape[0] != lhs.shape[0]
                || result_type.shape[1] != rhs.shape[1]
            {
                return Err(StableHloError::TypeMismatch(format!(
                    "matmul shape mismatch: {:?} x {:?} -> {:?}",
                    lhs.shape, rhs.shape, result_type.shape
                )));
            }
            if lhs.dtype != rhs.dtype {
                return Err(StableHloError::TypeMismatch(
                    "matmul operands must share dtype".into(),
                ));
            }
            if !is_valid_dot_result_dtype(lhs.dtype, result_type.dtype) {
                return Err(StableHloError::TypeMismatch(format!(
                    "unsupported matmul accumulation dtype: {:?} -> {:?}",
                    lhs.dtype, result_type.dtype
                )));
            }
        }
        StableHloOpKind::RmsNorm => {
            if operands.len() != 2 {
                return Err(StableHloError::SyntaxError(
                    "stablehlo.rms_norm expects 2 operands (input, weight)".into(),
                ));
            }
            let x = lookup_ssa(env, &operands[0])?;
            let w = lookup_ssa(env, &operands[1])?;
            let last_dim = *x
                .shape
                .last()
                .ok_or_else(|| StableHloError::InvalidShape("rms_norm input rank >= 1".into()))?;
            if w.shape.as_slice() != [last_dim] {
                return Err(StableHloError::TypeMismatch(format!(
                    "rms_norm weight shape {:?} must match last dim [{}]",
                    w.shape, last_dim
                )));
            }
            if x != result_type || x.dtype != w.dtype {
                return Err(StableHloError::TypeMismatch(
                    "rms_norm dtype/output shape mismatch".into(),
                ));
            }
        }
    }
    Ok(())
}
