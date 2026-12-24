// SPDX-License-Identifier: Apache-2.0
//! Pass 2: Graph partitioning & operator fusion for AMD XDNA 2 NPUs.

use crate::stablehlo::{StableHloModule, StableHloOp, StableHloOpKind};

/// Target execution placement for a partitioned subgraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    Xdna2Npu,
    HostFallback,
}

/// Fused subgraph unit emitted by Pass 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionedSubgraph {
    pub id: usize,
    pub target: ExecutionTarget,
    pub ops: Vec<StableHloOp>,
}

/// Result of partitioning a [`StableHloModule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionedGraph {
    pub module_name: String,
    pub subgraphs: Vec<PartitionedSubgraph>,
}

fn is_elementwise(kind: StableHloOpKind) -> bool {
    matches!(kind, StableHloOpKind::Add | StableHloOpKind::Multiply)
}

/// Partitions validated StableHLO operations into XDNA 2 NPU subgraphs, fusing
/// adjacent elementwise operations into single AIE2P kernel dispatches.
pub fn partition_and_fuse(module: &StableHloModule) -> PartitionedGraph {
    let mut subgraphs: Vec<PartitionedSubgraph> = Vec::new();
    for op in &module.ops {
        let can_fuse_into_prev = subgraphs.last().is_some_and(|prev| {
            prev.target == ExecutionTarget::Xdna2Npu
                && is_elementwise(op.kind)
                && prev.ops.iter().all(|p| is_elementwise(p.kind))
                && prev
                    .ops
                    .last()
                    .is_some_and(|last| last.result_type == op.result_type)
        });

        if can_fuse_into_prev {
            if let Some(prev) = subgraphs.last_mut() {
                prev.ops.push(op.clone());
            }
        } else {
            let id = subgraphs.len();
            subgraphs.push(PartitionedSubgraph {
                id,
                target: ExecutionTarget::Xdna2Npu,
                ops: vec![op.clone()],
            });
        }
    }

    PartitionedGraph {
        module_name: module.name.clone(),
        subgraphs,
    }
}
