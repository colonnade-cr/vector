# querious-vector

Vector similarity kernels, pure-Crystal multi-layer HNSW approximate nearest-neighbor index, and vectorized SQL UDFs for Querious—playing a role analogous to Rust's `lance-index` / `usearch` / `pgvector` extensions in the Apache DataFusion ecosystem.

## Features

- **Distance & similarity kernels:** High-throughput Cosine, L2 (Euclidean), Dot Product, and L1 (Manhattan) distance kernels over `Float32`/`Float64` slices and `VectorColumnReader` columnar arrays.
- **Multi-layer `HnswIndex`:** Thread-safe pure-Crystal Hierarchical Navigable Small World graph index with `add`, `delete`, filtered `search`, and compact binary serialization (`from_bytes`).
- **SQL-queryable `VectorSearchTable`:** Exposes top-K HNSW nearest-neighbor searches (with optional metadata columns and predicate filters) directly as a Querious `TableProvider` / `VectorSearchExec`.
- **Vectorized SQL UDFs:** `Session#register_vector_functions` registers `cosine_distance`, `l2_distance`, `dot_product`, `l1_distance`, `vector_norm`, and `vector_dims`.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  querious-vector:
    github: querious-cr/vector
    branch: main
```

No external native libraries beyond `querious-engine` prerequisites are required.

## Quick Example

```crystal
require "querious-vector"

index = Querious::Vector::HnswIndex.new
index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
index.add(3_i64, [0.0_f32, 1.0_f32, 0.0_f32])

hits = index.search([1.0_f32, 0.05_f32, 0.0_f32], k: 2)
puts hits # => [{1_i64, ...}, {2_i64, ...}]

session = Querious::Session.new
session.register_vector_functions
session.register_table("nearest", Querious::Vector::VectorSearchTable.new(index, [1.0_f32, 0.0_f32, 0.0_f32], k: 2))
```

## Testing & Benchmarking

```bash
crystal spec
crystal spec -Dexecution_context
crystal run --release -Dexecution_context bench/benchmark.cr
```
