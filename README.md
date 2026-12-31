# queryflow-vector

Vector similarity kernels, quantization utilities, pure-Crystal ANN indexes (HNSW, Flat, SQ8, IVF-Flat, IVF-PQ), SQL-queryable `VectorSearchTable`, and vectorized SQL UDFs for [QueryFlow](https://github.com/queryflow-cr/queryflow)—playing a role analogous to Rust's `lance-index` / `usearch` / `pgvector` extensions in the Apache DataFusion ecosystem.

## Features

- **Distance & similarity kernels:** High-throughput Cosine, L2 (Euclidean), Dot Product / Inner Product, L1 (Manhattan), Hamming, and Chebyshev distance kernels over `Float32`/`Float64` slices and `VectorColumnReader` Arrow columnar arrays.
- **Quantization:** `ScalarQuantizer` (SQ8), `ProductQuantizer` (PQ), and binary quantization (`quantize_binary`, `binary_hamming_distance`, `binary_cosine_distance`).
- **ANN & exact vector indexes:**
  - `HnswIndex` — thread-safe multi-layer Hierarchical Navigable Small World graph index with `add`, `delete`, `compact!`, predicate-filtered `search`, and binary persistence (`save` / `load` / `from_bytes`).
  - `FlatIndex` — exact brute-force nearest-neighbor search.
  - `ScalarQuantizedIndex` (`Sq8Index`) — 8-bit scalar-quantized index for ~4× memory compression.
  - `IvfFlatIndex` — Inverted File (k-means Voronoi) index with configurable `nlist` / `nprobe`.
  - `IvfPqIndex` — Inverted File with Product Quantization for large-scale compressed ANN search.
- **SQL-queryable `VectorSearchTable`:** Exposes top-K `HnswIndex` nearest-neighbor searches (with optional metadata columns and predicate filters) directly as a QueryFlow `TableProvider` / `VectorSearchExec`.
- **Arrow columnar helpers:** `VectorColumnReader`, `Vector.extract_vector`, `Vector.float32_list_array`, and `Vector.float64_list_array` for zero-copy `Arrow::ListArray` and JSON-string vector columns.
- **Vectorized SQL UDFs:** `Session#register_vector_functions` registers `cosine_distance`, `l2_distance`, `dot_product`, `l1_distance`, `hamming_distance`, `chebyshev_distance`, `vector_normalize`, `vector_norm`, and `vector_dims`.

## Architecture / Built On

`queryflow-vector` integrates three standalone vector algorithm shards into QueryFlow:

- [`algo-cr/vector-distance`](https://github.com/algo-cr/vector-distance) — distance/similarity kernels, `Metric`, `VectorSlice`, `ScalarQuantizer`, `ProductQuantizer`, and binary quantization
- [`algo-cr/hnsw`](https://github.com/algo-cr/hnsw) — `HnswIndex` (`::Hnsw::Index`)
- [`algo-cr/ivf`](https://github.com/algo-cr/ivf) — `FlatIndex`, `ScalarQuantizedIndex` / `Sq8Index`, `IvfFlatIndex`, and `IvfPqIndex`

On top of those upstream shards, `queryflow-vector` provides QueryFlow/Arrow adapters: `VectorColumnReader`, Arrow `ListArray` builders, the SQL-queryable `VectorSearchTable` / `VectorSearchExec` operator, and the 9 vectorized SQL UDFs registered via `Session#register_vector_functions`.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  queryflow-vector:
    github: queryflow-cr/vector
    branch: main
```

No external native libraries beyond `queryflow-engine` prerequisites are required.

## Quick Example

```crystal
require "queryflow-vector"

index = QueryFlow::Vector::HnswIndex.new(metric: QueryFlow::Vector::Metric::Cosine)
index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
index.add(3_i64, [0.0_f32, 1.0_f32, 0.0_f32])

hits = index.search([1.0_f32, 0.05_f32, 0.0_f32], k: 2)
puts hits # => [{1_i64, ...}, {2_i64, ...}]

# IVF-Flat / SQ8 / Flat indexes are also available under QueryFlow::Vector
sq8 = QueryFlow::Vector::ScalarQuantizedIndex.new(metric: QueryFlow::Vector::Metric::Cosine)
sq8.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])

session = QueryFlow::Session.new
session.register_vector_functions
session.register_table(
  "nearest",
  QueryFlow::Vector::VectorSearchTable.new(index, [1.0_f32, 0.0_f32, 0.0_f32], k: 2)
)

batches = session.collect(session.sql("SELECT doc_id, distance FROM nearest ORDER BY distance"))
batches.each(&.release)
```

## Testing & Benchmarking

```bash
crystal spec
crystal spec -Dexecution_context
crystal run --release -Dexecution_context bench/benchmark.cr
```

## License

MIT
