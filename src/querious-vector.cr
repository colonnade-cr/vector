require "querious-engine"
require "vector-distance"
require "hnsw"
require "ivf"
require "./querious/vector/distance"
require "./querious/vector/hnsw"
require "./querious/vector/indexes"
require "./querious/vector/vector_functions"

module Querious
  # Vector similarity kernels, quantization utilities, pure-Crystal ANN indexes
  # (`HnswIndex`, `FlatIndex`, `ScalarQuantizedIndex`/`Sq8Index`, `IvfFlatIndex`,
  # `IvfPqIndex`), SQL-queryable `VectorSearchTable`, and vectorized SQL UDFs.
  #
  # ```
  # require "querious-vector"
  #
  # index = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::Cosine)
  # index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
  # index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
  # hits = index.search([1.0_f32, 0.05_f32, 0.0_f32], k: 2)
  #
  # session = Querious::Session.new
  # session.register_vector_functions
  # session.register_table("nearest", Querious::Vector::VectorSearchTable.new(index, [1.0_f32, 0.0_f32, 0.0_f32], k: 2))
  # ```
  module Vector
  end

  class Session
    # Registers vectorized SQL similarity and embedding functions
    # (`cosine_distance`, `l2_distance`, `dot_product`, `l1_distance`,
    # `hamming_distance`, `chebyshev_distance`, `vector_normalize`,
    # `vector_norm`, and `vector_dims`).
    #
    # ```
    # session = Querious::Session.new
    # session.register_vector_functions
    # batches = session.collect(session.sql("SELECT cosine_distance('[1, 0]', '[0, 1]')"))
    # batches.each(&.release)
    # ```
    def register_vector_functions : Nil
      Vector.register_all(self)
    end
  end
end
