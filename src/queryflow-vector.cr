require "queryflow-engine"
require "vector-distance"
require "hnsw"
require "ivf"
require "./queryflow/vector/distance"
require "./queryflow/vector/hnsw"
require "./queryflow/vector/indexes"
require "./queryflow/vector/vector_functions"

module QueryFlow
  # Vector similarity kernels, quantization utilities, pure-Crystal ANN indexes
  # (`HnswIndex`, `FlatIndex`, `ScalarQuantizedIndex`/`Sq8Index`, `IvfFlatIndex`,
  # `IvfPqIndex`), SQL-queryable `VectorSearchTable`, and vectorized SQL UDFs.
  #
  # ```
  # require "queryflow-vector"
  #
  # index = QueryFlow::Vector::HnswIndex.new(metric: QueryFlow::Vector::Metric::Cosine)
  # index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
  # index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
  # hits = index.search([1.0_f32, 0.05_f32, 0.0_f32], k: 2)
  #
  # session = QueryFlow::Session.new
  # session.register_vector_functions
  # session.register_table("nearest", QueryFlow::Vector::VectorSearchTable.new(index, [1.0_f32, 0.0_f32, 0.0_f32], k: 2))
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
    # session = QueryFlow::Session.new
    # session.register_vector_functions
    # batches = session.collect(session.sql("SELECT cosine_distance('[1, 0]', '[0, 1]')"))
    # batches.each(&.release)
    # ```
    def register_vector_functions : Nil
      Vector.register_all(self)
    end
  end
end
