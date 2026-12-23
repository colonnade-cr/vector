require "querious-engine"
require "vector-distance"
require "hnsw"
require "ivf"
require "./querious/vector/distance"
require "./querious/vector/hnsw"
require "./querious/vector/indexes"
require "./querious/vector/vector_functions"

module Querious
  class Session
    # Registers vectorized SQL similarity and embedding functions
    # (`cosine_distance`, `l2_distance`, `dot_product`, `l1_distance`,
    # `vector_norm`, and `vector_dims`).
    def register_vector_functions : Nil
      Vector.register_all(self)
    end
  end
end
