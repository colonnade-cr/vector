require "vector-index"

module Querious
  module Vector
    # Exact brute-force, SQ8 scalar-quantized, IVF-Flat, and IVF-PQ indexes
    # delegated directly to `::VectorIndex`.
    alias FlatIndex = ::VectorIndex::FlatIndex
    alias ScalarQuantizedIndex = ::VectorIndex::ScalarQuantizedIndex
    alias Sq8Index = ::VectorIndex::Sq8Index
    alias IvfFlatIndex = ::VectorIndex::IvfFlatIndex
    alias IvfPqIndex = ::VectorIndex::IvfPqIndex
  end
end
