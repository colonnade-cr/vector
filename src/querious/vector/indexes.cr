require "ivf"

module Querious
  module Vector
    # Exact brute-force, SQ8 scalar-quantized, IVF-Flat, and IVF-PQ indexes
    # delegated directly to `::Ivf`.
    alias FlatIndex = ::Ivf::FlatIndex
    alias ScalarQuantizedIndex = ::Ivf::ScalarQuantizedIndex
    alias Sq8Index = ::Ivf::Sq8Index
    alias IvfFlatIndex = ::Ivf::IvfFlatIndex
    alias IvfPqIndex = ::Ivf::IvfPqIndex
  end
end
