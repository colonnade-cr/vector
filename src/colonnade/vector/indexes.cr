require "ivf"

module Colonnade
  module Vector
    # Exact brute-force, SQ8 scalar-quantized, IVF-Flat, and IVF-PQ indexes
    # delegated directly to `algo-cr/ivf` (`::Ivf`).
    #
    # ```
    # flat = Colonnade::Vector::FlatIndex.new(metric: Colonnade::Vector::Metric::Cosine)
    # sq8 = Colonnade::Vector::ScalarQuantizedIndex.new(metric: Colonnade::Vector::Metric::L2)
    # ivf = Colonnade::Vector::IvfFlatIndex.new(metric: Colonnade::Vector::Metric::Cosine, nlist: 16, nprobe: 4)
    # ```
    alias FlatIndex = ::Ivf::FlatIndex
    # 8-bit scalar-quantized vector index delegated to `::Ivf::ScalarQuantizedIndex`.
    alias ScalarQuantizedIndex = ::Ivf::ScalarQuantizedIndex
    # Shorthand alias for `ScalarQuantizedIndex`.
    alias Sq8Index = ::Ivf::Sq8Index
    # Inverted File (k-means Voronoi) exact-residual index delegated to `::Ivf::IvfFlatIndex`.
    alias IvfFlatIndex = ::Ivf::IvfFlatIndex
    # Inverted File with Product Quantization index delegated to `::Ivf::IvfPqIndex`.
    alias IvfPqIndex = ::Ivf::IvfPqIndex
  end
end
