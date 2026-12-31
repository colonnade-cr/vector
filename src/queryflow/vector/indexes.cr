require "ivf"

module QueryFlow
  module Vector
    # Exact brute-force, SQ8 scalar-quantized, IVF-Flat, and IVF-PQ indexes
    # delegated directly to `algo-cr/ivf` (`::Ivf`).
    #
    # ```
    # flat = QueryFlow::Vector::FlatIndex.new(metric: QueryFlow::Vector::Metric::Cosine)
    # sq8 = QueryFlow::Vector::ScalarQuantizedIndex.new(metric: QueryFlow::Vector::Metric::L2)
    # ivf = QueryFlow::Vector::IvfFlatIndex.new(metric: QueryFlow::Vector::Metric::Cosine, nlist: 16, nprobe: 4)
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
