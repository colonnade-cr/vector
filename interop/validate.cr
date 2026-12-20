require "file_utils"
require "../src/querious-vector"

# ==============================================================================
# Standalone Brute-Force Oracle Validator for querious-vector
#
# Validates:
# 1. Exact Float64 reference kernels (L2, Cosine, DotProduct, L1, Hamming,
#    Chebyshev, norm, normalize) across randomized normalized/unnormalized
#    vectors, edge cases, mixed Float32/Float64 slices, and finite validation.
# 2. Exact Float64 brute-force k-NN oracle on a multi-cluster 800x48 dataset
#    (30 queries) against FlatIndex, HnswIndex, IvfFlatIndex, and
#    ScalarQuantizedIndex (SQ8), including deletes, updates, compaction, and
#    predicate filtering.
# 3. Binary persistence round-trip (IO::Memory + temp file on disk) for
#    HnswIndex across metrics (including tombstones) with bit-exact result
#    equality and CRC32 tamper detection.
# 4. Concurrent multi-fiber read/write stress (Fiber::ExecutionContext::Parallel).
# 5. Zero-leak MemoryPool verification across all SQL vector UDFs and
#    VectorSearchTable scans/joins.
# ==============================================================================

module VectorOracleValidator
  class ValidationError < Exception
  end

  @@checks_passed = 0

  def self.checks_passed : Int32
    @@checks_passed
  end

  def self.assert_true(cond : Bool, msg : String) : Nil
    raise ValidationError.new("ASSERT FAILED: #{msg}") unless cond
    @@checks_passed += 1
  end

  def self.assert_eq(actual, expected, msg : String) : Nil
    unless actual == expected
      raise ValidationError.new("ASSERT EQ FAILED (#{msg}): expected #{expected.inspect}, got #{actual.inspect}")
    end
    @@checks_passed += 1
  end

  def self.assert_close(actual : Float64, expected : Float64, tol : Float64, msg : String) : Nil
    diff = (actual - expected).abs
    if actual.nan? || expected.nan? || diff > tol
      raise ValidationError.new(
        "ASSERT CLOSE FAILED (#{msg}): expected #{expected} +/- #{tol}, got #{actual} (diff=#{diff})"
      )
    end
    @@checks_passed += 1
  end

  def self.assert_raises(ex_class : T.class, msg : String, &) : Nil forall T
    raised = false
    begin
      yield
    rescue ex : T
      raised = true
    end
    raise ValidationError.new("ASSERT RAISES FAILED (#{msg}): expected #{T} to be raised") unless raised
    @@checks_passed += 1
  end

  # --------------------------------------------------------------------------
  # Independent Exact Float64 Reference Distance Kernels
  # --------------------------------------------------------------------------

  def self.ref_dot(a : Array(Float64), b : Array(Float64)) : Float64
    raise ArgumentError.new("dim mismatch") unless a.size == b.size
    sum = 0.0
    a.size.times { |i| sum += a[i] * b[i] }
    sum
  end

  def self.ref_norm(a : Array(Float64)) : Float64
    Math.sqrt(ref_dot(a, a))
  end

  def self.ref_l2_squared(a : Array(Float64), b : Array(Float64)) : Float64
    raise ArgumentError.new("dim mismatch") unless a.size == b.size
    sum = 0.0
    a.size.times do |i|
      d = a[i] - b[i]
      sum += d * d
    end
    sum
  end

  def self.ref_l2_distance(a : Array(Float64), b : Array(Float64)) : Float64
    Math.sqrt(ref_l2_squared(a, b))
  end

  def self.ref_l1_distance(a : Array(Float64), b : Array(Float64)) : Float64
    raise ArgumentError.new("dim mismatch") unless a.size == b.size
    sum = 0.0
    a.size.times { |i| sum += (a[i] - b[i]).abs }
    sum
  end

  def self.ref_cosine_similarity(a : Array(Float64), b : Array(Float64)) : Float64
    raise ArgumentError.new("dim mismatch") unless a.size == b.size
    return 0.0 if a.empty?
    na = ref_norm(a)
    nb = ref_norm(b)
    denom = na * nb
    return 0.0 if denom == 0.0
    (ref_dot(a, b) / denom).clamp(-1.0, 1.0)
  end

  def self.ref_cosine_distance(a : Array(Float64), b : Array(Float64)) : Float64
    return 1.0 if a.empty?
    na = ref_norm(a)
    nb = ref_norm(b)
    return 1.0 if na == 0.0 || nb == 0.0
    1.0 - ref_cosine_similarity(a, b)
  end

  def self.ref_hamming_distance(a : Array(Float64), b : Array(Float64)) : Float64
    raise ArgumentError.new("dim mismatch") unless a.size == b.size
    cnt = 0
    a.size.times { |i| cnt += 1 if a[i] != b[i] }
    cnt.to_f64
  end

  def self.ref_chebyshev_distance(a : Array(Float64), b : Array(Float64)) : Float64
    raise ArgumentError.new("dim mismatch") unless a.size == b.size
    best = 0.0
    a.size.times do |i|
      d = (a[i] - b[i]).abs
      best = d if d > best
    end
    best
  end

  def self.ref_distance(metric : Querious::Vector::Metric, a : Array(Float64), b : Array(Float64)) : Float64
    case metric
    when Querious::Vector::Metric::Cosine     then ref_cosine_distance(a, b)
    when Querious::Vector::Metric::L2         then ref_l2_distance(a, b)
    when Querious::Vector::Metric::DotProduct then -ref_dot(a, b)
    when Querious::Vector::Metric::L1         then ref_l1_distance(a, b)
    when Querious::Vector::Metric::Hamming    then ref_hamming_distance(a, b)
    when Querious::Vector::Metric::Chebyshev  then ref_chebyshev_distance(a, b)
    else                                           raise ArgumentError.new("Unsupported metric #{metric}")
    end
  end

  def self.ref_normalize(a : Array(Float64)) : Array(Float64)
    n = ref_norm(a)
    return Array(Float64).new(a.size, 0.0) if n == 0.0
    a.map { |v| v / n }
  end

  # Exact brute-force Float64 k-NN oracle over active vectors.
  def self.brute_force_knn(
    docs : Hash(Int64, Array(Float64)),
    query : Array(Float64),
    metric : Querious::Vector::Metric,
    k : Int32,
    &filter : Int64 -> Bool
  ) : Array({Int64, Float64})
    scored = Array({Int64, Float64}).new(docs.size)
    docs.each do |id, vec|
      next unless yield id
      scored << {id, ref_distance(metric, query, vec)}
    end
    scored.sort! do |a, b|
      cmp = (a[1] <=> b[1]) || 0
      cmp != 0 ? cmp : (a[0] <=> b[0])
    end
    scored.size > k ? scored[0, k] : scored
  end

  def self.brute_force_knn(
    docs : Hash(Int64, Array(Float64)),
    query : Array(Float64),
    metric : Querious::Vector::Metric,
    k : Int32,
  ) : Array({Int64, Float64})
    brute_force_knn(docs, query, metric, k) { |_id| true }
  end

  # Verifies structural invariants of any k-NN result list and returns recall against oracle.
  def self.verify_knn_invariants(
    hits : Array({Int64, Float64}),
    docs_f64 : Hash(Int64, Array(Float64)),
    query_f64 : Array(Float64),
    metric : Querious::Vector::Metric,
    expected_count : Int32,
    dist_tol : Float64?,
    label : String,
  ) : Nil
    assert_eq(hits.size, expected_count, "#{label}: result count")
    seen = Set(Int64).new(hits.size)
    prev_dist = -Float64::INFINITY
    hits.each_with_index do |(id, dist), idx|
      assert_true(!seen.includes?(id), "#{label}: duplicate id #{id} at rank #{idx}")
      seen << id
      assert_true(docs_f64.has_key?(id), "#{label}: returned unknown/deleted id #{id}")
      assert_true(dist.finite?, "#{label}: non-finite distance #{dist} at rank #{idx}")
      assert_true(dist >= prev_dist - 1e-9, "#{label}: non-monotonic distance at rank #{idx} (#{dist} < #{prev_dist})")
      prev_dist = dist

      if tol = dist_tol
        ref_d = ref_distance(metric, query_f64, docs_f64[id])
        assert_close(dist, ref_d, tol, "#{label}: distance accuracy for id=#{id} rank=#{idx}")
      end
    end
  end

  # --------------------------------------------------------------------------
  # Deterministic Dataset Generators
  # --------------------------------------------------------------------------

  def self.random_vector_f32(rng : Random::PCG32, dims : Int32, scale : Float64 = 1.0) : Array(Float32)
    Array(Float32).new(dims) { ((rng.next_float * 2.0 - 1.0) * scale).to_f32 }
  end

  def self.make_clustered_dataset(
    count : Int32,
    dims : Int32,
    clusters : Int32,
    seed : UInt64,
    spread : Float64 = 0.28,
  ) : Array(Array(Float32))
    rng = Random::PCG32.new(seed)
    centers = Array(Array(Float32)).new(clusters) do
      raw = Array(Float64).new(dims) { rng.next_float * 2.0 - 1.0 }
      # Spread centers with varying norms so DotProduct and L2 are also well-separated
      norm = ref_norm(raw)
      scale = 0.8 + rng.next_float * 1.4
      raw.map { |v| (norm > 0.0 ? (v / norm) * scale : v).to_f32 }
    end

    Array(Array(Float32)).new(count) do |i|
      if i < (count * 85) // 100
        center = centers[i % clusters]
        Array(Float32).new(dims) do |d|
          (center[d].to_f64 + (rng.next_float - 0.5) * 2.0 * spread).to_f32
        end
      else
        raw = Array(Float64).new(dims) { rng.next_float * 2.0 - 1.0 }
        norm = ref_norm(raw)
        scale = 0.8 + rng.next_float * 1.4
        raw.map { |v| (norm > 0.0 ? (v / norm) * scale : v).to_f32 }
      end
    end
  end

  def self.make_discrete_dataset(count : Int32, dims : Int32, seed : UInt64) : Array(Array(Float32))
    rng = Random::PCG32.new(seed)
    centers = Array(Array(Float32)).new(8) do
      Array(Float32).new(dims) { (rng.rand(4)).to_f32 }
    end
    Array(Array(Float32)).new(count) do |i|
      c = centers[i % centers.size]
      Array(Float32).new(dims) do |d|
        rng.next_float < 0.2 ? rng.rand(4).to_f32 : c[d]
      end
    end
  end

  # --------------------------------------------------------------------------
  # Section 1: Exact Float64 Reference Math vs Querious Vector Kernels
  # --------------------------------------------------------------------------

  def self.validate_distance_kernels : Nil
    puts "[1/5] Validating exact Float64 reference distance kernels..."
    rng = Random::PCG32.new(202601_u64)

    # Test dimensions covering scalar tails, 4x unroll, 8x unroll, and large vectors
    dims_list = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 48, 63, 64, 127]

    dims_list.each do |dims|
      8.times do |trial|
        scale_a = trial.even? ? 1.0 : (0.05 + rng.next_float * 25.0)
        scale_b = trial.even? ? 1.0 : (0.05 + rng.next_float * 25.0)
        a32 = random_vector_f32(rng, dims, scale_a)
        b32 = random_vector_f32(rng, dims, scale_b)

        # Every odd pair: normalize both vectors to test unit-sphere math too
        if trial % 3 == 0
          a32 = Querious::Vector.normalize(a32)
          b32 = Querious::Vector.normalize(b32)
        end

        a64 = a32.map(&.to_f64)
        b64 = b32.map(&.to_f64)
        sa32 = Slice.new(a32.to_unsafe, dims)
        sb32 = Slice.new(b32.to_unsafe, dims)
        sa64 = Slice.new(a64.to_unsafe, dims)
        sb64 = Slice.new(b64.to_unsafe, dims)

        exp_dot = ref_dot(a64, b64)
        exp_l2_sq = ref_l2_squared(a64, b64)
        exp_l2 = ref_l2_distance(a64, b64)
        exp_l1 = ref_l1_distance(a64, b64)
        exp_cos = ref_cosine_distance(a64, b64)
        exp_norm_a = ref_norm(a64)
        exp_ham = ref_hamming_distance(a64, b64)
        exp_cheb = ref_chebyshev_distance(a64, b64)

        # Float64 overloads (1e-11 precision; dot/l2_sq can have large scale)
        f64_dot_tol = Math.max(1e-11, exp_dot.abs * 1e-11)
        f64_l2sq_tol = Math.max(1e-11, exp_l2_sq * 1e-11)
        assert_close(Querious::Vector.dot_product(sa64, sb64), exp_dot, f64_dot_tol, "dot f64 d=#{dims}")
        assert_close(Querious::Vector.l2_squared(sa64, sb64), exp_l2_sq, f64_l2sq_tol, "l2_sq f64 d=#{dims}")
        assert_close(Querious::Vector.l2_distance(sa64, sb64), exp_l2, Math.max(1e-11, exp_l2 * 1e-11), "l2 f64 d=#{dims}")
        assert_close(Querious::Vector.l1_distance(sa64, sb64), exp_l1, Math.max(1e-11, exp_l1 * 1e-11), "l1 f64 d=#{dims}")
        assert_close(Querious::Vector.cosine_distance(sa64, sb64), exp_cos, 1e-11, "cos f64 d=#{dims}")
        assert_close(Querious::Vector.norm(sa64), exp_norm_a, Math.max(1e-11, exp_norm_a * 1e-11), "norm f64 d=#{dims}")
        assert_close(Querious::Vector.hamming_distance(sa64, sb64), exp_ham, 1e-12, "ham f64 d=#{dims}")
        assert_close(Querious::Vector.chebyshev_distance(sa64, sb64), exp_cheb, 1e-12, "cheb f64 d=#{dims}")

        # Float32 overloads (exact Float64 accumulation inside Slice kernels -> 1e-11 vs f64-promoted inputs!)
        assert_close(Querious::Vector.dot_product(sa32, sb32), exp_dot, f64_dot_tol, "dot f32 d=#{dims}")
        assert_close(Querious::Vector.l2_squared(sa32, sb32), exp_l2_sq, f64_l2sq_tol, "l2_sq f32 d=#{dims}")
        assert_close(Querious::Vector.l2_distance(sa32, sb32), exp_l2, Math.max(1e-11, exp_l2 * 1e-11), "l2 f32 d=#{dims}")
        assert_close(Querious::Vector.l1_distance(sa32, sb32), exp_l1, Math.max(1e-11, exp_l1 * 1e-11), "l1 f32 d=#{dims}")
        assert_close(Querious::Vector.cosine_distance(sa32, sb32), exp_cos, 1e-11, "cos f32 d=#{dims}")
        assert_close(Querious::Vector.norm(sa32), exp_norm_a, Math.max(1e-11, exp_norm_a * 1e-11), "norm f32 d=#{dims}")
        assert_close(Querious::Vector.hamming_distance(sa32, sb32), exp_ham, 1e-12, "ham f32 d=#{dims}")
        assert_close(Querious::Vector.chebyshev_distance(sa32, sb32), exp_cheb, Math.max(1e-6, exp_cheb * 1e-6), "cheb f32 d=#{dims}")

        # Mixed Float32 / Float64 slices (both orders)
        assert_close(Querious::Vector.dot_product(sa32, sb64), exp_dot, f64_dot_tol, "dot f32/f64 d=#{dims}")
        assert_close(Querious::Vector.dot_product(sa64, sb32), exp_dot, f64_dot_tol, "dot f64/f32 d=#{dims}")
        assert_close(Querious::Vector.l2_distance(sa32, sb64), exp_l2, Math.max(1e-11, exp_l2 * 1e-11), "l2 f32/f64 d=#{dims}")
        assert_close(Querious::Vector.cosine_distance(sa32, sb64), exp_cos, 1e-11, "cos f32/f64 d=#{dims}")
        assert_close(Querious::Vector.l1_distance(sa64, sb32), exp_l1, Math.max(1e-11, exp_l1 * 1e-11), "l1 f64/f32 d=#{dims}")

        # 8x-unrolled Float32 pointer kernels (Float32 accumulation -> relative tolerance 1e-5 or abs 1e-5)
        ptr_dot = Querious::Vector.dot_product_f32_ptr(a32.to_unsafe, b32.to_unsafe, dims).to_f64
        ptr_l2sq = Querious::Vector.l2_squared_f32_ptr(a32.to_unsafe, b32.to_unsafe, dims).to_f64
        ptr_l1 = Querious::Vector.l1_distance_f32_ptr(a32.to_unsafe, b32.to_unsafe, dims).to_f64
        ptr_ham = Querious::Vector.hamming_distance_f32_ptr(a32.to_unsafe, b32.to_unsafe, dims).to_f64
        ptr_cheb = Querious::Vector.chebyshev_distance_f32_ptr(a32.to_unsafe, b32.to_unsafe, dims).to_f64
        ptr_norm = Querious::Vector.norm_f32_ptr(a32.to_unsafe, dims)

        dot_f32_tol = Math.max(1e-5, (exp_norm_a * ref_norm(b64)) * 1e-5)
        l2sq_f32_tol = Math.max(1e-5, exp_l2_sq * 1e-5)
        l1_f32_tol = Math.max(1e-5, exp_l1 * 1e-5)
        assert_close(ptr_dot, exp_dot, dot_f32_tol, "ptr dot d=#{dims}")
        assert_close(ptr_l2sq, exp_l2_sq, l2sq_f32_tol, "ptr l2sq d=#{dims}")
        assert_close(ptr_l1, exp_l1, l1_f32_tol, "ptr l1 d=#{dims}")
        assert_close(ptr_ham, exp_ham, 1e-6, "ptr ham d=#{dims}")
        assert_close(ptr_cheb, exp_cheb, Math.max(1e-6, exp_cheb * 1e-6), "ptr cheb d=#{dims}")
        assert_close(ptr_norm, exp_norm_a, Math.max(1e-5, exp_norm_a * 1e-5), "ptr norm d=#{dims}")

        # Normalize verification
        normed = Querious::Vector.normalize(a32)
        ref_n = ref_normalize(a64)
        assert_eq(normed.size, dims, "normalize size d=#{dims}")
        dims.times do |d|
          assert_close(normed[d].to_f64, ref_n[d], 1e-6, "normalize elem d=#{dims} i=#{d}")
        end
        if exp_norm_a > 0.0
          assert_close(ref_norm(normed.map(&.to_f64)), 1.0, 1e-6, "normalize unit length d=#{dims}")
        end

        # Unified `Vector.distance(metric, ...)` dispatch
        Querious::Vector::Metric.each do |m|
          assert_close(
            Querious::Vector.distance(m, a32, b32),
            ref_distance(m, a64, b64),
            Math.max(1e-6, ref_distance(m, a64, b64).abs * 1e-6),
            "distance dispatch #{m} d=#{dims}"
          )
        end
      end
    end

    # Edge cases: zero vectors, identical, orthogonal, antiparallel, empty, dimension mismatch, NaN/Inf
    zero = Array(Float32).new(13, 0.0_f32)
    unit_x = Array(Float32).new(13) { |i| i == 0 ? 1.0_f32 : 0.0_f32 }
    unit_y = Array(Float32).new(13) { |i| i == 1 ? 1.0_f32 : 0.0_f32 }
    neg_x = Array(Float32).new(13) { |i| i == 0 ? -1.0_f32 : 0.0_f32 }
    empty32 = [] of Float32

    assert_close(Querious::Vector.cosine_distance(zero, zero), 1.0, 1e-12, "zero vs zero cosine")
    assert_close(Querious::Vector.cosine_distance(unit_x, zero), 1.0, 1e-12, "unit vs zero cosine")
    assert_close(Querious::Vector.cosine_distance(zero, unit_x), 1.0, 1e-12, "zero vs unit cosine")
    assert_close(Querious::Vector.cosine_distance(unit_x, unit_x), 0.0, 1e-12, "identical cosine")
    assert_close(Querious::Vector.cosine_distance(unit_x, unit_y), 1.0, 1e-12, "orthogonal cosine")
    assert_close(Querious::Vector.cosine_distance(unit_x, neg_x), 2.0, 1e-12, "antiparallel cosine")
    assert_close(Querious::Vector.l2_distance(zero, zero), 0.0, 1e-12, "zero l2")
    assert_close(Querious::Vector.l2_distance(unit_x, unit_x), 0.0, 1e-12, "identical l2")
    assert_close(Querious::Vector.dot_product(unit_x, neg_x), -1.0, 1e-12, "antiparallel dot")
    assert_eq(Querious::Vector.normalize(zero), zero, "normalize zero stays zero")
    assert_close(Querious::Vector.cosine_distance(empty32, empty32), 1.0, 1e-12, "empty cosine")
    assert_close(Querious::Vector.l2_distance(empty32, empty32), 0.0, 1e-12, "empty l2")
    assert_close(Querious::Vector.dot_product(empty32, empty32), 0.0, 1e-12, "empty dot")
    assert_close(Querious::Vector.norm(empty32), 0.0, 1e-12, "empty norm")

    assert_raises(ArgumentError, "dim mismatch") { Querious::Vector.l2_distance([1.0_f32], [1.0_f32, 2.0_f32]) }
    assert_raises(ArgumentError, "NaN validation") { Querious::Vector.validate_finite!([1.0_f32, Float32::NAN, 0.0_f32]) }
    assert_raises(ArgumentError, "Inf validation") { Querious::Vector.validate_finite!([1.0_f32, Float32::INFINITY, 0.0_f32]) }
    assert_raises(ArgumentError, "-Inf validation") { Querious::Vector.validate_finite!([1.0_f32, -Float32::INFINITY, 0.0_f32]) }

    # String vector parsing
    assert_eq(Querious::Vector.parse_vector_f64(" [ -1.5 , 0, 2.25e1 ] "), [-1.5, 0.0, 22.5], "parse_vector_f64")
    assert_eq(Querious::Vector.parse_vector_f32("[]"), [] of Float32, "parse_vector_f32 empty")
    assert_raises(ArgumentError, "invalid vector literal") { Querious::Vector.parse_vector_f64("[1.0, ]") }
  end

  # --------------------------------------------------------------------------
  # Section 2: Brute-Force Float64 k-NN Oracle vs Flat / HNSW / IVF / SQ8
  # --------------------------------------------------------------------------

  def self.validate_knn_indexes : Nil
    puts "[2/5] Validating FlatIndex, HnswIndex, IvfFlatIndex, ScalarQuantizedIndex vs Float64 brute-force oracle..."
    num_vecs = 800
    dims = 48
    clusters = 16
    num_queries = 30
    k = 10

    vectors = make_clustered_dataset(num_vecs, dims, clusters, seed: 1001_u64, spread: 0.25)
    queries = make_clustered_dataset(num_queries, dims, clusters, seed: 2002_u64, spread: 0.25)

    docs_f64 = Hash(Int64, Array(Float64)).new(initial_capacity: num_vecs)
    vectors.each_with_index { |v, i| docs_f64[i.to_i64] = v.map(&.to_f64) }
    queries_f64 = queries.map(&.map(&.to_f64))

    # 2a. FlatIndex across Cosine, L2, DotProduct, L1 -> exact 1.0 recall@10 and exact distances
    [
      Querious::Vector::Metric::Cosine,
      Querious::Vector::Metric::L2,
      Querious::Vector::Metric::DotProduct,
      Querious::Vector::Metric::L1,
    ].each do |metric|
      flat = Querious::Vector::FlatIndex.new(metric: metric)
      vectors.each_with_index { |v, i| flat.add(i.to_i64, v) }
      assert_eq(flat.size, num_vecs, "FlatIndex(#{metric}) size")
      assert_eq(flat.dimension, dims, "FlatIndex(#{metric}) dim")

      hits_matched = 0
      total_expected = 0
      queries.each_with_index do |q, qi|
        oracle = brute_force_knn(docs_f64, queries_f64[qi], metric, k)
        actual = flat.search(q, k)
        verify_knn_invariants(actual, docs_f64, queries_f64[qi], metric, k, 1e-4, "FlatIndex(#{metric}) q=#{qi}")

        oracle_ids = oracle.map(&.[0]).to_set
        actual.each { |id, _| hits_matched += 1 if oracle_ids.includes?(id) }
        total_expected += k

        # Exact distance parity on every rank (allows tie swaps within Float32 precision)
        k.times do |r|
          assert_close(actual[r][1], oracle[r][1], 1e-4, "FlatIndex(#{metric}) rank #{r} dist q=#{qi}")
        end
      end
      recall = hits_matched.to_f64 / total_expected.to_f64
      puts "    FlatIndex(#{metric}) recall@#{k} = #{recall.round(4)}"
      assert_true(recall >= 0.999, "FlatIndex(#{metric}) recall@#{k} must be 1.0, got #{recall}")
    end

    # 2b. HnswIndex across Cosine, L2, DotProduct, L1 -> high recall@10 (>= 0.92), exact distance & invariants
    [
      {Querious::Vector::Metric::Cosine, 0.95},
      {Querious::Vector::Metric::L2, 0.95},
      {Querious::Vector::Metric::DotProduct, 0.90},
      {Querious::Vector::Metric::L1, 0.92},
    ].each do |metric, min_recall|
      hnsw = Querious::Vector::HnswIndex.new(
        metric: metric,
        m: 16,
        ef_construction: 120,
        ef_search: 80,
        seed: 42_u64,
      )
      vectors.each_with_index { |v, i| hnsw.add(i.to_i64, v) }
      assert_eq(hnsw.size, num_vecs, "HnswIndex(#{metric}) size")
      assert_eq(hnsw.dimension, dims, "HnswIndex(#{metric}) dim")

      hits_matched = 0
      total_expected = 0
      queries.each_with_index do |q, qi|
        oracle = brute_force_knn(docs_f64, queries_f64[qi], metric, k)
        actual = hnsw.search(q, k)
        verify_knn_invariants(actual, docs_f64, queries_f64[qi], metric, k, 1e-4, "HnswIndex(#{metric}) q=#{qi}")

        oracle_ids = oracle.map(&.[0]).to_set
        actual.each { |id, _| hits_matched += 1 if oracle_ids.includes?(id) }
        total_expected += k
      end

      recall = hits_matched.to_f64 / total_expected.to_f64
      puts "    HnswIndex(#{metric}) recall@#{k} = #{recall.round(4)} (min #{min_recall})"
      assert_true(recall >= min_recall, "HnswIndex(#{metric}) recall@#{k} too low: #{recall} < #{min_recall}")
    end

    # 2c. HnswIndex deletes, updates, entry-point repair, compact!, and predicate filtering vs oracle
    mut_docs_f64 = docs_f64.dup
    mut_hnsw = Querious::Vector::HnswIndex.new(
      metric: Querious::Vector::Metric::L2,
      m: 16,
      ef_construction: 100,
      ef_search: 80,
      seed: 77_u64,
    )
    vectors.each_with_index { |v, i| mut_hnsw.add(i.to_i64, v) }

    # Delete 200 vectors (guaranteed to remove entry points and stress tombstones)
    200.times do |i|
      id = (i * 3).to_i64
      assert_true(mut_hnsw.delete(id), "delete existing id=#{id}")
      assert_true(!mut_hnsw.delete(id), "second delete id=#{id} returns false")
      mut_docs_f64.delete(id)
    end
    # Update 50 surviving vectors with fresh coordinates
    rng_upd = Random::PCG32.new(3003_u64)
    50.times do |i|
      id = (i * 3 + 1).to_i64
      new_v = random_vector_f32(rng_upd, dims, 1.0)
      mut_hnsw.add(id, new_v)
      mut_docs_f64[id] = new_v.map(&.to_f64)
    end
    assert_eq(mut_hnsw.size, 600, "HnswIndex post-delete/update size")

    # Verify recall BEFORE compact!
    pre_hits = 0
    15.times do |qi|
      oracle = brute_force_knn(mut_docs_f64, queries_f64[qi], Querious::Vector::Metric::L2, k)
      actual = mut_hnsw.search(queries[qi], k)
      verify_knn_invariants(actual, mut_docs_f64, queries_f64[qi], Querious::Vector::Metric::L2, k, 1e-4, "HnswIndex pre-compact q=#{qi}")
      oids = oracle.map(&.[0]).to_set
      actual.each { |id, _| pre_hits += 1 if oids.includes?(id) }
    end
    pre_recall = pre_hits.to_f64 / (15 * k).to_f64
    puts "    HnswIndex(L2) post-delete/update pre-compact recall@#{k} = #{pre_recall.round(4)}"
    assert_true(pre_recall >= 0.92, "HnswIndex pre-compact recall too low: #{pre_recall}")

    # Compact tombstones & verify recall AFTER compact!
    mut_hnsw.compact!
    assert_eq(mut_hnsw.size, 600, "HnswIndex post-compact live size")
    assert_eq(mut_hnsw.total_nodes, 600, "HnswIndex post-compact total_nodes reclaimed")

    post_hits = 0
    15.times do |qi|
      oracle = brute_force_knn(mut_docs_f64, queries_f64[qi], Querious::Vector::Metric::L2, k)
      actual = mut_hnsw.search(queries[qi], k)
      verify_knn_invariants(actual, mut_docs_f64, queries_f64[qi], Querious::Vector::Metric::L2, k, 1e-4, "HnswIndex post-compact q=#{qi}")
      oids = oracle.map(&.[0]).to_set
      actual.each { |id, _| post_hits += 1 if oids.includes?(id) }
    end
    post_recall = post_hits.to_f64 / (15 * k).to_f64
    puts "    HnswIndex(L2) post-compact recall@#{k} = #{post_recall.round(4)}"
    assert_true(post_recall >= 0.92, "HnswIndex post-compact recall too low: #{post_recall}")

    # Predicate filtering on compacted HnswIndex (15% selectivity: id % 7 == 0)
    filt_hits = 0
    15.times do |qi|
      oracle = brute_force_knn(mut_docs_f64, queries_f64[qi], Querious::Vector::Metric::L2, k) { |id| id % 7 == 0 }
      actual = mut_hnsw.search(queries[qi], k, ef: 100) { |id| id % 7 == 0 }
      verify_knn_invariants(actual, mut_docs_f64, queries_f64[qi], Querious::Vector::Metric::L2, k, 1e-4, "HnswIndex filtered q=#{qi}")
      actual.each { |id, _| assert_true(id % 7 == 0, "filtered hit id=#{id} violates predicate") }
      oids = oracle.map(&.[0]).to_set
      actual.each { |id, _| filt_hits += 1 if oids.includes?(id) }
    end
    filt_recall = filt_hits.to_f64 / (15 * k).to_f64
    puts "    HnswIndex(L2) filtered (1/7 selectivity) recall@#{k} = #{filt_recall.round(4)}"
    assert_true(filt_recall >= 0.90, "HnswIndex filtered recall too low: #{filt_recall}")

    # 2d. Hamming & Chebyshev on FlatIndex & HnswIndex
    disc_vecs = make_discrete_dataset(300, 24, seed: 4004_u64)
    disc_queries = make_discrete_dataset(15, 24, seed: 5005_u64)
    disc_f64 = Hash(Int64, Array(Float64)).new(initial_capacity: 300)
    disc_vecs.each_with_index { |v, i| disc_f64[i.to_i64] = v.map(&.to_f64) }

    [Querious::Vector::Metric::Hamming, Querious::Vector::Metric::Chebyshev].each do |metric|
      flat = Querious::Vector::FlatIndex.new(metric: metric)
      hnsw = Querious::Vector::HnswIndex.new(metric: metric, m: 16, ef_construction: 100, ef_search: 80, seed: 9_u64)
      disc_vecs.each_with_index do |v, i|
        flat.add(i.to_i64, v)
        hnsw.add(i.to_i64, v)
      end

      hnsw_hits = 0
      disc_queries.each_with_index do |q, qi|
        qf64 = q.map(&.to_f64)
        oracle = brute_force_knn(disc_f64, qf64, metric, k)
        flat_res = flat.search(q, k)
        hnsw_res = hnsw.search(q, k)
        verify_knn_invariants(flat_res, disc_f64, qf64, metric, k, 1e-5, "FlatIndex(#{metric}) q=#{qi}")
        verify_knn_invariants(hnsw_res, disc_f64, qf64, metric, k, 1e-5, "HnswIndex(#{metric}) q=#{qi}")
        # Note: discrete metrics have many exact distance ties; check worst distance at rank k-1 matches!
        assert_close(flat_res[k - 1][1], oracle[k - 1][1], 1e-5, "FlatIndex(#{metric}) kth dist")
        kth_oracle_dist = oracle[k - 1][1]
        hnsw_res.each { |_, d| hnsw_hits += 1 if d <= kth_oracle_dist + 1e-5 }
      end
      tie_recall = hnsw_hits.to_f64 / (disc_queries.size * k).to_f64
      puts "    HnswIndex(#{metric}) tie-aware recall@#{k} = #{tie_recall.round(4)}"
      assert_true(tie_recall >= 0.90, "HnswIndex(#{metric}) recall too low: #{tie_recall}")
    end

    # 2e. IvfFlatIndex across Cosine, L2, DotProduct (partial nprobe + full nprobe == 1.0 recall)
    [
      Querious::Vector::Metric::Cosine,
      Querious::Vector::Metric::L2,
      Querious::Vector::Metric::DotProduct,
    ].each do |metric|
      ivf = Querious::Vector::IvfFlatIndex.new(
        metric: metric,
        nlist: 16,
        nprobe: 6,
        max_kmeans_iters: 25,
        seed: 42_u64,
      )
      ivf.train(vectors)
      assert_true(ivf.trained?, "IvfFlatIndex(#{metric}) trained?")
      vectors.each_with_index { |v, i| ivf.add(i.to_i64, v) }
      assert_eq(ivf.size, num_vecs, "IvfFlatIndex(#{metric}) size")

      partial_hits = 0
      full_hits = 0
      queries.each_with_index do |q, qi|
        oracle = brute_force_knn(docs_f64, queries_f64[qi], metric, k)
        oracle_ids = oracle.map(&.[0]).to_set

        part_res = ivf.search(q, k)
        verify_knn_invariants(part_res, docs_f64, queries_f64[qi], metric, k, 1e-4, "IvfFlatIndex(#{metric}, nprobe=6) q=#{qi}")
        part_res.each { |id, _| partial_hits += 1 if oracle_ids.includes?(id) }

        full_res = ivf.search(q, k, nprobe: 16)
        verify_knn_invariants(full_res, docs_f64, queries_f64[qi], metric, k, 1e-4, "IvfFlatIndex(#{metric}, nprobe=16) q=#{qi}")
        full_res.each { |id, _| full_hits += 1 if oracle_ids.includes?(id) }
      end

      part_recall = partial_hits.to_f64 / (num_queries * k).to_f64
      full_recall = full_hits.to_f64 / (num_queries * k).to_f64
      puts "    IvfFlatIndex(#{metric}) recall@#{k} (nprobe=6/16) = #{part_recall.round(4)}, (nprobe=16/16) = #{full_recall.round(4)}"
      assert_true(part_recall >= 0.85, "IvfFlatIndex(#{metric}) partial recall too low: #{part_recall}")
      assert_true(full_recall >= 0.999, "IvfFlatIndex(#{metric}) full nprobe recall must be 1.0, got #{full_recall}")

      # Delete + filter check on IvfFlatIndex
      assert_true(ivf.delete(0_i64), "IvfFlatIndex delete 0")
      assert_true(!ivf.contains?(0_i64), "IvfFlatIndex contains? 0 false")
      filt = ivf.search(queries[0], 5, nprobe: 16) { |id| id.even? }
      assert_eq(filt.size, 5, "IvfFlatIndex filtered count")
      filt.each { |id, _| assert_true(id != 0_i64 && id.even?, "IvfFlatIndex filtered predicate") }
    end

    # 2f. ScalarQuantizedIndex (SQ8) across Cosine, L2, DotProduct
    [
      Querious::Vector::Metric::Cosine,
      Querious::Vector::Metric::L2,
      Querious::Vector::Metric::DotProduct,
    ].each do |metric|
      sq8 = Querious::Vector::ScalarQuantizedIndex.new(metric: metric)
      sq8.train(vectors)
      vectors.each_with_index { |v, i| sq8.add(i.to_i64, v) }
      assert_eq(sq8.size, num_vecs, "SQ8(#{metric}) size")
      assert_eq(sq8.memory_bytes, num_vecs.to_i64 * dims.to_i64, "SQ8(#{metric}) 4x compression footprint")

      sq_hits = 0
      queries.each_with_index do |q, qi|
        oracle = brute_force_knn(docs_f64, queries_f64[qi], metric, k)
        oracle_ids = oracle.map(&.[0]).to_set
        res = sq8.search(q, k)
        # Distances are quantized approximations so skip exact distance check, verify monotonicity & IDs
        verify_knn_invariants(res, docs_f64, queries_f64[qi], metric, k, nil, "SQ8(#{metric}) q=#{qi}")
        res.each { |id, _| sq_hits += 1 if oracle_ids.includes?(id) }
      end
      sq_recall = sq_hits.to_f64 / (num_queries * k).to_f64
      puts "    ScalarQuantizedIndex(#{metric}) recall@#{k} = #{sq_recall.round(4)}"
      assert_true(sq_recall >= 0.85, "SQ8(#{metric}) recall too low: #{sq_recall}")
    end

    # Verify SQ8 lazy auto-training (add before train)
    lazy_sq8 = Querious::Vector::ScalarQuantizedIndex.new(metric: Querious::Vector::Metric::L2)
    vectors[0, 100].each_with_index { |v, i| lazy_sq8.add(i.to_i64, v) }
    assert_true(!lazy_sq8.trained?, "SQ8 lazy not yet trained")
    lazy_res = lazy_sq8.search(vectors[10], 5)
    assert_true(lazy_sq8.trained?, "SQ8 lazy trained on first search")
    assert_eq(lazy_res.first[0], 10_i64, "SQ8 lazy exact self-match")
  end

  # --------------------------------------------------------------------------
  # Section 3: Persistence Round-Trip (IO & Disk File + CRC32 Tamper Check)
  # --------------------------------------------------------------------------

  def self.validate_persistence : Nil
    puts "[3/5] Validating HnswIndex persistence round-trip (IO + file + CRC32)..."
    vectors = make_clustered_dataset(400, 32, 10, seed: 6006_u64)
    queries = make_clustered_dataset(30, 32, 10, seed: 7007_u64)

    tmp_dir = File.join(Dir.tempdir, "querious_vector_interop_#{Process.pid}")
    Dir.mkdir_p(tmp_dir)
    begin
      [
        Querious::Vector::Metric::Cosine,
        Querious::Vector::Metric::L2,
        Querious::Vector::Metric::DotProduct,
      ].each do |metric|
        idx = Querious::Vector::HnswIndex.new(
          metric: metric,
          m: 12,
          ef_construction: 80,
          ef_search: 48,
          seed: 123_u64,
        )
        vectors.each_with_index { |v, i| idx.add(i.to_i64, v) }
        # Exercise persistence with tombstones present
        25.times { |i| idx.delete((i * 7).to_i64) }

        baseline = queries.map { |q| idx.search(q, 10) }

        # 3a. IO::Memory round-trip
        io = IO::Memory.new
        idx.save(io)
        bytes = io.to_slice.dup
        io.rewind
        from_io = Querious::Vector::HnswIndex.load(io)

        assert_eq(from_io.metric, metric, "persist IO metric")
        assert_eq(from_io.size, idx.size, "persist IO size")
        assert_eq(from_io.total_nodes, idx.total_nodes, "persist IO total_nodes")
        assert_eq(from_io.dimension, 32, "persist IO dim")
        assert_true(!from_io.contains?(0_i64), "persist IO tombstone preserved")
        assert_true(from_io.contains?(1_i64), "persist IO live id preserved")

        queries.each_with_index do |q, qi|
          reloaded = from_io.search(q, 10)
          assert_eq(reloaded.size, baseline[qi].size, "persist IO result size q=#{qi}")
          reloaded.each_with_index do |(id, dist), r|
            bid, bdist = baseline[qi][r]
            assert_eq(id, bid, "persist IO bit-exact id #{metric} q=#{qi} r=#{r}")
            assert_eq(dist.unsafe_as(UInt64), bdist.unsafe_as(UInt64), "persist IO bit-exact dist #{metric} q=#{qi} r=#{r}")
          end
        end

        # 3b. Disk file round-trip
        path = File.join(tmp_dir, "hnsw_#{metric.to_s.downcase}.qhns")
        idx.save(path)
        from_file = Querious::Vector::HnswIndex.load(path)
        queries.each_with_index do |q, qi|
          reloaded = from_file.search(q, 10)
          reloaded.each_with_index do |(id, dist), r|
            bid, bdist = baseline[qi][r]
            assert_eq(id, bid, "persist file bit-exact id #{metric} q=#{qi} r=#{r}")
            assert_eq(dist.unsafe_as(UInt64), bdist.unsafe_as(UInt64), "persist file bit-exact dist #{metric} q=#{qi} r=#{r}")
          end
        end

        # 3c. CRC32 corruption detection
        corrupted = bytes.dup
        corrupted[corrupted.size // 2] ^= 0x5A_u8
        assert_raises(Querious::Error, "CRC32 tamper check #{metric}") do
          Querious::Vector::HnswIndex.from_bytes(corrupted)
        end
      end
    ensure
      FileUtils.rm_rf(tmp_dir)
    end
  end

  # --------------------------------------------------------------------------
  # Section 4: Concurrency Stress (Parallel Readers + Concurrent Writers)
  # --------------------------------------------------------------------------

  def self.validate_concurrency : Nil
    puts "[4/5] Validating concurrent fiber reads & writes under ExecutionContext::Parallel..."
    vectors = make_clustered_dataset(500, 32, 10, seed: 8008_u64)
    queries = make_clustered_dataset(30, 32, 10, seed: 9009_u64)

    hnsw = Querious::Vector::HnswIndex.new(
      metric: Querious::Vector::Metric::Cosine,
      m: 12,
      ef_construction: 80,
      ef_search: 48,
      seed: 42_u64,
    )
    vectors.each_with_index { |v, i| hnsw.add(i.to_i64, v) }
    baseline = queries.map { |q| hnsw.search(q, 10) }

    ctx = Fiber::ExecutionContext::Parallel.new("vec-interop-stress", maximum: 4)

    # 4a. 8 parallel reader fibers must return bit-exact identical results to baseline
    read_ch = Channel(String?).new(8)
    8.times do |worker|
      ctx.spawn do
        err : String? = nil
        begin
          2.times do
            queries.each_with_index do |q, qi|
              res = hnsw.search(q, 10)
              if res != baseline[qi]
                err = "worker #{worker} query #{qi} mismatch: got #{res.first?} vs #{baseline[qi].first?}"
                break
              end
            end
            break if err
          end
        rescue ex
          err = "worker #{worker} exception: #{ex.message}"
        end
        read_ch.send(err)
      end
    end
    8.times do
      err = read_ch.receive
      assert_true(err.nil?, "parallel read stress failed: #{err}")
    end

    # 4b. Concurrent writers (inserting & deleting disjoint ID ranges) + concurrent readers
    mixed_ch = Channel(String?).new(6)
    4.times do |reader|
      ctx.spawn do
        err : String? = nil
        begin
          40.times do |iter|
            res = hnsw.search(queries[(reader * 7 + iter) % queries.size], 10)
            if res.size > 10
              err = "reader #{reader} got > 10 results"
              break
            end
            seen = Set(Int64).new
            prev = -Float64::INFINITY
            res.each do |id, dist|
              if seen.includes?(id) || !dist.finite? || dist < prev - 1e-9
                err = "reader #{reader} invalid result ordering/dup: id=#{id} dist=#{dist} prev=#{prev}"
                break
              end
              seen << id
              prev = dist
            end
            break if err
          end
        rescue ex
          err = "reader #{reader} exception: #{ex.message}"
        end
        mixed_ch.send(err)
      end
    end

    2.times do |writer|
      ctx.spawn do
        err : String? = nil
        begin
          base_id = (10_000 + writer * 1_000).to_i64
          40.times do |i|
            id = base_id + i.to_i64
            hnsw.add(id, vectors[(writer * 40 + i) % vectors.size])
            hnsw.delete(id) if i % 4 == 0 # delete 10 out of 40 -> +30 net per writer
          end
        rescue ex
          err = "writer #{writer} exception: #{ex.message}"
        end
        mixed_ch.send(err)
      end
    end
    6.times do
      err = mixed_ch.receive
      assert_true(err.nil?, "mixed read/write stress failed: #{err}")
    end

    # 500 initial + 2 writers * (40 added - 10 deleted) = 560 exact live vectors (no dropped inserts!)
    assert_eq(hnsw.size, 560, "no dropped vectors after concurrent writes")
    2.times do |writer|
      base_id = (10_000 + writer * 1_000).to_i64
      40.times do |i|
        id = base_id + i.to_i64
        if i % 4 == 0
          assert_true(!hnsw.contains?(id), "deleted concurrent id=#{id} absent")
        else
          assert_true(hnsw.contains?(id), "surviving concurrent id=#{id} present")
        end
      end
    end
  end

  # --------------------------------------------------------------------------
  # Section 5: MemoryPool Leak Checks & SQL UDF / VectorSearchTable Integration
  # --------------------------------------------------------------------------

  def self.validate_sql_and_memory_pool : Nil
    puts "[5/5] Validating SQL Vector UDFs, VectorSearchTable, and zero MemoryPool leaks..."
    pool = Querious::Columnar::MemoryPool.new
    begin
      env = Querious::RuntimeEnv.new(memory_pool: pool)
      session = Querious::Session.new(env)
      session.register_vector_functions

      rng = Random::PCG32.new(11111_u64)
      n_rows = 40
      dims = 16
      raw_vecs = Array(Array(Float32)?).new(n_rows) do |i|
        i % 8 == 7 ? nil : random_vector_f32(rng, dims, 2.0)
      end
      query_vec = random_vector_f32(rng, dims, 1.5)
      query_f64 = query_vec.map(&.to_f64)
      query_literal = "[#{query_vec.join(", ")}]"

      # 5a. SQL UDFs on ListArray(Float32) with NULLs compared against Float64 oracle
      schema = Querious::Columnar::Schema.new([
        Querious::Columnar::Field.new("id", Querious::Columnar::DataType.int64, nullable: false),
        Querious::Columnar::Field.new("emb", Querious::Columnar::DataType.list(Querious::Columnar::DataType.float32), nullable: true),
      ])
      ids_arr = Querious::Columnar::Int64Array.from_values(Array(Int64).new(n_rows, &.to_i64), pool: pool)
      emb_arr = Querious::Vector.float32_list_array(raw_vecs, pool: pool)
      batch = Querious::Columnar::RecordBatch.new(schema, [
        ids_arr.as(Querious::Columnar::ColumnArray),
        emb_arr.as(Querious::Columnar::ColumnArray),
      ])
      tbl = session.register_batches("vec_docs", schema, [batch])

      begin
        sql = <<-SQL
          SELECT
            id,
            cosine_distance(emb, '#{query_literal}') AS cos_d,
            l2_distance(emb, '#{query_literal}') AS l2_d,
            dot_product(emb, '#{query_literal}') AS dp,
            l1_distance(emb, '#{query_literal}') AS l1_d,
            hamming_distance(emb, '#{query_literal}') AS ham_d,
            chebyshev_distance(emb, '#{query_literal}') AS cheb_d,
            vector_norm(emb) AS vnorm,
            vector_dims(emb) AS vdims,
            vector_norm(vector_normalize(emb)) AS unit_norm
          FROM vec_docs
          ORDER BY id
        SQL
        res = session.collect(session.sql(sql))
        begin
          seen_rows = 0
          res.each do |rb|
            id_col = rb["id"].as(Querious::Columnar::Int64Array)
            cos_col = rb["cos_d"].as(Querious::Columnar::Float64Array)
            l2_col = rb["l2_d"].as(Querious::Columnar::Float64Array)
            dp_col = rb["dp"].as(Querious::Columnar::Float64Array)
            l1_col = rb["l1_d"].as(Querious::Columnar::Float64Array)
            ham_col = rb["ham_d"].as(Querious::Columnar::Float64Array)
            cheb_col = rb["cheb_d"].as(Querious::Columnar::Float64Array)
            norm_col = rb["vnorm"].as(Querious::Columnar::Float64Array)
            dims_col = rb["vdims"].as(Querious::Columnar::Int64Array)
            unorm_col = rb["unit_norm"].as(Querious::Columnar::Float64Array)

            rb.row_count.times do |r|
              id = id_col[r].not_nil!.to_i32
              seen_rows += 1
              if v = raw_vecs[id]
                vf64 = v.map(&.to_f64)
                assert_close(cos_col[r].not_nil!, ref_cosine_distance(vf64, query_f64), 1e-6, "SQL cosine row #{id}")
                assert_close(l2_col[r].not_nil!, ref_l2_distance(vf64, query_f64), 1e-5, "SQL l2 row #{id}")
                assert_close(dp_col[r].not_nil!, ref_dot(vf64, query_f64), 1e-5, "SQL dot row #{id}")
                assert_close(l1_col[r].not_nil!, ref_l1_distance(vf64, query_f64), 1e-5, "SQL l1 row #{id}")
                assert_close(ham_col[r].not_nil!, ref_hamming_distance(vf64, query_f64), 1e-6, "SQL hamming row #{id}")
                assert_close(cheb_col[r].not_nil!, ref_chebyshev_distance(vf64, query_f64), 1e-6, "SQL chebyshev row #{id}")
                assert_close(norm_col[r].not_nil!, ref_norm(vf64), 1e-5, "SQL norm row #{id}")
                assert_eq(dims_col[r], dims.to_i64, "SQL dims row #{id}")
                assert_close(unorm_col[r].not_nil!, 1.0, 1e-5, "SQL unit_norm row #{id}")
              else
                assert_true(cos_col[r].nil?, "SQL NULL cosine row #{id}")
                assert_true(l2_col[r].nil?, "SQL NULL l2 row #{id}")
                assert_true(dp_col[r].nil?, "SQL NULL dot row #{id}")
                assert_true(l1_col[r].nil?, "SQL NULL l1 row #{id}")
                assert_true(ham_col[r].nil?, "SQL NULL hamming row #{id}")
                assert_true(cheb_col[r].nil?, "SQL NULL chebyshev row #{id}")
                assert_true(norm_col[r].nil?, "SQL NULL norm row #{id}")
                assert_true(dims_col[r].nil?, "SQL NULL dims row #{id}")
                assert_true(unorm_col[r].nil?, "SQL NULL unit_norm row #{id}")
              end
            end
          end
          assert_eq(seen_rows, n_rows, "SQL UDF row count")
        ensure
          res.each(&.release)
        end

        # 5b. VectorSearchTable + SQL JOIN against vec_docs
        hnsw = Querious::Vector::HnswIndex.new(
          metric: Querious::Vector::Metric::Cosine,
          m: 12,
          ef_construction: 64,
          ef_search: 48,
          seed: 42_u64,
        )
        meta_labels = {} of Int64 => String
        raw_vecs.each_with_index do |v, i|
          next unless v
          hnsw.add(i.to_i64, v)
          meta_labels[i.to_i64] = "doc_#{i}"
        end

        expected_nn = hnsw.search(query_vec, 10)
        nn_tbl = Querious::Vector::VectorSearchTable.new(
          hnsw,
          query_vec,
          k: 10,
          metadata: {"label" => meta_labels},
        )
        session.register_table("nn_hits", nn_tbl)

        joined = session.collect(session.sql(<<-SQL))
          SELECT h.doc_id, h.distance, h.label, cosine_distance(d.emb, '#{query_literal}') AS sql_dist
          FROM nn_hits h
          JOIN vec_docs d ON h.doc_id = d.id
          ORDER BY distance
          LIMIT 5
        SQL
        begin
          out_ids = [] of Int64
          joined.each do |rb|
            id_c = rb["doc_id"].as(Querious::Columnar::Int64Array)
            d_c = rb["distance"].as(Querious::Columnar::Float64Array)
            l_c = rb["label"].as(Querious::Columnar::Utf8ViewArray)
            sd_c = rb["sql_dist"].as(Querious::Columnar::Float64Array)
            rb.row_count.times do |r|
              did = id_c[r].not_nil!
              out_ids << did
              assert_eq(l_c[r], "doc_#{did}", "VectorSearchTable metadata join")
              assert_close(d_c[r].not_nil!, sd_c[r].not_nil!, 1e-5, "VectorSearchTable vs SQL cosine_distance")
            end
          end
          assert_eq(out_ids, expected_nn[0, 5].map(&.[0]), "VectorSearchTable top-5 IDs")
        ensure
          joined.each(&.release)
        end
      ensure
        tbl.release
      end

      assert_eq(pool.used_bytes, 0_i64, "MemoryPool leaked bytes")
      assert_eq(pool.live_allocations, 0_i64, "MemoryPool leaked live allocations")
    ensure
      pool.trim_cache
    end
  end

  def self.run_all : Nil
    t0 = Time.instant
    validate_distance_kernels
    validate_knn_indexes
    validate_persistence
    validate_concurrency
    validate_sql_and_memory_pool
    elapsed = (Time.instant - t0).total_seconds.round(3)
    puts "PASS querious-vector interop validation (#{checks_passed} assertions in #{elapsed}s)"
  end
end

VectorOracleValidator.run_all
