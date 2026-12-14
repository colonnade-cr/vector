require "./spec_helper"

private def make_clustered_vectors(
  count : Int32,
  dims : Int32,
  clusters : Int32,
  seed : UInt64,
) : Array(Array(Float32))
  rng = Random::PCG32.new(seed)
  centers = Array(Array(Float32)).new(clusters) do
    Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
  end

  Array(Array(Float32)).new(count) do |i|
    if i < (count * 4) // 5
      center = centers[i % clusters]
      Array(Float32).new(dims) do |d|
        (center[d].to_f64 + (rng.next_float - 0.5) * 0.35).to_f32
      end
    else
      Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
    end
  end
end

private def brute_force_top_k(
  vectors : Array(Array(Float32)),
  query : Array(Float32),
  metric : Querious::Vector::Metric,
  k : Int32,
) : Array({Int64, Float64})
  scored = Array({Int64, Float64}).new(vectors.size) do |i|
    {i.to_i64, Querious::Vector.distance(metric, query, vectors[i])}
  end
  scored.sort! do |a, b|
    cmp = (a[1] <=> b[1]) || 0
    cmp != 0 ? cmp : a[0] <=> b[0]
  end
  scored.first(k)
end

describe Querious::Vector do
  describe "distance kernels" do
    it "computes exact dot_product, l2_squared, l2_distance, l1_distance, cosine_distance, norm, and normalize on Float32 and Float64" do
      # Length 7 exercises both the 4x unrolled loop and the scalar tail.
      a32 = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32, -1.0_f32, 0.5_f32, 2.5_f32]
      b32 = [2.0_f32, -1.0_f32, 0.0_f32, 4.0_f32, 3.0_f32, 1.5_f32, -0.5_f32]
      a64 = a32.map(&.to_f64)
      b64 = b32.map(&.to_f64)

      expected_dot = 1.0 * 2.0 + 2.0 * (-1.0) + 3.0 * 0.0 + 4.0 * 4.0 + (-1.0) * 3.0 + 0.5 * 1.5 + 2.5 * (-0.5)
      expected_l2_sq = (1.0 - 2.0) ** 2 + (2.0 + 1.0) ** 2 + 3.0 ** 2 + 0.0 ** 2 + (-1.0 - 3.0) ** 2 + (0.5 - 1.5) ** 2 + (2.5 + 0.5) ** 2
      expected_l1 = (1.0 - 2.0).abs + (2.0 + 1.0).abs + 3.0 + 0.0 + (-1.0 - 3.0).abs + (0.5 - 1.5).abs + (2.5 + 0.5).abs
      expected_norm_a = Math.sqrt(a64.sum { |x| x * x })
      expected_norm_b = Math.sqrt(b64.sum { |x| x * x })
      expected_cos_dist = 1.0 - (expected_dot / (expected_norm_a * expected_norm_b))

      s_a32 = Slice.new(a32.to_unsafe, a32.size)
      s_b32 = Slice.new(b32.to_unsafe, b32.size)
      s_a64 = Slice.new(a64.to_unsafe, a64.size)
      s_b64 = Slice.new(b64.to_unsafe, b64.size)

      Querious::Vector.dot_product(s_a32, s_b32).should be_close(expected_dot, 1e-6)
      Querious::Vector.dot_product(s_a64, s_b64).should be_close(expected_dot, 1e-12)
      Querious::Vector.dot_product(s_a32, s_b64).should be_close(expected_dot, 1e-6)

      Querious::Vector.l2_squared(s_a32, s_b32).should be_close(expected_l2_sq, 1e-6)
      Querious::Vector.l2_squared(s_a64, s_b64).should be_close(expected_l2_sq, 1e-12)
      Querious::Vector.l2_distance(s_a32, s_b32).should be_close(Math.sqrt(expected_l2_sq), 1e-6)
      Querious::Vector.l2_distance(s_a64, s_b64).should be_close(Math.sqrt(expected_l2_sq), 1e-12)

      Querious::Vector.l1_distance(s_a32, s_b32).should be_close(expected_l1, 1e-6)
      Querious::Vector.l1_distance(s_a64, s_b64).should be_close(expected_l1, 1e-12)

      Querious::Vector.cosine_distance(s_a32, s_b32).should be_close(expected_cos_dist, 1e-6)
      Querious::Vector.cosine_distance(s_a64, s_b64).should be_close(expected_cos_dist, 1e-12)

      Querious::Vector.norm(s_a32).should be_close(expected_norm_a, 1e-6)
      Querious::Vector.norm(s_a64).should be_close(expected_norm_a, 1e-12)

      unit = Querious::Vector.normalize(s_a32)
      unit.size.should eq(a32.size)
      Querious::Vector.norm(unit).should be_close(1.0, 1e-6)
      Querious::Vector.cosine_distance(unit, a32).should be_close(0.0, 1e-6)
    end

    it "handles identical, orthogonal, opposite, empty, and zero vectors cleanly" do
      x = [1.0_f32, 0.0_f32, 0.0_f32]
      y = [0.0_f32, 1.0_f32, 0.0_f32]
      neg_x = [-1.0_f32, 0.0_f32, 0.0_f32]
      zero = [0.0_f32, 0.0_f32, 0.0_f32]
      empty = [] of Float32

      Querious::Vector.cosine_distance(x, x).should be_close(0.0, 1e-12)
      Querious::Vector.cosine_distance(x, y).should be_close(1.0, 1e-12)
      Querious::Vector.cosine_distance(x, neg_x).should be_close(2.0, 1e-12)
      Querious::Vector.cosine_distance(x, zero).should eq(1.0)
      Querious::Vector.cosine_distance(empty, empty).should eq(1.0)
      Querious::Vector.l2_distance(empty, empty).should eq(0.0)
      Querious::Vector.l1_distance(empty, empty).should eq(0.0)
      Querious::Vector.dot_product(empty, empty).should eq(0.0)
      Querious::Vector.norm(empty).should eq(0.0)
      Querious::Vector.normalize(zero).should eq([0.0_f32, 0.0_f32, 0.0_f32])

      expect_raises(ArgumentError, /dimension mismatch/) do
        Querious::Vector.cosine_distance([1.0_f32, 2.0_f32], [1.0_f32])
      end
      expect_raises(ArgumentError, /dimension mismatch/) do
        Querious::Vector.l2_distance([1.0_f64, 2.0_f64], [1.0_f64, 2.0_f64, 3.0_f64])
      end
    end

    it "parses JSON/bracket vector strings and rejects invalid syntax" do
      Querious::Vector.parse_vector_f64("[0.1, -2.5, 3e-2]").should eq([0.1, -2.5, 0.03])
      Querious::Vector.parse_vector_f32("  [ 1, 2.5, -3.0 ]  ").should eq([1.0_f32, 2.5_f32, -3.0_f32])
      Querious::Vector.parse_vector_f64("[]").should eq([] of Float64)
      Querious::Vector.parse_vector_f64(" [  ] ").should eq([] of Float64)

      expect_raises(ArgumentError) { Querious::Vector.parse_vector_f64("0.1, 0.2") }
      expect_raises(ArgumentError) { Querious::Vector.parse_vector_f64("[1.0, ]") }
      expect_raises(ArgumentError) { Querious::Vector.parse_vector_f64("[1.0, nope]") }
    end
  end

  describe Querious::Vector::HnswIndex do
    it "achieves >95% top-10 recall on 500 clustered/random 32-dim vectors with Cosine metric" do
      vectors = make_clustered_vectors(500, 32, clusters: 12, seed: 101_u64)
      index = Querious::Vector::HnswIndex.new(
        metric: Querious::Vector::Metric::Cosine,
        m: 16,
        ef_construction: 120,
        ef_search: 64,
        seed: 42_u64
      )

      vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
      index.size.should eq(500)
      index.dimension.should eq(32)

      queries = make_clustered_vectors(30, 32, clusters: 12, seed: 999_u64)
      hits = 0
      total = 0

      queries.each do |q|
        exact = brute_force_top_k(vectors, q, Querious::Vector::Metric::Cosine, 10)
        approx = index.search(q, 10)
        approx.size.should eq(10)

        # Results must be sorted ascending by distance.
        (1...approx.size).each do |i|
          approx[i - 1][1].should be <= approx[i][1] + 1e-12
        end

        exact_ids = exact.map(&.[0]).to_set
        approx.each { |id, _| hits += 1 if exact_ids.includes?(id) }
        total += 10
      end

      recall = hits.to_f64 / total.to_f64
      recall.should be > 0.95
    end

    it "achieves >95% top-10 recall on 500 clustered/random 32-dim vectors with L2 metric" do
      vectors = make_clustered_vectors(500, 32, clusters: 10, seed: 202_u64)
      index = Querious::Vector::HnswIndex.new(
        metric: Querious::Vector::Metric::L2,
        m: 16,
        ef_construction: 120,
        ef_search: 64,
        seed: 7_u64
      )

      vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
      index.size.should eq(500)
      index.dimension.should eq(32)

      queries = make_clustered_vectors(30, 32, clusters: 10, seed: 777_u64)
      hits = 0
      total = 0

      queries.each do |q|
        exact = brute_force_top_k(vectors, q, Querious::Vector::Metric::L2, 10)
        approx = index.search(q, 10)
        approx.size.should eq(10)

        exact_ids = exact.map(&.[0]).to_set
        approx.each { |id, _| hits += 1 if exact_ids.includes?(id) }
        total += 10
      end

      recall = hits.to_f64 / total.to_f64
      recall.should be > 0.95
    end

    it "supports DotProduct and L1 metrics" do
      dot_idx = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::DotProduct, seed: 1_u64)
      dot_idx.add(1_i64, [1.0_f32, 0.0_f32])
      dot_idx.add(2_i64, [5.0_f32, 0.0_f32])
      dot_idx.add(3_i64, [-2.0_f32, 0.0_f32])

      dot_hits = dot_idx.search([1.0_f32, 0.0_f32], 3)
      dot_hits.map(&.[0]).should eq([2_i64, 1_i64, 3_i64])
      dot_hits[0][1].should be_close(-5.0, 1e-6)

      l1_idx = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::L1, seed: 1_u64)
      l1_idx.add(10_i64, [0.0_f32, 0.0_f32])
      l1_idx.add(20_i64, [1.0_f32, 1.0_f32])
      l1_idx.add(30_i64, [0.2_f32, 0.3_f32])

      l1_hits = l1_idx.search([0.0_f32, 0.0_f32], 2)
      l1_hits.map(&.[0]).should eq([10_i64, 30_i64])
      l1_hits[1][1].should be_close(0.5, 1e-6)
    end

    it "supports soft tombstone delete, replacement, and edge cases" do
      index = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::L2, seed: 11_u64)
      index.size.should eq(0)
      index.dimension.should be_nil
      index.search([1.0_f32, 0.0_f32], 5).should be_empty

      index.add(1_i64, [0.0_f32, 0.0_f32])
      index.add(2_i64, [0.1_f32, 0.0_f32])
      index.add(3_i64, [1.0_f32, 0.0_f32])
      index.add(4_i64, [2.0_f32, 0.0_f32])
      index.size.should eq(4)

      # Delete closest neighbor (id 1) and verify it is excluded from results.
      index.delete(1_i64).should be_true
      index.delete(1_i64).should be_false
      index.delete(999_i64).should be_false
      index.size.should eq(3)
      index.contains?(1_i64).should be_false

      hits = index.search([0.0_f32, 0.0_f32], 3)
      hits.map(&.[0]).should eq([2_i64, 3_i64, 4_i64])

      # Re-adding / updating an existing ID replaces the vector cleanly.
      index.add(4_i64, [0.01_f32, 0.0_f32])
      index.size.should eq(3)
      hits2 = index.search([0.0_f32, 0.0_f32], 2)
      hits2.map(&.[0]).should eq([4_i64, 2_i64])

      # Requesting more than size returns all live items.
      index.search([0.0_f32, 0.0_f32], 10).size.should eq(3)

      expect_raises(ArgumentError, /dimension mismatch/) do
        index.add(5_i64, [1.0_f32, 2.0_f32, 3.0_f32])
      end
      expect_raises(ArgumentError, /dimension mismatch/) do
        index.search([1.0_f32], 1)
      end
    end
  end

  describe "SQL Vector UDFs and VectorSearchTable" do
    it "runs SQL nearest-neighbor queries on ListArray(Float32) columns with zero leaks" do
      with_checked_pool do |pool|
        env = Querious::RuntimeEnv.new(memory_pool: pool)
        session = Querious::Session.new(env)
        session.register_vector_functions

        schema = Querious::Columnar::Schema.new([
          Querious::Columnar::Field.new("id", Querious::Columnar::DataType.int64, nullable: false),
          Querious::Columnar::Field.new("emb", Querious::Columnar::DataType.list(Querious::Columnar::DataType.float32), nullable: true),
        ])

        ids = Querious::Columnar::Int64Array.from_values([1_i64, 2_i64, 3_i64, 4_i64, 5_i64], pool: pool)
        embs = Querious::Vector.float32_list_array([
          [0.0_f32, 1.0_f32, 0.0_f32],  # orthogonal -> dist 1.0
          [1.0_f32, 0.0_f32, 0.0_f32],  # exact match -> dist 0.0
          [0.9_f32, 0.1_f32, 0.0_f32],  # very close -> dist ~0.006
          [-1.0_f32, 0.0_f32, 0.0_f32], # opposite -> dist 2.0
          [0.7_f32, 0.7_f32, 0.0_f32],  # 45 deg -> dist ~0.293
        ] of Array(Float32)?, pool: pool)

        batch = Querious::Columnar::RecordBatch.new(schema, [ids.as(Querious::Columnar::ColumnArray), embs.as(Querious::Columnar::ColumnArray)])
        table = session.register_batches("docs", schema, [batch])

        begin
          results = session.collect(
            session.sql("SELECT id, cosine_distance(emb, '[1.0, 0.0, 0.0]') AS dist FROM docs ORDER BY dist LIMIT 3")
          )
          begin
            out_ids = [] of Int64
            out_dists = [] of Float64
            results.each do |rb|
              id_col = rb[0].as(Querious::Columnar::Int64Array)
              dist_col = rb[1].as(Querious::Columnar::Float64Array)
              rb.row_count.times do |r|
                out_ids << id_col[r].not_nil!
                out_dists << dist_col[r].not_nil!
              end
            end

            out_ids.should eq([2_i64, 3_i64, 5_i64])
            out_dists[0].should be_close(0.0, 1e-6)
            out_dists[1].should be < 0.01
            out_dists[2].should be_close(1.0 - 1.0 / Math.sqrt(2.0), 1e-5)
          ensure
            results.each(&.release)
          end
        ensure
          table.release
        end
      end
    end

    it "evaluates all 6 SQL vector UDFs on string-encoded vector columns and handles NULLs cleanly" do
      with_checked_pool do |pool|
        env = Querious::RuntimeEnv.new(memory_pool: pool)
        session = Querious::Session.new(env)
        session.register_vector_functions

        schema = Querious::Columnar::Schema.new([
          Querious::Columnar::Field.new("id", Querious::Columnar::DataType.int64, nullable: false),
          Querious::Columnar::Field.new("emb", Querious::Columnar::DataType.utf8_view, nullable: true),
        ])

        ids = Querious::Columnar::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool)
        embs = Querious::Columnar::Utf8ViewArray.from_nullable([
          "[3.0, 4.0, 0.0]",
          "[1.0, 0.0, 0.0]",
          nil,
        ], pool: pool)

        batch = Querious::Columnar::RecordBatch.new(schema, [ids.as(Querious::Columnar::ColumnArray), embs.as(Querious::Columnar::ColumnArray)])
        table = session.register_batches("str_docs", schema, [batch])

        begin
          results = session.collect(
            session.sql(<<-SQL)
              SELECT
                id,
                cosine_distance(emb, '[1.0, 0.0, 0.0]') AS cos_d,
                l2_distance(emb, '[0.0, 0.0, 0.0]') AS l2_d,
                dot_product(emb, '[2.0, 1.0, 5.0]') AS dp,
                l1_distance(emb, '[1.0, 1.0, 1.0]') AS l1_d,
                vector_norm(emb) AS vnorm,
                vector_dims(emb) AS vdims
              FROM str_docs
              ORDER BY id
            SQL
          )
          begin
            results.size.should eq(1)
            rb = results[0]
            rb.row_count.should eq(3)

            cos_col = rb[1].as(Querious::Columnar::Float64Array)
            l2_col = rb[2].as(Querious::Columnar::Float64Array)
            dp_col = rb[3].as(Querious::Columnar::Float64Array)
            l1_col = rb[4].as(Querious::Columnar::Float64Array)
            norm_col = rb[5].as(Querious::Columnar::Float64Array)
            dims_col = rb[6].as(Querious::Columnar::Int64Array)

            # Row 0: [3, 4, 0]
            cos_col[0].not_nil!.should be_close(1.0 - 3.0 / 5.0, 1e-12)
            l2_col[0].not_nil!.should be_close(5.0, 1e-12)
            dp_col[0].not_nil!.should be_close(10.0, 1e-12)
            l1_col[0].not_nil!.should be_close(6.0, 1e-12)
            norm_col[0].not_nil!.should be_close(5.0, 1e-12)
            dims_col[0].should eq(3_i64)

            # Row 1: [1, 0, 0]
            cos_col[1].not_nil!.should be_close(0.0, 1e-12)
            l2_col[1].not_nil!.should be_close(1.0, 1e-12)
            dp_col[1].not_nil!.should be_close(2.0, 1e-12)
            l1_col[1].not_nil!.should be_close(2.0, 1e-12)
            norm_col[1].not_nil!.should be_close(1.0, 1e-12)
            dims_col[1].should eq(3_i64)

            # Row 2: NULL propagates cleanly across all 6 UDFs
            cos_col[2].should be_nil
            l2_col[2].should be_nil
            dp_col[2].should be_nil
            l1_col[2].should be_nil
            norm_col[2].should be_nil
            dims_col[2].should be_nil
          ensure
            results.each(&.release)
          end
        ensure
          table.release
        end
      end
    end

    it "supports direct UDF invocation with ConstantArray and ListArray(Float64)" do
      with_checked_pool do |pool|
        env = Querious::RuntimeEnv.new(memory_pool: pool)
        session = Querious::Session.new(env)
        session.register_vector_functions

        list_col = Querious::Vector.float64_list_array([
          [1.0, 0.0, 0.0],
          [0.0, 2.0, 0.0],
        ] of Array(Float64)?, pool: pool)
        lit_val = Querious::Columnar::Utf8ViewArray.from_values(["[1.0, 0.0, 0.0]"], pool: pool)
        const_col = Querious::Columnar::ConstantArray.new(lit_val, 2)

        begin
          udf = session.udf?("l2_distance").not_nil!
          out = udf.invoke([list_col.as(Querious::Columnar::ColumnArray), const_col.as(Querious::Columnar::ColumnArray)], pool)
          begin
            f64 = out.as(Querious::Columnar::Float64Array)
            f64[0].not_nil!.should be_close(0.0, 1e-12)
            f64[1].not_nil!.should be_close(Math.sqrt(5.0), 1e-12)
          ensure
            out.release
          end

          dims_udf = session.udf?("vector_dims").not_nil!
          dims_out = dims_udf.invoke([list_col.as(Querious::Columnar::ColumnArray)], pool)
          begin
            dims_out.as(Querious::Columnar::Int64Array).to_a.should eq([3_i64, 3_i64])
          ensure
            dims_out.release
          end
        ensure
          list_col.release
          const_col.release
        end
      end
    end

    it "queries and SQL-joins VectorSearchTable over an HnswIndex with zero leaks" do
      with_checked_pool do |pool|
        env = Querious::RuntimeEnv.new(memory_pool: pool)
        session = Querious::Session.new(env)
        session.register_vector_functions

        index = Querious::Vector::HnswIndex.new(
          metric: Querious::Vector::Metric::Cosine,
          m: 8,
          ef_construction: 64,
          ef_search: 32,
          seed: 42_u64
        )
        index.add(101_i64, [1.0_f32, 0.0_f32, 0.0_f32])
        index.add(102_i64, [0.95_f32, 0.31_f32, 0.0_f32])
        index.add(103_i64, [0.0_f32, 1.0_f32, 0.0_f32])
        index.add(104_i64, [0.99_f32, 0.14_f32, 0.0_f32])
        index.add(105_i64, [-1.0_f32, 0.0_f32, 0.0_f32])

        query = [1.0_f32, 0.0_f32, 0.0_f32]
        nn_table = Querious::Vector::VectorSearchTable.new(
          index,
          query,
          k: 5,
          metadata: {"tag" => {101_i64 => "exact", 102_i64 => "near", 104_i64 => "closer"}}
        )
        session.register_table("nn_hits", nn_table)

        # Register a relational docs table to test SQL JOIN against VectorSearchTable.
        docs_schema = Querious::Columnar::Schema.new([
          Querious::Columnar::Field.new("id", Querious::Columnar::DataType.int64, nullable: false),
          Querious::Columnar::Field.new("title", Querious::Columnar::DataType.utf8_view, nullable: false),
        ])
        doc_ids = Querious::Columnar::Int64Array.from_values([101_i64, 102_i64, 103_i64, 104_i64, 105_i64], pool: pool)
        doc_titles = Querious::Columnar::Utf8ViewArray.from_values([
          "Vector Kernels",
          "HNSW Graphs",
          "Streaming Windows",
          "SIMD Auto-Vectorization",
          "Unrelated Topic",
        ], pool: pool)
        docs_batch = Querious::Columnar::RecordBatch.new(docs_schema, [doc_ids.as(Querious::Columnar::ColumnArray), doc_titles.as(Querious::Columnar::ColumnArray)])
        docs_table = session.register_batches("docs", docs_schema, [docs_batch])

        begin
          # 1. Filtered scan directly on VectorSearchTable
          filtered = session.collect(
            session.sql("SELECT doc_id, distance, tag FROM nn_hits WHERE distance < 0.2 ORDER BY distance")
          )
          begin
            ids = [] of Int64
            tags = [] of String?
            filtered.each do |rb|
              id_col = rb[0].as(Querious::Columnar::Int64Array)
              dist_col = rb[1].as(Querious::Columnar::Float64Array)
              tag_col = rb[2].as(Querious::Columnar::Utf8ViewArray)
              rb.row_count.times do |r|
                ids << id_col[r].not_nil!
                dist_col[r].not_nil!.should be < 0.2
                tags << tag_col[r]
              end
            end
            ids.should eq([101_i64, 104_i64, 102_i64])
            tags.should eq(["exact", "closer", "near"])
          ensure
            filtered.each(&.release)
          end

          # 2. SQL JOIN between VectorSearchTable and relational docs table
          joined = session.collect(
            session.sql(<<-SQL)
              SELECT d.id, d.title, h.distance
              FROM nn_hits h
              JOIN docs d ON h.doc_id = d.id
              WHERE h.distance < 0.2
              ORDER BY distance
              LIMIT 2
            SQL
          )
          begin
            out_ids = [] of Int64
            out_titles = [] of String
            joined.each do |rb|
              id_col = rb[0].as(Querious::Columnar::Int64Array)
              title_col = rb[1].as(Querious::Columnar::Utf8ViewArray)
              rb.row_count.times do |r|
                out_ids << id_col[r].not_nil!
                out_titles << title_col[r].not_nil!
              end
            end
            out_ids.should eq([101_i64, 104_i64])
            out_titles.should eq(["Vector Kernels", "SIMD Auto-Vectorization"])
          ensure
            joined.each(&.release)
          end

          # 3. Projection pushdown + fetch limit on VectorSearchTable
          proj_only = session.collect(
            session.sql("SELECT doc_id FROM nn_hits LIMIT 2")
          )
          begin
            proj_ids = [] of Int64
            proj_only.each do |rb|
              rb.column_count.should eq(1)
              id_col = rb[0].as(Querious::Columnar::Int64Array)
              rb.row_count.times { |r| proj_ids << id_col[r].not_nil! }
            end
            proj_ids.should eq([101_i64, 104_i64])
          ensure
            proj_only.each(&.release)
          end
        ensure
          docs_table.release
        end
      end
    end
  end
end
