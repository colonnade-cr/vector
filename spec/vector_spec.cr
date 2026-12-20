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

  describe "Hardened HNSW concurrency, validation, compaction, filtering, persistence, Flat/SQ8/IVF, and new metrics" do
    it "rejects NaN and Infinity on add and search across all vector indexes" do
      nan_vec = [1.0_f32, Float32::NAN, 0.0_f32]
      inf_vec = [1.0_f32, Float32::INFINITY, 0.0_f32]
      good_vec = [1.0_f32, 0.0_f32, 0.0_f32]

      hnsw = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::L2)
      flat = Querious::Vector::FlatIndex.new(metric: Querious::Vector::Metric::L2)
      sq8 = Querious::Vector::ScalarQuantizedIndex.new(metric: Querious::Vector::Metric::L2)
      ivf = Querious::Vector::IvfFlatIndex.new(metric: Querious::Vector::Metric::L2, nlist: 2, nprobe: 2)

      [hnsw, flat, sq8, ivf].each do |idx|
        expect_raises(ArgumentError, /non-finite/) { idx.add(1_i64, nan_vec) }
        expect_raises(ArgumentError, /non-finite/) { idx.add(1_i64, inf_vec) }
        idx.add(1_i64, good_vec)
        expect_raises(ArgumentError, /non-finite/) { idx.search(nan_vec, 1) }
        expect_raises(ArgumentError, /non-finite/) { idx.search(inf_vec, 1) }
      end
    end

    it "handles concurrent multi-fiber HnswIndex#search reads and writes safely (parallel execution stress test)" do
      vectors = make_clustered_vectors(600, 32, clusters: 12, seed: 303_u64)
      queries = make_clustered_vectors(40, 32, clusters: 12, seed: 808_u64)

      index = Querious::Vector::HnswIndex.new(
        metric: Querious::Vector::Metric::Cosine,
        m: 12,
        ef_construction: 80,
        ef_search: 48,
        seed: 42_u64
      )
      vectors.each_with_index { |v, i| index.add(i.to_i64, v) }

      # Precompute exact single-thread baseline outputs for every query
      expected = queries.map { |q| index.search(q, 10) }

      # 1. Parallel concurrent readers must return bit-for-bit identical results!
      ctx = Fiber::ExecutionContext::Parallel.new("hnsw-read-stress", maximum: 4)
      done = Channel(Bool).new(8)
      8.times do |worker|
        ctx.spawn do
          ok = true
          queries.each_with_index do |q, qi|
            actual = index.search(q, 10)
            if actual.size != 10 || actual.map(&.[0]) != expected[qi].map(&.[0])
              ok = false
              break
            end
          end
          done.send(ok)
        end
      end
      8.times { done.receive.should be_true }

      # 2. Mixed concurrent readers + writer (adds + deletes) without races/crashes
      mixed_done = Channel(Nil).new(5)
      4.times do
        ctx.spawn do
          30.times do |i|
            res = index.search(queries[i % queries.size], 5)
            res.size.should be <= 5
          end
          mixed_done.send(nil)
        end
      end
      ctx.spawn do
        50.times do |i|
          id = (10_000 + i).to_i64
          index.add(id, vectors[i])
          index.delete(id) if i.even?
        end
        mixed_done.send(nil)
      end
      5.times { mixed_done.receive }
      index.size.should eq(625)
    end

    it "repairs deleted entry point and reclaims tombstones cleanly via HnswIndex#compact!" do
      vectors = make_clustered_vectors(200, 16, clusters: 6, seed: 55_u64)
      index = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::L2, m: 8, ef_construction: 64, ef_search: 40, seed: 7_u64)
      flat = Querious::Vector::FlatIndex.new(metric: Querious::Vector::Metric::L2)

      vectors.each_with_index do |v, i|
        index.add(i.to_i64, v)
        flat.add(i.to_i64, v)
      end

      # Delete 120 vectors (certainly deleting the entry point multiple times)
      120.times do |i|
        index.delete(i.to_i64).should be_true
        flat.delete(i.to_i64).should be_true
      end
      index.size.should eq(80)
      index.total_nodes.should eq(200)

      # Search still works after entry point deletion
      q = vectors[150]
      index.search(q, 5).first[0].should eq(150_i64)

      # Compact reclaims all 120 tombstones and preserves >95% recall@10
      index.compact!
      index.size.should eq(80)
      index.total_nodes.should eq(80)

      hits = 0
      total = 0
      20.times do |qi|
        qv = vectors[120 + qi * 3]
        exact = flat.search(qv, 10).map(&.[0]).to_set
        approx = index.search(qv, 10)
        approx.size.should eq(10)
        approx.each { |id, _| hits += 1 if exact.includes?(id) }
        total += 10
      end
      (hits.to_f64 / total.to_f64).should be > 0.95
    end

    it "supports predicate filtering on HnswIndex and VectorSearchTable with zero leaks" do
      vectors = make_clustered_vectors(300, 16, clusters: 8, seed: 91_u64)
      hnsw = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::Cosine, m: 12, ef_construction: 80, ef_search: 64, seed: 3_u64)
      flat = Querious::Vector::FlatIndex.new(metric: Querious::Vector::Metric::Cosine)

      vectors.each_with_index do |v, i|
        hnsw.add(i.to_i64, v)
        flat.add(i.to_i64, v)
      end

      # Selective 10% filter (id % 10 == 0)
      q = vectors[0]
      exact = flat.search(q, 10) { |id| id % 10 == 0 }
      approx = hnsw.search(q, 10) { |id| id % 10 == 0 }
      approx.size.should eq(10)
      approx.all? { |id, _| id % 10 == 0 }.should be_true
      overlap = approx.count { |id, _| exact.any? { |eid, _| eid == id } }
      (overlap.to_f64 / 10.0).should be >= 0.9

      # Filtered VectorSearchTable in SQL
      with_checked_pool do |pool|
        session = Querious::Session.new(Querious::RuntimeEnv.new(memory_pool: pool))
        tbl = Querious::Vector::VectorSearchTable.new(
          hnsw,
          q,
          k: 5,
          filter: ->(id : Int64) { id % 10 == 0 }
        )
        session.register_table("filtered_nn", tbl)
        res = session.collect(session.sql("SELECT doc_id FROM filtered_nn"))
        begin
          ids = res[0][0].as(Querious::Columnar::Int64Array).to_a.compact
          ids.size.should eq(5)
          ids.all? { |id| id % 10 == 0 }.should be_true
        ensure
          res.each(&.release)
        end
      end
    end

    it "round-trips HnswIndex via binary persistence (IO + file path) with CRC32 verification" do
      vectors = make_clustered_vectors(250, 24, clusters: 8, seed: 71_u64)
      index = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::Cosine, m: 12, ef_construction: 64, ef_search: 40, seed: 19_u64)
      vectors.each_with_index { |v, i| index.add(i.to_i64, v) }
      index.delete(5_i64)
      index.delete(10_i64)

      # IO round-trip
      io = IO::Memory.new
      index.save(io)
      raw = io.to_slice.dup
      io.rewind
      restored = Querious::Vector::HnswIndex.load(io)

      restored.size.should eq(index.size)
      restored.dimension.should eq(24)
      restored.metric.should eq(Querious::Vector::Metric::Cosine)
      restored.contains?(5_i64).should be_false
      restored.contains?(6_i64).should be_true

      10.times do |qi|
        q = vectors[qi * 17]
        restored.search(q, 10).should eq(index.search(q, 10))
      end

      # File path round-trip
      tmp_path = "/tmp/querious_hnsw_test_#{Process.pid}.qhns"
      begin
        index.save(tmp_path)
        from_file = Querious::Vector::HnswIndex.load(tmp_path)
        from_file.search(vectors[0], 10).should eq(index.search(vectors[0], 10))
      ensure
        File.delete?(tmp_path)
      end

      # CRC32 tamper detection
      raw[raw.size // 2] ^= 0xFF_u8
      expect_raises(Querious::Error, /CRC32/) do
        Querious::Vector::HnswIndex.from_bytes(raw)
      end
    end

    it "evaluates FlatIndex, ScalarQuantizedIndex (SQ8), and IvfFlatIndex recall@10 accurately" do
      vectors = make_clustered_vectors(500, 32, clusters: 12, seed: 404_u64)
      queries = make_clustered_vectors(25, 32, clusters: 12, seed: 505_u64)

      flat = Querious::Vector::FlatIndex.new(metric: Querious::Vector::Metric::Cosine)
      sq8 = Querious::Vector::ScalarQuantizedIndex.new(metric: Querious::Vector::Metric::Cosine)
      ivf = Querious::Vector::IvfFlatIndex.new(metric: Querious::Vector::Metric::Cosine, nlist: 16, nprobe: 8, seed: 42_u64)

      sq8.train(vectors)
      ivf.train(vectors)
      vectors.each_with_index do |v, i|
        flat.add(i.to_i64, v)
        sq8.add(i.to_i64, v)
        ivf.add(i.to_i64, v)
      end

      flat.size.should eq(500)
      sq8.size.should eq(500)
      sq8.memory_bytes.should eq(500_i64 * 32_i64) # 1 byte/dim (4x compression vs Float32!)
      ivf.size.should eq(500)
      ivf.trained?.should be_true

      sq8_hits = 0
      ivf_hits = 0
      ivf_exact_hits = 0
      total = 0

      queries.each do |q|
        exact_ids = flat.search(q, 10).map(&.[0]).to_set
        sq8.search(q, 10).each { |id, _| sq8_hits += 1 if exact_ids.includes?(id) }
        ivf.search(q, 10).each { |id, _| ivf_hits += 1 if exact_ids.includes?(id) }
        ivf.search(q, 10, nprobe: 16).each { |id, _| ivf_exact_hits += 1 if exact_ids.includes?(id) }
        total += 10
      end

      (sq8_hits.to_f64 / total.to_f64).should be > 0.90
      (ivf_hits.to_f64 / total.to_f64).should be >= 0.90
      (ivf_exact_hits.to_f64 / total.to_f64).should eq(1.0)

      # Verify deletion works on FlatIndex, SQ8, and IVF
      flat.delete(0_i64).should be_true
      sq8.delete(0_i64).should be_true
      ivf.delete(0_i64).should be_true
      flat.contains?(0_i64).should be_false
      sq8.contains?(0_i64).should be_false
      ivf.contains?(0_i64).should be_false
    end

    it "assigns IvfFlatIndex DotProduct vectors to L2 Voronoi centroids for accurate partial-nprobe MIPS" do
      # Cluster A has large norm around [3.0, 0.0], Cluster B has smaller norm around [0.25, 0.8].
      # Assigning by -dot_product would misassign cluster B points into cluster A;
      # L2 Voronoi assignment keeps each cluster intact so probing 1 cell for [0.0, 1.0] finds Cluster B.
      cluster_a = Array(Array(Float32)).new(20) { |i| [3.0_f32 + i * 0.01_f32, 0.0_f32] }
      cluster_b = Array(Array(Float32)).new(20) { |i| [0.25_f32, 0.8_f32 + i * 0.01_f32] }
      all_vecs = cluster_a + cluster_b

      ivf = Querious::Vector::IvfFlatIndex.new(
        metric: Querious::Vector::Metric::DotProduct,
        nlist: 2,
        nprobe: 1,
        seed: 42_u64,
      )
      ivf.train(all_vecs)
      all_vecs.each_with_index { |v, i| ivf.add(i.to_i64, v) }

      hits = ivf.search([0.0_f32, 1.0_f32], 5, nprobe: 1)
      hits.size.should eq(5)
      hits.map(&.[0]).should eq([39_i64, 38_i64, 37_i64, 36_i64, 35_i64])
    end

    it "supports Hamming and Chebyshev metrics and vector_normalize SQL UDF with zero leaks" do
      a = [1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32]
      b = [1.0_f32, 1.0_f32, 0.0_f32, 0.0_f32]
      Querious::Vector.hamming_distance(a, b).should eq(2.0)

      c = [1.0_f32, -5.0_f32, 2.0_f32]
      d = [2.0_f32, 3.0_f32, 0.0_f32]
      Querious::Vector.chebyshev_distance(c, d).should be_close(8.0, 1e-6)

      # HnswIndex with Hamming & Chebyshev metrics
      ham_idx = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::Hamming, seed: 1_u64)
      ham_idx.add(1_i64, [1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32])
      ham_idx.add(2_i64, [1.0_f32, 1.0_f32, 1.0_f32, 0.0_f32])
      ham_idx.add(3_i64, [0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32])
      ham_idx.search([1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32], 3).map(&.[0]).should eq([1_i64, 2_i64, 3_i64])

      cheb_idx = Querious::Vector::HnswIndex.new(metric: Querious::Vector::Metric::Chebyshev, seed: 1_u64)
      cheb_idx.add(1_i64, [0.0_f32, 0.0_f32])
      cheb_idx.add(2_i64, [1.0_f32, 1.0_f32])
      cheb_idx.add(3_i64, [0.0_f32, 5.0_f32])
      cheb_res = cheb_idx.search([0.0_f32, 0.0_f32], 3)
      cheb_res.map(&.[0]).should eq([1_i64, 2_i64, 3_i64])
      cheb_res[1][1].should be_close(1.0, 1e-6)
      cheb_res[2][1].should be_close(5.0, 1e-6)

      # SQL UDFs: hamming_distance, chebyshev_distance, vector_normalize
      with_checked_pool do |pool|
        session = Querious::Session.new(Querious::RuntimeEnv.new(memory_pool: pool))
        session.register_vector_functions

        schema = Querious::Columnar::Schema.new([
          Querious::Columnar::Field.new("id", Querious::Columnar::DataType.int64, nullable: false),
          Querious::Columnar::Field.new("v", Querious::Columnar::DataType.utf8_view, nullable: true),
        ])
        ids = Querious::Columnar::Int64Array.from_values([1_i64, 2_i64], pool: pool)
        vs = Querious::Columnar::Utf8ViewArray.from_nullable(["[3.0, 4.0, 0.0]", nil], pool: pool)
        batch = Querious::Columnar::RecordBatch.new(schema, [ids.as(Querious::Columnar::ColumnArray), vs.as(Querious::Columnar::ColumnArray)])
        tbl = session.register_batches("vec_ext", schema, [batch])
        begin
          res = session.collect(session.sql(<<-SQL))
            SELECT
              hamming_distance(v, '[3.0, 0.0, 1.0]') AS hd,
              chebyshev_distance(v, '[1.0, 1.0, 1.0]') AS cd,
              vector_norm(vector_normalize(v)) AS norm_unit,
              dot_product(vector_normalize(v), '[1.0, 0.0, 0.0]') AS cos_x
            FROM vec_ext
            ORDER BY id
          SQL
          begin
            r = res[0]
            r["hd"].as(Querious::Columnar::Float64Array)[0].not_nil!.should be_close(2.0, 1e-9)
            r["hd"].as(Querious::Columnar::Float64Array)[1].should be_nil
            r["cd"].as(Querious::Columnar::Float64Array)[0].not_nil!.should be_close(3.0, 1e-9)
            r["cd"].as(Querious::Columnar::Float64Array)[1].should be_nil
            r["norm_unit"].as(Querious::Columnar::Float64Array)[0].not_nil!.should be_close(1.0, 1e-6)
            r["norm_unit"].as(Querious::Columnar::Float64Array)[1].should be_nil
            r["cos_x"].as(Querious::Columnar::Float64Array)[0].not_nil!.should be_close(0.6, 1e-6)
          ensure
            res.each(&.release)
          end
        ensure
          tbl.release
        end
      end
    end
  end
end
