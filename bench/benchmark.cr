require "json"
require "../src/queryflow-vector"

struct BenchResult
  include JSON::Serializable

  getter name : String
  getter iterations : Int32
  getter min_ms : Float64
  getter median_ms : Float64
  getter p95_ms : Float64
  getter ops_per_sec : Float64
  getter items_per_sec : Float64
  getter unit : String

  def initialize(
    @name : String,
    @iterations : Int32,
    @min_ms : Float64,
    @median_ms : Float64,
    @p95_ms : Float64,
    @ops_per_sec : Float64,
    @items_per_sec : Float64,
    @unit : String,
  )
  end
end

struct BenchReport
  include JSON::Serializable

  getter shard : String
  getter benchmarks : Array(BenchResult)

  def initialize(@shard : String, @benchmarks : Array(BenchResult))
  end
end

def run_bench(
  name : String,
  items_per_iter : Int64,
  unit : String,
  warmup : Int32 = 2,
  iterations : Int32 = 10,
  &
) : BenchResult
  warmup.times { yield }

  samples = Array(Float64).new(iterations)
  iterations.times do
    t0 = Time.instant
    yield
    samples << (Time.instant - t0).total_milliseconds
  end

  samples.sort!
  min_ms = samples.first
  median_ms = if samples.size.odd?
                samples[samples.size // 2]
              else
                (samples[samples.size // 2 - 1] + samples[samples.size // 2]) / 2.0
              end
  p95_idx = Math.min(samples.size - 1, ((samples.size - 1) * 0.95).ceil.to_i)
  p95_ms = samples[p95_idx]

  safe_median = median_ms > 0.0 ? median_ms : 1e-6
  ops_per_sec = 1000.0 / safe_median
  items_per_sec = items_per_iter.to_f64 * ops_per_sec

  BenchResult.new(
    name: name,
    iterations: iterations,
    min_ms: min_ms.round(3),
    median_ms: median_ms.round(3),
    p95_ms: p95_ms.round(3),
    ops_per_sec: ops_per_sec.round(1),
    items_per_sec: items_per_sec.round(1),
    unit: unit,
  )
end

def emit_report(report : BenchReport, json_mode : Bool) : Nil
  if json_mode
    puts report.to_json
  else
    puts "Benchmark Report: #{report.shard}"
    puts sprintf("%-36s %6s %10s %10s %10s %12s %16s %s",
      "Name", "Iters", "Min(ms)", "Med(ms)", "P95(ms)", "Ops/s", "Throughput", "Unit")
    puts "-" * 116
    report.benchmarks.each do |b|
      puts sprintf("%-36s %6d %10.3f %10.3f %10.3f %12.1f %16.1f %s",
        b.name, b.iterations, b.min_ms, b.median_ms, b.p95_ms, b.ops_per_sec, b.items_per_sec, b.unit)
    end
  end
end

def make_clustered_vectors(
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
    center = centers[i % clusters]
    Array(Float32).new(dims) do |d|
      (center[d].to_f64 + (rng.next_float - 0.5) * 0.35).to_f32
    end
  end
end

json_mode = ARGV.includes?("--json")
results = [] of BenchResult
sink = 0_i64

num_vecs = 2_000
dims = 128
vectors = make_clustered_vectors(num_vecs, dims, clusters: 24, seed: 101_u64)
queries = make_clustered_vectors(500, dims, clusters: 24, seed: 999_u64)

# --- 1. hnsw_insert_2k_128d ---
shared_index : QueryFlow::Vector::HnswIndex? = nil
results << run_bench("hnsw_insert_2k_128d", num_vecs.to_i64, "vecs/s", warmup: 2, iterations: 7) do
  index = QueryFlow::Vector::HnswIndex.new(
    metric: QueryFlow::Vector::Metric::Cosine,
    m: 8,
    ef_construction: 32,
    ef_search: 32,
    seed: 42_u64,
  )
  vectors.each_with_index do |vec, i|
    index.add(i.to_i64, vec)
  end
  raise "Expected #{num_vecs} vectors" unless index.size == num_vecs
  sink &+= index.size.to_i64
  shared_index = index
end

hnsw_index = shared_index.not_nil!

# --- 2. hnsw_knn_search_500 ---
results << run_bench("hnsw_knn_search_500", 500_i64, "queries/s", warmup: 2, iterations: 10) do
  acc = 0_i64
  queries.each do |q|
    hits = hnsw_index.search(q, 10)
    raise "Expected 10 neighbors" unless hits.size == 10
    acc += hits[0][0]
  end
  sink &+= acc
end

raise "Unexpected sink" if sink == -1_i64
emit_report(BenchReport.new("queryflow-vector", results), json_mode)
