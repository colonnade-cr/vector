require "querious-engine"
require "./distance"

module Querious
  module Vector
    # Pure-Crystal multi-layer Hierarchical Navigable Small World (HNSW)
    # approximate nearest-neighbor index (Malkov & Yashunin, 2018).
    #
    # Supports `Cosine`, `L2`, `DotProduct`, and `L1` metrics, heuristic
    # neighbor diversification, deterministic RNG seeding, and soft-tombstone
    # deletions (`#delete`) that preserve graph connectivity.
    class HnswIndex
      private struct Candidate
        include Comparable(Candidate)

        getter dist : Float64
        getter node : Int32

        def initialize(@dist : Float64, @node : Int32)
        end

        def <=>(other : Candidate) : Int32
          cmp = (@dist <=> other.dist) || (@dist.nan? ? (other.dist.nan? ? 0 : 1) : -1)
          return cmp if cmp != 0
          @node <=> other.node
        end
      end

      # Lightweight binary min-heap keyed by `Candidate#dist` (smallest on top).
      private class MinHeap
        @data : Array(Candidate)

        def initialize(initial_capacity : Int32 = 32)
          @data = Array(Candidate).new(initial_capacity)
        end

        def size : Int32
          @data.size
        end

        def empty? : Bool
          @data.empty?
        end

        def peek : Candidate
          @data[0]
        end

        def push(item : Candidate) : Nil
          @data << item
          sift_up(@data.size - 1)
        end

        def pop : Candidate
          top = @data[0]
          last = @data.pop
          unless @data.empty?
            @data[0] = last
            sift_down(0)
          end
          top
        end

        private def sift_up(idx : Int32) : Nil
          while idx > 0
            parent = (idx - 1) >> 1
            if @data[idx].dist < @data[parent].dist
              @data.swap(idx, parent)
              idx = parent
            else
              break
            end
          end
        end

        private def sift_down(idx : Int32) : Nil
          n = @data.size
          loop do
            left = (idx << 1) + 1
            break if left >= n
            smallest = left
            right = left + 1
            if right < n && @data[right].dist < @data[left].dist
              smallest = right
            end
            if @data[smallest].dist < @data[idx].dist
              @data.swap(idx, smallest)
              idx = smallest
            else
              break
            end
          end
        end
      end

      # Lightweight binary max-heap keyed by `Candidate#dist` (largest on top).
      private class MaxHeap
        @data : Array(Candidate)

        def initialize(initial_capacity : Int32 = 32)
          @data = Array(Candidate).new(initial_capacity)
        end

        def size : Int32
          @data.size
        end

        def empty? : Bool
          @data.empty?
        end

        def peek : Candidate
          @data[0]
        end

        def push(item : Candidate) : Nil
          @data << item
          sift_up(@data.size - 1)
        end

        def pop : Candidate
          top = @data[0]
          last = @data.pop
          unless @data.empty?
            @data[0] = last
            sift_down(0)
          end
          top
        end

        def to_sorted_array : Array(Candidate)
          arr = @data.dup
          arr.sort!
          arr
        end

        private def sift_up(idx : Int32) : Nil
          while idx > 0
            parent = (idx - 1) >> 1
            if @data[idx].dist > @data[parent].dist
              @data.swap(idx, parent)
              idx = parent
            else
              break
            end
          end
        end

        private def sift_down(idx : Int32) : Nil
          n = @data.size
          loop do
            left = (idx << 1) + 1
            break if left >= n
            largest = left
            right = left + 1
            if right < n && @data[right].dist > @data[left].dist
              largest = right
            end
            if @data[largest].dist > @data[idx].dist
              @data.swap(idx, largest)
              idx = largest
            else
              break
            end
          end
        end
      end

      getter metric : Metric
      getter m : Int32
      getter m_max0 : Int32
      getter ef_construction : Int32
      property ef_search : Int32
      getter dimension : Int32?

      @m_l : Float64
      @rng : Random::PCG32
      @id_to_node : Hash(Int64, Int32)
      @node_ids : Array(Int64)
      @deleted : Array(Bool)
      @live_count : Int32 = 0
      @vec_data : Array(Float32)
      @neighbors : Array(Array(Array(Int32)))
      @entry_point : Int32 = -1
      @max_level : Int32 = -1

      def initialize(
        @metric : Metric = Metric::Cosine,
        @m : Int32 = 16,
        @ef_construction : Int32 = 100,
        @ef_search : Int32 = 50,
        seed : UInt64 = 42_u64,
      )
        raise ArgumentError.new("HNSW m must be >= 2, got #{@m}") if @m < 2
        raise ArgumentError.new("HNSW ef_construction must be >= 1, got #{@ef_construction}") if @ef_construction < 1
        raise ArgumentError.new("HNSW ef_search must be >= 1, got #{@ef_search}") if @ef_search < 1

        @m_max0 = @m * 2
        @m_l = 1.0 / Math.log(@m.to_f64)
        @rng = Random::PCG32.new(seed)
        @id_to_node = {} of Int64 => Int32
        @node_ids = [] of Int64
        @deleted = [] of Bool
        @vec_data = [] of Float32
        @neighbors = [] of Array(Array(Int32))
        @dimension = nil
      end

      # Number of active (non-deleted) vectors currently indexed.
      def size : Int32
        @live_count
      end

      def empty? : Bool
        @live_count == 0
      end

      def contains?(id : Int64) : Bool
        @id_to_node.has_key?(id)
      end

      # Inserts (or replaces) a vector under `id`.
      def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
        slice = vector.is_a?(Slice(Float32)) ? vector : Slice.new(vector.to_unsafe, vector.size)
        raise ArgumentError.new("Cannot insert an empty vector into HnswIndex") if slice.empty?

        if dim = @dimension
          unless slice.size == dim
            raise ArgumentError.new("Vector dimension mismatch: expected #{dim}, got #{slice.size}")
          end
        else
          @dimension = slice.size
        end

        # If replacing an existing ID, tombstone the previous node first.
        if old_node = @id_to_node[id]?
          unless @deleted[old_node]
            @deleted[old_node] = true
            @live_count -= 1
          end
        end

        new_node = @node_ids.size
        node_level = sample_level

        @node_ids << id
        @deleted << false
        @id_to_node[id] = new_node
        @live_count += 1

        slice.each { |v| @vec_data << v }
        @neighbors << Array(Array(Int32)).new(node_level + 1) { [] of Int32 }

        if @entry_point < 0
          @entry_point = new_node
          @max_level = node_level
          return
        end

        curr = @entry_point
        curr_dist = distance_to_node(slice, curr)

        # Phase 1: greedy descent on upper layers above `node_level`.
        lc = @max_level
        while lc > node_level
          curr, curr_dist = greedy_search_layer(slice, curr, curr_dist, lc)
          lc -= 1
        end

        # Phase 2: beam search & bidirectional linking from min(node_level, max_level) down to 0.
        top_connect = Math.min(node_level, @max_level)
        lc = top_connect
        while lc >= 0
          candidates = search_layer(slice, curr, @ef_construction, lc)
          max_m = lc == 0 ? @m_max0 : @m
          selected = select_neighbors_heuristic(candidates, max_m)
          @neighbors[new_node][lc] = selected

          selected.each do |nb|
            nb_edges = @neighbors[nb][lc]
            nb_edges << new_node
            if nb_edges.size > max_m
              @neighbors[nb][lc] = shrink_neighbors(nb, nb_edges, max_m)
            end
          end

          unless candidates.empty?
            curr = candidates[0].node
            curr_dist = candidates[0].dist
          end
          lc -= 1
        end

        if node_level > @max_level
          @entry_point = new_node
          @max_level = node_level
        end
      end

      # Soft-deletes `id` via tombstone exclusion so graph connectivity stays intact.
      # Returns `true` if `id` existed and was removed, `false` otherwise.
      def delete(id : Int64) : Bool
        node = @id_to_node.delete(id)
        return false unless node
        unless @deleted[node]
          @deleted[node] = true
          @live_count -= 1
        end
        true
      end

      # Searches for the top-`k` nearest active neighbors to `query`, returning
      # `{id, distance}` tuples sorted ascending by distance.
      def search(
        query : Array(Float32) | Slice(Float32),
        k : Int32,
        ef : Int32? = nil,
      ) : Array({Int64, Float64})
        return [] of {Int64, Float64} if k <= 0 || @live_count == 0 || @entry_point < 0

        slice = query.is_a?(Slice(Float32)) ? query : Slice.new(query.to_unsafe, query.size)
        if dim = @dimension
          unless slice.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{slice.size}")
          end
        end

        target_k = Math.min(k, @live_count)
        deleted_count = @node_ids.size - @live_count
        ef_val = Math.max(ef || @ef_search, target_k)
        if deleted_count > 0
          ef_val = Math.min(@node_ids.size, ef_val + deleted_count)
        end

        curr = @entry_point
        curr_dist = distance_to_node(slice, curr)

        lc = @max_level
        while lc > 0
          curr, curr_dist = greedy_search_layer(slice, curr, curr_dist, lc)
          lc -= 1
        end

        candidates = search_layer(slice, curr, ef_val, 0)

        results = Array({Int64, Float64}).new(target_k)
        candidates.each do |cand|
          next if @deleted[cand.node]
          results << {@node_ids[cand.node], cand.dist}
          break if results.size >= target_k
        end
        results
      end

      @[AlwaysInline]
      private def sample_level : Int32
        u = @rng.next_float
        u = 1e-12 if u < 1e-12
        (-Math.log(u) * @m_l).to_i32
      end

      @[AlwaysInline]
      private def node_vector(node : Int32) : Slice(Float32)
        dim = @dimension.not_nil!
        Slice.new(@vec_data.to_unsafe + node * dim, dim)
      end

      @[AlwaysInline]
      private def distance_to_node(query : Slice(Float32), node : Int32) : Float64
        Vector.distance(@metric, query, node_vector(node))
      end

      @[AlwaysInline]
      private def distance_between_nodes(a : Int32, b : Int32) : Float64
        Vector.distance(@metric, node_vector(a), node_vector(b))
      end

      private def greedy_search_layer(
        query : Slice(Float32),
        entry : Int32,
        entry_dist : Float64,
        level : Int32,
      ) : {Int32, Float64}
        curr = entry
        curr_dist = entry_dist
        loop do
          improved = false
          @neighbors[curr][level].each do |nb|
            d = distance_to_node(query, nb)
            if d < curr_dist
              curr = nb
              curr_dist = d
              improved = true
            end
          end
          break unless improved
        end
        {curr, curr_dist}
      end

      private def search_layer(
        query : Slice(Float32),
        entry : Int32,
        ef : Int32,
        level : Int32,
      ) : Array(Candidate)
        total_nodes = @node_ids.size
        words = (total_nodes + 63) >> 6
        visited = Array(UInt64).new(words, 0_u64)
        visited[entry >> 6] |= (1_u64 << (entry & 63))

        entry_dist = distance_to_node(query, entry)
        entry_cand = Candidate.new(entry_dist, entry)

        candidates = MinHeap.new(ef)
        results = MaxHeap.new(ef + 1)
        candidates.push(entry_cand)
        results.push(entry_cand)

        while !candidates.empty?
          c = candidates.pop
          if results.size >= ef && c.dist > results.peek.dist
            break
          end

          @neighbors[c.node][level].each do |nb|
            word_idx = nb >> 6
            bit_mask = 1_u64 << (nb & 63)
            next if (visited[word_idx] & bit_mask) != 0_u64
            visited[word_idx] |= bit_mask

            d = distance_to_node(query, nb)
            if results.size < ef || d < results.peek.dist
              cand = Candidate.new(d, nb)
              candidates.push(cand)
              results.push(cand)
              results.pop if results.size > ef
            end
          end
        end

        results.to_sorted_array
      end

      # Algorithm 4 (SELECT-NEIGHBORS-HEURISTIC) with `keepPrunedConnections = true`
      # for strong recall on clustered vector distributions.
      private def select_neighbors_heuristic(
        sorted_candidates : Array(Candidate),
        max_m : Int32,
      ) : Array(Int32)
        selected = Array(Int32).new(Math.min(max_m, sorted_candidates.size))
        discarded = [] of Int32

        sorted_candidates.each do |cand|
          break if selected.size >= max_m

          good = true
          selected.each do |sel|
            if distance_between_nodes(cand.node, sel) < cand.dist
              good = false
              break
            end
          end

          if good
            selected << cand.node
          else
            discarded << cand.node
          end
        end

        idx = 0
        while selected.size < max_m && idx < discarded.size
          selected << discarded[idx]
          idx += 1
        end

        selected
      end

      private def shrink_neighbors(node : Int32, neighbors : Array(Int32), max_m : Int32) : Array(Int32)
        cands = Array(Candidate).new(neighbors.size) do |i|
          nb = neighbors[i]
          Candidate.new(distance_between_nodes(node, nb), nb)
        end
        cands.sort!
        select_neighbors_heuristic(cands, max_m)
      end
    end

    # `TableProvider` wrapping an `HnswIndex` + query vector + `k` (and optional
    # string metadata columns), exposing HNSW nearest-neighbor results directly
    # as a SQL-queryable / joinable table.
    #
    # Default schema: `(doc_id: Int64, distance: Float64[, meta_col: Utf8View?, ...])`.
    class VectorSearchTable
      include TableProvider

      getter index : HnswIndex
      getter query : Array(Float32)
      getter k : Int32
      getter ef : Int32?
      getter id_column : String
      getter distance_column : String
      getter schema : Columnar::Schema

      @metadata_names : Array(String)
      @metadata_maps : Array(Hash(Int64, String))

      def initialize(
        @index : HnswIndex,
        query : Array(Float32) | Slice(Float32),
        @k : Int32,
        @ef : Int32? = nil,
        @id_column : String = "doc_id",
        @distance_column : String = "distance",
        metadata : Hash(String, Hash(Int64, String))? = nil,
      )
        raise ArgumentError.new("VectorSearchTable k must be >= 0, got #{@k}") if @k < 0
        @query = query.is_a?(Array(Float32)) ? query.dup : query.to_a

        fields = [
          Columnar::Field.new(@id_column, Columnar::DataType.int64, nullable: false),
          Columnar::Field.new(@distance_column, Columnar::DataType.float64, nullable: false),
        ]

        @metadata_names = [] of String
        @metadata_maps = [] of Hash(Int64, String)
        if meta = metadata
          meta.each do |col_name, lookup|
            @metadata_names << col_name
            @metadata_maps << lookup
            fields << Columnar::Field.new(col_name, Columnar::DataType.utf8_view, nullable: true)
          end
        end

        @schema = Columnar::Schema.new(fields)
      end

      def boundedness : Boundedness
        Boundedness::Bounded
      end

      def scan(
        projection : Array(Int32)?,
        filters : Array(LogicalExpr),
        fetch : Int64?,
      ) : ExecutionPlan
        VectorSearchExec.new(
          @index,
          @query,
          @k,
          @ef,
          @schema,
          @metadata_maps,
          projection,
          fetch
        )
      end

      # Physical execution plan for `VectorSearchTable`.
      class VectorSearchExec < ExecutionPlan
        getter schema : Columnar::Schema
        getter projection : Array(Int32)?
        getter fetch : Int64?

        @index : HnswIndex
        @query : Array(Float32)
        @k : Int32
        @ef : Int32?
        @full_schema : Columnar::Schema
        @metadata_maps : Array(Hash(Int64, String))

        def initialize(
          @index : HnswIndex,
          @query : Array(Float32),
          @k : Int32,
          @ef : Int32?,
          @full_schema : Columnar::Schema,
          @metadata_maps : Array(Hash(Int64, String)),
          @projection : Array(Int32)? = nil,
          @fetch : Int64? = nil,
        )
          @schema = if proj = @projection
                      @full_schema.project(proj)
                    else
                      @full_schema
                    end
        end

        def boundedness : Boundedness
          Boundedness::Bounded
        end

        def children : Array(ExecutionPlan)
          [] of ExecutionPlan
        end

        def execute(partition : Int32, context : TaskContext) : RecordBatchStream
          unless partition == 0
            raise ArgumentError.new("VectorSearchExec only has 1 partition, got #{partition}")
          end
          VectorSearchStream.new(
            @index,
            @query,
            @k,
            @ef,
            @schema,
            @full_schema,
            @metadata_maps,
            @projection,
            @fetch,
            context.memory_pool,
            context.cancellation
          )
        end

        def describe(io : IO, indent : Int32 = 0) : Nil
          parts = ["VectorSearchExec: k=#{@k} metric=#{@index.metric}"]
          if proj = @projection
            parts << "projection=[#{proj.join(", ")}]"
          end
          if f = @fetch
            parts << "fetch=#{f}"
          end
          write_line(io, indent, parts.join(' '))
        end
      end

      private class VectorSearchStream < RecordBatchStream
        getter schema : Columnar::Schema

        @index : HnswIndex
        @query : Array(Float32)
        @k : Int32
        @ef : Int32?
        @full_schema : Columnar::Schema
        @metadata_maps : Array(Hash(Int64, String))
        @projection : Array(Int32)?
        @fetch : Int64?
        @pool : Columnar::MemoryPool
        @cancellation : CancellationToken
        @state : Int32 = 0

        def initialize(
          @index : HnswIndex,
          @query : Array(Float32),
          @k : Int32,
          @ef : Int32?,
          @schema : Columnar::Schema,
          @full_schema : Columnar::Schema,
          @metadata_maps : Array(Hash(Int64, String)),
          @projection : Array(Int32)?,
          @fetch : Int64?,
          @pool : Columnar::MemoryPool,
          @cancellation : CancellationToken,
        )
        end

        def next_message : StreamMessage
          return EndOfStream.new if @state >= 2 || @cancellation.cancelled?

          if @state == 0
            @state = 1
            effective_k = if f = @fetch
                            Math.min(@k, Math.max(0_i64, f).to_i32)
                          else
                            @k
                          end
            hits = @index.search(@query, effective_k, @ef)
            unless hits.empty?
              return build_batch(hits)
            end
          end

          if @state == 1
            @state = 2
            return Watermark::MAX
          end

          EndOfStream.new
        end

        def close : Nil
          @state = 2
        end

        private def build_batch(hits : Array({Int64, Float64})) : Columnar::RecordBatch
          col_indices = @projection || Array(Int32).new(@full_schema.size) { |i| i }
          columns = Array(Columnar::ColumnArray).new(col_indices.size)
          n = hits.size

          begin
            col_indices.each do |col_idx|
              case col_idx
              when 0
                builder = Columnar::PrimitiveArrayBuilder(Int64).new(n, pool: @pool)
                begin
                  hits.each { |id, _| builder.append(id) }
                  columns << builder.finish
                rescue ex
                  builder.release
                  raise ex
                end
              when 1
                builder = Columnar::PrimitiveArrayBuilder(Float64).new(n, pool: @pool)
                begin
                  hits.each { |_, dist| builder.append(dist) }
                  columns << builder.finish
                rescue ex
                  builder.release
                  raise ex
                end
              else
                meta_map = @metadata_maps[col_idx - 2]
                builder = Columnar::Utf8ViewArrayBuilder.new(n, pool: @pool)
                begin
                  hits.each { |id, _| builder.append_nullable(meta_map[id]?) }
                  columns << builder.finish
                rescue ex
                  builder.release
                  raise ex
                end
              end
            end

            Columnar::RecordBatch.new(@schema, columns, n)
          rescue ex
            columns.each(&.release)
            raise ex
          end
        end
      end
    end
  end
end
