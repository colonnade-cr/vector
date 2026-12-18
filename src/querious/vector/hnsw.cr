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

        getter dist : Float32
        getter node : Int32

        def initialize(@dist : Float32, @node : Int32)
        end

        def <=>(other : Candidate) : Int32
          cmp = (@dist <=> other.dist) || (@dist.nan? ? (other.dist.nan? ? 0 : 1) : -1)
          return cmp if cmp != 0
          @node <=> other.node
        end
      end

      # Zero-allocation reusable binary min-heap keyed by `Candidate#dist` (smallest on top).
      private class MinHeap
        @data : Array(Candidate)

        def initialize(initial_capacity : Int32 = 64)
          @data = Array(Candidate).new(initial_capacity)
        end

        @[AlwaysInline]
        def clear : Nil
          @data.clear
        end

        @[AlwaysInline]
        def size : Int32
          @data.size
        end

        @[AlwaysInline]
        def empty? : Bool
          @data.empty?
        end

        @[AlwaysInline]
        def peek : Candidate
          @data.to_unsafe[0]
        end

        @[AlwaysInline]
        def push(item : Candidate) : Nil
          @data << item
          ptr = @data.to_unsafe
          idx = @data.size - 1
          d = item.dist
          while idx > 0
            parent = (idx - 1) >> 1
            p_item = ptr[parent]
            if d < p_item.dist
              ptr[idx] = p_item
              idx = parent
            else
              break
            end
          end
          ptr[idx] = item
        end

        @[AlwaysInline]
        def pop : Candidate
          ptr = @data.to_unsafe
          top = ptr[0]
          last = @data.pop
          n = @data.size
          if n > 0
            d = last.dist
            idx = 0
            half = n >> 1
            while idx < half
              left = (idx << 1) + 1
              right = left + 1
              smallest = left
              smallest_item = ptr[left]
              if right < n
                r_item = ptr[right]
                if r_item.dist < smallest_item.dist
                  smallest = right
                  smallest_item = r_item
                end
              end
              if smallest_item.dist < d
                ptr[idx] = smallest_item
                idx = smallest
              else
                break
              end
            end
            ptr[idx] = last
          end
          top
        end
      end

      # Zero-allocation reusable binary max-heap keyed by `Candidate#dist` (largest on top).
      private class MaxHeap
        @data : Array(Candidate)

        def initialize(initial_capacity : Int32 = 64)
          @data = Array(Candidate).new(initial_capacity)
        end

        @[AlwaysInline]
        def clear : Nil
          @data.clear
        end

        @[AlwaysInline]
        def size : Int32
          @data.size
        end

        @[AlwaysInline]
        def empty? : Bool
          @data.empty?
        end

        @[AlwaysInline]
        def peek : Candidate
          @data.to_unsafe[0]
        end

        @[AlwaysInline]
        def push(item : Candidate) : Nil
          @data << item
          ptr = @data.to_unsafe
          idx = @data.size - 1
          d = item.dist
          while idx > 0
            parent = (idx - 1) >> 1
            p_item = ptr[parent]
            if d > p_item.dist
              ptr[idx] = p_item
              idx = parent
            else
              break
            end
          end
          ptr[idx] = item
        end

        @[AlwaysInline]
        def replace_top(item : Candidate) : Nil
          ptr = @data.to_unsafe
          n = @data.size
          sift_down_item(ptr, item, 0, n)
        end

        # In-place heapsort of the max-heap into ascending `dist` order (zero allocations).
        def sort_ascending_in_place : Slice(Candidate)
          n = @data.size
          ptr = @data.to_unsafe
          i = n - 1
          while i > 0
            top = ptr[0]
            last = ptr[i]
            ptr[i] = top
            sift_down_item(ptr, last, 0, i)
            i -= 1
          end
          Slice.new(ptr, n)
        end

        @[AlwaysInline]
        private def sift_down_item(ptr : Pointer(Candidate), item : Candidate, idx : Int32, n : Int32) : Nil
          d = item.dist
          half = n >> 1
          while idx < half
            left = (idx << 1) + 1
            right = left + 1
            largest = left
            largest_item = ptr[left]
            if right < n
              r_item = ptr[right]
              if r_item.dist > largest_item.dist
                largest = right
                largest_item = r_item
              end
            end
            if largest_item.dist > d
              ptr[idx] = largest_item
              idx = largest
            else
              break
            end
          end
          ptr[idx] = item
        end
      end

      getter metric : Metric
      getter m : Int32
      getter m_max0 : Int32
      getter ef_construction : Int32
      property ef_search : Int32
      getter dimension : Int32?

      @dim : Int32 = 0
      @m_l : Float64
      @rng : Random::PCG32
      @id_to_node : Hash(Int64, Int32)
      @node_ids : Array(Int64)
      @deleted : Array(Bool)
      @live_count : Int32 = 0

      # Contiguous arena storage for vectors and level-0 adjacency lists + cached edge distances.
      @node_cap : Int32 = 0
      @vec_buf : Pointer(Float32) = Pointer(Float32).null
      @l0_stride : Int32
      @l0_neighbors : Pointer(Int32) = Pointer(Int32).null
      @l0_dists : Pointer(Float32) = Pointer(Float32).null
      @l0_counts : Pointer(Int32) = Pointer(Int32).null
      @upper_neighbors : Array(Array(Array(Int32))?)

      # Reusable zero-alloc search & construction scratch buffers.
      @visited : Pointer(UInt16) = Pointer(UInt16).null
      @visited_epoch : UInt16 = 0_u16
      @cand_heap : MinHeap
      @res_heap : MaxHeap
      @selected_buf : Array(Candidate)
      @shrink_buf : Array(Candidate)
      @query_buf : Pointer(Float32) = Pointer(Float32).null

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
        @l0_stride = @m_max0
        @m_l = 1.0 / Math.log(@m.to_f64)
        @rng = Random::PCG32.new(seed)
        @id_to_node = {} of Int64 => Int32
        @node_ids = [] of Int64
        @deleted = [] of Bool
        @upper_neighbors = [] of Array(Array(Int32))?
        @dimension = nil

        init_cap = Math.max(@ef_construction, @ef_search) + 16
        @cand_heap = MinHeap.new(init_cap * 2)
        @res_heap = MaxHeap.new(init_cap)
        @selected_buf = Array(Candidate).new(@m_max0 + 1)
        @shrink_buf = Array(Candidate).new(@m_max0 + 1)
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
        src_ptr = vector.to_unsafe
        src_len = vector.size
        raise ArgumentError.new("Cannot insert an empty vector into HnswIndex") if src_len == 0

        dim = @dim
        if dim > 0
          unless src_len == dim
            raise ArgumentError.new("Vector dimension mismatch: expected #{dim}, got #{src_len}")
          end
        else
          dim = src_len
          @dim = dim
          @dimension = dim
          @query_buf = Pointer(Float32).malloc(dim)
        end

        # If replacing an existing ID, tombstone the previous node first.
        if old_node = @id_to_node[id]?
          unless @deleted[old_node]
            @deleted[old_node] = true
            @live_count -= 1
          end
        end

        new_node = @node_ids.size
        ensure_node_capacity(new_node + 1, dim)
        node_level = sample_level

        @node_ids << id
        @deleted << false
        @id_to_node[id] = new_node
        @live_count += 1

        dst = @vec_buf + new_node.to_i64 * dim
        if @metric.cosine?
          copy_normalized(src_ptr, dst, dim)
        else
          dst.copy_from(src_ptr, dim)
        end

        @l0_counts[new_node] = 0
        if node_level > 0
          @upper_neighbors << Array(Array(Int32)).new(node_level) { [] of Int32 }
        else
          @upper_neighbors << nil
        end

        if @entry_point < 0
          @entry_point = new_node
          @max_level = node_level
          return
        end

        qptr = dst
        curr = @entry_point
        curr_dist = distance_ptr_to_node(qptr, curr)

        # Phase 1: greedy descent on upper layers above `node_level`.
        lc = @max_level
        while lc > node_level
          curr, curr_dist = greedy_search_layer_upper(qptr, curr, curr_dist, lc)
          lc -= 1
        end

        # Phase 2: beam search & bidirectional linking from min(node_level, max_level) down to 0.
        top_connect = Math.min(node_level, @max_level)
        lc = top_connect
        while lc > 0
          candidates = search_layer_upper(qptr, curr, curr_dist, @ef_construction, lc)
          unless candidates.empty?
            curr = candidates[0].node
            curr_dist = candidates[0].dist
          end

          select_neighbors_heuristic_into(candidates, @m, @selected_buf)
          sel_count = @selected_buf.size
          sel_copy = Array(Int32).new(sel_count) { |i| @selected_buf.to_unsafe[i].node }
          @upper_neighbors[new_node].not_nil![lc - 1] = sel_copy

          s_idx = 0
          while s_idx < sel_count
            nb = sel_copy.to_unsafe[s_idx]
            nb_edges = @upper_neighbors[nb].not_nil![lc - 1]
            nb_edges << new_node
            if nb_edges.size > @m
              @upper_neighbors[nb].not_nil![lc - 1] = shrink_upper_neighbors(nb, nb_edges, @m)
            end
            s_idx += 1
          end

          lc -= 1
        end

        # Level 0: flat contiguous neighbor table + cached distances (zero heap allocations).
        candidates0 = search_layer_l0(qptr, curr, curr_dist, @ef_construction)
        select_neighbors_heuristic_into(candidates0, @m_max0, @selected_buf)

        sel0_count = @selected_buf.size
        sel0_ptr = @selected_buf.to_unsafe
        new_base = new_node.to_i64 * @l0_stride
        new_l0_dst = @l0_neighbors + new_base
        new_l0_dist_dst = @l0_dists + new_base
        k_idx = 0
        while k_idx < sel0_count
          c = sel0_ptr[k_idx]
          new_l0_dst[k_idx] = c.node
          new_l0_dist_dst[k_idx] = c.dist
          k_idx += 1
        end
        @l0_counts[new_node] = sel0_count

        s_idx = 0
        while s_idx < sel0_count
          nb = new_l0_dst[s_idx]
          nb_dist = new_l0_dist_dst[s_idx]
          nb_cnt = @l0_counts[nb]
          if nb_cnt < @m_max0
            nb_slot = nb.to_i64 * @l0_stride + nb_cnt
            @l0_neighbors[nb_slot] = new_node
            @l0_dists[nb_slot] = nb_dist
            @l0_counts[nb] = nb_cnt + 1
          else
            shrink_l0_neighbors(nb, new_node, nb_dist)
          end
          s_idx += 1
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

        dim = @dim
        unless query.size == dim
          raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
        end

        qptr = if @metric.cosine?
                 copy_normalized(query.to_unsafe, @query_buf, dim)
                 @query_buf
               else
                 query.to_unsafe
               end

        target_k = Math.min(k, @live_count)
        deleted_count = @node_ids.size - @live_count
        ef_val = Math.max(ef || @ef_search, target_k)
        if deleted_count > 0
          ef_val = Math.min(@node_ids.size, ef_val + deleted_count)
        end

        curr = @entry_point
        curr_dist = distance_ptr_to_node(qptr, curr)

        lc = @max_level
        while lc > 0
          curr, curr_dist = greedy_search_layer_upper(qptr, curr, curr_dist, lc)
          lc -= 1
        end

        candidates = search_layer_l0(qptr, curr, curr_dist, ef_val)

        results = Array({Int64, Float64}).new(target_k)
        cptr = candidates.to_unsafe
        c_len = candidates.size
        del_ptr = @deleted.to_unsafe
        ids_ptr = @node_ids.to_unsafe
        is_l2 = @metric.l2?
        is_cosine = @metric.cosine?

        i = 0
        while i < c_len
          cand = cptr[i]
          i += 1
          next if del_ptr[cand.node]
          dist64 = if is_l2
                     Math.sqrt(Math.max(0.0, cand.dist.to_f64))
                   elsif is_cosine
                     cand.dist.to_f64.clamp(0.0, 2.0)
                   else
                     cand.dist.to_f64
                   end
          results << {ids_ptr[cand.node], dist64}
          break if results.size >= target_k
        end
        results
      end

      private def ensure_node_capacity(needed : Int32, dim : Int32) : Nil
        return if needed <= @node_cap

        if @node_cap == 0
          new_cap = Math.max(256, needed)
          @vec_buf = Pointer(Float32).malloc(new_cap.to_i64 * dim)
          @l0_neighbors = Pointer(Int32).malloc(new_cap.to_i64 * @l0_stride)
          @l0_dists = Pointer(Float32).malloc(new_cap.to_i64 * @l0_stride)
          @l0_counts = Pointer(Int32).malloc(new_cap, 0)
          @visited = Pointer(UInt16).malloc(new_cap, 0_u16)
          @node_cap = new_cap
        else
          new_cap = @node_cap * 2
          new_cap = needed if new_cap < needed
          @vec_buf = @vec_buf.realloc(new_cap.to_i64 * dim)
          @l0_neighbors = @l0_neighbors.realloc(new_cap.to_i64 * @l0_stride)
          @l0_dists = @l0_dists.realloc(new_cap.to_i64 * @l0_stride)
          @l0_counts = @l0_counts.realloc(new_cap)
          @visited = @visited.realloc(new_cap)
          (@l0_counts + @node_cap).clear(new_cap - @node_cap)
          (@visited + @node_cap).clear(new_cap - @node_cap)
          @node_cap = new_cap
        end
      end

      @[AlwaysInline]
      private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
        norm_sq = Vector.dot_product_f32_ptr(src, src, n).to_f64
        if norm_sq <= 0.0
          dst.clear(n)
          return
        end
        inv = (1.0 / Math.sqrt(norm_sq)).to_f32
        i = 0
        limit = n & ~7
        while i < limit
          dst[i] = src[i] * inv
          dst[i + 1] = src[i + 1] * inv
          dst[i + 2] = src[i + 2] * inv
          dst[i + 3] = src[i + 3] * inv
          dst[i + 4] = src[i + 4] * inv
          dst[i + 5] = src[i + 5] * inv
          dst[i + 6] = src[i + 6] * inv
          dst[i + 7] = src[i + 7] * inv
          i += 8
        end
        while i < n
          dst[i] = src[i] * inv
          i += 1
        end
      end

      @[AlwaysInline]
      private def sample_level : Int32
        u = @rng.next_float
        u = 1e-12 if u < 1e-12
        (-Math.log(u) * @m_l).to_i32
      end

      @[AlwaysInline]
      private def next_visited_epoch : UInt16
        @visited_epoch &+= 1_u16
        if @visited_epoch == 0_u16
          @visited.clear(@node_ids.size)
          @visited_epoch = 1_u16
        end
        @visited_epoch
      end

      @[AlwaysInline]
      private def distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float32
        case @metric
        when Metric::Cosine     then 1.0_f32 - Vector.dot_product_f32_ptr(a, b, dim)
        when Metric::L2         then Vector.l2_squared_f32_ptr(a, b, dim)
        when Metric::DotProduct then -Vector.dot_product_f32_ptr(a, b, dim)
        else                         Vector.l1_distance_f32_ptr(a, b, dim)
        end
      end

      @[AlwaysInline]
      private def distance_ptr_to_node(qptr : Pointer(Float32), node : Int32) : Float32
        dim = @dim
        distance_ptrs(qptr, @vec_buf + node.to_i64 * dim, dim)
      end

      private def greedy_search_layer_upper(
        qptr : Pointer(Float32),
        entry : Int32,
        entry_dist : Float32,
        level : Int32,
      ) : {Int32, Float32}
        curr = entry
        curr_dist = entry_dist
        upper_idx = level - 1
        vec_buf = @vec_buf
        dim = @dim

        loop do
          improved = false
          edges = @upper_neighbors.to_unsafe[curr].not_nil!.to_unsafe[upper_idx]
          eptr = edges.to_unsafe
          ecnt = edges.size
          i = 0
          while i < ecnt
            nb = eptr[i]
            d = distance_ptrs(qptr, vec_buf + nb.to_i64 * dim, dim)
            if d < curr_dist
              curr = nb
              curr_dist = d
              improved = true
            end
            i += 1
          end
          break unless improved
        end
        {curr, curr_dist}
      end

      private def search_layer_upper(
        qptr : Pointer(Float32),
        entry : Int32,
        entry_dist : Float32,
        ef : Int32,
        level : Int32,
      ) : Slice(Candidate)
        case @metric
        when Metric::Cosine
          search_layer_upper_impl(qptr, entry, entry_dist, ef, level) { |a, b, n| 1.0_f32 - Vector.dot_product_f32_ptr(a, b, n) }
        when Metric::L2
          search_layer_upper_impl(qptr, entry, entry_dist, ef, level) { |a, b, n| Vector.l2_squared_f32_ptr(a, b, n) }
        when Metric::DotProduct
          search_layer_upper_impl(qptr, entry, entry_dist, ef, level) { |a, b, n| -Vector.dot_product_f32_ptr(a, b, n) }
        else
          search_layer_upper_impl(qptr, entry, entry_dist, ef, level) { |a, b, n| Vector.l1_distance_f32_ptr(a, b, n) }
        end
      end

      @[AlwaysInline]
      private def search_layer_upper_impl(
        qptr : Pointer(Float32),
        entry : Int32,
        entry_dist : Float32,
        ef : Int32,
        level : Int32,
        & : Pointer(Float32), Pointer(Float32), Int32 -> Float32
      ) : Slice(Candidate)
        epoch = next_visited_epoch
        vis = @visited
        vis[entry] = epoch

        entry_cand = Candidate.new(entry_dist, entry)
        candidates = @cand_heap
        results = @res_heap
        candidates.clear
        results.clear
        candidates.push(entry_cand)
        results.push(entry_cand)

        vec_buf = @vec_buf
        dim = @dim
        upper_idx = level - 1
        upper_ptr = @upper_neighbors.to_unsafe
        worst_dist = entry_dist

        while !candidates.empty?
          c = candidates.pop
          break if results.size >= ef && c.dist > worst_dist

          edges = upper_ptr[c.node].not_nil!.to_unsafe[upper_idx]
          eptr = edges.to_unsafe
          ecnt = edges.size
          i = 0
          while i < ecnt
            nb = eptr[i]
            i += 1
            next if vis[nb] == epoch
            vis[nb] = epoch

            d = yield qptr, vec_buf + nb.to_i64 * dim, dim
            if results.size < ef
              cand = Candidate.new(d, nb)
              candidates.push(cand)
              results.push(cand)
              worst_dist = results.peek.dist
            elsif d < worst_dist
              cand = Candidate.new(d, nb)
              candidates.push(cand)
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
        end

        results.sort_ascending_in_place
      end

      private def search_layer_l0(
        qptr : Pointer(Float32),
        entry : Int32,
        entry_dist : Float32,
        ef : Int32,
      ) : Slice(Candidate)
        case @metric
        when Metric::Cosine
          search_layer_l0_impl(qptr, entry, entry_dist, ef) { |a, b, n| 1.0_f32 - Vector.dot_product_f32_ptr(a, b, n) }
        when Metric::L2
          search_layer_l0_impl(qptr, entry, entry_dist, ef) { |a, b, n| Vector.l2_squared_f32_ptr(a, b, n) }
        when Metric::DotProduct
          search_layer_l0_impl(qptr, entry, entry_dist, ef) { |a, b, n| -Vector.dot_product_f32_ptr(a, b, n) }
        else
          search_layer_l0_impl(qptr, entry, entry_dist, ef) { |a, b, n| Vector.l1_distance_f32_ptr(a, b, n) }
        end
      end

      @[AlwaysInline]
      private def search_layer_l0_impl(
        qptr : Pointer(Float32),
        entry : Int32,
        entry_dist : Float32,
        ef : Int32,
        & : Pointer(Float32), Pointer(Float32), Int32 -> Float32
      ) : Slice(Candidate)
        epoch = next_visited_epoch
        vis = @visited
        vis[entry] = epoch

        entry_cand = Candidate.new(entry_dist, entry)
        candidates = @cand_heap
        results = @res_heap
        candidates.clear
        results.clear
        candidates.push(entry_cand)
        results.push(entry_cand)

        vec_buf = @vec_buf
        dim = @dim
        l0_ptr = @l0_neighbors
        l0_cnt = @l0_counts
        stride = @l0_stride
        worst_dist = entry_dist

        while !candidates.empty?
          c = candidates.pop
          break if results.size >= ef && c.dist > worst_dist

          c_node = c.node
          ecnt = l0_cnt[c_node]
          eptr = l0_ptr + c_node.to_i64 * stride
          i = 0
          while i < ecnt
            nb = eptr[i]
            i += 1
            next if vis[nb] == epoch
            vis[nb] = epoch

            d = yield qptr, vec_buf + nb.to_i64 * dim, dim
            if results.size < ef
              cand = Candidate.new(d, nb)
              candidates.push(cand)
              results.push(cand)
              worst_dist = results.peek.dist
            elsif d < worst_dist
              cand = Candidate.new(d, nb)
              candidates.push(cand)
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
        end

        results.sort_ascending_in_place
      end

      # Algorithm 4 (SELECT-NEIGHBORS-HEURISTIC) with `keepPrunedConnections = true`
      # writing `{dist, node}` directly into `selected` (zero heap allocations).
      private def select_neighbors_heuristic_into(
        sorted_candidates : Slice(Candidate),
        max_m : Int32,
        selected : Array(Candidate),
      ) : Nil
        selected.clear
        c_len = sorted_candidates.size
        cptr = sorted_candidates.to_unsafe

        # When keepPrunedConnections = true and total candidates <= max_m,
        # every candidate is guaranteed to be selected.
        if c_len <= max_m
          i = 0
          while i < c_len
            selected << cptr[i]
            i += 1
          end
          return
        end

        case @metric
        when Metric::Cosine
          select_heuristic_impl(cptr, c_len, max_m, selected) { |a, b, n| 1.0_f32 - Vector.dot_product_f32_ptr(a, b, n) }
        when Metric::L2
          select_heuristic_impl(cptr, c_len, max_m, selected) { |a, b, n| Vector.l2_squared_f32_ptr(a, b, n) }
        when Metric::DotProduct
          select_heuristic_impl(cptr, c_len, max_m, selected) { |a, b, n| -Vector.dot_product_f32_ptr(a, b, n) }
        else
          select_heuristic_impl(cptr, c_len, max_m, selected) { |a, b, n| Vector.l1_distance_f32_ptr(a, b, n) }
        end
      end

      @[AlwaysInline]
      private def select_heuristic_impl(
        cptr : Pointer(Candidate),
        c_len : Int32,
        max_m : Int32,
        selected : Array(Candidate),
        & : Pointer(Float32), Pointer(Float32), Int32 -> Float32
      ) : Nil
        vec_buf = @vec_buf
        dim = @dim

        ci = 0
        while ci < c_len
          break if selected.size >= max_m
          cand = cptr[ci]
          ci += 1

          cand_dist = cand.dist
          cand_vec = vec_buf + cand.node.to_i64 * dim

          good = true
          sel_ptr = selected.to_unsafe
          sel_len = selected.size
          si = 0
          while si < sel_len
            sel_node = sel_ptr[si].node
            if (yield cand_vec, vec_buf + sel_node.to_i64 * dim, dim) < cand_dist
              good = false
              break
            end
            si += 1
          end

          if good
            selected << cand
          end
        end
      end

      # In-place level-0 neighbor shrinking using cached `@l0_dists` (zero distance
      # recomputation for existing edges, zero heap allocations).
      private def shrink_l0_neighbors(node : Int32, new_neighbor : Int32, new_dist : Float32) : Nil
        buf = @shrink_buf
        buf.clear
        base = node.to_i64 * @l0_stride
        eptr = @l0_neighbors + base
        dptr = @l0_dists + base
        cnt = @l0_counts[node]

        i = 0
        while i < cnt
          buf << Candidate.new(dptr[i], eptr[i])
          i += 1
        end
        buf << Candidate.new(new_dist, new_neighbor)

        insertion_sort_candidates(buf)
        select_neighbors_heuristic_into(Slice.new(buf.to_unsafe, buf.size), @m_max0, @selected_buf)

        sel_cnt = @selected_buf.size
        sel_ptr = @selected_buf.to_unsafe
        k = 0
        while k < sel_cnt
          c = sel_ptr[k]
          eptr[k] = c.node
          dptr[k] = c.dist
          k += 1
        end
        @l0_counts[node] = sel_cnt
      end

      private def shrink_upper_neighbors(node : Int32, neighbors : Array(Int32), max_m : Int32) : Array(Int32)
        buf = @shrink_buf
        buf.clear
        vec_buf = @vec_buf
        dim = @dim
        node_vec = vec_buf + node.to_i64 * dim
        nptr = neighbors.to_unsafe
        ncnt = neighbors.size

        i = 0
        while i < ncnt
          nb = nptr[i]
          buf << Candidate.new(distance_ptrs(node_vec, vec_buf + nb.to_i64 * dim, dim), nb)
          i += 1
        end

        insertion_sort_candidates(buf)
        select_neighbors_heuristic_into(Slice.new(buf.to_unsafe, buf.size), max_m, @selected_buf)
        Array(Int32).new(@selected_buf.size) { |idx| @selected_buf.to_unsafe[idx].node }
      end

      @[AlwaysInline]
      private def insertion_sort_candidates(arr : Array(Candidate)) : Nil
        ptr = arr.to_unsafe
        n = arr.size
        i = 1
        while i < n
          key = ptr[i]
          kd = key.dist
          j = i - 1
          while j >= 0 && ptr[j].dist > kd
            ptr[j + 1] = ptr[j]
            j -= 1
          end
          ptr[j + 1] = key
          i += 1
        end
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
