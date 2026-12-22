require "sync"
require "./distance"

module Querious
  module Vector
    # Shared top-k max-heap helper keeping the `k` smallest `{id, distance}` pairs.
    private struct TopKCollector
      @data : Array({Int64, Float64})
      @k : Int32
      @worst : Float64

      def initialize(@k : Int32)
        @data = Array({Int64, Float64}).new(@k)
        @worst = Float64::INFINITY
      end

      @[AlwaysInline]
      def worst_dist : Float64
        @worst
      end

      @[AlwaysInline]
      def full? : Bool
        @data.size >= @k
      end

      @[AlwaysInline]
      def consider(id : Int64, dist : Float64) : Nil
        if @data.size < @k
          @data << {id, dist}
          sift_up(@data.size - 1)
          @worst = @data.to_unsafe[0][1] if @data.size == @k
        elsif dist < @worst || (dist == @worst && id < @data.to_unsafe[0][0])
          @data.to_unsafe[0] = {id, dist}
          sift_down(0)
          @worst = @data.to_unsafe[0][1]
        end
      end

      def finish : Array({Int64, Float64})
        @data.sort! do |a, b|
          cmp = (a[1] <=> b[1]) || 0
          cmp != 0 ? cmp : (a[0] <=> b[0])
        end
        @data
      end

      @[AlwaysInline]
      private def worse?(a : {Int64, Float64}, b : {Int64, Float64}) : Bool
        a[1] > b[1] || (a[1] == b[1] && a[0] > b[0])
      end

      @[AlwaysInline]
      private def sift_up(idx : Int32) : Nil
        ptr = @data.to_unsafe
        item = ptr[idx]
        while idx > 0
          parent = (idx - 1) >> 1
          p_item = ptr[parent]
          break unless worse?(item, p_item)
          ptr[idx] = p_item
          idx = parent
        end
        ptr[idx] = item
      end

      @[AlwaysInline]
      private def sift_down(idx : Int32) : Nil
        ptr = @data.to_unsafe
        n = @data.size
        item = ptr[idx]
        half = n >> 1
        while idx < half
          left = (idx << 1) + 1
          right = left + 1
          worst = left
          worst_item = ptr[left]
          if right < n
            r_item = ptr[right]
            if worse?(r_item, worst_item)
              worst = right
              worst_item = r_item
            end
          end
          break unless worse?(worst_item, item)
          ptr[idx] = worst_item
          idx = worst
        end
        ptr[idx] = item
      end
    end

    # Exact brute-force nearest-neighbor vector index (100% recall ground-truth
    # baseline for recall evaluation and small-to-medium datasets).
    class FlatIndex
      getter metric : Metric
      getter dimension : Int32?

      @mutex = Sync::RWLock.new
      @dim : Int32 = 0
      @ids : Array(Int64)
      @id_to_slot : Hash(Int64, Int32)
      @vec_cap : Int32 = 0
      @vec_buf : Pointer(Float32) = Pointer(Float32).null

      def initialize(@metric : Metric = Metric::Cosine)
        @ids = [] of Int64
        @id_to_slot = {} of Int64 => Int32
        @dimension = nil
      end

      def size : Int32
        @mutex.read { @ids.size }
      end

      def empty? : Bool
        size == 0
      end

      def contains?(id : Int64) : Bool
        @mutex.read { @id_to_slot.has_key?(id) }
      end

      def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
        src_ptr = vector.to_unsafe
        src_len = vector.size
        raise ArgumentError.new("Cannot insert an empty vector into FlatIndex") if src_len == 0
        Vector.validate_finite!(src_ptr, src_len)

        @mutex.write do
          if @dim == 0
            @dim = src_len
            @dimension = src_len
          elsif src_len != @dim
            raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
          end

          slot = if existing = @id_to_slot[id]?
                   existing
                 else
                   s = @ids.size
                   ensure_capacity(s + 1)
                   @ids << id
                   @id_to_slot[id] = s
                   s
                 end

          dst = @vec_buf + slot.to_i64 * @dim
          if @metric.cosine?
            copy_normalized(src_ptr, dst, @dim)
          else
            dst.copy_from(src_ptr, @dim)
          end
        end
      end

      def delete(id : Int64) : Bool
        @mutex.write do
          slot = @id_to_slot.delete(id)
          return false unless slot
          last = @ids.size - 1
          if slot != last
            moved_id = @ids[last]
            @ids[slot] = moved_id
            @id_to_slot[moved_id] = slot
            (@vec_buf + slot.to_i64 * @dim).copy_from(@vec_buf + last.to_i64 * @dim, @dim)
          end
          @ids.pop
          true
        end
      end

      def search(query : Array(Float32) | Slice(Float32), k : Int32) : Array({Int64, Float64})
        search(query, k) { |_id| true }
      end

      def search(
        query : Array(Float32) | Slice(Float32),
        k : Int32,
        &filter : Int64 -> Bool
      ) : Array({Int64, Float64})
        return [] of {Int64, Float64} if k <= 0
        Vector.validate_finite!(query.to_unsafe, query.size)

        @mutex.read do
          n = @ids.size
          return [] of {Int64, Float64} if n == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          q_arr : Array(Float32)? = nil
          qptr = if @metric.cosine?
                   buf = Array(Float32).new(dim, 0.0_f32)
                   copy_normalized(query.to_unsafe, buf.to_unsafe, dim)
                   q_arr = buf
                   buf.to_unsafe
                 else
                   query.to_unsafe
                 end

          collector = TopKCollector.new(Math.min(k, n))
          ids_ptr = @ids.to_unsafe
          vbuf = @vec_buf

          i = 0
          while i < n
            id = ids_ptr[i]
            if yield id
              d = metric_distance_ptrs(qptr, vbuf + i.to_i64 * dim, dim)
              collector.consider(id, d)
            end
            i += 1
          end

          _ = q_arr
          collector.finish
        end
      end

      private def ensure_capacity(needed : Int32) : Nil
        return if needed <= @vec_cap
        new_cap = @vec_cap == 0 ? Math.max(256, needed) : Math.max(@vec_cap * 2, needed)
        @vec_buf = @vec_buf.null? ? Pointer(Float32).malloc(new_cap.to_i64 * @dim) : @vec_buf.realloc(new_cap.to_i64 * @dim)
        @vec_cap = new_cap
      end

      private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
        norm_sq = Vector.dot_product_f32_ptr(src, src, n).to_f64
        if norm_sq <= 0.0
          dst.clear(n)
          return
        end
        inv = (1.0 / Math.sqrt(norm_sq)).to_f32
        n.times { |i| dst[i] = src[i] * inv }
      end

      @[AlwaysInline]
      private def metric_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
        case @metric
        when Metric::Cosine
          (1.0 - Vector.dot_product_f32_ptr(a, b, dim).to_f64).clamp(0.0, 2.0)
        when Metric::L2
          Math.sqrt(Math.max(0.0, Vector.l2_squared_f32_ptr(a, b, dim).to_f64))
        when Metric::DotProduct
          -Vector.dot_product_f32_ptr(a, b, dim).to_f64
        when Metric::L1
          Vector.l1_distance_f32_ptr(a, b, dim).to_f64
        when Metric::Hamming
          Vector.hamming_distance_f32_ptr(a, b, dim).to_f64
        else
          Vector.chebyshev_distance_f32_ptr(a, b, dim).to_f64
        end
      end
    end

    # 8-bit Scalar Quantized (`SQ8` / `Int8`) vector index achieving 4x memory
    # compression over `Float32` storage with per-dimension affine quantization
    # and asymmetric full-precision query evaluation.
    class ScalarQuantizedIndex
      getter metric : Metric
      getter dimension : Int32?

      @mutex = Sync::RWLock.new
      @dim : Int32 = 0
      @trained : Bool = false
      @mins : Array(Float32)
      @scales : Array(Float32)
      @inv_scales : Array(Float32)

      @ids : Array(Int64)
      @id_to_slot : Hash(Int64, Int32)
      @q_cap : Int32 = 0
      @q_buf : Pointer(Int8) = Pointer(Int8).null

      # Staging vectors before `train` is explicitly called (cleared once trained)
      @staging_vecs : Array(Array(Float32))

      def initialize(@metric : Metric = Metric::Cosine)
        @mins = [] of Float32
        @scales = [] of Float32
        @inv_scales = [] of Float32
        @ids = [] of Int64
        @id_to_slot = {} of Int64 => Int32
        @staging_vecs = [] of Array(Float32)
        @dimension = nil
      end

      def size : Int32
        @mutex.read { @ids.size }
      end

      def empty? : Bool
        size == 0
      end

      def trained? : Bool
        @mutex.read { @trained }
      end

      def contains?(id : Int64) : Bool
        @mutex.read { @id_to_slot.has_key?(id) }
      end

      # Quantized vector payload footprint in bytes (`size * dim` bytes vs `size * dim * 4` for Float32).
      def memory_bytes : Int64
        @mutex.read { @ids.size.to_i64 * @dim.to_i64 }
      end

      # Calibrates per-dimension `[min, max]` quantization parameters from `vectors`
      # and quantizes any previously staged vectors.
      def train(vectors : Array(Array(Float32))) : Nil
        raise ArgumentError.new("Cannot train ScalarQuantizedIndex on empty vector set") if vectors.empty?
        first_dim = vectors[0].size
        raise ArgumentError.new("Cannot train ScalarQuantizedIndex on 0-dim vectors") if first_dim == 0
        vectors.each do |v|
          raise ArgumentError.new("Vector dimension mismatch: expected #{first_dim}, got #{v.size}") unless v.size == first_dim
          Vector.validate_finite!(v)
        end

        @mutex.write do
          train_unlocked(vectors)
        end
      end

      def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
        src_ptr = vector.to_unsafe
        src_len = vector.size
        raise ArgumentError.new("Cannot insert an empty vector into ScalarQuantizedIndex") if src_len == 0
        Vector.validate_finite!(src_ptr, src_len)

        @mutex.write do
          if @dim == 0
            @dim = src_len
            @dimension = src_len
          elsif src_len != @dim
            raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
          end

          normed = Array(Float32).new(@dim, 0.0_f32)
          if @metric.cosine?
            copy_normalized(src_ptr, normed.to_unsafe, @dim)
          else
            normed.to_unsafe.copy_from(src_ptr, @dim)
          end

          if @trained
            slot = if existing = @id_to_slot[id]?
                     existing
                   else
                     s = @ids.size
                     ensure_q_capacity(s + 1)
                     @ids << id
                     @id_to_slot[id] = s
                     s
                   end
            quantize_into(normed.to_unsafe, @q_buf + slot.to_i64 * @dim)
          else
            if existing = @id_to_slot[id]?
              @staging_vecs[existing] = normed
            else
              s = @ids.size
              @ids << id
              @id_to_slot[id] = s
              @staging_vecs << normed
            end
          end
        end
      end

      def delete(id : Int64) : Bool
        @mutex.write do
          slot = @id_to_slot.delete(id)
          return false unless slot
          last = @ids.size - 1
          if slot != last
            moved_id = @ids[last]
            @ids[slot] = moved_id
            @id_to_slot[moved_id] = slot
            if @trained
              (@q_buf + slot.to_i64 * @dim).copy_from(@q_buf + last.to_i64 * @dim, @dim)
            else
              @staging_vecs[slot] = @staging_vecs[last]
            end
          end
          @ids.pop
          @staging_vecs.pop unless @trained
          true
        end
      end

      def search(query : Array(Float32) | Slice(Float32), k : Int32) : Array({Int64, Float64})
        search(query, k) { |_id| true }
      end

      def search(
        query : Array(Float32) | Slice(Float32),
        k : Int32,
        &filter : Int64 -> Bool
      ) : Array({Int64, Float64})
        return [] of {Int64, Float64} if k <= 0
        Vector.validate_finite!(query.to_unsafe, query.size)

        loop do
          needs_train = false
          result = @mutex.read do
            n = @ids.size
            return [] of {Int64, Float64} if n == 0
            dim = @dim
            unless query.size == dim
              raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
            end

            # Auto-calibrate quantizer lazily on first search if `train` wasn't called explicitly
            unless @trained
              needs_train = true
              next nil
            end

            q_arr = Array(Float32).new(dim, 0.0_f32)
            if @metric.cosine?
              copy_normalized(query.to_unsafe, q_arr.to_unsafe, dim)
            else
              q_arr.to_unsafe.copy_from(query.to_unsafe, dim)
            end
            qptr = q_arr.to_unsafe
            mins_ptr = @mins.to_unsafe
            scales_ptr = @scales.to_unsafe
            qbuf = @q_buf
            ids_ptr = @ids.to_unsafe

            collector = TopKCollector.new(Math.min(k, n))
            i = 0
            while i < n
              id = ids_ptr[i]
              if yield id
                d = asymmetric_distance(qptr, qbuf + i.to_i64 * dim, mins_ptr, scales_ptr, dim)
                collector.consider(id, d)
              end
              i += 1
            end

            collector.finish
          end
          return result if result

          if needs_train
            @mutex.write do
              if !@trained && !@staging_vecs.empty?
                train_unlocked(@staging_vecs, already_normalized: true)
              end
            end
          end
        end
      end

      private def train_unlocked(vectors : Array(Array(Float32)), already_normalized : Bool = false) : Nil
        dim = vectors[0].size
        @dim = dim
        @dimension = dim

        mins = Array(Float32).new(dim, Float32::INFINITY)
        maxs = Array(Float32).new(dim, -Float32::INFINITY)
        tmp = Array(Float32).new(dim, 0.0_f32)

        vectors.each do |vec|
          vptr = if @metric.cosine? && !already_normalized
                   copy_normalized(vec.to_unsafe, tmp.to_unsafe, dim)
                   tmp.to_unsafe
                 else
                   vec.to_unsafe
                 end
          d = 0
          while d < dim
            val = vptr[d]
            mins[d] = val if val < mins[d]
            maxs[d] = val if val > maxs[d]
            d += 1
          end
        end

        @mins = mins
        @scales = Array(Float32).new(dim) do |d|
          span = maxs[d] - mins[d]
          span > 0.0_f32 ? (span / 255.0_f32) : 0.0_f32
        end
        @inv_scales = Array(Float32).new(dim) do |d|
          s = @scales[d]
          s > 0.0_f32 ? (1.0_f32 / s) : 0.0_f32
        end
        @trained = true

        # Quantize any staged vectors and free raw float copies
        unless @staging_vecs.empty?
          ensure_q_capacity(@staging_vecs.size)
          @staging_vecs.each_with_index do |sv, slot|
            quantize_into(sv.to_unsafe, @q_buf + slot.to_i64 * dim)
          end
          @staging_vecs.clear
        end
      end

      private def ensure_q_capacity(needed : Int32) : Nil
        return if needed <= @q_cap
        new_cap = @q_cap == 0 ? Math.max(256, needed) : Math.max(@q_cap * 2, needed)
        @q_buf = @q_buf.null? ? Pointer(Int8).malloc(new_cap.to_i64 * @dim) : @q_buf.realloc(new_cap.to_i64 * @dim)
        @q_cap = new_cap
      end

      @[AlwaysInline]
      private def quantize_into(src : Pointer(Float32), dst : Pointer(Int8)) : Nil
        dim = @dim
        mins = @mins.to_unsafe
        inv_s = @inv_scales.to_unsafe
        d = 0
        while d < dim
          inv = inv_s[d]
          if inv == 0.0_f32
            dst[d] = -128_i8
          else
            q = ((src[d] - mins[d]) * inv).round.to_i32.clamp(0, 255) - 128
            dst[d] = q.to_i8
          end
          d += 1
        end
      end

      @[AlwaysInline]
      private def asymmetric_distance(
        q : Pointer(Float32),
        code : Pointer(Int8),
        mins : Pointer(Float32),
        scales : Pointer(Float32),
        dim : Int32,
      ) : Float64
        case @metric
        when Metric::Cosine
          dot = 0.0
          d = 0
          while d < dim
            v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
            dot += q[d].to_f64 * v.to_f64
            d += 1
          end
          (1.0 - dot).clamp(0.0, 2.0)
        when Metric::L2
          sum = 0.0
          d = 0
          while d < dim
            v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
            diff = q[d].to_f64 - v.to_f64
            sum += diff * diff
            d += 1
          end
          Math.sqrt(sum)
        when Metric::DotProduct
          dot = 0.0
          d = 0
          while d < dim
            v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
            dot += q[d].to_f64 * v.to_f64
            d += 1
          end
          -dot
        when Metric::L1
          sum = 0.0
          d = 0
          while d < dim
            v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
            sum += (q[d].to_f64 - v.to_f64).abs
            d += 1
          end
          sum
        when Metric::Hamming
          cnt = 0
          d = 0
          while d < dim
            v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
            cnt += 1 if (q[d] - v).abs > 1e-3_f32
            d += 1
          end
          cnt.to_f64
        else # Chebyshev
          best = 0.0
          d = 0
          while d < dim
            v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
            diff = (q[d].to_f64 - v.to_f64).abs
            best = diff if diff > best
            d += 1
          end
          best
        end
      end

      private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
        norm_sq = Vector.dot_product_f32_ptr(src, src, n).to_f64
        if norm_sq <= 0.0
          dst.clear(n)
          return
        end
        inv = (1.0 / Math.sqrt(norm_sq)).to_f32
        n.times { |i| dst[i] = src[i] * inv }
      end
    end

    # Inverted File Flat (`IVF-Flat`) vector index partitioning vectors into `nlist`
    # k-means++ Voronoi cells and probing only the `nprobe` closest centroids at query time.
    class IvfFlatIndex
      getter metric : Metric
      getter nlist : Int32
      property nprobe : Int32
      getter max_kmeans_iters : Int32
      getter dimension : Int32?

      @mutex = Sync::RWLock.new
      @dim : Int32 = 0
      @rng : Random::PCG32
      @trained : Bool = false

      # Flattened centroid matrix: `@centroids_count * @dim` Float32s
      @centroids_count : Int32 = 0
      @centroids : Array(Float32)

      # Inverted lists: per-centroid list of `{doc_id, vector_offset_in_vec_buf}`
      @lists : Array(Array(Int32))
      @ids : Array(Int64)
      @deleted : Array(Bool)
      @id_to_slot : Hash(Int64, Int32)
      @slot_to_list : Array(Int32)
      @live_count : Int32 = 0
      @vec_cap : Int32 = 0
      @vec_buf : Pointer(Float32) = Pointer(Float32).null

      def initialize(
        @metric : Metric = Metric::Cosine,
        @nlist : Int32 = 16,
        @nprobe : Int32 = 4,
        @max_kmeans_iters : Int32 = 20,
        seed : UInt64 = 42_u64,
      )
        raise ArgumentError.new("IVF nlist must be >= 1, got #{@nlist}") if @nlist < 1
        raise ArgumentError.new("IVF nprobe must be >= 1, got #{@nprobe}") if @nprobe < 1
        @rng = Random::PCG32.new(seed)
        @centroids = [] of Float32
        @lists = [] of Array(Int32)
        @ids = [] of Int64
        @deleted = [] of Bool
        @id_to_slot = {} of Int64 => Int32
        @slot_to_list = [] of Int32
        @dimension = nil
      end

      def size : Int32
        @mutex.read { @live_count }
      end

      def empty? : Bool
        size == 0
      end

      def trained? : Bool
        @mutex.read { @trained }
      end

      def contains?(id : Int64) : Bool
        @mutex.read { @id_to_slot.has_key?(id) }
      end

      # Trains `min(nlist, vectors.size)` Voronoi centroids via k-means++ seeding
      # and Lloyd's iterations, then re-assigns any previously inserted vectors.
      def train(vectors : Array(Array(Float32))) : Nil
        raise ArgumentError.new("Cannot train IvfFlatIndex on empty vector set") if vectors.empty?
        first_dim = vectors[0].size
        raise ArgumentError.new("Cannot train IvfFlatIndex on 0-dim vectors") if first_dim == 0
        vectors.each do |v|
          raise ArgumentError.new("Vector dimension mismatch: expected #{first_dim}, got #{v.size}") unless v.size == first_dim
          Vector.validate_finite!(v)
        end

        @mutex.write do
          if @dim == 0
            @dim = first_dim
            @dimension = first_dim
          elsif first_dim != @dim
            raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{first_dim}")
          end

          # Copy (and normalize for Cosine) into contiguous training buffer
          n = vectors.size
          train_buf = Array(Float32).new(n * @dim, 0.0_f32)
          tptr = train_buf.to_unsafe
          n.times do |i|
            dst = tptr + i.to_i64 * @dim
            if @metric.cosine?
              copy_normalized(vectors[i].to_unsafe, dst, @dim)
            else
              dst.copy_from(vectors[i].to_unsafe, @dim)
            end
          end

          run_kmeans_unlocked(tptr, n)
          reassign_all_live_unlocked
        end
      end

      def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
        src_ptr = vector.to_unsafe
        src_len = vector.size
        raise ArgumentError.new("Cannot insert an empty vector into IvfFlatIndex") if src_len == 0
        Vector.validate_finite!(src_ptr, src_len)

        @mutex.write do
          if @dim == 0
            @dim = src_len
            @dimension = src_len
          elsif src_len != @dim
            raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
          end

          if old_slot = @id_to_slot[id]?
            @deleted[old_slot] = true
            @live_count -= 1
          end

          slot = @ids.size
          ensure_capacity(slot + 1)
          @ids << id
          @deleted << false
          @id_to_slot[id] = slot
          @live_count += 1

          dst = @vec_buf + slot.to_i64 * @dim
          if @metric.cosine?
            copy_normalized(src_ptr, dst, @dim)
          else
            dst.copy_from(src_ptr, @dim)
          end

          if @trained
            cid = nearest_centroid_unlocked(dst)
            @lists[cid] << slot
            @slot_to_list << cid
          else
            @slot_to_list << -1
          end
        end
      end

      def delete(id : Int64) : Bool
        @mutex.write do
          slot = @id_to_slot.delete(id)
          return false unless slot
          unless @deleted[slot]
            @deleted[slot] = true
            @live_count -= 1
          end
          true
        end
      end

      def search(
        query : Array(Float32) | Slice(Float32),
        k : Int32,
        nprobe : Int32? = nil,
      ) : Array({Int64, Float64})
        search(query, k, nprobe: nprobe) { |_id| true }
      end

      def search(
        query : Array(Float32) | Slice(Float32),
        k : Int32,
        nprobe : Int32? = nil,
        &filter : Int64 -> Bool
      ) : Array({Int64, Float64})
        return [] of {Int64, Float64} if k <= 0
        Vector.validate_finite!(query.to_unsafe, query.size)

        loop do
          needs_train = false
          result = @mutex.read do
            return [] of {Int64, Float64} if @live_count == 0
            dim = @dim
            unless query.size == dim
              raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
            end

            # If not yet explicitly trained and we have enough vectors, release read lock and train under write lock
            if !@trained && @live_count >= @nlist
              needs_train = true
              next nil
            end

            q_arr = Array(Float32).new(dim, 0.0_f32)
            if @metric.cosine?
              copy_normalized(query.to_unsafe, q_arr.to_unsafe, dim)
            else
              q_arr.to_unsafe.copy_from(query.to_unsafe, dim)
            end
            qptr = q_arr.to_unsafe
            ids_ptr = @ids.to_unsafe
            del_ptr = @deleted.to_unsafe
            vbuf = @vec_buf

            # If not yet explicitly trained and fewer than nlist vectors, scan directly
            if !@trained
              collector = TopKCollector.new(Math.min(k, @live_count))
              @ids.size.times do |slot|
                next if del_ptr[slot]
                id = ids_ptr[slot]
                next unless yield id
                collector.consider(id, metric_distance_ptrs(qptr, vbuf + slot.to_i64 * dim, dim))
              end
              next collector.finish
            end

            eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
            # Find top-`eff_probe` nearest centroids to `qptr`
            cptr = @centroids.to_unsafe
            cdists = Array({Int32, Float64}).new(@centroids_count) do |c|
              {c, centroid_distance_ptrs(qptr, cptr + c.to_i64 * dim, dim)}
            end
            cdists.sort_by!(&.[1])

            collector = TopKCollector.new(Math.min(k, @live_count))
            eff_probe.times do |pi|
              cid = cdists[pi][0]
              list = @lists[cid]
              lptr = list.to_unsafe
              lcnt = list.size
              i = 0
              while i < lcnt
                slot = lptr[i]
                i += 1
                next if del_ptr[slot]
                id = ids_ptr[slot]
                next unless yield id
                d = metric_distance_ptrs(qptr, vbuf + slot.to_i64 * dim, dim)
                collector.consider(id, d)
              end
            end

            collector.finish
          end
          return result if result

          if needs_train
            @mutex.write do
              if !@trained && @live_count >= @nlist
                train_from_live_unlocked
              end
            end
          end
        end
      end

      private def train_from_live_unlocked : Nil
        dim = @dim
        buf = Array(Float32).new(@live_count * dim, 0.0_f32)
        bptr = buf.to_unsafe
        k = 0
        @ids.size.times do |slot|
          next if @deleted[slot]
          (bptr + k.to_i64 * dim).copy_from(@vec_buf + slot.to_i64 * dim, dim)
          k += 1
        end
        run_kmeans_unlocked(bptr, k)
        reassign_all_live_unlocked
      end

      private def run_kmeans_unlocked(tptr : Pointer(Float32), n : Int32) : Nil
        dim = @dim
        k = Math.min(@nlist, n)
        @centroids_count = k
        @centroids = Array(Float32).new(k * dim, 0.0_f32)
        cptr = @centroids.to_unsafe

        # k-means++ seeding
        first = (@rng.next_u % n.to_u32).to_i32
        cptr.copy_from(tptr + first.to_i64 * dim, dim)

        min_d2 = Array(Float64).new(n, Float64::INFINITY)
        (1...k).each do |ci|
          prev_c = cptr + (ci - 1).to_i64 * dim
          total_d2 = 0.0
          n.times do |i|
            d2 = Vector.l2_squared_f32_ptr(tptr + i.to_i64 * dim, prev_c, dim).to_f64
            min_d2[i] = d2 if d2 < min_d2[i]
            total_d2 += min_d2[i]
          end

          chosen = if total_d2 <= 0.0
                     ci % n
                   else
                     r = @rng.next_float * total_d2
                     acc = 0.0
                     pick = n - 1
                     n.times do |i|
                       acc += min_d2[i]
                       if acc >= r
                         pick = i
                         break
                       end
                     end
                     pick
                   end
          (cptr + ci.to_i64 * dim).copy_from(tptr + chosen.to_i64 * dim, dim)
        end

        # Lloyd's iterations
        assign = Array(Int32).new(n, 0)
        sums = Array(Float64).new(k * dim, 0.0)
        counts = Array(Int32).new(k, 0)

        @max_kmeans_iters.times do
          changed = false
          sums.fill(0.0)
          counts.fill(0)

          n.times do |i|
            vptr = tptr + i.to_i64 * dim
            best_c = 0
            best_d = Float64::INFINITY
            k.times do |c|
              d = Vector.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim).to_f64
              if d < best_d
                best_d = d
                best_c = c
              end
            end
            if assign[i] != best_c
              assign[i] = best_c
              changed = true
            end
            counts[best_c] += 1
            sbase = best_c * dim
            dim.times { |d| sums[sbase + d] += vptr[d].to_f64 }
          end

          k.times do |c|
            cnt = counts[c]
            next if cnt == 0
            inv = 1.0 / cnt.to_f64
            cbase = cptr + c.to_i64 * dim
            sbase = c * dim
            dim.times { |d| cbase[d] = (sums[sbase + d] * inv).to_f32 }
            if @metric.cosine?
              copy_normalized(cbase, cbase, dim)
            end
          end

          break unless changed
        end

        @lists = Array(Array(Int32)).new(k) { [] of Int32 }
        @trained = true
      end

      private def reassign_all_live_unlocked : Nil
        @lists.each(&.clear)
        @ids.size.times do |slot|
          if @deleted[slot]
            @slot_to_list[slot] = -1
          else
            cid = nearest_centroid_unlocked(@vec_buf + slot.to_i64 * @dim)
            @lists[cid] << slot
            @slot_to_list[slot] = cid
          end
        end
      end

      # Assigns a data vector to its nearest k-means Voronoi centroid using L2
      # squared distance (matching `run_kmeans_unlocked`, and equivalent to Cosine
      # distance on unit-normalized vectors). Using L2 Voronoi assignment for
      # `Metric::DotProduct` ensures `x ≈ c` so `c · q` accurately approximates
      # `x · q` when probing centroids by inner product at query time.
      @[AlwaysInline]
      private def nearest_centroid_unlocked(vptr : Pointer(Float32)) : Int32
        cptr = @centroids.to_unsafe
        dim = @dim
        best_c = 0
        best_d = Float64::INFINITY
        @centroids_count.times do |c|
          d = Vector.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim).to_f64
          if d < best_d
            best_d = d
            best_c = c
          end
        end
        best_c
      end

      @[AlwaysInline]
      private def centroid_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
        case @metric
        when Metric::Cosine
          1.0 - Vector.dot_product_f32_ptr(a, b, dim).to_f64
        when Metric::DotProduct
          -Vector.dot_product_f32_ptr(a, b, dim).to_f64
        else
          Vector.l2_squared_f32_ptr(a, b, dim).to_f64
        end
      end

      @[AlwaysInline]
      private def metric_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
        case @metric
        when Metric::Cosine
          (1.0 - Vector.dot_product_f32_ptr(a, b, dim).to_f64).clamp(0.0, 2.0)
        when Metric::L2
          Math.sqrt(Math.max(0.0, Vector.l2_squared_f32_ptr(a, b, dim).to_f64))
        when Metric::DotProduct
          -Vector.dot_product_f32_ptr(a, b, dim).to_f64
        when Metric::L1
          Vector.l1_distance_f32_ptr(a, b, dim).to_f64
        when Metric::Hamming
          Vector.hamming_distance_f32_ptr(a, b, dim).to_f64
        else
          Vector.chebyshev_distance_f32_ptr(a, b, dim).to_f64
        end
      end

      private def ensure_capacity(needed : Int32) : Nil
        return if needed <= @vec_cap
        new_cap = @vec_cap == 0 ? Math.max(256, needed) : Math.max(@vec_cap * 2, needed)
        @vec_buf = @vec_buf.null? ? Pointer(Float32).malloc(new_cap.to_i64 * @dim) : @vec_buf.realloc(new_cap.to_i64 * @dim)
        @vec_cap = new_cap
      end

      private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
        norm_sq = Vector.dot_product_f32_ptr(src, src, n).to_f64
        if norm_sq <= 0.0
          dst.clear(n)
          return
        end
        inv = (1.0 / Math.sqrt(norm_sq)).to_f32
        n.times { |i| dst[i] = src[i] * inv }
      end
    end
  end
end
