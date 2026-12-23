require "querious-engine"
require "vector-distance"

module Querious
  module Vector
    # Core types and quantization utilities delegated to `::VectorDistance`.
    alias Error = ::VectorDistance::Error
    alias Metric = ::VectorDistance::Metric
    alias VectorSlice = ::VectorDistance::VectorSlice
    alias ScalarQuantizer = ::VectorDistance::ScalarQuantizer
    alias ProductQuantizer = ::VectorDistance::ProductQuantizer

    # ------------------------------------------------------------------
    # Distance kernels, validation, quantization & parsing delegated to `::VectorDistance`
    # ------------------------------------------------------------------

    @[AlwaysInline]
    def self.validate_finite!(ptr : Pointer(Float32), n : Int32) : Nil
      ::VectorDistance.validate_finite!(ptr, n)
    end

    @[AlwaysInline]
    def self.validate_finite!(ptr : Pointer(Float64), n : Int32) : Nil
      ::VectorDistance.validate_finite!(ptr, n)
    end

    def self.validate_finite!(vec : Array(Float32) | Slice(Float32)) : Nil
      ::VectorDistance.validate_finite!(vec)
    end

    def self.validate_finite!(vec : Array(Float64) | Slice(Float64)) : Nil
      ::VectorDistance.validate_finite!(vec)
    end

    @[AlwaysInline]
    def self.dot_product_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
      ::VectorDistance.dot_product_f32_ptr(pa, pb, n)
    end

    @[AlwaysInline]
    def self.l2_squared_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
      ::VectorDistance.l2_squared_f32_ptr(pa, pb, n)
    end

    @[AlwaysInline]
    def self.l1_distance_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
      ::VectorDistance.l1_distance_f32_ptr(pa, pb, n)
    end

    @[AlwaysInline]
    def self.hamming_distance_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
      ::VectorDistance.hamming_distance_f32_ptr(pa, pb, n)
    end

    @[AlwaysInline]
    def self.chebyshev_distance_f32_ptr(pa : Pointer(Float32), pb : Pointer(Float32), n : Int32) : Float32
      ::VectorDistance.chebyshev_distance_f32_ptr(pa, pb, n)
    end

    @[AlwaysInline]
    def self.norm_f32_ptr(pa : Pointer(Float32), n : Int32) : Float64
      ::VectorDistance.norm_f32_ptr(pa, n)
    end

    def self.dot_product(a, b) : Float64
      ::VectorDistance.dot_product(a, b)
    end

    def self.inner_product(a, b) : Float64
      ::VectorDistance.inner_product(a, b)
    end

    def self.l2_squared(a, b) : Float64
      ::VectorDistance.l2_squared(a, b)
    end

    def self.l2_distance(a, b) : Float64
      ::VectorDistance.l2_distance(a, b)
    end

    def self.l1_distance(a, b) : Float64
      ::VectorDistance.l1_distance(a, b)
    end

    def self.manhattan_distance(a, b) : Float64
      ::VectorDistance.manhattan_distance(a, b)
    end

    def self.cosine_distance(a, b) : Float64
      ::VectorDistance.cosine_distance(a, b)
    end

    def self.norm(a) : Float64
      ::VectorDistance.norm(a)
    end

    def self.normalize(a) : Array(Float32)
      ::VectorDistance.normalize(a)
    end

    def self.hamming_distance(a, b) : Float64
      ::VectorDistance.hamming_distance(a, b)
    end

    def self.chebyshev_distance(a, b) : Float64
      ::VectorDistance.chebyshev_distance(a, b)
    end

    def self.distance(metric : Metric, a, b) : Float64
      ::VectorDistance.distance(metric, a, b)
    end

    def self.parse_vector_f64(bytes : Bytes) : Array(Float64)
      ::VectorDistance.parse_vector_f64(bytes)
    end

    def self.parse_vector_f64(str : String) : Array(Float64)
      ::VectorDistance.parse_vector_f64(str)
    end

    def self.parse_vector_f32(bytes : Bytes) : Array(Float32)
      ::VectorDistance.parse_vector_f32(bytes)
    end

    def self.parse_vector_f32(str : String) : Array(Float32)
      ::VectorDistance.parse_vector_f32(str)
    end

    def self.quantize_binary(vec : Array(Float32) | Slice(Float32), threshold : Float32 = 0.0_f32) : Array(UInt64)
      ::VectorDistance.quantize_binary(vec, threshold)
    end

    def self.binary_hamming_distance(a : Slice(UInt64) | Array(UInt64), b : Slice(UInt64) | Array(UInt64)) : Int32
      ::VectorDistance.binary_hamming_distance(a, b)
    end

    def self.binary_cosine_distance(hamming_dist : Int32, dim : Int32) : Float64
      ::VectorDistance.binary_cosine_distance(hamming_dist, dim)
    end

    # ------------------------------------------------------------------
    # Arrow columnar vector extraction & array builder helpers
    # ------------------------------------------------------------------

    # Stateful per-column vector extractor supporting:
    # - `Arrow::ListArray` of `Float32Array` or `Float64Array` (zero-copy!)
    # - `Arrow::ListArray` of `Int32Array` or `Int64Array`
    # - `Arrow::Utf8ViewArray` containing JSON/bracket vectors (`"[0.1, 0.2]"`)
    #   with single-entry byte cache so broadcast query literals are parsed once per batch
    # - `Arrow::ConstantArray` wrapping any of the above (parsed/extracted once!)
    class VectorColumnReader
      getter length : Int32

      @source : Arrow::ColumnArray
      @is_constant : Bool
      @const_resolved : Bool = false
      @const_value : VectorSlice? = nil
      @const_backing : Array(Float64)? = nil

      @cached_bytes : Bytes? = nil
      @cached_parsed : Array(Float64)? = nil
      @scratch : Array(Float64)? = nil

      def initialize(array : Arrow::ColumnArray)
        @length = array.length
        if array.is_a?(Arrow::ConstantArray)
          @is_constant = true
          @source = array.value
        else
          @is_constant = false
          @source = array
        end
      end

      # Returns a `VectorSlice` (`Slice(Float32) | Slice(Float64)`) for `row`,
      # or `nil` if `row` is null. The returned slice is valid until the next call
      # to `#at?` on this reader.
      def at?(row : Int32) : VectorSlice?
        if @is_constant
          unless @const_resolved
            @const_resolved = true
            val = extract_row(@source, 0)
            @const_value = val
          end
          return @const_value
        end

        extract_row(@source, row)
      end

      # Returns the dimensionality of row `row`, or `nil` if null.
      # Fast O(1) path for `ListArray` without touching element values.
      def dims_at?(row : Int32) : Int64?
        actual_row = @is_constant ? 0 : row
        src = @source
        return nil if src.null?(actual_row)

        if src.is_a?(Arrow::ListArray)
          s, e = src.value_range(actual_row)
          return (e - s).to_i64
        end

        if vec = at?(row)
          vec.size.to_i64
        else
          nil
        end
      end

      private def extract_row(src : Arrow::ColumnArray, row : Int32) : VectorSlice?
        return nil if src.null?(row)

        case src
        when Arrow::ListArray
          s, e = src.value_range(row)
          count = e - s
          vals = src.values
          case vals
          when Arrow::Float32Array
            if v = vals.validity
              (s...e).each do |idx|
                return nil if v.null?(idx)
              end
            end
            Slice.new(vals.values_ptr + s, count)
          when Arrow::Float64Array
            if v = vals.validity
              (s...e).each do |idx|
                return nil if v.null?(idx)
              end
            end
            Slice.new(vals.values_ptr + s, count)
          when Arrow::Int64Array
            extract_int_list(vals, s, e)
          when Arrow::Int32Array
            extract_int_list(vals, s, e)
          else
            raise TypeError.new("Unsupported ListArray element type for vector: #{vals.data_type}")
          end
        when Arrow::Utf8ViewArray
          bytes = src.raw_bytes(row)
          if (cb = @cached_bytes) && (cp = @cached_parsed) && cb == bytes
            return Slice.new(cp.to_unsafe, cp.size)
          end
          parsed = Vector.parse_vector_f64(bytes)
          @cached_bytes = bytes
          @cached_parsed = parsed
          Slice.new(parsed.to_unsafe, parsed.size)
        else
          raise TypeError.new("Unsupported vector column type: #{src.data_type} (#{src.class})")
        end
      end

      private def extract_int_list(
        vals : Arrow::PrimitiveArray(T),
        s : Int32,
        e : Int32,
      ) : Slice(Float64)? forall T
        if v = vals.validity
          (s...e).each do |idx|
            return nil if v.null?(idx)
          end
        end
        buf = @scratch ||= [] of Float64
        buf.clear
        ptr = vals.values_ptr
        i = s
        while i < e
          buf << ptr[i].to_f64
          i += 1
        end
        Slice.new(buf.to_unsafe, buf.size)
      end
    end

    # Convenience one-shot vector extractor for a single row of any supported column array.
    # For batch loops, prefer `VectorColumnReader` to benefit from constant/literal caching.
    def self.extract_vector(array : Arrow::ColumnArray, row : Int32) : VectorSlice?
      VectorColumnReader.new(array).at?(row)
    end

    # Builds an off-GC `Arrow::ListArray` of `Float32` embeddings from Crystal arrays.
    def self.float32_list_array(
      vectors : Array(Array(Float32)?),
      pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
    ) : Arrow::ListArray
      list_builder = Arrow::ListArrayBuilder.new(vectors.size, pool: pool)
      val_builder = Arrow::PrimitiveArrayBuilder(Float32).new(vectors.size * 4, pool: pool)
      begin
        vectors.each do |vec|
          if vec.nil?
            list_builder.append_null
          else
            vec.each { |v| val_builder.append(v) }
            list_builder.append_list(vec.size)
          end
        end
        values = val_builder.finish
        begin
          list_builder.finish(values)
        rescue ex
          values.release
          raise ex
        end
      rescue ex
        list_builder.release
        val_builder.release
        raise ex
      end
    end

    # Builds an off-GC `Arrow::ListArray` of `Float64` embeddings from Crystal arrays.
    def self.float64_list_array(
      vectors : Array(Array(Float64)?),
      pool : Arrow::MemoryPool = Arrow::MemoryPool.default,
    ) : Arrow::ListArray
      list_builder = Arrow::ListArrayBuilder.new(vectors.size, pool: pool)
      val_builder = Arrow::PrimitiveArrayBuilder(Float64).new(vectors.size * 4, pool: pool)
      begin
        vectors.each do |vec|
          if vec.nil?
            list_builder.append_null
          else
            vec.each { |v| val_builder.append(v) }
            list_builder.append_list(vec.size)
          end
        end
        values = val_builder.finish
        begin
          list_builder.finish(values)
        rescue ex
          values.release
          raise ex
        end
      rescue ex
        list_builder.release
        val_builder.release
        raise ex
      end
    end
  end
end
