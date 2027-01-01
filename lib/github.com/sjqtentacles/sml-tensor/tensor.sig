(* tensor.sig

   N-dimensional dense arrays of reals in pure Standard ML (Basis only).

   A value of type `t` is an immutable, contiguous, row-major tensor: a
   `real vector` of data together with a `shape` (a list of non-negative
   dimension sizes). The rank is the length of the shape; a rank-0 tensor
   (shape `[]`) is a scalar holding a single element. The number of elements
   `numel` is the product of the shape (the empty product, 1, for a scalar).

   Indexing is zero-based and row-major: for shape `[d0, d1, ..., d{k-1}]` the
   element at multi-index `[i0, ..., i{k-1}]` lives at flat offset
   `sum_j i_j * stride_j`, where `stride_j` is the product of the dimensions
   after axis `j`.

   Conventions:
   - All operations are pure; tensors never mutate after construction.
   - Shape errors (size mismatches, negative dimensions, more than 2^31 - 1
     elements (counting zero-sized dimensions as 1), bad axes, non-broadcastable operands,
     ragged rows, malformed `einsum` specs) raise `Shape` with a message.
   - Elementwise binary operations broadcast their operands using NumPy rules:
     shapes are right-aligned and, per axis, the sizes must be equal or one of
     them must be 1 (which is then stretched).
   - Reals are inexact: compare with `approxEq eps` and print through the
     fixed-point `fmtReal` (a decimal point whenever d >= 1, leading '-' not
     '~') so output is byte-identical across MLton and Poly/ML. The one
     exception is negative zero, which `fmtReal` and `toString` print as
     "0.0" under MLton and "-0.0" under Poly/ML; `pretty` prints "-0.0"
     under both.
   - Every `axis` argument may be negative, counting from the end: `~1` is
     the last axis and `~rank` the first. Anything outside `~rank .. rank-1`
     raises `Shape`.
   - NaN: the maximum and minimum functions (`maxAll`, `minAll`, `argmaxAll`,
     `argminAll`, `maxAxis`, `minAxis`, `argmaxAxis`, `argminAxis`, `maximum`,
     `minimum`) skip NaN and give NaN (index 0) only when every candidate is
     NaN. Everything else propagates NaN as ordinary arithmetic does.
   - Signed zeros: `maximum`, `minimum` and `minAxis` order ~0.0 below 0.0
     (IEEE 754-2019 maximumNumber / minimumNumber). `maxAll`, `minAll` and
     `maxAxis` are older and use `Real.max` / `Real.min`, whose choice
     between 0.0 and ~0.0 on a tie depends on the compiler. `sum` starts
     from 0.0, so a lane of ~0.0 sums to 0.0; `cumsum` starts from the
     lane's first element and keeps a leading ~0.0.
   - Empty tensors: `sumAll` is 0.0, `prodAll` is 1.0, `meanAll` and `mean`
     over a size-0 axis are NaN, and the maximum and minimum functions raise
     `Shape` when they would have to pick from nothing. A reduction over a
     size-0 axis whose result is itself empty (`minAxis 0 (zeros [0, 0])`)
     picks nothing and returns the empty tensor, and `norm` over a size-0
     axis is 0.0 for every p.
   - Sizes up to the 2^31 - 1 element limit are taken literally: `fill`,
     `pad`, `tile`, `repeat` and the like allocate what they are asked for,
     and `split axis k` of an empty axis builds k empty tensors. *)

signature TENSOR =
sig
  type t

  exception Shape of string

  (* ---- construction ---- *)

  (* fromList shape data : build from a row-major element list. Raises Shape if
     `length data <> product shape`. *)
  val fromList  : int list -> real list -> t
  val fromArray : int list -> real array -> t
  (* A rank-0 scalar holding x. *)
  val scalar    : real -> t
  (* fill shape x : every element equal to x. *)
  val fill      : int list -> real -> t
  val zeros     : int list -> t
  val ones      : int list -> t
  (* 2-D convenience: build from equal-length rows (raises Shape on ragged). *)
  val fromRows  : real list list -> t
  (* tabulate shape f : element at multi-index `idx` is `f idx`; `f` is called
     once per element in row-major order. *)
  val tabulate  : int list -> (int list -> real) -> t
  (* arange n : the rank-1 tensor [0.0, 1.0, ..., n-1]. Raises Shape if
     n < 0 or n > 2^31 - 1. *)
  val arange    : int -> t
  (* linspace (lo, hi, n) : n evenly spaced values, both endpoints included.
     Element i is `lo + i * ((hi - lo) / (n - 1))`, except that the last is
     exactly `hi`; n = 1 gives [lo] (also when an endpoint is not finite,
     where NumPy gives NaN) and n = 0 the empty tensor. Raises Shape if
     n < 0 or n > 2^31 - 1. *)
  val linspace  : real * real * int -> t
  (* eye n : the n-by-n identity matrix. *)
  val eye       : int -> t

  (* ---- introspection ---- *)

  val shape   : t -> int list
  val rank    : t -> int
  val numel   : t -> int
  (* Flattened row-major contents. *)
  val toList  : t -> real list
  val toArray : t -> real array
  (* Rows of a rank-2 tensor; raises Shape otherwise. *)
  val toRows  : t -> real list list
  (* Element at a multi-index; raises Shape on rank/range errors. *)
  val sub     : t -> int list -> real
  (* Row-major strides of the shape: entry j is the product of the dimensions
     after axis j (so `[3,4,5]` has strides `[20,5,1]`). *)
  val strides : t -> int list

  (* ---- shape transformations ---- *)

  (* Reinterpret the same data under a new shape of equal numel. Exactly one
     dimension may be `~1`; it is inferred from the others (raises Shape if
     they do not divide numel, or if one of them is 0). *)
  val reshape   : int list -> t -> t
  (* Collapse to a rank-1 tensor. *)
  val flatten   : t -> t
  (* Reverse all axes (generalised matrix transpose). *)
  val transpose : t -> t
  (* General axis permutation; `perm` must be a permutation of 0..rank-1. *)
  val permute   : int list -> t -> t
  (* Broadcast (read-only stretch) to a compatible larger shape. *)
  val broadcastTo : int list -> t -> t
  (* swapAxes a b : exchange two axes. *)
  val swapAxes  : int -> int -> t -> t
  (* moveAxis src dst : take axis `src` out and put it back at position `dst`
     of the result; the other axes keep their order (NumPy `moveaxis`). *)
  val moveAxis  : int -> int -> t -> t
  (* Drop every axis of size 1. *)
  val squeeze   : t -> t
  (* Drop one axis, which must have size 1. *)
  val squeezeAxis : int -> t -> t
  (* expandDims axis : insert an axis of size 1 at position `axis` of the
     result (0 .. rank, or ~1 .. ~(rank+1) from the end, so `~1` appends). *)
  val expandDims  : int -> t -> t

  (* ---- indexing and slicing ---- *)

  (* slice ranges t : apply one `(start, stop, step)` range to each leading
     axis; axes beyond the list are kept whole. A range selects positions
     start, start+step, ... up to but not including stop, as Python's
     `start:stop:step` does: a negative start or stop counts from the end of
     the axis, and out-of-range bounds are clamped, never an error. With a
     negative step the positions run backwards, and because `~1` means "the
     last position", running down through position 0 needs a stop at or below
     `~(d+1)` for an axis of size d: `(~1, ~(d+1), ~1)` reverses the axis.
     Raises Shape on a zero step or more ranges than axes. *)
  val slice : (int * int * int) list -> t -> t
  (* index axis i : the sub-tensor at position i of `axis`; the axis is
     removed. i may be negative (from the end). *)
  val index : int -> int -> t -> t
  (* take axis positions : select positions of `axis` in the given order;
     repeats are allowed and each may be negative. *)
  val take  : int -> int list -> t -> t
  (* Reverse one axis. *)
  val flip  : int -> t -> t
  (* roll axis shift : rotate an axis; the element at position i moves to
     position (i + shift) mod d. *)
  val roll  : int -> int -> t -> t

  (* ---- joining and repeating ---- *)

  (* concat axis ts : join along an existing axis. All operands must have the
     same rank (at least 1) and the same sizes on every other axis. Raises
     Shape on an empty list. *)
  val concat : int -> t list -> t
  (* stack axis ts : join equal-shaped tensors along a new axis inserted at
     `axis` (0 .. rank, or negative as for expandDims). *)
  val stack  : int -> t list -> t
  (* split axis k : cut into k equal parts along `axis`; raises Shape unless
     k > 0 divides the axis size. `concat axis (split axis k t)` is `t`. *)
  val split  : int -> int -> t -> t list
  (* tile reps t : repeat the whole tensor `reps` times per axis (NumPy
     `tile`): a short `reps` is padded with leading 1s, a long one gives the
     tensor leading axes of size 1 first. *)
  val tile   : int list -> t -> t
  (* repeat axis k : repeat each element k times along `axis` (NumPy
     `repeat`), so [1,2] becomes [1,1,2,2] for k = 2. *)
  val repeat : int -> int -> t -> t
  (* pad widths x t : add `(before, after)` cells of the constant `x` to each
     leading axis; axes beyond the list are not padded. Raises Shape on a
     negative width or more pairs than axes. *)
  val pad    : (int * int) list -> real -> t -> t

  (* ---- elementwise ---- *)

  val map    : (real -> real) -> t -> t
  (* Like map, with the element's multi-index. *)
  val mapi   : (int list * real -> real) -> t -> t
  (* Broadcasting elementwise combine. *)
  val map2   : (real * real -> real) -> t -> t -> t
  val add    : t -> t -> t
  val sub'   : t -> t -> t
  val mul    : t -> t -> t
  val divide : t -> t -> t
  val neg    : t -> t
  val scale     : real -> t -> t
  val addScalar : real -> t -> t

  (* Broadcasting elementwise maximum and minimum, as IEEE 754-2019
     maximumNumber / minimumNumber (NumPy's `fmax` / `fmin`): a NaN operand
     is skipped, the result is NaN only when both are NaN, and ~0.0 is
     smaller than 0.0, so `maximum` of the two is 0.0 and `minimum` is ~0.0
     in either order, under both compilers. *)
  val maximum : t -> t -> t
  val minimum : t -> t -> t
  (* clip (lo, hi) : limit every element to [lo, hi], computed as
     min (max (x, lo), hi) like NumPy, so every element becomes `hi` when
     lo > hi. A NaN element stays NaN; a NaN bound leaves that side open. *)
  val clip    : real * real -> t -> t
  (* Broadcasting comparisons giving a mask of 1.0 (true) and 0.0 (false).
     A comparison with NaN is false. `eq` is IEEE equality (`Real.==`). *)
  val lt : t -> t -> t
  val le : t -> t -> t
  val gt : t -> t -> t
  val ge : t -> t -> t
  val eq : t -> t -> t
  (* where' c a b : take from `a` where the mask `c` is non-zero and from `b`
     elsewhere; the three operands broadcast together. (`where` is a reserved
     word in Standard ML, hence the prime, as for `sub'`.) *)
  val where' : t -> t -> t -> t
  (* Is any element non-zero? Are all of them? NaN counts as non-zero;
     `any` of an empty tensor is false and `all` of one is true. *)
  val any : t -> bool
  val all : t -> bool
  (* pow p t : every element x raised to the power p. `Math.pow (x, p)`
     except where IEEE 754-2019 (9.2.1) and the Basis Library differ, where
     the IEEE (and NumPy) result is returned under both compilers:
     x to the power 0.0 or ~0.0 is 1.0 for every x, NaN included;
     1.0 to any power is 1.0, NaN included; ~1.0 to the power +-inf is 1.0. *)
  val pow     : real -> t -> t
  (* max (x, 0); NaN stays NaN. *)
  val relu    : t -> t
  (* 1 / (1 + exp (~x)), computed without overflow for any x. *)
  val sigmoid : t -> t

  (* ---- reductions over all elements ----

     The maximum and minimum functions, including `argmaxAll` and `maxAxis`,
     skip NaN elements; the result is NaN (index 0) only if all are NaN. *)

  val sumAll  : t -> real
  val prodAll : t -> real
  val maxAll  : t -> real
  val minAll  : t -> real
  val meanAll : t -> real
  (* Flat index of the (first) maximum element. *)
  val argmaxAll : t -> int
  (* Flat index of the (first) minimum element. *)
  val argminAll : t -> int

  (* ---- reductions along one axis (the axis is removed) ----

     To keep the reduced axis with size 1 (NumPy's `keepdims`), compose with
     `expandDims`: `expandDims axis (sum axis t)`. *)

  val sum     : int -> t -> t
  val mean    : int -> t -> t
  val maxAxis : int -> t -> t
  (* Lane minimum; NaN is skipped and ~0.0 counts as smaller than 0.0. *)
  val minAxis : int -> t -> t
  val prod    : int -> t -> t
  (* Population variance and standard deviation (divisor n, not n - 1). *)
  val variance : int -> t -> t
  val std      : int -> t -> t
  (* Position along the axis of the first maximum / minimum of each lane,
     listed in row-major order of the reduced shape. *)
  val argmaxAxis : int -> t -> int list
  val argminAxis : int -> t -> int list
  (* norm p axis : vector p-norm along an axis for p >= 1: sum of absolute
     values (p = 1.0), Euclidean (p = 2.0), largest absolute value
     (p = Real.posInf), otherwise (sum |x|^p)^(1/p). Raises Shape if p < 1.
     A NaN in a lane makes its norm NaN. *)
  val norm    : real -> int -> t -> t
  (* Sum over several distinct axes at once. *)
  val sumAxes : int list -> t -> t
  (* reduceAxis f axis : the general reduction; `f` receives each lane's
     elements in order as a list (empty for a size-0 axis). *)
  val reduceAxis : (real list -> real) -> int -> t -> t

  (* ---- along one axis, shape preserved ---- *)

  (* Running sum and running product. The first element of each lane is
     copied as it is (a leading ~0.0 stays ~0.0, as in NumPy). *)
  val cumsum  : int -> t -> t
  val cumprod : int -> t -> t
  (* softmax axis : exp (x) / sum (exp (x)) along the axis, computed after
     subtracting the lane maximum so it cannot overflow. Each lane of finite
     values (and ~inf, which gets 0.0) sums to 1. A lane containing +inf
     takes the limit: its k elements equal to +inf get 1/k each and the
     others 0.0. A lane with a NaN, or of nothing but ~inf, is all NaN. *)
  val softmax   : int -> t -> t
  (* logSumExp axis : ln (sum (exp (x))) along the axis (the axis is
     removed), stable in the same way; ~inf for a size-0 axis or a lane of
     nothing but ~inf, +inf for a lane containing +inf. *)
  val logSumExp : int -> t -> t

  (* ---- matrix structure ---- *)

  (* Rank 1 to the square matrix with it on the main diagonal. *)
  val diag     : t -> t
  (* Rank 2 (any shape) to its main diagonal, of length min (rows, cols). *)
  val diagonal : t -> t
  (* Sum of the main diagonal of a rank-2 tensor. *)
  val trace    : t -> real
  (* tril k / triu k : zero the elements above / below the k-th diagonal
     (k = 0 is the main diagonal, k > 0 above it) of the matrices held in the
     last two axes. Raises Shape below rank 2. *)
  val tril : int -> t -> t
  val triu : int -> t -> t

  (* ---- linear algebra ---- *)

  (* Matrix product. Accepts 2-D*2-D, 1-D*2-D, 2-D*1-D and 1-D*1-D (the last
     gives a scalar). Raises Shape on incompatible inner dimensions.
     When either operand has rank 3 or more the NumPy `matmul` rule applies:
     the last two axes are the matrices and the leading axes broadcast; a
     rank-1 operand is treated as a row (on the left) or a column (on the
     right) and that axis is dropped from the result. A rank-0 operand raises
     Shape. *)
  val matmul : t -> t -> t
  (* Dot product of two equal-length rank-1 tensors. *)
  val dot    : t -> t -> real
  (* Frobenius norm: sqrt of the sum of squares. *)
  val normFro : t -> real
  (* tensordot n a b : contract the last n axes of `a` with the first n axes
     of `b` (which must have the same sizes); the result has the remaining
     axes of `a` followed by those of `b`. n = 0 is the outer product and
     n = 1 on two matrices is matmul. *)
  val tensordot : int -> t -> t -> t
  (* Outer product of two rank-1 tensors: shape [m, n]. *)
  val outer : t -> t -> t
  (* Kronecker product of two rank-2 tensors: [m,n] by [p,q] gives
     [m*p, n*q]. *)
  val kron  : t -> t -> t

  (* ---- einsum-lite ----

     A general Einstein-summation over any number of operands, written
     "<in0>,<in1>,...-><out>" with single-letter indices, e.g.
     "ij,jk->ik" (matmul), "ij->ji" (transpose), "ii->" (trace),
     "i,i->" (dot), "ij->" (sum all). Repeated indices not present in the
     output are summed. Spaces are ignored. Raises Shape if an index is not an
     ASCII letter or digit, or is repeated in the output. *)
  val einsum : string -> t list -> t

  (* ---- traversal ---- *)

  (* Fold and iterate over the elements in row-major order. *)
  val foldl : (real * 'a -> 'a) -> 'a -> t -> 'a
  val app   : (real -> unit) -> t -> unit

  (* ---- comparison & formatting ---- *)

  (* Same shape and every element within `eps` (absolute). *)
  val approxEq : real -> t -> t -> bool
  (* Same shape and every element equal under `Real.==` (so NaN differs from
     itself and 0.0 equals ~0.0). *)
  val equal    : t -> t -> bool
  (* relEq tol a b : same shape and, per element, either equal or
     |x - y| <= tol * max (|x|, |y|). *)
  val relEq    : real -> t -> t -> bool
  (* Fixed-point formatting: `fmtReal d x` shows a finite `x` with `d`
     fractional digits and a leading '-' (never '~') for negatives. For
     d >= 1 there is always a decimal point; d = 0 prints none ("5"). A
     non-zero value that rounds to zero from below keeps its sign ("-0.00").
     NaN prints as "nan" and the infinities as "inf" and "-inf".
     Compiler-dependent, as `Real.fmt` is: negative zero itself prints as
     "0.0" under MLton and "-0.0" under Poly/ML, and d > 200 raises Size
     under Poly/ML only. Raises Size (not Shape) if d < 0. *)
  val fmtReal  : int -> real -> string
  (* Compact rendering with `d` fractional digits: a `tensor(shape=[..])`
     header line, then every element on one line as a flat list. Cells are
     formatted by `fmtReal`, with its compiler-dependent cases; a negative
     `d` raises Size when there is at least one element to format. *)
  val toString : int -> t -> string
  (* Structured rendering with `d` fractional digits: the same header line,
     then nested brackets with one innermost row per line, cells
     right-aligned to the widest one shown, and a blank line between the
     blocks of a tensor of rank 3 or more. An axis longer than 8 shows its
     first 3 and last 3 entries around `...`. No trailing newline.
     Cells look like `fmtReal`'s, but the output is the same bytes under
     both compilers for every value: negative zero is "-0.0" (with the same
     column width everywhere), every NaN is "nan", the infinities are "inf"
     and "-inf". Raises Shape if d < 0 or d > 200, also for an empty tensor. *)
  val pretty   : int -> t -> string
end
