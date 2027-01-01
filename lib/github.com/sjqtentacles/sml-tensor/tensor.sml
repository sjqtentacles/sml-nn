(* tensor.sml

   N-dimensional dense arrays of reals. Storage is an immutable, contiguous,
   row-major `real vector` plus its integer shape. See tensor.sig for the
   contract. The arithmetic kernels are pure +,-,*,/ over the data, so their
   results are byte-identical across MLton and Poly/ML; the functions that
   call `Math` (`normFro`, `std`, `norm`, `pow`, `sigmoid`, `softmax`,
   `logSumExp`) defer to the platform libm and are accurate to a few ulps.

   Implementation notes. Every copying shape operation (permute, broadcast,
   slice, take, flip, roll, tile, repeat) is a "separable gather": the source
   offset of an output element is a sum of one term per output axis. Each
   axis gets a small table of those terms and one loop nest (`walk`) adds
   them up, so no coordinate list is allocated per element. *)

structure Tensor :> TENSOR =
struct
  exception Shape of string

  type t = { shape : int list, data : real vector }

  val maxElems = 2147483647
  val emptyData : real vector = Vector.fromList []

  (* product of a dimension list (empty product = 1, so a scalar has numel 1) *)
  fun iprod xs = List.foldl (op * ) 1 xs

  (* Number of elements of a shape supplied by the caller. Raises Shape on a
     negative dimension, and when the product of the non-zero dimensions
     exceeds 2^31 - 1: that bound keeps every stride and offset inside a
     32-bit `int`, and makes both compilers agree on what is too large. *)
  fun checkShape s =
    let
      fun go (d, acc) =
        if d < 0 then raise Shape "negative dimension"
        else if d = 0 then acc
        else if acc > 2147483647 div d then raise Shape "too many elements"
        else acc * d
      val n = List.foldl go 1 s
    in if List.exists (fn d => d = 0) s then 0 else n end

  (* overflow-checked product and sum of two non-negative sizes *)
  fun mulDim (a, b) =
    if a = 0 orelse b = 0 then 0
    else if a > maxElems div b then raise Shape "too many elements"
    else a * b
  fun addDim (a, b) =
    if a > maxElems - b then raise Shape "too many elements" else a + b

  (* row-major strides: stride_j = product of the dimensions after axis j *)
  fun stridesOf s =
    let fun go [] = []
          | go (_ :: rest) = iprod rest :: go rest
    in go s end

  (* coordinates of a flat offset, given the strides of its shape *)
  fun unravel (strides, flat) =
    let fun go ([], _) = []
          | go (st :: sts, f) = (f div st) :: go (sts, f mod st)
    in go (strides, flat) end

  fun insertAt (xs, 0, v) = v :: xs
    | insertAt (x :: xs, n, v) = x :: insertAt (xs, n - 1, v)
    | insertAt ([], n, v) = if n = 0 then [v] else raise Shape "insertAt: out of range"

  fun nub xs =
    let fun go ([], _) = []
          | go (x :: rest, seen) =
              if List.exists (fn y => y = x) seen then go (rest, seen)
              else x :: go (rest, x :: seen)
    in go (xs, []) end

  (* dot of strides with a coordinate list -> flat offset *)
  fun flatOf (strides, coords) =
    ListPair.foldlEq (fn (st, c, acc) => acc + st * c) 0 (strides, coords)

  (* An axis argument may count from the end: ~1 is the last axis. `n` is the
     number of valid positions (the rank, or rank + 1 when inserting). *)
  fun normAxis (n, axis) =
    if axis >= 0 andalso axis < n then axis
    else if axis < 0 andalso axis >= ~n then axis + n
    else raise Shape "axis out of range"

  (* a position along an axis of size d, also countable from the end *)
  fun normIndex name (d, i) =
    if i >= 0 andalso i < d then i
    else if i < 0 andalso i >= ~d then i + d
    else raise Shape (name ^ ": index out of range")

  (* ---- the gather kernel ---- *)

  (* walk (tabs, leaf): call `leaf` on the sum of one entry from each table,
     for every combination, in row-major order (last table fastest). *)
  fun walk (tabs : int vector list, leaf : int -> unit) =
    let
      fun go ([], base) = leaf base
        | go ([tab], base) =
            let
              val n = Vector.length tab
              fun lp j = if j = n then ()
                         else (leaf (base + Vector.sub (tab, j)); lp (j + 1))
            in lp 0 end
        | go (tab :: rest, base) =
            let
              val n = Vector.length tab
              fun lp j = if j = n then ()
                         else (go (rest, base + Vector.sub (tab, j)); lp (j + 1))
            in lp 0 end
    in go (tabs, 0) end

  (* the same over two operands at once *)
  fun walk2 (tabs : (int vector * int vector) list, leaf : int * int -> unit) =
    let
      fun go ([], x, y) = leaf (x, y)
        | go ((ta, tb) :: rest, x, y) =
            let
              val n = Vector.length ta
              fun lp j =
                if j = n then ()
                else (go (rest, x + Vector.sub (ta, j), y + Vector.sub (tb, j));
                      lp (j + 1))
            in lp 0 end
    in go (tabs, 0, 0) end

  (* total = checkShape outShape > 0 *)
  fun gatherInto (outShape, total, tabs, data : real vector) : t =
    let
      val out = Array.array (total, 0.0)
      val pos = ref 0
      val () = walk (tabs, fn off =>
                 (Array.update (out, !pos, Vector.sub (data, off));
                  pos := !pos + 1))
    in { shape = outShape, data = Array.vector out } end

  fun idTab (d, st) = Vector.tabulate (d, fn i => i * st)

  (* gatherSel (t, sels): per axis, NONE keeps the axis; SOME (n, f) makes it
     n long with output position i reading source position f i. *)
  fun gatherSel (t : t, sels : (int * (int -> int)) option list) : t =
    let
      val s = #shape t
      val newshape =
        ListPair.mapEq (fn (d, NONE) => d | (_, SOME (n, _)) => n) (s, sels)
      val total = checkShape newshape
      fun tabs ([], _, _) = []
        | tabs (d :: ds, st :: sts, sel :: sels) =
            (case sel of
               NONE => idTab (d, st)
             | SOME (n, f) => Vector.tabulate (n, fn i => f i * st))
            :: tabs (ds, sts, sels)
        | tabs _ = raise Shape "gather: internal rank mismatch"
    in
      if total = 0 then { shape = newshape, data = emptyData }
      else gatherInto (newshape, total, tabs (s, stridesOf s, sels), #data t)
    end

  fun selAxis (t : t, ax, sel) =
    gatherSel (t, List.tabulate (length (#shape t),
                                 fn k => if k = ax then SOME sel else NONE))

  (* Tables that read a tensor of shape `src` as if broadcast to `target`
     (all of whose dimensions are positive); `unit` scales the strides. *)
  fun bcastTabs (src, target, unit) =
    let
      val padded = List.tabulate (length target - length src, fn _ => 1) @ src
      fun go ([], _, _) = []
        | go (p :: ps, st :: sts, d :: ds) =
            (if p = d then idTab (d, st * unit)
             else Vector.tabulate (d, fn _ => 0)) :: go (ps, sts, ds)
        | go _ = raise Shape "broadcast: internal rank mismatch"
    in go (padded, stridesOf padded, target) end

  (* ---- construction ---- *)

  fun build (s, v) =
    if checkShape s = Vector.length v then { shape = s, data = v }
    else raise Shape "data length does not match shape"

  fun fromList s xs = build (s, Vector.fromList xs)
  fun fromArray s a = build (s, Array.vector a)
  fun scalar x = { shape = [], data = Vector.fromList [x] }
  fun fill s x = { shape = s, data = Vector.tabulate (checkShape s, fn _ => x) }
  fun zeros s = fill s 0.0
  fun ones s = fill s 1.0
  fun fromRows rows =
    let
      val r = length rows
      val c = case rows of [] => 0 | (x :: _) => length x
      val () = if List.all (fn row => length row = c) rows then ()
               else raise Shape "fromRows: ragged rows"
    in fromList [r, c] (List.concat rows) end

  fun tabulate s f : t =
    let
      val total = checkShape s
      val strides = stridesOf s
    in { shape = s, data = Vector.tabulate (total, fn i => f (unravel (strides, i))) } end

  fun arange n : t =
    if n < 0 then raise Shape "arange: negative length"
    else { shape = [n], data = Vector.tabulate (checkShape [n], Real.fromInt) }

  fun linspace (lo, hi, n) : t =
    if n < 0 then raise Shape "linspace: negative length"
    else if n = 1 then { shape = [1], data = Vector.fromList [lo] }
    else
      let
        val n = checkShape [n]
        val step = (hi - lo) / Real.fromInt (n - 1)
      in { shape = [n],
           data = Vector.tabulate (n, fn i =>
                    if i = n - 1 then hi else lo + Real.fromInt i * step) }
      end

  fun eye n : t =
    let val total = checkShape [n, n]
    in { shape = [n, n],
         data = Vector.tabulate (total, fn p =>
                  if p div n = p mod n then 1.0 else 0.0) }
    end

  (* ---- introspection ---- *)

  fun shape ({ shape = s, ... } : t) = s
  fun rank t = length (shape t)
  fun numel ({ data, ... } : t) = Vector.length data
  fun strides t = stridesOf (shape t)
  fun toList ({ data, ... } : t) = Vector.foldr (op ::) [] data
  fun toArray ({ data, ... } : t) =
    Array.tabulate (Vector.length data, fn i => Vector.sub (data, i))

  fun toRows (t : t) =
    case shape t of
      [r, c] => List.tabulate (r, fn i =>
                  List.tabulate (c, fn j => Vector.sub (#data t, i * c + j)))
    | _ => raise Shape "toRows: not rank-2"

  fun sub (t : t) idx =
    let
      val s = shape t
      val () = if length idx = length s then ()
               else raise Shape "sub: index rank mismatch"
      val () = ListPair.appEq
                 (fn (i, d) => if i >= 0 andalso i < d then ()
                               else raise Shape "sub: index out of range")
                 (idx, s)
    in Vector.sub (#data t, flatOf (stridesOf s, idx)) end

  (* ---- shape transforms ---- *)

  fun reshape newshape (t : t) =
    let
      val n = numel t
      val holes = List.filter (fn d => d = ~1) newshape
      val rest = List.filter (fn d => d <> ~1) newshape
    in
      if length holes = 1 andalso List.all (fn d => d >= 0) rest then
        (* exactly one ~1: infer it from the others *)
        let
          val known = checkShape rest
          val () = if known = 0 then
                     raise Shape "reshape: cannot infer ~1 next to a 0 dimension"
                   else if n mod known <> 0 then
                     raise Shape "reshape: size mismatch"
                   else ()
          val inferred = n div known
        in { shape = List.map (fn d => if d = ~1 then inferred else d) newshape,
             data = #data t }
        end
      else if checkShape newshape = n then { shape = newshape, data = #data t }
      else raise Shape "reshape: size mismatch"
    end

  fun flatten (t : t) = { shape = [numel t], data = #data t }

  fun permute perm (t : t) =
    let
      val s = shape t
      val n = length s
      val () = if length perm = n then () else raise Shape "permute: bad length"
      val () = if List.all (fn p => p >= 0 andalso p < n) perm
                  andalso length (nub perm) = n
               then () else raise Shape "permute: not a permutation"
      val newshape = List.map (fn p => List.nth (s, p)) perm
      val total = numel t
    in
      if total = 0 then { shape = newshape, data = emptyData }
      else if perm = List.tabulate (n, fn i => i) then t
      else
        let
          val sv = Vector.fromList s
          val stv = Vector.fromList (stridesOf s)
          val tabs = List.map (fn p => idTab (Vector.sub (sv, p), Vector.sub (stv, p))) perm
        in gatherInto (newshape, total, tabs, #data t) end
    end

  fun transpose (t : t) =
    let val n = rank t
    in permute (List.tabulate (n, fn i => n - 1 - i)) t end

  fun swapAxes a b (t : t) =
    let
      val n = rank t
      val a' = normAxis (n, a) and b' = normAxis (n, b)
    in permute (List.tabulate (n, fn i => if i = a' then b'
                                          else if i = b' then a' else i)) t
    end

  fun moveAxis src dst (t : t) =
    let
      val n = rank t
      val s' = normAxis (n, src) and d' = normAxis (n, dst)
      val others = List.filter (fn i => i <> s') (List.tabulate (n, fn i => i))
    in permute (List.take (others, d') @ [s'] @ List.drop (others, d')) t end

  fun broadcastTo target (t : t) =
    let
      val total = checkShape target
      val s = shape t
      val ns = length s and nt = length target
      val () = if nt >= ns then ()
               else raise Shape "broadcastTo: target rank too small"
      val padded = List.tabulate (nt - ns, fn _ => 1) @ s
      val () = ListPair.appEq
                 (fn (a, b) => if a = b orelse a = 1 then ()
                               else raise Shape "broadcastTo: incompatible shape")
                 (padded, target)
    in
      if s = target then t
      else if total = 0 then { shape = target, data = emptyData }
      else gatherInto (target, total, bcastTabs (s, target, 1), #data t)
    end

  fun squeeze (t : t) : t =
    { shape = List.filter (fn d => d <> 1) (shape t), data = #data t }

  fun squeezeAxis axis (t : t) : t =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
    in
      if List.nth (s, ax) = 1
      then { shape = List.take (s, ax) @ List.drop (s, ax + 1), data = #data t }
      else raise Shape "squeezeAxis: axis size is not 1"
    end

  fun expandDims axis (t : t) : t =
    let
      val s = shape t
      val ax = normAxis (length s + 1, axis)
    in { shape = insertAt (s, ax, 1), data = #data t } end

  (* ---- indexing and slicing ---- *)

  (* positions selected by (start, stop, step) on an axis of size d, with
     NumPy's clamping: as a count and a function from output position *)
  fun sliceSel (d, (start, stop, step)) =
    if step = 0 then raise Shape "slice: zero step"
    else if step > 0 then
      let
        fun cl x =
          let val y = if x < 0 then x + d else x
          in if y < 0 then 0 else if y > d then d else y end
        val a = cl start and b = cl stop
        val n = if b > a then (b - a - 1) div step + 1 else 0
      in (n, fn i => a + i * step) end
    else
      let
        fun cl x =
          let val y = if x < 0 then x + d else x
          in if y < ~1 then ~1 else if y > d - 1 then d - 1 else y end
        val a = cl start and b = cl stop
        val n = if a > b then (b + 1 - a) div step + 1 else 0
      in (n, fn i => a + i * step) end

  fun slice specs (t : t) =
    let
      val s = shape t
      val n = length s
      val k = length specs
      val () = if k <= n then () else raise Shape "slice: more ranges than axes"
      val sels =
        ListPair.map (fn (d, spec) => SOME (sliceSel (d, spec)))
                     (List.take (s, k), specs)
        @ List.tabulate (n - k, fn _ => NONE)
    in gatherSel (t, sels) end

  fun take axis positions (t : t) =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val d = List.nth (s, ax)
      val pv = Vector.fromList (List.map (fn i => normIndex "take" (d, i)) positions)
    in selAxis (t, ax, (Vector.length pv, fn i => Vector.sub (pv, i))) end

  fun index axis pos (t : t) =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val p = normIndex "index" (List.nth (s, ax), pos)
      val r = selAxis (t, ax, (1, fn _ => p))
    in { shape = List.take (s, ax) @ List.drop (s, ax + 1), data = #data r } end

  fun flip axis (t : t) =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val d = List.nth (s, ax)
    in selAxis (t, ax, (d, fn i => d - 1 - i)) end

  fun roll axis shift (t : t) =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val d = List.nth (s, ax)
    in
      if d = 0 then t
      else let val k = shift mod d
           in if k = 0 then t
              else selAxis (t, ax, (d, fn i => (i - k) mod d))
           end
    end

  fun repeat axis count (t : t) =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val () = if count >= 0 then () else raise Shape "repeat: negative count"
      val d = List.nth (s, ax)
    in selAxis (t, ax, (mulDim (d, count), fn i => i div count)) end

  fun tile reps (t : t) =
    let
      val s = shape t
      val () = if List.all (fn r => r >= 0) reps then ()
               else raise Shape "tile: negative count"
      val n = Int.max (length s, length reps)
      val s' = List.tabulate (n - length s, fn _ => 1) @ s
      val reps' = List.tabulate (n - length reps, fn _ => 1) @ reps
      val sels =
        ListPair.map (fn (d, r) => if r = 1 then NONE
                                   else SOME (mulDim (d, r), fn i => i mod d))
                     (s', reps')
    in gatherSel ({ shape = s', data = #data t }, sels) end

  (* ---- joining ---- *)

  fun concat axis (ts : t list) : t =
    case ts of
      [] => raise Shape "concat: empty list"
    | t0 :: _ =>
        let
          val s0 = shape t0
          val n = length s0
          val () = if n > 0 then () else raise Shape "concat: rank-0 operand"
          val ax = normAxis (n, axis)
          val pre = List.take (s0, ax) and post = List.drop (s0, ax + 1)
          fun dimOf (t : t) =
            let val s = shape t
            in if length s = n andalso List.take (s, ax) = pre
                  andalso List.drop (s, ax + 1) = post
               then List.nth (s, ax)
               else raise Shape "concat: shapes differ off the joined axis"
            end
          val dims = List.map dimOf ts
          val newshape = pre @ [List.foldl addDim 0 dims] @ post
          val total = checkShape newshape
        in
          if total = 0 then { shape = newshape, data = emptyData }
          else
            let
              val outer = iprod pre and inner = iprod post
              val out = Array.array (total, 0.0)
              val pos = ref 0
              fun copy b ((t : t), d) =
                let val len = d * inner
                in ArraySlice.copyVec
                     { src = VectorSlice.slice (#data t, b * len, SOME len),
                       dst = out, di = !pos };
                   pos := !pos + len
                end
              fun lo b = if b = outer then ()
                         else (ListPair.app (copy b) (ts, dims); lo (b + 1))
              val () = lo 0
            in { shape = newshape, data = Array.vector out } end
        end

  fun stack axis (ts : t list) : t =
    case ts of
      [] => raise Shape "stack: empty list"
    | t0 :: _ =>
        let
          val s0 = shape t0
          val () = if List.all (fn (t : t) => shape t = s0) ts then ()
                   else raise Shape "stack: shapes differ"
          val ax = normAxis (length s0 + 1, axis)
        in concat ax (List.map (expandDims ax) ts) end

  fun split axis parts (t : t) : t list =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val d = List.nth (s, ax)
      val () = if parts > 0 then () else raise Shape "split: part count must be positive"
      val () = if d mod parts = 0 then ()
               else raise Shape "split: count does not divide the axis"
      val w = d div parts
    in List.tabulate (parts, fn p => selAxis (t, ax, (w, fn i => p * w + i))) end

  fun pad pads fillv (t : t) : t =
    let
      val s = shape t
      val n = length s
      val () = if length pads <= n then ()
               else raise Shape "pad: more pairs than axes"
      val full = pads @ List.tabulate (n - length pads, fn _ => (0, 0))
      val () = if List.all (fn (b, a) => b >= 0 andalso a >= 0) full then ()
               else raise Shape "pad: negative width"
      val newshape =
        ListPair.map (fn (d, (b, a)) => addDim (addDim (d, b), a)) (s, full)
      val total = checkShape newshape
    in
      if total = 0 then { shape = newshape, data = emptyData }
      else
        let
          val out = Array.array (total, fillv)
          val data = #data t
          fun tabs ([], _, _) = []
            | tabs (d :: ds, st :: sts, (b, _) :: ps) =
                Vector.tabulate (d, fn i => (i + b) * st) :: tabs (ds, sts, ps)
            | tabs _ = raise Shape "pad: internal rank mismatch"
          val pos = ref 0
          val () =
            if Vector.length data = 0 then ()
            else walk (tabs (s, stridesOf newshape, full), fn off =>
                   (Array.update (out, off, Vector.sub (data, !pos));
                    pos := !pos + 1))
        in { shape = newshape, data = Array.vector out } end
    end

  (* ---- elementwise ---- *)

  fun map f (t : t) = { shape = #shape t, data = Vector.map f (#data t) }

  fun mapi f (t : t) : t =
    let val strides = stridesOf (#shape t)
    in { shape = #shape t,
         data = Vector.mapi (fn (i, x) => f (unravel (strides, i), x)) (#data t) }
    end

  fun broadcastShape (a, b) =
    let
      val na = length a and nb = length b
      val n = Int.max (na, nb)
      val pa = List.tabulate (n - na, fn _ => 1) @ a
      val pb = List.tabulate (n - nb, fn _ => 1) @ b
    in
      ListPair.mapEq
        (fn (x, y) =>
            if x = y then x
            else if x = 1 then y
            else if y = 1 then x
            else raise Shape "broadcast: incompatible shapes")
        (pa, pb)
    end

  (* `f` is applied once per output element in row-major order. Equal shapes
     and one-element operands take a single pass with no index arithmetic. *)
  fun map2 f (a : t) (b : t) : t =
    let
      val sa = #shape a and sb = #shape b
      val da = #data a and db = #data b
    in
      if sa = sb then
        { shape = sa,
          data = Vector.tabulate (Vector.length da, fn i =>
                   f (Vector.sub (da, i), Vector.sub (db, i))) }
      else
        let
          val bs = broadcastShape (sa, sb)
          val total = checkShape bs
        in
          if total = 0 then { shape = bs, data = emptyData }
          else if Vector.length da = 1 then
            let val x = Vector.sub (da, 0)
            in { shape = bs, data = Vector.map (fn y => f (x, y)) db } end
          else if Vector.length db = 1 then
            let val y = Vector.sub (db, 0)
            in { shape = bs, data = Vector.map (fn x => f (x, y)) da } end
          else
            let
              val out = Array.array (total, 0.0)
              val pos = ref 0
              val tabs = ListPair.zip (bcastTabs (sa, bs, 1), bcastTabs (sb, bs, 1))
              val () = walk2 (tabs, fn (x, y) =>
                         (Array.update (out, !pos,
                                        f (Vector.sub (da, x), Vector.sub (db, y)));
                          pos := !pos + 1))
            in { shape = bs, data = Array.vector out } end
        end
    end

  fun add a b = map2 (op +) a b
  fun sub' a b = map2 (op -) a b
  fun mul a b = map2 (op * ) a b
  fun divide a b = map2 (op /) a b
  fun neg t = map (fn x => ~ x) t
  fun scale c t = map (fn x => c * x) t
  fun addScalar c t = map (fn x => x + c) t

  (* IEEE 754-2019 maximumNumber / minimumNumber (section 9.6): a NaN
     operand is skipped, and ~0.0 orders below 0.0. Real.max and Real.min
     agree with these except on a 0.0 / ~0.0 tie, where the Basis leaves the
     choice open and MLton and Poly/ML choose differently. *)
  fun maxNum (x : real, y : real) =
    if Real.isNan x then y
    else if Real.isNan y then x
    else if x > y then x
    else if y > x then y
    else if Real.signBit x then y else x
  fun minNum (x : real, y : real) =
    if Real.isNan x then y
    else if Real.isNan y then x
    else if x < y then x
    else if y < x then y
    else if Real.signBit x then x else y

  fun maximum a b = map2 maxNum a b
  fun minimum a b = map2 minNum a b
  (* NumPy's rule, minimum (maximum (x, lo), hi): `hi` wins when lo > hi *)
  fun clip (lo, hi) t =
    map (fn x => let val y = if x < lo then lo else x
                 in if y > hi then hi else y end) t

  fun mask p = fn (x : real, y : real) => if p (x, y) then 1.0 else 0.0
  fun lt a b = map2 (mask (op <)) a b
  fun le a b = map2 (mask (op <=)) a b
  fun gt a b = map2 (mask (op >)) a b
  fun ge a b = map2 (mask (op >=)) a b
  fun eq a b = map2 (mask Real.==) a b

  fun truthy (x : real) = not (Real.== (x, 0.0))
  fun any ({ data, ... } : t) = Vector.exists truthy data
  fun all ({ data, ... } : t) = Vector.all truthy data

  fun where' (c : t) (a : t) (b : t) : t =
    let
      val bs = broadcastShape (broadcastShape (shape c, shape a), shape b)
      val dc = #data (broadcastTo bs c)
      val da = #data (broadcastTo bs a)
      val db = #data (broadcastTo bs b)
    in { shape = bs,
         data = Vector.tabulate (Vector.length dc, fn i =>
                  if truthy (Vector.sub (dc, i)) then Vector.sub (da, i)
                  else Vector.sub (db, i)) }
    end

  (* IEEE 754-2019 section 9.2.1 (and C99 F.9.4.4, which NumPy follows):
     pow (x, +-0) = 1 and pow (1, y) = 1 for every x and y, NaN included, and
     pow (~1, +-inf) = 1. The Basis Library specifies NaN for some of these,
     and MLton and Poly/ML disagree, so they are decided here. *)
  fun powReal (x, p) =
    if Real.== (p, 0.0) orelse Real.== (x, 1.0) then 1.0
    else if Real.== (x, ~1.0) andalso not (Real.isFinite p)
            andalso not (Real.isNan p) then 1.0
    else Math.pow (x, p)
  fun pow p t = map (fn x => powReal (x, p)) t
  fun relu t = map (fn x => if x < 0.0 then 0.0 else x) t
  (* branch on the sign so that Math.exp never sees a large positive value *)
  fun sigmoid t =
    map (fn x => if x >= 0.0 then 1.0 / (1.0 + Math.exp (~ x))
                 else let val e = Math.exp x in e / (1.0 + e) end) t

  (* ---- reductions over all elements ---- *)

  fun sumAll ({ data, ... } : t) = Vector.foldl (op +) 0.0 data
  fun prodAll ({ data, ... } : t) = Vector.foldl (op * ) 1.0 data
  fun meanAll t = sumAll t / Real.fromInt (numel t)

  (* Real.max and Real.min skip a NaN operand; argmaxAll does the same. *)
  fun maxAll ({ data, ... } : t) =
    if Vector.length data = 0 then raise Shape "maxAll: empty tensor"
    else Vector.foldl Real.max (Vector.sub (data, 0)) data
  fun minAll ({ data, ... } : t) =
    if Vector.length data = 0 then raise Shape "minAll: empty tensor"
    else Vector.foldl Real.min (Vector.sub (data, 0)) data

  fun argmaxAll ({ data, ... } : t) =
    let
      val n = Vector.length data
      val () = if n = 0 then raise Shape "argmaxAll: empty tensor" else ()
      fun go (i, bi, bv) =
        if i = n then bi
        else let val v = Vector.sub (data, i)
             in if v > bv orelse (Real.isNan bv andalso not (Real.isNan v))
                then go (i + 1, i, v) else go (i + 1, bi, bv) end
    in go (1, 0, Vector.sub (data, 0)) end

  (* position of the first best element of the lane base, base + inner, ...
     (dim >= 1 elements); NaN is skipped unless the whole lane is NaN *)
  fun laneArg better (data, base, inner, dim) =
    let
      fun go (j, bj, bv) =
        if j = dim then bj
        else let val v = Vector.sub (data, base + j * inner)
             in if better (v, bv) orelse (Real.isNan bv andalso not (Real.isNan v))
                then go (j + 1, j, v) else go (j + 1, bj, bv) end
    in go (1, 0, Vector.sub (data, base)) end

  fun argminAll ({ data, ... } : t) =
    if Vector.length data = 0 then raise Shape "argminAll: empty tensor"
    else laneArg (op <) (data, 0, 1, Vector.length data)

  (* ---- reductions along one axis ---- *)

  (* An axis cuts the flat data into `outer` blocks of `dim` rows of `inner`
     elements: element (o, j, i) is at (o * dim + j) * inner + i, and the
     reduced tensor has shape pre @ post with (o, i) at o * inner + i. *)
  fun axisParts (axis, t : t) =
    let
      val s = shape t
      val ax = normAxis (length s, axis)
      val pre = List.take (s, ax) and post = List.drop (s, ax + 1)
    in { dim = List.nth (s, ax), pre = pre, post = post,
         outer = iprod pre, inner = iprod post } end

  (* fold rows j0 .. dim-1 into `out` in place: out := step (element, out) *)
  fun accumAxis (data, out, outer, dim, inner, j0, step) =
    let
      fun lo b =
        if b = outer then () else
        let
          val ob = b * inner
          fun lj j =
            if j = dim then () else
            let
              val sb = (b * dim + j) * inner
              fun li i =
                if i = inner then ()
                else (Array.update (out, ob + i,
                        step (Vector.sub (data, sb + i), Array.sub (out, ob + i)));
                      li (i + 1))
            in (li 0; lj (j + 1)) end
        in (lj j0; lo (b + 1)) end
    in lo 0 end

  (* start from `init` *)
  fun foldAxis0 (init, step) axis (t : t) : t =
    let
      val { dim, pre, post, outer, inner } = axisParts (axis, t)
      val out = Array.array (outer * inner, init)
      val () = accumAxis (#data t, out, outer, dim, inner, 0, step)
    in { shape = pre @ post, data = Array.vector out } end

  (* start from the first row; an empty axis has no answer *)
  fun foldAxis1 (name, step) axis (t : t) : t =
    let
      val { dim, pre, post, outer, inner } = axisParts (axis, t)
      val total = outer * inner
      val data = #data t
    in
      if total = 0 then { shape = pre @ post, data = emptyData }
      else if dim = 0 then raise Shape (name ^ ": empty axis")
      else
        let
          val out = Array.tabulate (total, fn p =>
                      Vector.sub (data, (p div inner) * dim * inner + p mod inner))
          val () = accumAxis (data, out, outer, dim, inner, 1, step)
        in { shape = pre @ post, data = Array.vector out } end
    end

  fun sum axis t = foldAxis0 (0.0, op +) axis t
  fun mean axis (t : t) =
    let
      val s = sum axis t
      val dim = #dim (axisParts (axis, t))
      val n = Real.fromInt dim
    in map (fn x => x / n) s end
  fun maxAxis axis t = foldAxis1 ("maxAxis", Real.max) axis t
  fun minAxis axis t = foldAxis1 ("minAxis", minNum) axis t
  fun prod axis t = foldAxis0 (1.0, op * ) axis t

  fun sumAxes axes (t : t) =
    let
      val n = rank t
      val norm = List.map (fn a => normAxis (n, a)) axes
      val () = if length (nub norm) = length norm then ()
               else raise Shape "sumAxes: repeated axis"
      fun insert (x, []) = [x]
        | insert (x, y :: ys) = if x >= y then x :: y :: ys else y :: insert (x, ys)
      val desc = List.foldl insert [] norm
    in List.foldl (fn (a, acc) => sum a acc) t desc end

  (* forLanes (parts, k): call k (pos, base) for every lane in row-major
     order of the reduced shape; lane element j is at base + j * inner. *)
  fun forLanes (outer, dim, inner, k : int * int -> unit) =
    let
      fun lo b =
        if b = outer then () else
        let fun li i = if i = inner then ()
                       else (k (b * inner + i, b * dim * inner + i); li (i + 1))
        in (li 0; lo (b + 1)) end
    in lo 0 end

  (* one real per lane *)
  fun laneReduce f axis (t : t) : t =
    let
      val { dim, pre, post, outer, inner } = axisParts (axis, t)
      val out = Array.array (outer * inner, 0.0)
      val data = #data t
      val () = forLanes (outer, dim, inner, fn (pos, base) =>
                 Array.update (out, pos, f (data, base, inner, dim)))
    in { shape = pre @ post, data = Array.vector out } end

  (* a lane of the same length per lane, written through `put j v` *)
  fun laneMap f axis (t : t) : t =
    let
      val { dim, outer, inner, ... } = axisParts (axis, t)
      val data = #data t
      val out = Array.array (Vector.length data, 0.0)
      val () = forLanes (outer, dim, inner, fn (_, base) =>
                 f (data, base, inner, dim,
                    fn (j, v) => Array.update (out, base + j * inner, v)))
    in { shape = shape t, data = Array.vector out } end

  fun laneFold (step : real * real -> real) init (data, base, inner, dim) =
    let fun go (j, acc) =
          if j = dim then acc
          else go (j + 1, step (Vector.sub (data, base + j * inner), acc))
    in go (0, init) end

  fun reduceAxis f axis t =
    laneReduce (fn (data, base, inner, dim) =>
                  f (List.tabulate (dim, fn j => Vector.sub (data, base + j * inner))))
               axis t

  fun laneVariance (lane as (_, _, _, dim)) =
    let
      val n = Real.fromInt dim
      val m = laneFold (op +) 0.0 lane / n
      val ss = laneFold (fn (v, acc) => acc + (v - m) * (v - m)) 0.0 lane
    in ss / n end

  fun variance axis t = laneReduce laneVariance axis t
  fun std axis t = laneReduce (fn lane => Math.sqrt (laneVariance lane)) axis t

  fun argAxis (name, better) axis (t : t) : int list =
    let
      val { dim, outer, inner, ... } = axisParts (axis, t)
      val total = outer * inner
      val data = #data t
    in
      if total = 0 then []
      else if dim = 0 then raise Shape (name ^ ": empty axis")
      else
        let
          val out = Array.array (total, 0)
          val () = forLanes (outer, dim, inner, fn (pos, base) =>
                     Array.update (out, pos, laneArg better (data, base, inner, dim)))
        in Array.foldr (op ::) [] out end
    end

  fun argmaxAxis axis t = argAxis ("argmaxAxis", op >) axis t
  fun argminAxis axis t = argAxis ("argminAxis", op <) axis t

  (* the first element of a lane is copied as it is, so a leading ~0.0 or
     NaN is not disturbed by a starting value *)
  fun cumulative (step : real * real -> real) axis t =
    laneMap (fn (data, base, inner, dim, put) =>
               let fun go (j, acc) =
                     if j = dim then ()
                     else let val acc' = step (acc, Vector.sub (data, base + j * inner))
                          in (put (j, acc'); go (j + 1, acc')) end
               in if dim = 0 then ()
                  else let val x0 = Vector.sub (data, base)
                       in (put (0, x0); go (1, x0)) end
               end)
            axis t

  fun cumsum axis t = cumulative (op +) axis t
  fun cumprod axis t = cumulative (op * ) axis t

  (* NaN poisons a norm (unlike maxAxis, which skips it) *)
  fun maxAbsStep (v, acc) =
    if Real.isNan acc then acc
    else if Real.isNan v then v
    else Real.max (acc, Real.abs v)

  fun norm p axis t =
    if Real.isNan p orelse p < 1.0 then raise Shape "norm: p must be >= 1"
    else if Real.== (p, 1.0) then
      laneReduce (laneFold (fn (v, acc) => acc + Real.abs v) 0.0) axis t
    else if Real.== (p, 2.0) then
      laneReduce (fn lane =>
        Math.sqrt (laneFold (fn (v, acc) => acc + v * v) 0.0 lane)) axis t
    else if not (Real.isFinite p) then
      laneReduce (laneFold maxAbsStep 0.0) axis t
    else
      laneReduce (fn lane =>
        Math.pow (laneFold (fn (v, acc) => acc + Math.pow (Real.abs v, p)) 0.0 lane,
                  1.0 / p)) axis t

  (* the lane maximum (NaN skipped), or 0.0 when it is not finite or the
     lane is empty, so that subtracting it never produces inf - inf *)
  fun laneShift (lane as (data, base, _, dim)) =
    if dim = 0 then 0.0
    else
      let val m = laneFold Real.max (Vector.sub (data, base)) lane
      in if Real.isFinite m then m else 0.0 end

  (* A lane whose maximum is +inf takes the limit: the k elements equal to
     +inf share the mass (1/k each) and the rest get 0. A NaN anywhere in
     the lane still makes the whole lane NaN. *)
  fun softmaxInf (data, base, inner, dim, put : int * real -> unit) =
    let
      fun at j = Vector.sub (data, base + j * inner)
      fun isTop x = x > 0.0 andalso not (Real.isFinite x)
      fun count (j, k, nan) =
        if j = dim then (k, nan)
        else count (j + 1, if isTop (at j) then k + 1 else k,
                    nan orelse Real.isNan (at j))
      val (k, nan) = count (0, 0, false)
      val share = 1.0 / Real.fromInt k
      fun go j =
        if j = dim then ()
        else (put (j, if nan then 0.0 / 0.0
                      else if isTop (at j) then share else 0.0);
              go (j + 1))
    in go 0 end

  fun softmax axis t =
    laneMap (fn (data, base, inner, dim, put) =>
               if dim > 0 andalso
                  let val m = laneFold Real.max (Vector.sub (data, base))
                                       (data, base, inner, dim)
                  in m > 0.0 andalso not (Real.isFinite m) end
               then softmaxInf (data, base, inner, dim, put)
               else
               let
                 val m = laneShift (data, base, inner, dim)
                 val es = Array.tabulate (dim, fn j =>
                            Math.exp (Vector.sub (data, base + j * inner) - m))
                 val s = Array.foldl (op +) 0.0 es
               in Array.appi (fn (j, e) => put (j, e / s)) es end)
            axis t

  fun logSumExp axis t =
    laneReduce (fn lane =>
                  let
                    val m = laneShift lane
                    val s = laneFold (fn (v, acc) => acc + Math.exp (v - m)) 0.0 lane
                  in Math.ln s + m end)
               axis t

  (* ---- matrix structure ---- *)

  fun diag (t : t) : t =
    case shape t of
      [n] =>
        let
          val total = checkShape [n, n]
          val data = #data t
        in { shape = [n, n],
             data = Vector.tabulate (total, fn p =>
                      if p div n = p mod n then Vector.sub (data, p div n) else 0.0) }
        end
    | _ => raise Shape "diag: not rank-1"

  fun diagonal (t : t) : t =
    case shape t of
      [r, c] =>
        let val n = Int.min (r, c)
        in { shape = [n],
             data = Vector.tabulate (n, fn i => Vector.sub (#data t, i * c + i)) }
        end
    | _ => raise Shape "diagonal: not rank-2"

  fun trace t =
    (sumAll (diagonal t)) handle Shape _ => raise Shape "trace: not rank-2"

  (* keep the elements of the last two axes whose column - row satisfies p *)
  fun triangle (name, p) (t : t) : t =
    case List.rev (shape t) of
      c :: r :: _ =>
        { shape = shape t,
          data = Vector.mapi (fn (q, x) =>
                   if p (q mod c - (q div c) mod r) then x else 0.0) (#data t) }
    | _ => raise Shape (name ^ ": rank below 2")

  fun tril k t = triangle ("tril", fn d => d <= k) t
  fun triu k t = triangle ("triu", fn d => d >= k) t

  (* ---- linear algebra ---- *)

  (* out[oo + i*n + j] = sum_l da[oa + i*k + l] * db[ob + l*n + j] *)
  fun mmKernel (da, oa, db, ob, m, k, n, out, oo) =
    let
      fun loopI i =
        if i = m then () else
        let
          fun loopJ j =
            if j = n then () else
            let
              fun loopL (l, acc) =
                if l = k then acc
                else loopL (l + 1,
                      acc + Vector.sub (da, oa + i * k + l)
                            * Vector.sub (db, ob + l * n + j))
            in (Array.update (out, oo + i * n + j, loopL (0, 0.0)); loopJ (j + 1)) end
        in (loopJ 0; loopI (i + 1)) end
    in loopI 0 end

  fun offsets (count, tabs) =
    let
      val arr = Array.array (count, 0)
      val pos = ref 0
      val () = walk (tabs, fn off => (Array.update (arr, !pos, off); pos := !pos + 1))
    in arr end

  (* NumPy matmul rule for rank >= 3 on either side: the last two axes are
     the matrices and the leading axes broadcast. *)
  fun matmulBatched (a : t) (b : t) : t =
    let
      val sa0 = shape a and sb0 = shape b
      val va = length sa0 = 1 and vb = length sb0 = 1
      val sa = if va then 1 :: sa0 else sa0
      val sb = if vb then sb0 @ [1] else sb0
      val na = length sa and nb = length sb
      val () = if na >= 2 andalso nb >= 2 then ()
               else raise Shape "matmul: unsupported ranks"
      val batchA = List.take (sa, na - 2) and batchB = List.take (sb, nb - 2)
      val (m, k) = case List.drop (sa, na - 2) of [m, k] => (m, k) | _ => (0, 0)
      val (k2, n) = case List.drop (sb, nb - 2) of [k2, n] => (k2, n) | _ => (0, 0)
      val () = if k = k2 then () else raise Shape "matmul: inner dimension mismatch"
      val batch = broadcastShape (batchA, batchB)
      val total = checkShape (batch @ [m, n])
      val outShape = batch @ (if va then [] else [m]) @ (if vb then [] else [n])
    in
      if total = 0 then { shape = outShape, data = emptyData }
      else
        let
          val count = iprod batch
          val offA = offsets (count, bcastTabs (batchA, batch, m * k))
          val offB = offsets (count, bcastTabs (batchB, batch, k * n))
          val out = Array.array (total, 0.0)
          val da = #data a and db = #data b
          fun lp c =
            if c = count then ()
            else (mmKernel (da, Array.sub (offA, c), db, Array.sub (offB, c),
                            m, k, n, out, c * m * n);
                  lp (c + 1))
          val () = lp 0
        in { shape = outShape, data = Array.vector out } end
    end

  fun matmul a b =
    case (shape a, shape b) of
      ([m, k], [k2, n]) =>
        if k <> k2 then raise Shape "matmul: inner dimension mismatch"
        else
          let
            val out = Array.array (checkShape [m, n], 0.0)
            val () = mmKernel (#data a, 0, #data b, 0, m, k, n, out, 0)
          in { shape = [m, n], data = Array.vector out } end
    | ([k], [k2, n]) =>
        reshape [n] (matmul (reshape [1, k] a) b)
    | ([m, k], [k2]) =>
        reshape [m] (matmul a (reshape [k2, 1] b))
    | ([k], [k2]) =>
        if k <> k2 then raise Shape "matmul: vector length mismatch"
        else scalar (let
                       val da = #data a and db = #data b
                       fun go (i, acc) = if i = k then acc
                                         else go (i + 1, acc + Vector.sub (da, i) * Vector.sub (db, i))
                     in go (0, 0.0) end)
    | ([], _) => raise Shape "matmul: unsupported ranks"
    | (_, []) => raise Shape "matmul: unsupported ranks"
    | _ => matmulBatched a b

  fun dot a b =
    case (shape a, shape b) of
      ([n], [m]) =>
        if n <> m then raise Shape "dot: length mismatch"
        else sumAll (mul a b)
    | _ => raise Shape "dot: operands must be rank-1"

  fun normFro t = Math.sqrt (sumAll (mul t t))

  fun tensordot n (a : t) (b : t) : t =
    let
      val sa = shape a and sb = shape b
      val ra = length sa
      val () = if n >= 0 andalso n <= ra andalso n <= length sb then ()
               else raise Shape "tensordot: axis count out of range"
      val lead = List.take (sa, ra - n) and ca = List.drop (sa, ra - n)
      val cb = List.take (sb, n) and trail = List.drop (sb, n)
      val () = if ca = cb then ()
               else raise Shape "tensordot: contracted dimensions differ"
      val l = checkShape lead and k = checkShape ca and r = checkShape trail
      val _ = checkShape (lead @ trail)
      val a2 = { shape = [l, k], data = #data a }
      val b2 = { shape = [k, r], data = #data b }
    in { shape = lead @ trail, data = #data (matmul a2 b2) } end

  fun outer (a : t) (b : t) : t =
    case (shape a, shape b) of
      ([m], [n]) => mul { shape = [m, 1], data = #data a }
                        { shape = [1, n], data = #data b }
    | _ => raise Shape "outer: operands must be rank-1"

  fun kron (a : t) (b : t) : t =
    case (shape a, shape b) of
      ([m, n], [p, q]) =>
        let
          val r = mul { shape = [m, 1, n, 1], data = #data a }
                      { shape = [1, p, 1, q], data = #data b }
        in { shape = [m * p, n * q], data = #data r } end
    | _ => raise Shape "kron: operands must be rank-2"

  (* ---- einsum-lite ---- *)

  fun splitArrow s =
    let
      val n = String.size s
      fun find i =
        if i + 1 >= n then raise Shape "einsum: missing '->'"
        else if String.sub (s, i) = #"-" andalso String.sub (s, i + 1) = #">"
             then i else find (i + 1)
      val i = find 0
    in (String.substring (s, 0, i), String.extract (s, i + 2, NONE)) end

  fun einsum spec tensors =
    let
      val s = String.translate (fn c => if c = #" " then "" else str c) spec
      val (lhsStr, rhsStr) = splitArrow s
      val inSpecs = String.fields (fn c => c = #",") lhsStr
      val () = if length inSpecs = length tensors then ()
               else raise Shape "einsum: operand count mismatch"
      val inLabels = List.map explode inSpecs
      val outLabels = explode rhsStr
      val () = if List.all (List.all Char.isAlphaNum) (outLabels :: inLabels) then ()
               else raise Shape "einsum: index is not a letter or digit"
      val () = if length (nub outLabels) = length outLabels then ()
               else raise Shape "einsum: repeated output index"
      val pairs = ListPair.zip (inLabels, tensors)
      val () = List.app
                 (fn (lbls, t) =>
                     if length lbls = rank t then ()
                     else raise Shape "einsum: operand rank mismatch") pairs

      (* label -> size, checking consistency across all occurrences *)
      val sizeTab = ref ([] : (char * int) list)
      fun setSize (c, sz) =
        case List.find (fn (c', _) => c' = c) (!sizeTab) of
          SOME (_, sz') => if sz = sz' then ()
                           else raise Shape "einsum: inconsistent index size"
        | NONE => sizeTab := (c, sz) :: (!sizeTab)
      val () = List.app
                 (fn (lbls, t) =>
                     ListPair.appEq (fn (c, d) => setSize (c, d)) (lbls, shape t))
                 pairs
      fun sizeOf c =
        case List.find (fn (c', _) => c' = c) (!sizeTab) of
          SOME (_, sz) => sz
        | NONE => raise Shape "einsum: output index absent from inputs"

      val lhsAll = nub (List.concat inLabels)
      val sumLabels =
        List.filter (fn c => not (List.exists (fn ol => ol = c) outLabels)) lhsAll
      val allLabels = outLabels @ sumLabels
      val nLabels = length allLabels
      fun labelIndex c =
        let fun go (_, []) = raise Shape "einsum: unknown label"
              | go (i, x :: xs) = if x = c then i else go (i + 1, xs)
        in go (0, allLabels) end
      val sizes = Vector.fromList (List.map sizeOf allLabels)

      val outShape = List.map sizeOf outLabels
      val outStrides = stridesOf outShape
      val outInfo = ListPair.zip (List.map labelIndex outLabels, outStrides)
      val inInfo =
        List.map
          (fn (lbls, t) =>
              (#data t,
               ListPair.zip (List.map labelIndex lbls, stridesOf (shape t))))
          pairs

      val out = Array.array (checkShape outShape, 0.0)
      val assign = Array.array (Int.max (nLabels, 1), 0)

      fun term () =
        List.foldl
          (fn ((data, info), acc) =>
              acc * Vector.sub (data,
                List.foldl (fn ((li, st), a) => a + st * Array.sub (assign, li)) 0 info))
          1.0 inInfo
      fun outPos () =
        List.foldl (fn ((li, st), a) => a + st * Array.sub (assign, li)) 0 outInfo
      fun loop k =
        if k = nLabels then
          let val p = outPos () in Array.update (out, p, Array.sub (out, p) + term ()) end
        else
          let
            val sz = Vector.sub (sizes, k)
            fun iter j =
              if j = sz then ()
              else (Array.update (assign, k, j); loop (k + 1); iter (j + 1))
          in iter 0 end
      val () = loop 0
    in { shape = outShape, data = Array.vector out } end

  (* ---- traversal ---- *)

  fun foldl f init ({ data, ... } : t) = Vector.foldl f init data
  fun app f ({ data, ... } : t) = Vector.app f data

  (* ---- comparison & formatting ---- *)

  fun approxEq eps a b =
    shape a = shape b
    andalso
    let
      val da = #data a and db = #data b
      val n = Vector.length da
      fun go i =
        if i = n then true
        else if Real.abs (Vector.sub (da, i) - Vector.sub (db, i)) <= eps
        then go (i + 1) else false
    in go 0 end

  fun equal (a : t) (b : t) =
    shape a = shape b
    andalso
    let
      val da = #data a and db = #data b
      val n = Vector.length da
      fun go i = i = n orelse (Real.== (Vector.sub (da, i), Vector.sub (db, i))
                               andalso go (i + 1))
    in go 0 end

  fun relEq tol (a : t) (b : t) =
    shape a = shape b
    andalso
    let
      val da = #data a and db = #data b
      val n = Vector.length da
      fun close (x, y) =
        Real.== (x, y)
        orelse Real.abs (x - y) <= tol * Real.max (Real.abs x, Real.abs y)
      fun go i = i = n orelse (close (Vector.sub (da, i), Vector.sub (db, i))
                               andalso go (i + 1))
    in go 0 end

  (* Unchanged since the first release: a negative n raises Size (from
     Real.fmt), and ~0.0 prints as the compiler's Real.fmt prints it. *)
  fun fmtReal n r =
    let val s = Real.fmt (StringCvt.FIX (SOME n)) r
    in if String.isPrefix "~" s then "-" ^ String.extract (s, 1, NONE) else s end

  (* The cell format of `pretty`: the same digits as fmtReal, but the sign
     and the special values are written here instead of being left to
     Real.fmt, so ~0.0 is "-0.0" and NaN is "nan" under every compiler. *)
  fun fmtCell n r =
    if Real.isNan r then "nan"
    else if not (Real.isFinite r) then (if r > 0.0 then "inf" else "-inf")
    else
      let val s = Real.fmt (StringCvt.FIX (SOME n)) (Real.abs r)
      in if Real.signBit r then "-" ^ s else s end

  fun header s =
    "tensor(shape=[" ^ String.concatWith "," (List.map Int.toString s) ^ "])\n"

  fun toString n (t : t) =
    let
      val body = "[" ^ String.concatWith ", " (List.map (fmtReal n) (toList t)) ^ "]"
    in header (shape t) ^ body end

  (* positions of an axis that `pretty` shows; NONE stands for the gap *)
  fun shown n =
    if n > 8 then [SOME 0, SOME 1, SOME 2, NONE, SOME (n - 3), SOME (n - 2), SOME (n - 1)]
    else List.tabulate (n, SOME)

  fun pretty n (t : t) =
    let
      val s = shape t
      val data = #data t
      (* 200 is the most digits Poly/ML's Real.fmt accepts *)
      val () = if n < 0 then raise Shape "pretty: negative digit count"
               else if n > 200 then raise Shape "pretty: more than 200 digits"
               else ()
      fun cell off = fmtCell n (Vector.sub (data, off))
      fun widest ([], _, off) = String.size (cell off)
        | widest (d :: ds, st :: sts, off) =
            List.foldl (fn (SOME i, w) => Int.max (w, widest (ds, sts, off + i * st))
                         | (NONE, w) => w) 0 (shown d)
        | widest _ = 0
      val width = widest (s, stridesOf s, 0)
      fun spaces k = CharVector.tabulate (k, fn _ => #" ")
      fun render ([], _, off, _) = StringCvt.padLeft #" " width (cell off)
        | render (d :: ds, st :: sts, off, indent) =
            let
              val sep = case length ds of
                          0 => ", "
                        | 1 => ",\n" ^ spaces (indent + 1)
                        | _ => ",\n\n" ^ spaces (indent + 1)
              val items =
                List.map (fn SOME i => render (ds, sts, off + i * st, indent + 1)
                           | NONE => "...") (shown d)
            in "[" ^ String.concatWith sep items ^ "]" end
        | render _ = ""
    in
      header s ^ (case s of [] => cell 0 | _ => render (s, stridesOf s, 0, 0))
    end
end
