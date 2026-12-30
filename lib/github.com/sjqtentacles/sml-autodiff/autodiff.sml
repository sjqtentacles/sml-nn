(* autodiff.sml -- forward (dual numbers) and reverse (tape) automatic
   differentiation.  See autodiff.sig for the contract.

   FORWARD MODE.  `Dual.t = {v, d}` is a truncated power series  v + d*eps
   with eps^2 = 0; every operation propagates `d` by the chain rule.  A single
   evaluation with one coordinate seeded `d = 1` yields one partial; `grad`
   does this per coordinate, `directionalDeriv` seeds the whole direction at
   once, and `jacobian` collects one seeded sweep per input column.

   REVERSE MODE.  Expressions build a Wengert tape: each `node` records its
   forward value and, for every parent, the LOCAL partial derivative
   d(this)/d(parent).  A single backward pass from the output accumulates the
   adjoint d(output)/d(node) of every node, so the whole gradient falls out of
   one sweep regardless of the number of inputs.

   FORWARD-OVER-REVERSE HESSIAN.  The tape's value and adjoint are themselves
   *dual numbers*, not bare reals.  Seeding input j with a unit forward
   perturbation makes each input's adjoint a dual whose value channel is
   df/dx_i and whose derivative channel is d/deps (df/dx_i) = H_ij.  n reverse
   passes (one per seed direction e_j) therefore give the full Hessian.  Plain
   `gradReverse` just leaves the perturbation channel at zero. *)

structure Autodiff :> AUTODIFF =
struct

  (* ------------------------------------------------------------------ *)
  (* Forward mode.                                                      *)
  (* ------------------------------------------------------------------ *)
  structure Dual =
  struct
    type t = { v : real, d : real }

    fun const x = { v = x, d = 0.0 }
    fun var x   = { v = x, d = 1.0 }
    fun value ({ v, ... } : t) = v
    fun deriv ({ d, ... } : t) = d

    fun add ({ v = a, d = a' } : t, { v = b, d = b' } : t) =
          { v = a + b, d = a' + b' }
    fun sub ({ v = a, d = a' } : t, { v = b, d = b' } : t) =
          { v = a - b, d = a' - b' }
    fun mul ({ v = a, d = a' } : t, { v = b, d = b' } : t) =
          { v = a * b, d = a' * b + a * b' }
    fun divide ({ v = a, d = a' } : t, { v = b, d = b' } : t) =
          (* not (a'b - ab') / b^2: b^2 under/overflows long before b does.
             A constant denominator is separate, since q may be infinite. *)
          let
            val q = a / b
          in
            { v = q
            , d = if Real.== (b', 0.0) then a' / b else (a' - q * b') / b }
          end
    fun neg ({ v, d } : t) = { v = ~v, d = ~d }

    fun exp ({ v, d } : t) = let val e = Math.exp v in { v = e, d = d * e } end
    fun ln  ({ v, d } : t) = { v = Math.ln v, d = d / v }
    fun sin ({ v, d } : t) = { v = Math.sin v, d = d * Math.cos v }
    fun cos ({ v, d } : t) = { v = Math.cos v, d = ~(d * Math.sin v) }
    fun tan ({ v, d } : t) =
          let val c = Math.cos v in { v = Math.tan v, d = d / (c * c) } end
    fun sqrt ({ v, d } : t) =
          let
            val s = Math.sqrt v
          in
            (* A constant 0 has derivative 0, not 0/0. *)
            { v = s
            , d = if Real.== (d, 0.0) andalso Real.== (s, 0.0) then 0.0
                  else d / (2.0 * s) }
          end
    fun pow ({ v, d } : t, c) =
          let
            val k = if Real.== (c, 0.0) then 0.0
                    else c * Math.pow (v, c - 1.0)
          in
            (* k may be infinite (v = 0, c < 1); a constant still has
               derivative 0, not inf * 0.  A NaN k is a domain error: keep it. *)
            { v = Math.pow (v, c)
            , d = if Real.== (d, 0.0) andalso not (Real.isNan k) then 0.0
                  else k * d }
          end

    (* Operator aliases last, so the elementary functions above keep the basis
       real arithmetic; callers may `open Dual` to use these on dual numbers. *)
    val op + = add
    val op - = sub
    val op * = mul
    val op / = divide
    val op ~ = neg
  end

  (* NESTED DIFFERENTIATION.  A dual does not say which differentiation its
     perturbation belongs to, so when an inner function closes over a dual of
     an enclosing call, the outer perturbation leaks into the inner result.
     The derivative channel is linear in the perturbations, so the leaked part
     is exactly what the function yields with the inner seed set to 0.
     `isolated subtract run` evaluates `run 1.0` (the seed scale) and, only when it
     is itself running inside another differentiation, subtracts `run 0.0`.
     `depth` counts the differentiations in progress; it is restored on
     exceptions and never affects an un-nested call.  Where the derivative is
     infinite, `run 0.0` is inf * 0 = NaN and says nothing about a leak: the
     first result is kept. *)
  val depth = ref 0

  fun isolated subtract run =
    let
      val outer = !depth
      val () = depth := outer + 1
      val r =
        (if outer = 0 then run 1.0 else subtract (run 1.0, run 0.0))
        handle e => (depth := outer; raise e)
    in
      depth := outer; r
    end

  fun minus (a, b) = if Real.isNan b then a else Real.- (a, b)

  fun minusVec (a, b) =
    Vector.tabulate
      (Vector.length a, fn i => minus (Vector.sub (a, i), Vector.sub (b, i)))

  fun deriv f x = isolated minus (fn s => Dual.deriv (f { v = x, d = s }))

  fun directionalDeriv f x dir =
    let
      val n = Vector.length x
      fun seeded s =
        Vector.tabulate
          (n, fn j => { v = Vector.sub (x, j), d = s * Vector.sub (dir, j) })
    in
      isolated minus (fn s => Dual.deriv (f (seeded s)))
    end

  fun grad f x =
    let
      val n = Vector.length x
    in
      Vector.tabulate
        (n, fn i =>
           let
             fun seeded s =
               Vector.tabulate
                 (n, fn j =>
                    { v = Vector.sub (x, j)
                    , d = if i = j then s else 0.0 })
           in
             isolated minus (fn s => Dual.deriv (f (seeded s)))
           end)
    end

  fun jacobian field x =
    let
      val n = Vector.length x
      (* Column j = (dF_i/dx_j)_i, from seeding coordinate j. *)
      val cols =
        Vector.tabulate
          (n, fn j =>
             let
               fun seeded s =
                 Vector.tabulate
                   (n, fn k =>
                      { v = Vector.sub (x, k)
                      , d = if k = j then s else 0.0 })
             in
               isolated minusVec
                 (fn s => Vector.map Dual.deriv (field (seeded s)))
             end)
      val m = if n = 0 then 0 else Vector.length (Vector.sub (cols, 0))
    in
      Vector.tabulate
        (m, fn i =>
           Vector.tabulate (n, fn j => Vector.sub (Vector.sub (cols, j), i)))
    end

  (* ------------------------------------------------------------------ *)
  (* Reverse mode (tape).                                               *)
  (* ------------------------------------------------------------------ *)
  structure Reverse =
  struct
    (* A node stores its forward value and adjoint as DUAL numbers so the
       reverse pass can simultaneously carry a forward perturbation (Hessian).
       `parents` pairs each parent with the local partial d(this)/d(parent),
       itself a dual.  Nodes get a strictly increasing `id`, and since a node
       is always created after its parents, descending-id order is a valid
       reverse-topological order for the backward sweep.  Ids count every node
       made by the process, so they are LargeInt: a 32-bit int would overflow. *)
    datatype node =
      N of { id : LargeInt.int
           , value : Dual.t
           , adj : Dual.t ref
           , parents : (Dual.t * node) list }

    val counter = ref (0 : LargeInt.int)
    fun fresh () = (counter := LargeInt.+ (!counter, 1); !counter)

    fun make (value, parents) =
      N { id = fresh ()
        , value = value
        , adj = ref { v = 0.0, d = 0.0 }
        , parents = parents }

    (* Public constructors: a constant / a bare variable have zero
       perturbation; the seeded variable (internal) carries one. *)
    fun const c = make (Dual.const c, [])
    fun var x = make (Dual.const x, [])
    fun mkVarDual dv = make (dv, [])

    fun value (N { value = v, ... }) = Dual.value v
    fun valueDual (N { value = v, ... }) = v

    val one = Dual.const 1.0

    fun add (x as N { value = xv, ... }, y as N { value = yv, ... }) =
      make (Dual.add (xv, yv), [(one, x), (one, y)])

    fun sub (x as N { value = xv, ... }, y as N { value = yv, ... }) =
      make (Dual.sub (xv, yv), [(one, x), (Dual.const ~1.0, y)])

    fun mul (x as N { value = xv, ... }, y as N { value = yv, ... }) =
      make (Dual.mul (xv, yv), [(yv, x), (xv, y)])

    fun divide (x as N { value = xv, ... }, y as N { value = yv, ... }) =
      make ( Dual.divide (xv, yv)
           , [ (Dual.divide (one, yv), x)
             , (Dual.neg (Dual.divide (Dual.divide (xv, yv), yv)), y) ])

    fun neg (x as N { value = xv, ... }) =
      make (Dual.neg xv, [(Dual.const ~1.0, x)])

    fun exp (x as N { value = xv, ... }) =
      let val e = Dual.exp xv in make (e, [(e, x)]) end

    fun ln (x as N { value = xv, ... }) =
      make (Dual.ln xv, [(Dual.divide (one, xv), x)])

    fun sin (x as N { value = xv, ... }) =
      make (Dual.sin xv, [(Dual.cos xv, x)])

    fun cos (x as N { value = xv, ... }) =
      make (Dual.cos xv, [(Dual.neg (Dual.sin xv), x)])

    fun tan (x as N { value = xv, ... }) =
      let val c = Dual.cos xv
      in make (Dual.tan xv, [(Dual.divide (one, Dual.mul (c, c)), x)]) end

    fun sqrt (x as N { value = xv, ... }) =
      let val s = Dual.sqrt xv
      in make (s, [(Dual.divide (one, Dual.mul (Dual.const 2.0, s)), x)]) end

    fun pow (x as N { value = xv, ... }, c) =
      make ( Dual.pow (xv, c)
           , [ ( if Real.== (c, 0.0) then Dual.const 0.0
                 else Dual.mul (Dual.const c, Dual.pow (xv, c - 1.0))
               , x ) ])

    (* Operator aliases last, so the operations above keep basis real
       arithmetic for their scalar constants; callers `open Reverse`. *)
    val op + = add
    val op - = sub
    val op * = mul
    val op / = divide
    val op ~ = neg

    (* Merge sort of nodes by descending id (reverse-topological order). *)
    fun nodeId (N { id, ... }) = id
    fun merge ([], ys) = ys
      | merge (xs, []) = xs
      | merge (x :: xs, y :: ys) =
          if LargeInt.>= (nodeId x, nodeId y) then x :: merge (xs, y :: ys)
          else y :: merge (x :: xs, ys)
    fun split [] = ([], [])
      | split [a] = ([a], [])
      | split (a :: b :: rest) =
          let val (l, r) = split rest in (a :: l, b :: r) end
    fun sortDesc [] = []
      | sortDesc [a] = [a]
      | sortDesc xs =
          let val (l, r) = split xs in merge (sortDesc l, sortDesc r) end

    (* Reverse sweep: accumulate adjoints from the output back to the inputs.
       A nested sweep reaches the nodes of the enclosing graph its function
       closed over and leaves adjoints there, so every sweep first zeroes the
       inputs (read afterwards even if unreachable) and each node it visits. *)
    fun backward (inputs, output, seedAdj) =
      let
        fun clear (N { adj, ... }) = adj := Dual.const 0.0
        val () = Vector.app clear inputs
        (* nodes are recognised by their adjoint cell: cheaper than by id *)
        val seen = ref ([] : Dual.t ref list)
        val nodes = ref ([] : node list)
        fun visit (nd as N { adj, parents, ... }) =
          if List.exists (fn r => r = adj) (!seen) then ()
          else
            ( clear nd
            ; seen := adj :: !seen
            ; nodes := nd :: !nodes
            ; List.app (fn (_, p) => visit p) parents )
        val () = visit output
        val () = let val N { adj, ... } = output in adj := seedAdj end
        val ordered = sortDesc (!nodes)
        fun pushOne (N { adj, parents, ... }) =
          let
            val a = !adj
          in
            List.app
              (fn (local', N { adj = padj, ... }) =>
                 padj := Dual.add (!padj, Dual.mul (local', a)))
              parents
          end
      in
        List.app pushOne ordered
      end
  end

  fun valueAndGradReverse f x =
    let
      val n = Vector.length x
      val inputs =
        Vector.tabulate
          (n, fn i => Reverse.mkVarDual (Dual.const (Vector.sub (x, i))))
      val output = f inputs
      val () = Reverse.backward (inputs, output, Dual.const 1.0)
      val grad =
        Vector.map
          (fn Reverse.N { adj, ... } => Dual.value (!adj))
          inputs
    in
      (Reverse.value output, grad)
    end

  fun gradReverse f x = #2 (valueAndGradReverse f x)

  fun hessian f x =
    let
      val n = Vector.length x
      (* Column j: seed input j with a unit forward perturbation, run reverse;
         the perturbation channel of input i's adjoint is H_ij. *)
      val cols =
        Vector.tabulate
          (n, fn j =>
             let
               fun column s =
                 let
                   val inputs =
                     Vector.tabulate
                       (n, fn i =>
                          Reverse.mkVarDual
                            { v = Vector.sub (x, i)
                            , d = if i = j then s else 0.0 })
                   val output = f inputs
                   val () = Reverse.backward (inputs, output, Dual.const 1.0)
                 in
                   Vector.map
                     (fn Reverse.N { adj, ... } => Dual.deriv (!adj))
                     inputs
                 end
             in
               isolated minusVec column
             end)
    in
      Vector.tabulate
        (n, fn i =>
           Vector.tabulate (n, fn j => Vector.sub (Vector.sub (cols, j), i)))
    end
end
