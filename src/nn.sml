(* nn.sml

   Neural networks differentiated by the vendored sml-autodiff reverse-mode
   engine, with sml-tensor used for real-space inference.

   The whole forward pass + loss is expressed twice: once over `Reverse.node`
   (so `valueAndGradReverse` can backprop through it for the parameter gradient)
   and once over plain `real` via Tensor (for `predict`/`lossOf`). The two paths
   share the parameter layout and agree to rounding. *)

structure Nn :> NN =
struct
  structure AD = Autodiff
  structure R = Autodiff.Reverse
  structure Tn = Tensor

  exception Shape of string

  datatype activation = Id | Relu | Sigmoid | Tanh
  datatype lossKind   = MSE | CrossEntropy

  type layer = { inDim : int, outDim : int, act : activation }

  (* a layer with its base offset into the flat parameter vector *)
  type linfo = { inDim : int, outDim : int, act : activation, base : int }
  type model = { layers : linfo list, total : int }

  fun dense (i, ot, a) = { inDim = i, outDim = ot, act = a }

  fun layerSize (l : layer) = #inDim l * #outDim l + #outDim l

  fun stack (layers : layer list) : model =
    let
      fun go ([], base, acc) = (List.rev acc, base)
        | go (l :: rest, base, acc) =
            go (rest, base + layerSize l,
                { inDim = #inDim l, outDim = #outDim l, act = #act l, base = base } :: acc)
      val (linfos, total) = go (layers, 0, [])
    in { layers = linfos, total = total } end

  fun numParams (m : model) = #total m

  (* ---- deterministic init (injected via an explicit seed) ---- *)

  fun initParams (m : model) { seed, scale } =
    let
      (* a tiny LCG producing reals in [-scale, scale]; biases left at 0 *)
      val st = ref (Word.fromInt seed + 0w1)
      fun nextWeight () =
        ( st := !st * 0w1103515245 + 0w12345;
          let val u = Word.toInt (Word.andb (Word.>> (!st, 0w8), 0wxFFFF))
              val f = Real.fromInt u / 65535.0          (* [0,1] *)
          in (f * 2.0 - 1.0) * scale end )
      fun layerInit (l : linfo) =
        let
          val nW = #inDim l * #outDim l
          val ws = List.tabulate (nW, fn _ => nextWeight ())
          val bs = List.tabulate (#outDim l, fn _ => 0.0)
        in ws @ bs end
    in Vector.fromList (List.concat (List.map layerInit (#layers m))) end

  (* ---- helpers ---- *)

  fun vecToList v = Vector.foldr (op ::) [] v

  (* ====================================================================== *)
  (* Node-space forward (Reverse.node) for autodiff                          *)
  (* ====================================================================== *)

  fun actNode Id z = z
    | actNode Relu z = if R.value z > 0.0 then z else R.const 0.0
    (* sigmoid and tanh only ever take exp of a non-positive argument, so
       neither the value nor the local derivatives can overflow *)
    | actNode Sigmoid z =
        if R.value z >= 0.0
        then R.divide (R.const 1.0, R.add (R.const 1.0, R.exp (R.neg z)))
        else let val e = R.exp z in R.divide (e, R.add (R.const 1.0, e)) end
    | actNode Tanh z =
        if R.value z >= 0.0
        then
          let val e = R.exp (R.mul (R.const ~2.0, z))
          in R.divide (R.sub (R.const 1.0, e), R.add (R.const 1.0, e)) end
        else
          let val e = R.exp (R.mul (R.const 2.0, z))
          in R.divide (R.sub (e, R.const 1.0), R.add (e, R.const 1.0)) end

  (* one dense layer over nodes: P reads a parameter node by flat index *)
  fun denseNode (l : linfo) P (xs : R.node list) : R.node list =
    let
      val m = #inDim l and n = #outDim l and base = #base l
      val () = if length xs = m then ()
               else raise Shape "dense: input dimension mismatch"
      val xarr = Vector.fromList xs
      fun neuron j =
        let
          val wbase = base + j * m
          fun addTerm (i, acc) =
            R.add (acc, R.mul (P (wbase + i), Vector.sub (xarr, i)))
          val z = List.foldl addTerm (P (base + n * m + j))
                              (List.tabulate (m, fn i => i))
        in actNode (#act l) z end
    in List.tabulate (n, neuron) end

  fun forwardNode (m : model) P (x : real vector) : R.node list =
    let
      val inNodes = List.map R.const (vecToList x)
      fun go ([], nodes) = nodes
        | go (l :: rest, nodes) = go (rest, denseNode l P nodes)
    in go (#layers m, inNodes) end

  fun checkTarget (nPred, target : real vector) =
    if nPred = Vector.length target then ()
    else raise Shape "loss: target length differs from output length"

  (* per-example loss as a node *)
  fun lossNode kind (preds, target) =
    ( checkTarget (length preds, target)
    ; lossTerms kind (preds, target) )

  and lossTerms MSE (preds, target) =
        let
          val ts = vecToList target
          val terms =
            ListPair.map (fn (p, t) => let val d = R.sub (p, R.const t) in R.mul (d, d) end)
                         (preds, ts)
          val s = List.foldl (fn (e, a) => R.add (a, e)) (R.const 0.0) terms
        in R.divide (s, R.const (Real.fromInt (length preds))) end
    | lossTerms CrossEntropy (preds, target) =
        let
          val ts = vecToList target
          (* shift by the largest logit so exp cannot overflow; softmax does
             not depend on the shift *)
          val mx = R.const (List.foldl (fn (z, a) => Real.max (R.value z, a))
                                       Real.negInf preds)
          val shifted = List.map (fn z => R.sub (z, mx)) preds
          val exps = List.map R.exp shifted
          val denom = List.foldl (fn (e, a) => R.add (a, e)) (R.const 0.0) exps
          val lndenom = R.ln denom
          (* ln softmax_j = z_j - ln(sum exp), for the shifted z *)
          val logps = List.map (fn z => R.sub (z, lndenom)) shifted
          val terms = ListPair.map (fn (lp, t) => R.mul (R.const t, lp)) (logps, ts)
          val s = List.foldl (fn (e, a) => R.add (a, e)) (R.const 0.0) terms
        in R.neg s end

  (* average loss over the dataset, as a function of the parameter NODES *)
  fun lossFn (m : model) lossKind data =
    fn (pnodes : R.node vector) =>
      let
        fun P i = Vector.sub (pnodes, i)
        val terms =
          List.map (fn (x, y) => lossNode lossKind (forwardNode m P x, y)) data
        val total = List.foldl (fn (e, a) => R.add (a, e)) (R.const 0.0) terms
      in R.divide (total, R.const (Real.fromInt (length data))) end

  fun gradient (m : model) lossKind params data =
    #2 (AD.valueAndGradReverse (lossFn m lossKind data) params)

  (* ====================================================================== *)
  (* Real-space forward (Tensor) for inference                               *)
  (* ====================================================================== *)

  fun realAct Id x = x
    | realAct Relu x = if x > 0.0 then x else 0.0
    | realAct Sigmoid x =
        if x >= 0.0 then 1.0 / (1.0 + Math.exp (~ x))
        else let val e = Math.exp x in e / (1.0 + e) end
    | realAct Tanh x =
        if x >= 0.0
        then let val e = Math.exp (~2.0 * x) in (1.0 - e) / (1.0 + e) end
        else let val e = Math.exp (2.0 * x) in (e - 1.0) / (e + 1.0) end

  fun predict (m : model) params (input : real vector) : real vector =
    let
      fun slice (base, len) = Array.tabulate (len, fn i => Vector.sub (params, base + i))
      fun layerForward (l : linfo, xs : real list) : real list =
        let
          val mIn = #inDim l and n = #outDim l and base = #base l
          val () = if length xs = mIn then ()
                   else raise Shape "predict: input dimension mismatch"
          val w = Tn.fromArray [n, mIn] (slice (base, n * mIn))
          val b = Tn.fromArray [n] (slice (base + n * mIn, n))
          val x = Tn.fromList [mIn] xs
          val y = Tn.add (Tn.matmul w x) b          (* shape [n] *)
        in List.map (realAct (#act l)) (Tn.toList y) end
      val out = List.foldl layerForward (vecToList input) (#layers m)
    in Vector.fromList out end

  fun perExampleLossReal lossKind (pred : real vector, target : real vector) =
   (checkTarget (Vector.length pred, target);
    case lossKind of
      MSE =>
        let
          val n = Vector.length pred
          val s = Vector.foldli
                    (fn (i, p, a) => let val d = p - Vector.sub (target, i) in a + d * d end)
                    0.0 pred
        in s / Real.fromInt n end
    | CrossEntropy =>
        let
          val mx = Vector.foldl Real.max (Vector.sub (pred, 0)) pred
          val exps = Vector.map (fn z => Math.exp (z - mx)) pred
          val denom = Vector.foldl (op +) 0.0 exps
          val ce = Vector.foldli
                     (fn (i, z, a) =>
                        a - Vector.sub (target, i) * (z - mx - Math.ln denom))
                     0.0 pred
        in ce end)

  fun lossOf (m : model) lossKind params data =
    let
      val total = List.foldl
        (fn ((x, y), a) => a + perExampleLossReal lossKind (predict m params x, y))
        0.0 data
    in total / Real.fromInt (length data) end

  (* ====================================================================== *)
  (* Optimisers                                                              *)
  (* ====================================================================== *)

  datatype optimizer =
      SGD of real
    | Adam of { lr : real, b1 : real, b2 : real, eps : real }

  datatype optState =
      SGDState
    | AdamState of { m : real vector, v : real vector, t : int }

  fun sgd lr = SGD lr
  fun adam r = Adam r

  fun initState (SGD _) _ = SGDState
    | initState (Adam _) model =
        let val zeros = Vector.tabulate (numParams model, fn _ => 0.0)
        in AdamState { m = zeros, v = zeros, t = 0 } end

  fun applyUpdate (SGD lr) (params, st, grad) =
        (Vector.mapi (fn (i, p) => p - lr * Vector.sub (grad, i)) params, st)
    | applyUpdate (Adam { lr, b1, b2, eps }) (params, AdamState { m, v, t }, grad) =
        let
          val tt = t + 1
          val b1t = Math.pow (b1, Real.fromInt tt)
          val b2t = Math.pow (b2, Real.fromInt tt)
          fun g i = Vector.sub (grad, i)
          val m' = Vector.mapi
            (fn (i, mi) => b1 * mi + (1.0 - b1) * g i) m
          val v' = Vector.mapi
            (fn (i, vi) => b2 * vi + (1.0 - b2) * g i * g i) v
          val np = Vector.mapi
            (fn (i, p) =>
               let
                 val mh = Vector.sub (m', i) / (1.0 - b1t)
                 val vh = Vector.sub (v', i) / (1.0 - b2t)
               in p - lr * mh / (Math.sqrt vh + eps) end)
            params
        in (np, AdamState { m = m', v = v', t = tt }) end
    | applyUpdate _ _ = raise Fail "Nn: optimizer/state mismatch"

  fun step model lossKind optim (params, st) data =
    let
      val (lossVal, grad) = AD.valueAndGradReverse (lossFn model lossKind data) params
      val (params', st') = applyUpdate optim (params, st, grad)
    in (params', st', lossVal) end

  fun train { model, loss, optim, epochs, init } data =
    let
      val () = if epochs < 0 then raise Shape "train: negative epochs" else ()
      val st0 = initState optim model
      fun go (0, params, _, acc) = (params, List.rev acc)
        | go (k, params, st, acc) =
            let val (p', st', l) = step model loss optim (params, st) data
            in go (k - 1, p', st', l :: acc) end
    in go (epochs, init, st0, []) end

  fun fmtReal n r =
    let val s = Real.fmt (StringCvt.FIX (SOME n)) r
    in if String.isPrefix "~" s then "-" ^ String.extract (s, 1, NONE) else s end
end
