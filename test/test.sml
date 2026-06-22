(* Tests for sml-nn.

   The headline reference vectors are HAND-DERIVED on a 1-input/1-output linear
   model (y = w*x + b, MSE), where the loss, gradient, and SGD trajectory are
   exact rationals - an independent check of the autodiff integration, the
   parameter layout, MSE, and the optimiser. A tiny MLP then trains to a
   deterministic, monotonically-decreasing loss curve (locked golden values),
   and the Tensor-backed real-space `predict`/`lossOf` are cross-checked against
   the autodiff path. *)

structure Tests =
struct
  open Harness
  structure N = Nn

  val eps = 1e~9
  fun approx e (a, b) = Real.abs (a - b) <= eps + e

  fun checkReal name (expected, actual) =
    if Real.abs (expected - actual) <= eps then check name true
    else (print ("    expected " ^ N.fmtReal 8 expected ^ " got "
                 ^ N.fmtReal 8 actual ^ "\n"); check name false)

  fun checkRealEps name e (expected, actual) =
    if Real.abs (expected - actual) <= e then check name true
    else (print ("    expected " ^ N.fmtReal 8 expected ^ " got "
                 ^ N.fmtReal 8 actual ^ "\n"); check name false)

  fun checkVec name (expected, v) =
    let
      val got = Vector.foldr (op ::) [] v
      val ok = length expected = length got
               andalso ListPair.all (fn (a, b) => Real.abs (a - b) <= eps) (expected, got)
      fun show xs = "[" ^ String.concatWith "," (List.map (N.fmtReal 6) xs) ^ "]"
    in
      if ok then check name true
      else (print ("    expected " ^ show expected ^ " got " ^ show got ^ "\n");
            check name false)
    end

  fun vec xs = Vector.fromList xs

  fun runAll () =
    let
      (* ===== hand-derived linear model: y = w*x + b, MSE ===== *)
      val () = section "linear 1->1 (hand-derived golden)"
      val lin = N.stack [N.dense (1, 1, N.Id)]
      val () = checkInt "numParams = 2" (2, N.numParams lin)
      (* params layout: [w, b]; data: (1->2), (2->3) *)
      val data = [(vec [1.0], vec [2.0]), (vec [2.0], vec [3.0])]
      val p0 = vec [0.0, 0.0]
      (* loss at (0,0): mean((0-2)^2,(0-3)^2) = (4+9)/2 = 6.5 *)
      val () = checkReal "loss(0,0) = 6.5" (6.5, N.lossOf lin N.MSE p0 data)
      (* gradient: dL/dw = mean 2(pred-t)x = (-4 + -12)/2 = -8; dL/db = -5 *)
      val () = checkVec "grad(0,0) = [-8,-5]" ([~8.0, ~5.0], N.gradient lin N.MSE p0 data)
      (* predict(0,0) on x=1 -> 0 *)
      val () = checkVec "predict(0,0)[1] = [0]" ([0.0], N.predict lin p0 (vec [1.0]))

      (* one SGD step (lr 0.1): w' = 0.8, b' = 0.5, reported loss 6.5 *)
      val () = section "linear SGD trajectory (exact)"
      val opt = N.sgd 0.1
      val st0 = N.initState opt lin
      val (p1, st1, l0) = N.step lin N.MSE opt (p0, st0) data
      val () = checkReal "step1 loss = 6.5" (6.5, l0)
      val () = checkVec "step1 params = [0.8,0.5]" ([0.8, 0.5], p1)
      (* second step: loss 0.65, params [1.05, 0.66] *)
      val (p2, _, l1) = N.step lin N.MSE opt (p1, st1) data
      val () = checkReal "step2 loss = 0.65" (0.65, l1)
      val () = checkVec "step2 params = [1.05,0.66]" ([1.05, 0.66], p2)
      (* train 2 epochs gives the loss curve [6.5, 0.65] and final [1.05,0.66] *)
      val (pf, curve) = N.train { model = lin, loss = N.MSE, optim = N.sgd 0.1,
                                  epochs = 2, init = p0 } data
      val () = checkInt "curve length = 2" (2, length curve)
      val () = checkReal "curve[0] = 6.5" (6.5, List.nth (curve, 0))
      val () = checkReal "curve[1] = 0.65" (0.65, List.nth (curve, 1))
      val () = checkVec "final params = [1.05,0.66]" ([1.05, 0.66], pf)
      (* predict after step1 on x=1 -> 0.8*1+0.5 = 1.3 *)
      val () = checkReal "predict(step1)[1] = 1.3"
                 (1.3, Vector.sub (N.predict lin p1 (vec [1.0]), 0))

      (* ===== cross-entropy hand value ===== *)
      val () = section "cross-entropy (hand value)"
      (* identity 2->2 linear so logits = input; input [0,0] -> softmax [.5,.5] *)
      val ce = N.stack [N.dense (2, 2, N.Id)]
      val ceP = vec [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]   (* W = I2, b = 0 *)
      val ceData = [(vec [0.0, 0.0], vec [1.0, 0.0])]
      (* CE = -ln(0.5) = ln 2 *)
      val () = checkReal "CE([0,0],[1,0]) = ln 2"
                 (Math.ln 2.0, N.lossOf ce N.CrossEntropy ceP ceData)
      (* the autodiff path agrees: step reports the same loss *)
      val (_, _, ceLoss) = N.step ce N.CrossEntropy (N.sgd 0.1)
                             (ceP, N.initState (N.sgd 0.1) ce) ceData
      val () = checkReal "CE node-space == real-space" (Math.ln 2.0, ceLoss)

      (* ===== tiny MLP regression (XOR-shaped), deterministic ===== *)
      (* Golden loss values captured from the converged run and locked in; they
         are reproducible to well within 1e~6 on both MLton and Poly/ML. *)
      val () = section "MLP training (deterministic loss curve)"
      val mlp = N.stack [N.dense (2, 8, N.Tanh), N.dense (8, 1, N.Id)]
      val xorData =
        [ (vec [0.0, 0.0], vec [0.0]),
          (vec [0.0, 1.0], vec [1.0]),
          (vec [1.0, 0.0], vec [1.0]),
          (vec [1.0, 1.0], vec [0.0]) ]
      val initW = N.initParams mlp { seed = 12345, scale = 0.5 }
      val () = checkInt "MLP numParams" (2*8 + 8 + 8*1 + 1, N.numParams mlp)
      val (mlpFinal, mlpCurve) =
        N.train { model = mlp, loss = N.MSE, optim = N.sgd 0.2,
                  epochs = 2000, init = initW } xorData
      val first = List.nth (mlpCurve, 0)
      val last = List.nth (mlpCurve, length mlpCurve - 1)
      val gold = 1e~6
      val () = checkInt "MLP curve length 2000" (2000, length mlpCurve)
      val () = checkRealEps "MLP golden first = 0.4653340" gold (0.4653339770, first)
      val () = checkRealEps "MLP golden c10  = 0.2455273" gold (0.2455273308, List.nth (mlpCurve, 10))
      val () = checkRealEps "MLP golden c100 = 0.1271193" gold (0.1271193357, List.nth (mlpCurve, 100))
      val () = checkRealEps "MLP golden last = 0.0000000" gold (0.0, last)
      val () = checkBool "MLP loss decreases (first > last)" (true, first > last)
      val () = checkBool "MLP converges (last < 0.01)" (true, last < 0.01)
      (* milestone descent (plain full-batch GD can transiently wiggle, but the
         loss drops by orders of magnitude across these checkpoints). *)
      val curveV = Vector.fromList mlpCurve
      val () = checkBool "MLP descent 0 > 100"
                 (true, Vector.sub (curveV, 0) > Vector.sub (curveV, 100))
      val () = checkBool "MLP descent 100 > 400"
                 (true, Vector.sub (curveV, 100) > Vector.sub (curveV, 400))
      val () = checkBool "MLP near-converged by 400 (< 1e-3)"
                 (true, Vector.sub (curveV, 400) < 1e~3)
      (* real-space predict cross-checks the autodiff-trained net: average MSE
         from predict equals lossOf at the final params *)
      val () = checkRealEps "predict/lossOf agree at final" 1e~9
                 (N.lossOf mlp N.MSE mlpFinal xorData,
                  let
                    val sq = List.foldl
                      (fn ((x, y), a) =>
                         let val p = N.predict mlp mlpFinal x
                             val d = Vector.sub (p, 0) - Vector.sub (y, 0)
                         in a + d * d end) 0.0 xorData
                  in sq / 4.0 end)

      (* ===== Adam runs and decreases ===== *)
      val () = section "Adam optimiser"
      val (_, adamCurve) =
        N.train { model = mlp, loss = N.MSE,
                  optim = N.adam { lr = 0.05, b1 = 0.9, b2 = 0.999, eps = 1e~8 },
                  epochs = 200, init = initW } xorData
      val () = checkBool "Adam decreases loss"
                 (true, List.nth (adamCurve, 0) > List.nth (adamCurve, 199))
      val () = checkBool "Adam converges (last < 0.05)"
                 (true, List.nth (adamCurve, 199) < 0.05)

      (* ===== activations affect output (sanity) ===== *)
      val () = section "activations"
      val relu = N.stack [N.dense (1, 1, N.Relu)]
      (* w=-1,b=0 on x=1 -> z=-1 -> relu 0 *)
      val () = checkVec "relu clamps negative" ([0.0], N.predict relu (vec [~1.0, 0.0]) (vec [1.0]))
      (* w=2,b=0 on x=1 -> 2 -> relu 2 *)
      val () = checkVec "relu passes positive" ([2.0], N.predict relu (vec [2.0, 0.0]) (vec [1.0]))
      val sigm = N.stack [N.dense (1, 1, N.Sigmoid)]
      (* w=0,b=0 -> sigmoid 0 = 0.5 *)
      val () = checkReal "sigmoid(0) = 0.5"
                 (0.5, Vector.sub (N.predict sigm (vec [0.0, 0.0]) (vec [1.0]), 0))
    in () end

  fun run () = (reset (); runAll (); Harness.run ())
end
