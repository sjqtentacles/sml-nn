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

      (* ===== optimiser state is a value ===== *)
      val () = section "Adam state is not shared between steps"
      val adam = N.adam { lr = 0.1, b1 = 0.9, b2 = 0.999, eps = 1e~8 }
      val s0 = N.initState adam lin
      fun steps (0, ps) = ps
        | steps (k, (p, s)) =
            let val (p', s', _) = N.step lin N.MSE adam (p, s) data
            in steps (k - 1, (p', s')) end
      val (_, s20) = steps (20, (p0, s0))
      (* Adam's first step moves each parameter by lr against the gradient's
         sign (up to eps): both gradients are positive at (3,3) *)
      val p3 = vec [3.0, 3.0]
      val (fromS0, _, _) = N.step lin N.MSE adam (p3, s0) data
      val () = checkVec "initial state is unchanged after 20 steps" ([2.9, 2.9], fromS0)
      val (again1, _, _) = N.step lin N.MSE adam (p3, s20) data
      val (again2, _, _) = N.step lin N.MSE adam (p3, s20) data
      val () = checkVec "same step twice gives the same result"
                 (Vector.foldr (op ::) [] again1, again2)

      (* ===== saturated inputs stay finite ===== *)
      val () = section "large logits and activations"
      fun stepLoss m k p d =
        #3 (N.step m k (N.sgd 0.1) (p, N.initState (N.sgd 0.1) m) d)
      val big = [(vec [1000.0, 0.0], vec [1.0, 0.0])]
      val () = checkReal "CE([1000,0],[1,0]) = 0, autodiff path"
                 (0.0, stepLoss ce N.CrossEntropy ceP big)
      val () = checkVec "CE gradient there is 0"
                 ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], N.gradient ce N.CrossEntropy ceP big)
      (* wrong class: loss 1000, dL/dlogits = softmax - target = [1, -1] *)
      val wrong = [(vec [1000.0, 0.0], vec [0.0, 1.0])]
      val () = checkReal "CE([1000,0],[0,1]) = 1000, autodiff path"
                 (1000.0, stepLoss ce N.CrossEntropy ceP wrong)
      val () = checkVec "CE gradient for the wrong class"
                 ([1000.0, 0.0, ~1000.0, 0.0, 1.0, ~1.0],
                  N.gradient ce N.CrossEntropy ceP wrong)
      val () = checkReal "CE([-1000,-1000],[1,0]) = ln 2, autodiff path"
                 (Math.ln 2.0, stepLoss ce N.CrossEntropy ceP
                                 [(vec [~1000.0, ~1000.0], vec [1.0, 0.0])])
      val tanh1 = N.stack [N.dense (1, 1, N.Tanh)]
      fun at m w = Vector.sub (N.predict m (vec [w, 0.0]) (vec [1.0]), 0)
      val () = checkReal "tanh 400 = 1" (1.0, at tanh1 400.0)
      val () = checkReal "tanh -400 = -1" (~1.0, at tanh1 ~400.0)
      val () = checkReal "tanh 1" (Math.tanh 1.0, at tanh1 1.0)
      val () = checkReal "tanh -1" (Math.tanh ~1.0, at tanh1 ~1.0)
      val () = checkReal "sigmoid 800 = 1" (1.0, at sigm 800.0)
      val () = checkReal "sigmoid -800 = 0" (0.0, at sigm ~800.0)
      fun gradAt m w = N.gradient m N.MSE (vec [w, 0.0]) [(vec [1.0], vec [0.0])]
      val () = checkVec "tanh gradient at 400 = 0" ([0.0, 0.0], gradAt tanh1 400.0)
      val () = checkVec "tanh gradient at -400 = 0" ([0.0, 0.0], gradAt tanh1 ~400.0)
      val () = checkVec "sigmoid gradient at 800 = 0" ([0.0, 0.0], gradAt sigm 800.0)
      val () = checkVec "sigmoid gradient at -800 = 0" ([0.0, 0.0], gradAt sigm ~800.0)
      (* d/dz y^2 = 2 y y', with y' = 1 - y^2 for tanh and y (1 - y) for sigmoid *)
      fun tanhG z = let val y = Math.tanh z in 2.0 * y * (1.0 - y * y) end
      fun sigG z = let val y = 1.0 / (1.0 + Math.exp (~ z)) in 2.0 * y * y * (1.0 - y) end
      val () = checkVec "tanh gradient at 1" ([tanhG 1.0, tanhG 1.0], gradAt tanh1 1.0)
      val () = checkVec "tanh gradient at -1" ([tanhG ~1.0, tanhG ~1.0], gradAt tanh1 ~1.0)
      val () = checkVec "sigmoid gradient at 1" ([sigG 1.0, sigG 1.0], gradAt sigm 1.0)
      val () = checkVec "sigmoid gradient at -1" ([sigG ~1.0, sigG ~1.0], gradAt sigm ~1.0)

      (* ===== malformed arguments ===== *)
      val () = section "malformed arguments raise Shape"
      fun shape name f = check name ((ignore (f ()); false) handle N.Shape _ => true | _ => false)
      val two = N.stack [N.dense (1, 2, N.Id)]
      val zero4 = vec [0.0, 0.0, 0.0, 0.0]
      fun badTarget (name, kind, y) =
        let val d = [(vec [1.0], vec y)]
        in
          shape (name ^ ": lossOf") (fn () => N.lossOf two kind zero4 d);
          shape (name ^ ": step") (fn () => stepLoss two kind zero4 d);
          shape (name ^ ": gradient") (fn () => N.gradient two kind zero4 d)
        end
      val () = badTarget ("MSE, short target", N.MSE, [1.0])
      val () = badTarget ("MSE, long target", N.MSE, [1.0, 1.0, 1.0])
      val () = badTarget ("CE, short target", N.CrossEntropy, [1.0])
      val () = badTarget ("CE, long target", N.CrossEntropy, [1.0, 0.0, 0.0])
      fun trainFor n = N.train { model = lin, loss = N.MSE, optim = N.sgd 0.1,
                                 epochs = n, init = p0 } data
      val () = checkInt "0 epochs: empty curve" (0, length (#2 (trainFor 0)))
      val () = shape "-1 epochs" (fn () => trainFor ~1)

      (* ===== seeds ===== *)
      val () = section "seed range"
      fun init seed = Vector.foldr (op ::) [] (N.initParams mlp { seed = seed, scale = 0.5 })
      val () = checkVec "seed 2^31-1 is accepted (equals seed -1 mod 2^24)"
                 (init ~1, N.initParams mlp { seed = 2147483647, scale = 0.5 })
    in () end

  fun run () = (reset (); runAll (); Harness.run ())
end
