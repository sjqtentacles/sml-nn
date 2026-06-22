(* demo.sml - train a tiny MLP on the XOR-shaped dataset to a deterministic
   loss curve, then show its predictions. All arithmetic is pure plus libm
   exp/sqrt, so the transcript is byte-identical under MLton and Poly/ML. *)

structure N = Nn

fun line s = print (s ^ "\n")
fun vec xs = Vector.fromList xs

val mlp = N.stack [N.dense (2, 8, N.Tanh), N.dense (8, 1, N.Id)]

val xorData =
  [ (vec [0.0, 0.0], vec [0.0]),
    (vec [0.0, 1.0], vec [1.0]),
    (vec [1.0, 0.0], vec [1.0]),
    (vec [1.0, 1.0], vec [0.0]) ]

val init = N.initParams mlp { seed = 12345, scale = 0.5 }
val () = line ("MLP 2 -> 8 (tanh) -> 1 (linear),  " ^
               Int.toString (N.numParams mlp) ^ " parameters")
val () = line "Training on XOR with full-batch SGD (lr = 0.2):"

val (final, curve) =
  N.train { model = mlp, loss = N.MSE, optim = N.sgd 0.2, epochs = 2000, init = init } xorData

val cv = Vector.fromList curve
fun showAt e = line ("  epoch " ^ StringCvt.padLeft #" " 4 (Int.toString e)
                     ^ "   loss = " ^ N.fmtReal 8 (Vector.sub (cv, e)))
val () = List.app showAt [0, 50, 100, 200, 400, 800, 1600, 1999]

val () = line ""
val () = line "Learned predictions:"
val () = List.app
  (fn (x, y) =>
     line ("  " ^ N.fmtReal 1 (Vector.sub (x, 0)) ^ " XOR "
           ^ N.fmtReal 1 (Vector.sub (x, 1)) ^ "  ->  pred "
           ^ N.fmtReal 4 (Vector.sub (N.predict mlp final x, 0))
           ^ "   (target " ^ N.fmtReal 1 (Vector.sub (y, 0)) ^ ")"))
  xorData
