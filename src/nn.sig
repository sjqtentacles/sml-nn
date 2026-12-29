(* nn.sig

   A small neural-network library in pure Standard ML, differentiated by the
   vendored sml-autodiff reverse-mode engine and using vendored sml-tensor for
   real-space inference.

   A model is a stack of `dense` (fully-connected) layers, each with an
   activation. All trainable parameters live in a single flat `real vector`,
   laid out layer by layer: for a dense layer with `inDim = m` and `outDim = n`
   the weights come first as an n-by-m row-major block (neuron j's weights at
   offset `base + j*m`), followed by the n biases.

   Training expresses the average loss over the dataset as one differentiable
   scalar of the parameter vector and asks sml-autodiff's `gradReverse` (well,
   `valueAndGradReverse`) for the gradient in a single backward pass. An
   optimizer (`sgd` or `adam`) then updates the parameters.

   Everything is pure and deterministic: there is no wall-clock and no hidden
   randomness (initialisation takes an explicit seed). The only transcendentals
   are `Math.exp`/`Math.sqrt`/`Math.pow`, which both MLton and Poly/ML defer to
   the same libm, so loss curves are byte-identical across compilers. Compare
   reals with an epsilon and print through the forced-decimal `fmtReal`. *)

signature NN =
sig
  exception Shape of string

  datatype activation = Id | Relu | Sigmoid | Tanh
  datatype lossKind   = MSE | CrossEntropy

  (* ---- layers & models ---- *)

  type layer
  (* dense (inDim, outDim, activation) *)
  val dense : int * int * activation -> layer

  type model
  val stack     : layer list -> model
  val numParams : model -> int

  (* Deterministic small initialisation from an integer seed (a reproducible
     LCG); weights in roughly [-scale, scale], biases zero. Only the low 24
     bits of the seed matter: seeds equal modulo 2^24 give the same vector. *)
  val initParams : model -> { seed : int, scale : real } -> real vector

  (* ---- inference (real space, sml-tensor backed) ---- *)

  (* predict model params input : the network output for one input vector. *)
  val predict : model -> real vector -> real vector -> real vector

  (* Average loss over a dataset, computed in real space (independent of the
     autodiff path; the two agree to rounding). Here and in `step`, `train`
     and `gradient`, a target whose length differs from the network output
     raises `Shape`. *)
  val lossOf : model -> lossKind -> real vector
               -> (real vector * real vector) list -> real

  (* ---- optimizers ---- *)

  type optimizer
  type optState

  val sgd  : real -> optimizer                                   (* learning rate *)
  val adam : { lr : real, b1 : real, b2 : real, eps : real } -> optimizer
  val initState : optimizer -> model -> optState

  (* ---- training ---- *)

  (* One full-batch optimisation step over the whole dataset. Returns the
     updated parameters, updated optimiser state, and the average loss measured
     BEFORE the update (so a sequence of these traces the loss curve). *)
  val step : model -> lossKind -> optimizer
             -> real vector * optState
             -> (real vector * real vector) list
             -> real vector * optState * real

  (* Run `epochs` steps from `init`; returns the final parameters and the loss
     at the start of each epoch (length `epochs`). Raises `Shape` if `epochs`
     is negative. *)
  val train : { model : model, loss : lossKind, optim : optimizer,
                epochs : int, init : real vector }
              -> (real vector * real vector) list
              -> real vector * real list

  (* The gradient of the average loss at the given parameters (one reverse
     pass), exposed for testing and custom training loops. *)
  val gradient : model -> lossKind -> real vector
                 -> (real vector * real vector) list -> real vector

  (* ---- formatting ---- *)

  val fmtReal : int -> real -> string
end
