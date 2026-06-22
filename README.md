# sml-nn

[![CI](https://github.com/sjqtentacles/sml-nn/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-nn/actions/workflows/ci.yml)

A small **neural-network** library in pure Standard ML, differentiated by the
vendored [`sml-autodiff`](https://github.com/sjqtentacles/sml-autodiff)
reverse-mode engine and using [`sml-tensor`](https://github.com/sjqtentacles/sml-tensor)
for real-space inference: dense layers, activations (`Id`/`Relu`/`Sigmoid`/
`Tanh`), losses (`MSE`/`CrossEntropy`), `SGD` and `Adam`, and a full-batch
training loop.

A model is a stack of `dense` layers; every trainable parameter lives in one
flat `real vector`. Training expresses the average loss over the dataset as a
single differentiable scalar of that vector and asks autodiff's
`valueAndGradReverse` for the gradient in one backward pass; an optimiser then
updates the parameters.

Everything is pure and deterministic - no wall-clock, no hidden randomness
(initialisation takes an explicit seed). The only transcendentals are
`Math.exp`/`Math.sqrt`/`Math.pow`, which both **MLton** and **Poly/ML** defer to
the same `libm`, so loss curves are **byte-identical** across compilers. Compare
reals with an epsilon and print through the forced-decimal `fmtReal`.

## API

```sml
signature NN =
sig
  exception Shape of string
  datatype activation = Id | Relu | Sigmoid | Tanh
  datatype lossKind   = MSE | CrossEntropy

  type layer
  val dense : int * int * activation -> layer        (* inDim, outDim, act *)

  type model
  val stack     : layer list -> model
  val numParams : model -> int
  val initParams : model -> { seed : int, scale : real } -> real vector

  val predict : model -> real vector -> real vector -> real vector
  val lossOf  : model -> lossKind -> real vector
                -> (real vector * real vector) list -> real

  type optimizer
  type optState
  val sgd  : real -> optimizer
  val adam : { lr : real, b1 : real, b2 : real, eps : real } -> optimizer
  val initState : optimizer -> model -> optState

  val step : model -> lossKind -> optimizer
             -> real vector * optState
             -> (real vector * real vector) list
             -> real vector * optState * real
  val train : { model : model, loss : lossKind, optim : optimizer,
                epochs : int, init : real vector }
              -> (real vector * real vector) list
              -> real vector * real list
  val gradient : model -> lossKind -> real vector
                 -> (real vector * real vector) list -> real vector
  val fmtReal : int -> real -> string
end
```

Parameter layout: for a dense layer with `inDim = m`, `outDim = n`, the weights
come first as an `n`-by-`m` row-major block (neuron `j`'s weights at offset
`base + j*m`), followed by the `n` biases.

## Example

```sml
val mlp = Nn.stack [Nn.dense (2, 8, Nn.Tanh), Nn.dense (8, 1, Nn.Id)]
val data = [ (#[0.0,0.0], #[0.0]), (#[0.0,1.0], #[1.0]),
             (#[1.0,0.0], #[1.0]), (#[1.0,1.0], #[0.0]) ]   (* XOR *)
val init = Nn.initParams mlp { seed = 12345, scale = 0.5 }
val (final, curve) =
  Nn.train { model = mlp, loss = Nn.MSE, optim = Nn.sgd 0.2, epochs = 2000, init = init } data
val y = Nn.predict mlp final (#[1.0, 0.0])                  (* ~ [1.0] *)
```

Running [`examples/demo.sml`](examples/demo.sml) with `make example` prints:

```
MLP 2 -> 8 (tanh) -> 1 (linear),  33 parameters
Training on XOR with full-batch SGD (lr = 0.2):
  epoch    0   loss = 0.46533398
  epoch   50   loss = 0.21936230
  epoch  100   loss = 0.12711934
  epoch  200   loss = 0.00113211
  epoch  400   loss = 0.00000226
  epoch  800   loss = 0.00000000
  epoch 1600   loss = 0.00000000
  epoch 1999   loss = 0.00000000

Learned predictions:
  0.0 XOR 0.0  ->  pred 0.0000   (target 0.0)
  0.0 XOR 1.0  ->  pred 1.0000   (target 1.0)
  1.0 XOR 0.0  ->  pred 1.0000   (target 1.0)
  1.0 XOR 1.0  ->  pred 0.0000   (target 0.0)
```

## Build & test

Requires [MLton](http://mlton.org/) and/or [Poly/ML](https://polyml.org/).

```sh
make test        # build + run the suite under MLton
make test-poly   # run the suite under Poly/ML
make all-tests   # both
make example     # build + run the demo
make clean
```

## Installing with smlpkg

```sh
smlpkg add github.com/sjqtentacles/sml-nn
smlpkg sync
```

Reference `src/nn.mlb` from your own `.mlb` (MLton / MLKit), or feed
`test/sources.mlb` to `tools/polybuild` for Poly/ML.

## Vendored dependencies

[`sml-tensor`](https://github.com/sjqtentacles/sml-tensor) and
[`sml-autodiff`](https://github.com/sjqtentacles/sml-autodiff) are vendored under
`lib/github.com/sjqtentacles/` and loaded first (see `src/sources.mlb`); the
copied files are byte-identical to their upstream canonical sources.

## Layout

```
sml.pkg                                       smlpkg manifest (requires tensor, autodiff)
Makefile                                      MLton + Poly/ML targets
.github/workflows/ci.yml                      CI: MLton + Poly/ML 5.9.1 (from source)
lib/github.com/sjqtentacles/
  sml-tensor/    tensor.sig tensor.sml ...    (vendored)
  sml-autodiff/  autodiff.sig autodiff.sml ...(vendored)
src/
  nn.sig   NN signature
  nn.sml   Nn implementation (layers, losses, optimisers, training)
  nn.mlb   public basis
  sources.mlb  dependency-ordered flat source list
examples/
  demo.sml   tiny MLP trained on XOR
test/
  harness.sml  shared assertion harness
  test.sml     hand-derived linear golden + MLP loss curve + cross-checks (32 checks)
  entry.sml / main.sml
tools/polybuild  Poly/ML build wrapper
```

## Tests

32 deterministic checks. The headline reference vectors are **hand-derived** on a
1-input/1-output linear model (`y = w*x + b`, MSE) where the loss (`6.5`),
gradient (`[-8, -5]`), and the exact SGD trajectory (`[0.8, 0.5]` then
`[1.05, 0.66]`, loss curve `[6.5, 0.65]`) are exact rationals - an independent
check of the autodiff integration, parameter layout, MSE and the optimiser. A
cross-entropy hand value (`-ln 0.5 = ln 2`) checks the softmax path. A tiny
MLP then trains on XOR to a **locked golden loss curve** (`0.4653340` →
`0.1271193` → `0.0`), the Tensor-backed real-space `predict`/`lossOf` are
cross-checked against the autodiff path, and `Adam` is shown to converge.
`make all-tests` verifies identical output under both compilers.

## License

MIT. See [LICENSE](LICENSE).
