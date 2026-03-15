// This file is in Typst, a modern typesetting system for scientific documents and presentations. This has a different syntax than LaTeX.

#import "@preview/touying:0.6.3": *
#import themes.simple: *

#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import fletcher.shapes: hexagon, house

#show: simple-theme.with(
  aspect-ratio: "16-9",
  primary: rgb("#649"),
  footer: [Transformers In-Context Autoregressive Learning],
)

#set text(font: "New Computer Modern", size: 19pt)

#show raw: set text(font: "JetBrains Mono")

#let cal(it) = math.class(
  "normal",
  box({
    show math.equation: set text(font: "Garamond-Math", stylistic-set: 3)
    $#math.cal(it)$
  })
    + h(0pt),
)

#set math.mat(delim: "[")

#let qed = $square$

#let circ(label, color: black) = {
  $#circle(radius: 0.6em, stroke: 1pt + color)[
    #set align(center + horizon)
    $label$
  ]$
}

#title-slide[
  = In-Context Autoregressive Learning

  #v(0.75em)

  #[
    #set text(size: 24pt)
    How do Transformers perform In-Context Autoregressive Learning?
  ]

  #v(2em)

  Antonio De Lucreziis

  12 Marzo 2026
]

= Introduction

// #centered-slide[
//   == Few Shot Learning
//   #image("assets/brown-1.png", height: 1fr)
//   Brown et al. (2020) -- "Language Models are Few-Shot Learners"
// ]

#centered-slide[
  == Few Shot Learning
  #image("assets/brown-2.png", height: 1fr)
  Brown et al. (2020) -- "Language Models are Few-Shot Learners"
]

= Transformers

#box(width: 73%)[
  Process a sequence of tokens $x_1, x_2, dots, x_T$ that get embedded through a vocabulary into vectors $e_1, e_2, dots, e_T in RR^d$.
]

#image("assets/transformer-1.jpg", height: 1fr)

== Architecture

#alternatives[
  $
             cal(A)_(t, :) & := "softmax"((P_(t, t') chevron.l W_Q^h e_t mid(|) W_K^h e_t' chevron.r)_(t' = 1)^T) \
    cal(T)_theta (e_(1:T)) & := (
                               sum_(h=1)^H W_O^h sum_(t'=1)^t cal(A)_(t, t')^h W_V^h e_t'
                             )_(t = 1)^T
  $
][
  $
             cal(A)_(t, :) & := "softmax"((P_(t, t') chevron.l W_Q^h e_t mid(|) W_K^h e_t' chevron.r)_(t' = 1)^T) \
    cal(T)_theta (e_(1:T)) & := (
                               sum_(h=1)^H W_O^h sum_(t'=1)^t cal(A)_(t, t')^h W_V^h e_t'
                             )_(t = 1)^T \
                     theta & := (W_Q^h, W_K^h, W_V^h, W_O^h)_(h = 1)^H
  $
][
  $
    cal(A)_(t, :) &:= "softmax"((P_(t, t') chevron.l text(fill: #rgb("084"), W_Q^h) e_t mid(|) text(fill: #rgb("084"), W_K^h) e_t' chevron.r)_(t' = 1)^T) \
    cal(T)_theta (e_(1:T)) &:= (
      sum_(h=1)^H text(fill: #rgb("c50"), W_O^h) sum_(t'=1)^t cal(A)_(t, t')^h text(fill: #rgb("c50"), W_V^h) e_t'
    )_(t = 1)^T \
    theta &:= (text(fill: #rgb("084"), W_Q^h), text(fill: #rgb("084"), W_K^h), text(fill: #rgb("c50"), W_V^h), text(fill: #rgb("c50"), W_O^h))_(h = 1)^H
  $

  #v(1em)

  $
    text(fill: #rgb("084"), A^h) := text(fill: #rgb("084"), W_Q^h)^(top) text(fill: #rgb("084"), W_K^h), quad text(fill: #rgb("c50"), B^h) := text(fill: #rgb("c50"), W_V^h)^top text(fill: #rgb("c50"), W_O^h) \
    theta := ((text(fill: #rgb("084"), A^h), text(fill: #rgb("c50"), B^h))_(h = 1)^H, P)
  $
]


== Literature

- Brown et al. (2020) -- "Language Models are Few-Shot Learners" #h(1fr)

  $
    (x_1, f(x_1), dots, x_(n-1), f(x_(n-1)), x_n)
    #h(1em)
    arrow.squiggly
    #h(1em)
    f(x_n)
  $

- Other formulations by Von Oswald et al. (2023a); Mahankali et al. (2023); Ahn et al. (2023); Zhang et al. (2023) are all based on

  $
    mat(
      x_1, dots, x_(n-1), x_n;
      f(x_1), dots, f(x_(n-1)), 0;
    ) in RR^((d+1) times n)
    #h(1em)
    arrow.squiggly
    #h(1em)
    f(x_n) in RR
  $

#pause

- *How do Transformers perform In-Context Autoregressive Learning?* by _Michael E. Sander, Raja Giryes, Taiji Suzuki, Mathieu Blondel, Gabriel Peyré_: This is one fo the first works that comprehensively characterizes the minimizers of the training loss in a precise setting.

== Main Setting

We consider a unitary and orthogonal case

- *Unitary*: $cal(C)_U subset U(d)$

- *Orthogonal*: $cal(C)_O subset O(d)$

and let $cal(W) := "Unif"(cal(C))$, and we take a sample matrix $W ~ cal(W)$. We then consider sequences following the relation

#grid(
  columns: (1fr, auto),
  [
    $
      s_(t+1) = W s_t
      quad
      quad
      arrow.squiggly
      quad
      quad
      (s, W s, W^2 s, dots, W^(T-1) s)
    $

    #only("2-")[
      We will consider two settings:
      - *Augmented*: $e_t := (0, s_t, s_(t-1))$

      - *Non-Augmented*: $e_t := s_t$
    ]
  ],
  image("assets/matrices.png", height: 9em),
)

== Main Setting

=== Architecture

We consider a simplified architecture a without MLP layers, optional positional encoding and with *linear transformers* (where the $"softmax"$ is replaced by $"Id"$).

More precisely the model we consider is the following:

$
  cal(A)_(t, t')^h & := P_(t, t') chevron.l text(fill: #rgb("084"), A^h) e_t mid(|) e_t' chevron.r, \
           e_(1:T) & mapsto (
                       sum_(h=1)^H sum_(t'=1)^t text(fill: #rgb("c50"), B^h) cal(A)_(t, t')^h e_t'
                     )_(t = 1)^T
$

#pause

*Population loss*: $display(
  ell(theta) := sum_(T=2)^(T_"max") EE_(
  W ~ #scale(80%, reflow: true)[$cal(W)$]
  )[
    || cal(T_theta)(e_(1:T)) - s_(T+1) ||^2
  ]
)$

Notice that $e_(1:T), s_(T+1)$ depend on $W$.

== In-Context Learning

What do we mean precisely by *in-context learning*? In this paper it is defined as follows:

$cal(T)_theta$ *learns autoregressively in-context* the dynamics $s_(t+1) = W s_t$ if $cal(T)_theta (e_(1:T))$ can be decomposed as the composition of two mappings

1. $gamma := Gamma_theta(e_(1:T))$ an *in-context mapping*

2. $psi_gamma (e_(1:T)) := gamma dot s_tau$ a *prediction mapping*, for some $tau in {1, dots, T}$.

#pause

#line(length: 100%, stroke: gray)

In the case of linear RNNs, with $h_(t+1) := A h_t + B x_t$, we have

$
  y_t = sum_(k=1)^t A^(t-k) B W^(k-1) e_1
$

for $y_t approx W^t s_1$, we would need $A, B approx W$. Good performance only for that specific sequence with matrix $W$.

== Paper Structure

- *Augmented Setting* -- Tokens are well approximated by transformers, in-context mapping is *one step of gradient descent*, we can describe the minimizer and the asymptotic behavior of the step size of the inner loss.

- *Non-Augmented Setting*

  - *Unitary Case* -- In-context mapping, orthogonality, convergence of GD, $1$-dim case.

  - *Orthogonal Case* -- In-context mapping, orthogonality.

// #line(length: 100%, stroke: gray)

// - *Problems with $"softmax"$*

// - *Positional Embedding Only* -- Still an optimal solution, but the hessian is not nice and GD can be ill-conditioned.

== Assumption #circ(1)

We assume the matrices in $cal(C)$ commute, this makes them codiagonalizable. So up to a change of basis we can assume

- $cal(C)_U = { "diag"(lambda_1, dots, lambda_d) mid(|) |lambda_i| = 1 }$

- $cal(C)_O = { "diag"(lambda_1, dash(lambda)_1, dots, lambda_delta, dash(lambda)_delta) mid(|) |lambda_i| = 1 }$ with $2 delta = d$

#pause

#v(1em)

$
  W #h(1em) arrow.l.r #h(1em) "diag"(lambda_1, dots, lambda_d) #h(1em) arrow.l.r #h(1em) lambda in CC^d
$

= Augmented Setting

== Augmented Setting -- Architecture

#{
  set align(center + horizon)
  box[
    #set align(left + top)
    #grid(
      columns: 2,
      align: horizon,
      gutter: 1.5em,
      [
        $e_t := (0, s_t, s_(t-1)) in RR^(3d)$

        $display(
          cal(T)_theta (e_(1:T)) := (
            e_T
            + sum_(t=1)^T lr(chevron.l A e_T mid(|) e_t chevron.r_CC) B e_t
          )_(1:d)
        )$
      ],
      image("assets/transformer-2.jpg"),
    )

    #v(1em)

    #pause

    *Lemma.* The augmented tokens $e_(1:T)$ can be arbitrarily well approximated by a transformer-based model.
  ]
}

== Augmented Setting -- In-Context Learning

*Prop (Von Oswald).* $exists theta_0$ such that $Gamma_(theta_0) (e_(1:T)) = W_0 - eta nabla L (W_0, e_(1:T))$ with

$
  L(W_0, e_(1:T)) := 1/2 sum_(t=1)^(T-1) lr(|| s_(t+1) - W s_t ||)^2
$

here $L$ is the *inner loss* and $eta$ is the *step size*.

#pause

*Proof.* Case $W_0 = 0$, let $A := mat(
  0, 0, 0;
  0, 0, 0;
  0, I_d, 0;
)$, $B := mat(
  0, eta I_d, 0;
  0, 0, 0;
  0, 0, 0;
)$

#pause

- $cal(T)_theta (e_(1:T)) = cal(T)_theta ((0, s_t, s_(t-1))_(t=1)^T) = ... = eta sum_(t=1)^T s_(t-1)^top s_T s_t$

- $nabla_W L(0, e_(1:T)) = ... = -sum_(t=1)^(T-1) s_(t+1) s_t^top$

#pause

$=>$ $cal(T)_theta (e_(1:T)) = - eta nabla_W L(0, e_(1:T)) s_T$

== Augmented Setting -- Optimality

*Assumption #circ(2, color: rgb("#649"))*#{
  sym.space.thin
  "."
} We assume $A = mat(
  0, 0, 0;
  0, A_1, A_2;
  0, A_3, A_4;
)$ and $B = mat(
  0, B_1, B_2;
  0, 0, 0;
  0, 0, 0;
)$ with $A_i, B_i$ diagonal.

#pause

*Proposition.* Suppose $cal(C) = cal(C)_U$, assumptions #circ(1) and #circ(2) hold. Then the inner loss is minimal for $theta^*$ such that $a_1^* + a_4^* = a_2^* = b_2^* = 0$ and

$ a_3^* b_1^* = (sum_(T=2)^(T_max) T)/(sum_(T=2)^(T_max) (T^2 + (d-1)T)) $

An optimal $Gamma_(theta^*)$ is _one step of gradient descent_ starting from $lambda = 0$, step size $eta ~ 3 slash 2T_max$.

#pause

*Proof Sketch.* We can explicitly compute the _population loss_ with some long calculations, at the end we get a sum of quadratic terms$...$ The resulting predictive mapping we get that at optimality is

$
  cal(T)_theta^*(e_(1:T)) = -eta^* nabla_W L(0, e_(1:T)) s_T = Gamma_theta^*(e_(1:T)) s_T
  quad
  quad
  "with "
  Gamma_theta (e_(1:T)) := -eta^* nabla_W L(0, e_(1:T))
$

= Non-Augmented Setting

== Non-Augmented Setting -- Architecture

#{
  set align(center + horizon)
  box[
    #set align(left + top)
    #grid(
      columns: (auto, 1fr),
      align: horizon,
      gutter: 1.5em,
      [
        $e_t := s_t in RR^d$

        $display(
          cal(T)_theta (e_(1:T)) :=
          sum_(h=1)^H sum_(t=1)^T P_(T-1, t) lr(chevron.l e_t mid(|) A^h e_(T-1) chevron.r_CC) B^h e_t
        )$
      ],
      image("assets/transformer-3.jpg"),
    )

    #v(1em)

    - The output is the second to last token (this trick lets us achieve zero loss) i.e. $tau = T - 1$

    - There are no residual connections

    - This is still a _causal_ model, we still mask the attention.
  ]
}

== Assumption #circ(3)

We now assume $A^h = "diag"(a_h)$, $B^h = "diag"(b_h)$ with $a_h, b_h in RR^d$.

We also define $mono(A)$, $mono(B)$ as the matrices obtained by concatenating the diagonals of $A^h$, $B^h$ respectively, so that $mono(A), mono(B) in RR^(H times d)$.

#pause

#line(length: 100%, stroke: gray)

*Lemma.* For input tokens $e_(1:T) = (1_d, lambda, dots, lambda^(T-1))$, we have

$
  cal(T)_theta (e_(1:T)) = sum_(t=1)^T P_(T-1, t) [
    mono(B)^top mono(A)
  ] lambda^(t-T+1) dot.o lambda^(t-1)
$

We can notice that choice $P_(T-1, t) := delta_(t=T), mono(B)^top mono(A) = I_d => cal(T)_theta (e_(1:T)) = lambda^T$ is optimal i.e. $ell(theta) = 0$.

== Non-Augmented Setting -- In-Context Learning

*Proposition.* Assuming #circ(1) and #circ(3), then any $theta^*$ such that $ell(theta^*) = 0$ satisfies

- $P_(T-1, t) = 0$ if $t != T$

- $P_(T-1, T) (mono(B)^top mono(A))_(i,i) = 1$ for all $i$

- $(mono(B)^top mono(A))_(i,j) = 0$ for all $i != j$ #only("2-")[*$arrow.squiggly$ orthogonality*]

and $Gamma_(theta^*) (e_(1:T)) = dash(e)_(T-1) dot.o e_T$ and the predictive mapping is $psi_gamma (e_(1:T)) = gamma dot.o e_T$.

== Non-Augmented Setting -- Optimality & Convergence of GD

*Proposition.* The population loss can be written as a quadratic form in $mono(B)^top mono(A)$ and $P$.

#pause

#line(length: 100%, stroke: gray)

This lets us prove optimality in the case of an optimal $P_(T-1, t) = delta_(t=T)$ using a previous result of Nguegnang et al. (2021) that argues that for almost all initial values, _gradient flow_ on $ell$ will converge to a global minimum, that is $mono(B)^top mono(A) = I_d$.

When $P_(T-1, t)$ is also trainable, this is still#footnote[up to this paper] an open problem even for $T_max = 2$.

== Non-Augmented Setting -- $1$-dim Case

*Proposition.* For $H = 1$, $ell(a, b, p) = (p a b - 1)^2$. If at $theta_0$ we have $|p a b - 1| < 1$, gradient flow converges to a global minimum such that $a^* b^* p^* = 1$ is optimal.

#pause

*Proof.* We can consider the trajectories of the parameters under gradient flow $p(t), a(t), b(t)$. The gradients are:

$
  nabla_p ell = 2(p a b - 1)a b = 0
  quad
  quad
  nabla_a ell = 2(p a b - 1)p b = 0
  quad
  quad
  nabla_b ell = 2(p a b - 1)p a = 0 \
  => p a b = 1 or (a b = 0 and p b = 0 and p a = 0)
$

If $p a b = 1$, then $ell = 0$ is optimal.

Otherwise, $p a b = 0$ but $ell(t -> infinity) = 1 > ell(t=0)$ if we start with $|p a b - 1| < 1$. But GD must decrease loss over time $=> bot$. #h(1fr) $qed$

== Conclusion

#let done-check = {
  set text(fill: green.darken(20%), size: 24pt)
  $""^#sym.checkmark.heavy$
}

- *Augmented Setting* -- Tokens are well approximated by transformers#done-check, in-context mapping is *one step of gradient descent*#done-check, we can describe the minimizer and the asymptotic behavior of the step size of the inner loss#done-check.

- *Non-Augmented Setting*

  - *Unitary Case* -- In-context mapping#done-check, orthogonality#done-check, convergence of GD#done-check, $1$-dim case#done-check.

  - *Orthogonal Case* -- In-context mapping, orthogonality.

#pause

#line(length: 100%, stroke: gray)

- *Problems with $"softmax"$*

- *Positional Embedding Only* -- Still an optimal solution, but the hessian is not nice and GD can be ill-conditioned.

#let circ(label, color: black) = {
  $#circle(radius: 0.6em, stroke: 1pt + color)[
    #set align(center + horizon)
    $label$
  ]$
}

= The End
